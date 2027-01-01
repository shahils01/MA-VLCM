"""Do the critics see collisions coming, and at what cost elsewhere? Old and new training side by side.

    python summarize_collision_critic.py BASELINES NEW [after_test | best_validation]

Reads <name>_predictions.csv (default after_test: test set, trained colour pairs). Brackets: 95% intervals over layouts, seeds averaged.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from contract_eval import auroc
from summarize_ood_value import paired

# Name, folder in the old runs, folder in the new runs
CRITICS = (("States, goal hidden", "state_only", "state_only"), ("SmolVLM + LoRA, goal hidden", "lora_critic/grid_state", "lora_state"),
           ("States, goal given", "state_goal", "state_goal"), ("SmolVLM + LoRA, goal given", None, "lora_goal"))
ALARM = .5                                              # P(collision) that counts as a warning
COLUMNS = ["episode", "anchor", "layout", "stage", "subset", "assignment", "termination_reason", "event", "tau", "nll",
           "predicted_value", "contract_return", "p_success", "p_collision", "p_out_of_bounds", "p_other_failure"]


def per_layout(d):
    """Sums and counts per layout of everything that is a plain mean."""
    d = d.sort_values(["episode", "anchor"])
    error = (d.predicted_value - d.contract_return).abs()
    crash, near = d.termination_reason == "collision", d.tau <= 1 + 1e-6
    best = d[["p_success", "p_collision", "p_out_of_bounds", "p_other_failure"]].to_numpy().argmax(1)
    alarm = (d.p_collision > ALARM).groupby(d.episode).transform("max")
    warned = ((d.p_collision > ALARM) & (d.tau >= .5 - 1e-6)).groupby(d.episode).transform("max")
    first = ~d.episode.duplicated()
    parts = {"Value error, all": (error, d.event >= 0), "Value error, success": (error, d.termination_reason == "success"),
             "Value error, collision": (error, crash), "Value error, out of bounds": (error, d.termination_reason == "out_of_bounds"),
             "Value 0-1 s before a collision": (d.predicted_value, crash & near),
             "Collision is the likeliest ending (%)": (100. * (best == 1), crash),
             "Collisions warned of 0.5 s ahead (%)": (100. * warned, crash & first),
             "False alarms, other episodes (%)": (100. * alarm, ~crash & first)}
    out = {}
    for name, (value, mask) in parts.items():
        out[name, "sum"] = pd.Series(value, d.index).where(mask, 0.).groupby(d.layout).sum()
        out[name, "n"] = mask.astype(float).groupby(d.layout).sum()
    return pd.DataFrame(out), list(parts)


def ranking(d):
    """AUROC of P(collision): the last second before a collision against episodes without one."""
    crash = d.termination_reason == "collision"
    keep = ~crash | (d.tau <= 1 + 1e-6)
    return auroc(d.p_collision[keep], crash[keep])


def warned_at(d, false_alarms=.1):
    """Collisions warned of 0.5 s ahead (%) when the alarm level gives every critic the same false alarms."""
    crash = d.termination_reason == "collision"
    top = d[~crash | (d.tau >= .5 - 1e-6)].groupby("episode").agg(p=("p_collision", "max"), reason=("termination_reason", "first"))
    hit = top.reason == "collision"
    return 100 * (top.p[hit] > np.quantile(top.p[~hit], 1 - false_alarms)).mean()


def folder_of(root, before, after):
    """The earlier run of a critic: old training, or another version with the new names."""
    return next((Path(root) / name for name in (before, after) if name and (Path(root) / name).exists()), None)


def main(old, new, name="after_test"):
    split = name
    rng, rows, names, sums = np.random.default_rng(0), {}, [], {}
    for title, before, after in CRITICS:
        for label, folder in (("before", folder_of(old, before, after)), ("new", Path(new) / after)):
            files = sorted(folder.glob(f"seed*/{split}_predictions.csv")) if folder else []
            files = [f for f in files if label == "new" or (Path(new) / after / f.parent.name / f.name).exists()]
            if not files:
                continue
            data = [pd.read_csv(f, usecols=COLUMNS) for f in files]
            tables = [per_layout(d) for d in data]
            names, total = tables[0][1], sum(t for t, _ in tables)
            sums[title, label] = total
            draws = rng.integers(0, len(total), (4000, len(total)))
            cells = {"Seeds": str(len(files))}
            for name in names:
                s, n = total[name, "sum"].to_numpy(), total[name, "n"].to_numpy()
                low, high = np.nanquantile(s[draws].sum(1) / np.maximum(n[draws].sum(1), 1), [.025, .975])
                digits = 0 if "%" in name else 3
                cells[name] = f"{s.sum() / n.sum():.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"
            cells["Collision AUROC, last second"] = f"{np.mean([ranking(d) for d in data]):.3f}"
            cells["Warned 0.5 s ahead at 10% false alarms (%)"] = f"{np.mean([warned_at(d) for d in data]):.0f}"
            scores = sum(paired(d) for d in data) / len(data)
            pick = rng.integers(0, len(scores), (4000, len(scores)))
            for part in ("all", "late"):
                low, high = np.quantile(scores[part].to_numpy()[pick].mean(1), [.025, .975])
                cells[f"Right instruction, swapped, {part} (%)"] = f"{scores[part].mean():.1f} [{low:.1f}, {high:.1f}]"
            cells["NLL, all clips"] = f"{np.mean([d.nll.mean() for d in data]):.3f}"
            rows[f"{title}, {label}"] = cells
    if not rows:
        raise SystemExit("No finished runs")
    print(f"# {Path(new).name} against {Path(old).name}, {split}\n")
    table = pd.DataFrame(rows).T
    print("| Critic | " + " | ".join(table.columns) + " |\n" + "|---" * (len(table.columns) + 1) + "|")
    for name, row in table.iterrows():
        print(f"| {name} | " + " | ".join(row) + " |")
    print("\n## Differences (negative value error = better)\n\n| Comparison | " + " | ".join(names) + " |\n" + "|---" * (len(names) + 1) + "|")
    weight = "new"
    for title, a, b in [(f"{t}: new - old", (t, weight), (t, "before")) for t, *_ in CRITICS] + [
            (f"LoRA - states, {goal}", (f"SmolVLM + LoRA, {goal}", weight), (f"States, {goal}", weight)) for goal in ("goal hidden", "goal given")]:
        if a not in sums or b not in sums:
            continue
        x, y = sums[a], sums[b]
        assert x.index.equals(y.index), "Different test layouts"
        draws, cells = rng.integers(0, len(x), (4000, len(x))), []
        for name in names:
            def mean(t, pick):
                return t[name, "sum"].to_numpy()[pick].sum(-1) / np.maximum(t[name, "n"].to_numpy()[pick].sum(-1), 1)
            every = np.arange(len(x))
            low, high = np.quantile(mean(x, draws) - mean(y, draws), [.025, .975])
            digits = 0 if "%" in name else 3
            cells.append(f"{mean(x, every) - mean(y, every):+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
        print(f"| {title} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
