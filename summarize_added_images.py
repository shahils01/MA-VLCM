"""SmolVLM + LoRA added to a trained states critic, against that critic and against training both together.

    python summarize_added_images.py STATES_ROOT NEW [after_test | best_validation]

Rows of differences are critic minus state_goal; brackets: 95% intervals over layouts, seeds averaged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_collision_critic import COLUMNS, per_layout, ranking, warned_at
from summarize_ood_value import paired


def main(states_root, new, split="after_test"):
    old, new = Path(states_root), Path(new)
    critics = {"state_goal": old / "state_goal", "lora_goal, trained together": old / "lora_goal",
               "added, state part fixed": new / "lora_goal_fixed", "added, state part 10x slower": new / "lora_goal_tuned"}
    data = {name: [pd.read_csv(f, usecols=COLUMNS).sort_values(["episode", "anchor"]).reset_index(drop=True)
                   for f in sorted(folder.glob(f"seed*/{split}_predictions.csv"))] for name, folder in critics.items()}
    data = {name: runs for name, runs in data.items() if runs}
    print(f"# {new.name}, {split}\n")
    base = data["state_goal"]
    sums = {name: sum(per_layout(d)[0] for d in runs) for name, runs in data.items()}
    parts = per_layout(base[0])[1]
    draws = np.random.default_rng(0).integers(0, len(sums["state_goal"]), (4000, len(sums["state_goal"])))

    def mean(t, part, pick=slice(None)):
        return t[part, "sum"].to_numpy()[pick].sum(-1) / np.maximum(t[part, "n"].to_numpy()[pick].sum(-1), 1)

    rows, differences = {}, {}
    for name, runs in data.items():
        if len(runs) != len(base):
            print(f"{name}: {len(runs)} of {len(base)} seeds\n")
            continue
        t = sums[name]
        assert t.index.equals(sums["state_goal"].index), "Different layouts"
        row = {part: f"{mean(t, part):.{0 if '%' in part else 3}f}" for part in parts}
        row["Collision AUROC, last second"] = f"{np.mean([ranking(d) for d in runs]):.3f}"
        row["Warned 0.5 s ahead at 10% false alarms (%)"] = " / ".join(f"{warned_at(d):.1f}" for d in runs)
        row["Right instruction, swapped (%)"] = f"{np.mean([paired(d)['all'].mean() for d in runs]):.1f}"
        row["NLL, all clips"] = " / ".join(f"{d.nll.mean():.3f}" for d in runs)
        row["Mean change of value from state_goal"] = " / ".join(
            f"{(d.predicted_value - b.predicted_value).abs().mean():.3f}" for d, b in zip(runs, base))
        chosen = [best_epoch(f) for f in sorted(critics[name].glob("seed*"))]
        row["Validation loss that chose the epoch"] = " / ".join(f"{loss:.3f}" for loss, _ in chosen)
        row["Chosen epoch"] = " / ".join(str(epoch) for _, epoch in chosen)
        rows[name] = row
        if name != "state_goal":
            cells = {}
            for part in parts:
                low, high = np.quantile(mean(t, part, draws) - mean(sums["state_goal"], part, draws), [.025, .975])
                digits = 0 if "%" in part else 3
                cells[part] = f"{mean(t, part) - mean(sums['state_goal'], part):+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"
            differences[name] = cells
    for title, table in (("Critics (seed 42 / seed 43 where two numbers)", rows), ("Critic minus state_goal", differences)):
        table = pd.DataFrame(table)
        print(f"## {title}\n\n| | " + " | ".join(table.columns) + " |\n" + "|---" * (len(table.columns) + 1) + "|")
        for part, row in table.iterrows():
            print(f"| {part} | " + " | ".join(row) + " |")
        print()


def best_epoch(folder):
    """0 means that no epoch improved on the start: the critic is still state_goal."""
    score = lambda m: m["macro_task_normalized_mse"]
    best, epoch = score(json.loads((folder / "before_validation_metrics.json").read_text())), 0
    for line in (folder / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        if score(record["validation"]) < best:
            best, epoch = score(record["validation"]), record["epoch"]
    return best, epoch


if __name__ == "__main__":
    main(*sys.argv[1:])
