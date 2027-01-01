"""Tables of ood_value_test.py. Seeds are averaged per clip score; 95% intervals resample layouts.

    python summarize_ood_value.py OOD_FOLDER
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CHANGES = ("original", "text_new_wording", "text_none", "text_other_scene", "image_white_floor", "image_square_goals",
           "image_blur", "image_dark", "image_extra_goal", "image_empty_floor", "image_other_scene")
CRITICS = ("state_only", "vlm_state", "grid_state", "lora_grid_state")
COLUMNS = ["episode", "anchor", "stage", "layout", "subset", "assignment", "event", "predicted_value", "contract_return"]


def paired(d):
    """Per layout: how often the right instruction gets the higher value, all and last third (%)."""
    d = d[d.stage.isin(["avoid", "wrong_goals"]) & (d.subset == "swapped")]
    to = np.where(d.stage == "avoid", d.assignment, d.assignment.map({"A": "B", "B": "A"}))
    p = d.assign(to=to).pivot_table(index=["layout", "to", "anchor"], columns="stage", values="predicted_value").dropna()
    gap = p.avoid - p.wrong_goals
    wins = pd.Series(np.where(gap.abs() < 1e-6, .5, gap > 0), index=p.index)
    rows = {k: (v.mean(), v.iloc[-max(1, len(v) // 3):].mean()) for k, v in wins.groupby(level=[0, 1])}
    return 100 * pd.DataFrame(rows, index=["all", "late"]).T.groupby(level=0).mean()


def main(root):
    root, rng = Path(root), np.random.default_rng(0)
    files = {(c, x, s.name): s / f"{x}_predictions.csv" for c in CRITICS for s in sorted((root / c).glob("seed*"))
             for x in CHANGES if (s / f"{x}_predictions.csv").exists()}
    with ThreadPoolExecutor(8) as pool:
        data = dict(zip(files, pool.map(lambda f: pd.read_csv(f, usecols=COLUMNS).sort_values(["episode", "anchor"])
                                        .reset_index(drop=True), files.values())))
    seeds = {c: sorted({k[2] for k in data if k[0] == c}) for c in CRITICS}

    def per_layout(c, x):
        """Sums per layout, over seeds: absolute error and its count (finished episodes), |change|, count."""
        x = x if (c, x, seeds[c][0]) in data else "original"            # states only: nothing changes
        total = 0
        for s in seeds[c]:
            d, o = data[c, x, s], data[c, "original", s]
            done = d.event >= 0
            total = total + pd.DataFrame(dict(
                error=(d.predicted_value - d.contract_return).abs().where(done, 0.), n=done.astype(float),
                change=(d.predicted_value - o.predicted_value).abs(), m=1.)).groupby(d.layout).sum()
        return total.to_numpy()

    def ratio(a, i, j, pick):
        return a[pick, i].sum(-1) / a[pick, j].sum(-1)

    def text(value, samples, digits=3, sign=False):
        low, high = np.quantile(samples, [.025, .975])
        f = f"{'+' if sign else ''}.{digits}f"
        return f"{value:{f}} [{low:{f}}, {high:{f}}]"

    for c in CRITICS:
        if not seeds[c]:
            continue
        print(f"\n## {c}\n\n| Change | Value error | Against original | Against `state_only` | Mean change of value | "
              "Correlation with original | Swapped, all (%) | Swapped, late (%) |\n" + "|---" * 8 + "|")
        base, states = per_layout(c, "original"), per_layout("state_only", "original")
        draws = rng.integers(0, len(base), (5000, len(base)))
        every = np.arange(len(base))
        for x in CHANGES:
            if (c, x, seeds[c][0]) not in data:
                continue
            a = per_layout(c, x)
            scores = sum(paired(data[c, x, s]) for s in seeds[c]) / len(seeds[c])
            pick = rng.integers(0, len(scores), (5000, len(scores)))
            corr = np.mean([np.corrcoef(data[c, x, s].predicted_value, data[c, "original", s].predicted_value)[0, 1]
                            for s in seeds[c]])
            against = [text(ratio(a, 0, 1, every) - ratio(b, 0, 1, every), ratio(a, 0, 1, draws) - ratio(b, 0, 1, draws), sign=True)
                       for b in (base, states)]
            print(f"| {x} | {ratio(a, 0, 1, every):.3f} | {against[0]} | {against[1]} | {ratio(a, 2, 3, every):.3f} | {corr:.3f} | "
                  + " | ".join(text(scores[k].mean(), scores[k].to_numpy()[pick].mean(1), 1) for k in ("all", "late")) + " |")


if __name__ == "__main__":
    main(sys.argv[1])
