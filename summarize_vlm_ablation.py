"""Test-set comparison of the five critics in one VLM ablation run (mean ± std over seeds)."""
import json
from pathlib import Path
import sys

import numpy as np

CASES = ("state_only", "cnn_state", "vlm_state", "vlm_only", "cnn_only")
# (column, how to read it from the metrics of one task); value errors use completed episodes only
METRICS = (
    ("Outcome NLL ↓", lambda r: r["nll"]),
    ("Value MAE ↓", lambda r: r["value"]["mae"]),
    ("Value R² ↑", lambda r: r["value"]["r2"]),
    ("Value Spearman ↑", lambda r: r["value_contract_return_spearman"]),
    ("P(success) AUROC ↑", lambda r: r["success_auroc"]),
    ("P(success) Brier ↓", lambda r: r["success_brier"]),
)


def main(root):
    root = Path(root)
    runs = {}
    for case in CASES:
        for path in sorted(root.glob(f"{case}/seed*/after_test_metrics.json")):
            runs.setdefault(case, {})[path.parent.name] = json.loads(path.read_text())
    if not runs:
        raise SystemExit(f"No finished runs under {root}")

    print(f"# VLM ablation: {root.name}\n")
    print("Test set, mean ± standard deviation over seeds. ↑ higher is better, ↓ lower is better.\n")
    tasks = sorted(next(iter(next(iter(runs.values())).values()))["by_task"])
    for task in tasks:
        print(f"## {task}\n")
        print("| Critic | Seeds | " + " | ".join(name for name, _ in METRICS) + " |")
        print("|---" * (len(METRICS) + 2) + "|")
        for case, seeds in runs.items():
            cells = []
            for _, read in METRICS:
                values = [read(m["by_task"][task]) for m in seeds.values()]
                # AUROC is undefined when every test episode ends the same way.
                cells.append("–" if None in values else f"{np.mean(values):.3f} ± {np.std(values):.3f}")
            print(f"| {case} | {len(seeds)} | " + " | ".join(cells) + " |")
        print()

    print("## Trainable weights\n")
    for case in runs:
        run = json.loads(next(iter(sorted(root.glob(f"{case}/seed*/run.json")))).read_text())
        print(f"- {case}: {run['trainable_parameters']:,}")
    missing = [case for case in CASES if case not in runs]
    if missing:
        print(f"\nNot finished: {', '.join(missing)}")


if __name__ == "__main__":
    main(sys.argv[1])
