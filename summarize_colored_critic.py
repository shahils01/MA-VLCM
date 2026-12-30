"""Test tables of the coloured-navigation critics: does the critic use image and instruction?"""
import json
from pathlib import Path
import sys

import numpy as np


def cell(values, scale=1., digits=3):
    values = [v for v in values if v is not None]
    return f"{scale * np.mean(values):.{digits}f} ± {scale * np.std(values):.{digits}f}" if values else "–"


def main(root):
    root = Path(root)
    runs = {}
    for name in ("test", "test_unseen"):
        for path in sorted(root.glob(f"*/seed*/after_{name}_metrics.json")):
            runs.setdefault(path.parent.parent.name, {}).setdefault(name, []).append(json.loads(path.read_text()))
    if not runs:
        raise SystemExit(f"No finished runs under {root}")
    print(f"# Coloured-navigation critics: {root.name}\n")
    print("Mean ± standard deviation over seeds.\n\n## Paired instruction test (%)\n")
    print("Same motion, right or wrong instruction: how often the right one gets the higher value. "
          "Ignoring the text gives 50% on swapped and unseen. Late = last third of the motion.\n")
    columns = [(split, subset, part) for split, subset in (("test", "same"), ("test", "swapped"), ("test_unseen", "unseen"))
               for part in ("all", "late")]
    print("| Critic | Seeds | " + " | ".join(f"{subset}, {part}" for _, subset, part in columns) + " |")
    print("|---" * (len(columns) + 2) + "|")
    for case, splits in runs.items():
        cells = [cell([m["paired_instruction"].get(subset, {}).get(part, {}).get("accuracy") for m in splits.get(split, [])], 100, 1)
                 for split, subset, part in columns]
        print(f"| {case} | {len(splits.get('test', []))} | " + " | ".join(cells) + " |")
    metrics = (("Outcome NLL ↓", lambda r: r["nll"]), ("Value MAE ↓", lambda r: r["value"]["mae"]),
               ("Value R² ↑", lambda r: r["value"]["r2"]), ("P(success) AUROC ↑", lambda r: r["success_auroc"]))
    for split, title in (("test", "Test, trained colour pairs"), ("test_unseen", "Test, unseen colour pairs")):
        print(f"\n## {title}\n\nValue and AUROC use finished episodes only.\n")
        print("| Critic | " + " | ".join(name for name, _ in metrics) + " |")
        print("|---" * (len(metrics) + 1) + "|")
        for case, splits in runs.items():
            print(f"| {case} | " + " | ".join(cell([read(m) for m in splits.get(split, [])]) for _, read in metrics) + " |")


if __name__ == "__main__":
    main(sys.argv[1])
