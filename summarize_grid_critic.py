"""Tables for the image-grid critic runs: collision test, then value accuracy (mean ± std over seeds)."""
import json
from pathlib import Path
import sys

import numpy as np

CASES = ("grid_state", "grid_only", "vlm_state", "state_only")
DRIVERS = ("straight", "early", "late", "policy")
SECONDS = (2.0, 1.0, 0.5)


def cell(values, form="{:.3f}"):
    if not values or None in values:
        return "–"
    return f"{form.format(np.mean(values))} ± {form.format(np.std(values))}"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---" * len(header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def main(root):
    root = Path(root)
    tests, probes = {}, {}
    for case in CASES:
        for path in sorted(root.glob(f"{case}/seed*/after_test_metrics.json")):
            tests.setdefault(case, []).append(json.loads(path.read_text()))
        for path in sorted(root.glob(f"{case}/seed*/collision_probe/summary.json")):
            probes.setdefault(case, []).append(json.loads(path.read_text()))
    if not tests:
        raise SystemExit(f"No finished runs under {root}")

    print(f"# Image-grid critic: {root.name}\n")
    print("## Collision test\n")
    print("Share of unseen layouts where the colliding run is valued lower than the avoiding run,")
    print("by time before contact. A critic passes with at least 90% at 1 s.\n")
    rows = []
    for case, runs in probes.items():
        at = [{r["seconds_before"]: r for r in run["all"]["times"]} for run in runs]
        rows.append([case, *(cell([a[s]["value_ranked_right"] for a in at], "{:.0%}") for s in SECONDS),
                     cell([a[1.0]["value_collide"] - a[1.0]["value_avoid"] for a in at], "{:+.2f}"),
                     f"{sum(run['passed'] for run in runs)} of {len(runs)}"])
    table(["Critic", *(f"{s:g} s" for s in SECONDS), "Value gap at 1 s", "Seeds passed"], rows)

    print("## Value accuracy on the test episodes\n")
    print("Mean absolute error of the value ↓. Navigation includes the crossing episodes.\n")
    groups = [("Formation", "by_task", "formation_control"), ("Navigation", "by_task", "goal_to_goal")]
    groups += [(f"Crossing: {d}", "by_stage", d) for d in DRIVERS]
    rows = []
    for case, runs in tests.items():
        row = [case]
        for _, by, key in groups:
            results = [run[by].get(key) for run in runs]
            row.append(cell([r["value"]["mae"] if r and r["value"] else None for r in results]))
        rows.append(row)
    table(["Critic", *(name for name, _, _ in groups)], rows)

    unfinished = [f"{case} ({len(probes.get(case, []))} of 3)" for case in CASES if len(probes.get(case, [])) < 3]
    if unfinished:
        print("Not finished: " + ", ".join(unfinished))


if __name__ == "__main__":
    main(sys.argv[1])
