"""Markdown comparison of the four critics in one contract run root (test split)."""
import json
from pathlib import Path
import sys

CASES = ("native_shared", "native_task", "contract_scalar", "contract_outcome")


def fmt(value):
    return "–" if value is None else f"{value:.3f}"


def main(root):
    root = Path(root)
    metrics = {}
    for case in CASES:
        path = root / case / "after_test_metrics.json"
        if path.exists():
            metrics[case] = json.loads(path.read_text())
    if not metrics:
        raise SystemExit(f"No after_test_metrics.json under {root}")
    tasks = sorted({task for m in metrics.values() for task in m["by_task"]})
    print(f"# Critic comparison: {root.name}\n")
    print("Ranking metrics use only orderings, so native-reward and contract critics are comparable. "
          "Success AUROC uses completed test episodes; Spearman is against the common contract return.\n")
    for task in tasks:
        print(f"## {task}\n")
        print("| Critic | Value: success AUROC | Value: Spearman vs contract return | Value R² (own target) "
              "| P(success) AUROC | P(success) Brier | Outcome NLL | Progress MAE |")
        print("|---|---|---|---|---|---|---|---|")
        for case, m in metrics.items():
            r = m["by_task"].get(task)
            if r is None:
                continue
            if case == "contract_outcome":
                print(f"| {case} | {fmt(r.get('value_success_auroc'))} | {fmt(r.get('value_contract_return_spearman'))} "
                      f"| {fmt((r.get('value') or {}).get('r2'))} | {fmt(r.get('success_auroc'))} "
                      f"| {fmt(r.get('success_brier'))} | {fmt(r.get('nll'))} | {fmt(r.get('progress_mae'))} |")
            else:
                print(f"| {case} | {fmt(r.get('success_auroc'))} | {fmt(r.get('contract_return_spearman'))} "
                      f"| {fmt(r.get('r2'))} | – | – | – | – |")
        print()
    outcome = metrics.get("contract_outcome")
    if outcome:
        print("## contract_outcome by stage and team size\n")
        print("| Task | Group | P(success) AUROC | Brier | Value MAE | Success-time MAE (s) |")
        print("|---|---|---|---|---|---|")
        for task in tasks:
            r = outcome["by_task"][task]
            for kind in ("by_stage", "by_num_agents"):
                for group, g in r.get(kind, {}).items():
                    print(f"| {task} | {kind[3:]}={group} | {fmt(g.get('success_auroc'))} | {fmt(g.get('success_brier'))} "
                          f"| {fmt((g.get('value') or {}).get('mae'))} | {fmt(g.get('success_time_mae_s'))} |")


if __name__ == "__main__":
    main(sys.argv[1])
