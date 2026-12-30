"""Evaluation for outcome-time critics, plus unit-free metrics shared by every critic."""

import csv
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from contract import OUTCOMES, hazard_nll, hazard_readout
from data_utils import collate_clips


def _ranks(values):
    """Zero-based ranks; ties share their average rank."""
    _, inverse, counts = np.unique(np.asarray(values, float), return_inverse=True, return_counts=True)
    stop = np.cumsum(counts)
    return ((stop - counts + stop - 1) / 2)[inverse.reshape(-1)]


def auroc(scores, labels):
    """Probability a random positive scores above a random negative (Mann-Whitney)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    positives, negatives = labels.sum(), (~labels).sum()
    if not positives or not negatives:
        return None
    ranks = _ranks(scores)
    return float((ranks[labels].sum() - positives * (positives - 1) / 2) / (positives * negatives))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return None
    a, b = _ranks(x[keep]), _ranks(y[keep])
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def ranking_metrics(rows, score_key):
    """Comparable across native and contract critics: only orderings are used.

    Success AUROC uses completed episodes only (a timeout's eventual outcome is unknown).
    """
    complete = [r for r in rows if r.get("event", 0) >= 0]
    return dict(
        success_auroc=auroc([r[score_key] for r in complete], [bool(r["success"]) for r in complete]),
        contract_return_spearman=spearman([r[score_key] for r in rows],
                                          [r.get("contract_return", math.nan) for r in rows]),
    )


def _regression(pred, target):
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    if not len(pred):
        return None
    error = pred - target
    variance = target.var()
    return dict(mse=float(np.mean(error ** 2)), mae=float(np.mean(np.abs(error))),
                r2=float(1 - np.mean(error ** 2) / variance) if variance > 0 else None,
                count=int(len(pred)))


def paired_instruction_test(rows):
    """Does the critic use the instruction? The `avoid` and `wrong_goals` drivers of a layout move
    identically to the same goals, but only for `avoid` are these the goals the text names.
    Counts how often, at the same time, the critic values the right episode higher (ties: half).

    A critic that ignores the text gets 50% on `swapped` and `unseen`, where the images are equal
    too. Pairs count equally within a layout, layouts count equally; se is over layouts.
    Early and late are the first and last third of the motion: at the start no critic can know."""
    pairs = {}
    for r in rows:
        if r.get("stage") in ("avoid", "wrong_goals") and r.get("layout") is not None:
            driven_to = r["assignment"] if r["stage"] == "avoid" else {"A": "B", "B": "A"}[r["assignment"]]
            pairs.setdefault((r["subset"], r["layout"], driven_to), {}).setdefault(r["stage"], {})[r["anchor"]] = \
                r["predicted_value"]
    scores = {}
    for (subset, layout, _), pair in pairs.items():
        if len(pair) < 2:
            continue
        shared = sorted(pair["avoid"].keys() & pair["wrong_goals"].keys())
        gap = np.array([pair["avoid"][t] - pair["wrong_goals"][t] for t in shared])
        wins = np.where(np.abs(gap) < 1e-6, .5, gap > 0)
        third = max(1, len(shared) // 3)
        for part, values in (("all", wins), ("early", wins[:third]), ("late", wins[-third:])):
            scores.setdefault(subset, {}).setdefault(part, {}).setdefault(layout, []).append(values.mean())
    result = {}
    for subset, parts in scores.items():
        for part, layouts in parts.items():
            means = np.array([np.mean(v) for v in layouts.values()])
            result.setdefault(subset, {})[part] = dict(
                accuracy=float(means.mean()), layouts=len(means),
                se=float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else None)
    return result


def outcome_metrics(rows):
    complete = [r for r in rows if r["event"] >= 0]
    result = dict(rows=len(rows), episodes=len({r["episode"] for r in rows}),
                  nll=float(np.mean([r["nll"] for r in rows])) if rows else None,
                  value=_regression([r["predicted_value"] for r in complete], [r["contract_return"] for r in complete]),
                  shaped_value=_regression([r["predicted_shaped_value"] for r in complete],
                                           [r["contract_return"] - r["potential"] for r in complete]),
                  progress_mae=float(np.mean([abs(r["predicted_progress"] - r["progress"]) for r in rows]))
                  if rows and "predicted_progress" in rows[0] else None)
    if complete:
        success = np.array([r["event"] == 0 for r in complete])
        p_success = np.array([r["p_success"] for r in complete])
        predicted = np.array([np.argmax([r[f"p_{name}"] for name in OUTCOMES]) for r in complete])
        result.update(
            success_brier=float(np.mean((p_success - success) ** 2)),
            success_auroc=auroc(p_success, success),
            outcome_accuracy=float(np.mean(predicted == np.array([r["event"] for r in complete]))),
        )
        succeeded = [r for r in complete if r["event"] == 0]
        if succeeded:
            result["success_time_mae_s"] = float(np.mean([abs(r["expected_success_time"] - r["tau"]) for r in succeeded]))
    result.update({f"value_{k}": v for k, v in ranking_metrics(rows, "predicted_value").items()})
    return result


@torch.no_grad()
def evaluate_outcome(model, dataset, batch_size, device, output_dir, split_name, accelerator=None, num_workers=0):
    from accelerate.utils import send_to_device

    model.eval()
    if accelerator is not None:
        from torch.utils.data import Subset
        dataset = Subset(dataset, range(accelerator.process_index, len(dataset), accelerator.num_processes))
    rows = []
    edges = model.cfg.time_bin_edges
    for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_clips, num_workers=num_workers,
                            pin_memory=device.type == "cuda", **({"prefetch_factor": 2} if num_workers else {})):
        metadata = batch.pop("metadata")
        batch = send_to_device(batch, device, non_blocking=True)
        out = model(batch, return_outputs=True)
        read = hazard_readout(out["logits"], edges, model.contract)
        nll = hazard_nll(out["logits"], batch["tau"], batch["event"], edges)
        columns = dict(predicted_value=read["value"], nll=nll, p_no_event=read["no_event_prob"],
                       expected_success_time=read["expected_success_time"],
                       tau=batch["tau"], event=batch["event"], contract_return=batch["contract_return"],
                       progress=batch["progress"], potential=batch["potential"])
        columns.update({f"p_{name}": read["outcome_prob"][:, i] for i, name in enumerate(OUTCOMES)})
        if "progress" in out:
            columns["predicted_progress"] = out["progress"]
        columns = {k: v.float().cpu().tolist() if k != "event" else v.cpu().tolist() for k, v in columns.items()}
        for i, info in enumerate(metadata):
            row = dict(info, **{k: v[i] for k, v in columns.items()})
            row["predicted_shaped_value"] = row["predicted_value"] - row["potential"]
            rows.append(row)
    if accelerator is not None:
        from accelerate.utils import gather_object
        rows = gather_object(rows)
        if not accelerator.is_main_process:
            return None
    rows.sort(key=lambda r: (r["episode"], r["anchor"]))
    with (output_dir / f"{split_name}_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(key for row in rows for key in row))
        writer.writeheader()
        writer.writerows(rows)
    metrics = outcome_metrics(rows)
    for key in ("task_domain", "num_agents", "stage", "noise", "termination_reason"):
        metrics[f"by_{key}"] = {str(v): outcome_metrics([r for r in rows if r[key] == v])
                                for v in sorted({r[key] for r in rows}, key=str)}
    colored = [r for r in rows if r.get("subset")]
    if colored:
        metrics["by_subset"] = {s: outcome_metrics([r for r in colored if r["subset"] == s])
                                for s in sorted({r["subset"] for r in colored})}
        metrics["paired_instruction"] = paired_instruction_test(colored)
    metrics["by_task"] = metrics.pop("by_task_domain")
    for task, result in metrics["by_task"].items():
        selected = [r for r in rows if r["task_domain"] == task]
        result["by_num_agents"] = {str(n): outcome_metrics([r for r in selected if r["num_agents"] == n])
                                   for n in sorted({r["num_agents"] for r in selected})}
        result["by_stage"] = {s: outcome_metrics([r for r in selected if r["stage"] == s])
                              for s in sorted({r["stage"] for r in selected})}
    return metrics
