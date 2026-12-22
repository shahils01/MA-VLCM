"""Held-out value and team-progress analysis for the contract_h200 critics (3-6 agents).

Reads each critic's after_test_predictions.csv (no model rerun) and writes, per task and
team size: value accuracy against each critic's own target, unit-free ranking metrics,
progress-head accuracy (contract_outcome) and how closely each value tracks recorded
team progress inside an episode.

    python utils/analyze_contract_value_progress.py outputs/palmetto/contract_h200_22405585
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

CRITICS = ("native_shared", "native_task", "contract_scalar", "contract_outcome")
TASKS = {"formation_control": "Formation", "goal_to_goal": "Navigation (go-to-goal)"}
AGENTS = (3, 4, 5, 6)
# Validated reference categorical slots (light mode), fixed order per critic.
COLORS = dict(zip(CRITICS, ("#257de0", "#f47230", "#00b894", "#6a4ce2")))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(root):
    outcome = pd.read_csv(root / "contract_outcome/after_test_predictions.csv")
    keys = ["episode", "anchor"]
    # Recorded progress and contract labels come from the outcome critic's CSV (all test frames).
    labels = outcome[keys + ["progress", "predicted_progress", "p_success", "tau"]]
    frames = {}
    for critic in CRITICS:
        df = pd.read_csv(root / critic / "after_test_predictions.csv")
        if critic == "contract_outcome":
            # Own target: the contract return; NaN for censored (timeout) episodes.
            df["target_return"] = np.where(df["termination_reason"].isin(["timeout", "max_steps"]),
                                           np.nan, df["contract_return"])
        else:
            df = df.merge(labels, on=keys, how="left", validate="one_to_one")
            if df["progress"].isna().any():
                raise ValueError(f"{critic}: test frames missing from the outcome critic's CSV")
        frames[critic] = df
    return frames


def safe_auc(y, s):
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def r2(pred, target):
    var = np.sum((target - target.mean()) ** 2)
    return float(1 - np.sum((pred - target) ** 2) / var) if var > 1e-12 else np.nan


def within_episode_spearman(df, a, b):
    values = []
    for _, g in df.groupby("episode"):
        if len(g) >= 5 and g[a].std() > 1e-8 and g[b].std() > 1e-8:
            values.append(spearmanr(g[a], g[b]).statistic)
    return float(np.median(values)) if values else np.nan


def value_rows(frames):
    rows = []
    for critic, df in frames.items():
        for task in TASKS:
            for n in (*AGENTS, "all"):
                g = df[(df.task_domain == task) & ((df.num_agents == n) if n != "all" else True)]
                done = g[g.target_return.notna()]
                first = done[done.anchor == 0]
                p, t = done.predicted_value.to_numpy(), done.target_return.to_numpy()
                rows.append(dict(
                    critic=critic, task=task, agents=n, episodes=done.episode.nunique(), frames=len(done),
                    mae=float(np.mean(np.abs(p - t))), mae_over_target_std=float(np.mean(np.abs(p - t)) / t.std()),
                    r2=r2(p, t), pearson=float(np.corrcoef(p, t)[0, 1]),
                    spearman_vs_contract_return=float(spearmanr(p, done.contract_return).statistic),
                    success_auroc_all_frames=safe_auc(done.success, p),
                    success_auroc_initial=safe_auc(first.success, first.predicted_value),
                    episode_spearman_value_vs_progress=within_episode_spearman(done, "predicted_value", "progress"),
                    episode_spearman_target_vs_progress=within_episode_spearman(done, "target_return", "progress"),
                ))
    return pd.DataFrame(rows)


def progress_rows(df):
    rows = []
    for task in TASKS:
        for n in (*AGENTS, "all"):
            g = df[(df.task_domain == task) & ((df.num_agents == n) if n != "all" else True)]
            p, t = g.predicted_progress.to_numpy(), g.progress.to_numpy()
            final = g.loc[g.groupby("episode").anchor.idxmax()]
            rows.append(dict(
                task=task, agents=n, episodes=g.episode.nunique(), frames=len(g),
                timeout_episodes=g[g.termination_reason.isin(["timeout", "max_steps"])].episode.nunique(),
                progress_mae=float(np.mean(np.abs(p - t))), progress_r2=r2(p, t),
                progress_pearson=float(np.corrcoef(p, t)[0, 1]),
                episode_spearman=within_episode_spearman(g, "predicted_progress", "progress"),
                final_frame_mae=float(np.mean(np.abs(final.predicted_progress - final.progress))),
                success_auroc_p_success=safe_auc(g.success, g.p_success),
            ))
    return pd.DataFrame(rows)


def by_progress_bin(df, column):
    bins = np.linspace(0, 1, 11)
    g = df.assign(bin=pd.cut(df.progress, bins, include_lowest=True))
    return g.groupby(["task_domain", "bin"], observed=True)[column].mean().unstack(0)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)


def figures(frames, values, progress, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK})

    # 1. Value R2 and initial-state success AUROC by team size, per critic.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    width = .2
    for col, task in enumerate(TASKS):
        for row, (metric, label) in enumerate((("r2", "Value R² (own return target)"),
                                               ("success_auroc_initial", "Success AUROC of first-frame value"))):
            ax = axes[row, col]
            for i, critic in enumerate(CRITICS):
                v = values[(values.critic == critic) & (values.task == task) & (values.agents != "all")]
                ax.bar(np.arange(4) + (i - 1.5) * width, v[metric], width - .03, color=COLORS[critic],
                       label=critic if (row, col) == (0, 0) else None)
            ax.set_ylim(.3 if row else 0, 1)
            if row:
                ax.axhline(.5, color=INK2, lw=1, ls="--")  # chance
            ax.set_xticks(range(4), [f"{n} agents" for n in AGENTS])
            ax.set_ylabel(label)
            if row == 0:
                ax.set_title(TASKS[task], loc="left", fontweight="bold")
            style(ax)
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "fig1_value_by_team_size.png", dpi=150)
    plt.close(fig)

    # 2. Predicted vs recorded progress (outcome critic), hexbin per task.
    df = frames["contract_outcome"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, task in zip(axes, TASKS):
        g = df[df.task_domain == task]
        hb = ax.hexbin(g.progress, g.predicted_progress, gridsize=40, extent=(0, 1, 0, 1), bins="log", cmap="Blues", mincnt=1)
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
        p = progress[(progress.task == task) & (progress.agents == "all")].iloc[0]
        ax.set_title(f"{TASKS[task]}\nMAE {p.progress_mae:.3f}, R² {p.progress_r2:.2f}", loc="left", fontsize=10)
        ax.set_xlabel("Recorded team progress")
        ax.set_ylabel("Predicted team progress")
        style(ax)
        fig.colorbar(hb, ax=ax, label="frames (log)")
    fig.tight_layout()
    fig.savefig(out / "fig2_progress_head.png", dpi=150)
    plt.close(fig)

    # 3. Mean predicted value vs mean realized return, by recorded-progress decile (contract_outcome).
    done = df[df.target_return.notna()]
    pred, target = by_progress_bin(done, "predicted_value"), by_progress_bin(done, "target_return")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, task in zip(axes, TASKS):
        x = [b.mid for b in pred.index]
        ax.plot(x, target[task], color=COLORS["native_shared"], lw=2, marker="o", ms=5, label="Realized contract return")
        ax.plot(x, pred[task], color=COLORS["native_task"], lw=2, marker="o", ms=5, label="Predicted value")
        ax.set_title(TASKS[task], loc="left", fontweight="bold")
        ax.set_xlabel("Recorded team progress (decile midpoint)")
        style(ax)
    axes[0].set_ylabel("Mean over test frames")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig3_value_vs_progress.png", dpi=150)
    plt.close(fig)

    # 4. Example episodes: one success and one failure per task x team size.
    fig, axes = plt.subplots(4, 4, figsize=(15, 12))
    rng = np.random.default_rng(0)
    for c, (task, success) in enumerate([(t, s) for t in TASKS for s in (True, False)]):
        for r, n in enumerate(AGENTS):
            ax = axes[r, c]
            g = done[(done.task_domain == task) & (done.num_agents == n) & (done.success == success)]
            eps = g.episode.unique()
            if not len(eps):
                ax.set_axis_off()
                continue
            e = g[g.episode == rng.choice(eps)].sort_values("anchor")
            t = e.tau.iloc[0] - e.tau
            ax.plot(t, e.target_return, color=COLORS["native_shared"], lw=2, label="Realized return")
            ax.plot(t, e.predicted_value, color=COLORS["native_task"], lw=2, label="Predicted value")
            ax2 = ax.twinx()  # progress lives on its own [0,1] scale, labelled on the right
            ax2.plot(t, e.progress, color=COLORS["contract_scalar"], lw=1.5, ls="--", label="Team progress")
            ax2.plot(t, e.predicted_progress, color=COLORS["contract_outcome"], lw=1.5, ls=":", label="Predicted progress")
            ax2.set_ylim(-.05, 1.05)
            ax2.tick_params(colors=INK2, labelsize=8)
            ax.set_ylim(-2.2, 1.1)
            reason = e.termination_reason.iloc[0]
            ax.set_title(f"{TASKS[task].split()[0]}, {n} agents: {reason}", fontsize=9, loc="left")
            style(ax)
            if r == 3:
                ax.set_xlabel("time (s)")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 0].get_figure().axes[-1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=4, frameon=False)
    fig.text(.005, .5, "Contract value / return (left axis)", rotation=90, va="center")
    fig.text(.985, .5, "Team progress (right axis)", rotation=270, va="center")
    fig.tight_layout(rect=(.01, 0, .975, .97))
    fig.savefig(out / "fig4_example_episodes.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.root / "analysis_3to6"
    out.mkdir(parents=True, exist_ok=True)
    frames = load(args.root)
    values, progress = value_rows(frames), progress_rows(frames["contract_outcome"])
    values.to_csv(out / "value_metrics.csv", index=False)
    progress.to_csv(out / "progress_metrics.csv", index=False)
    figures(frames, values, progress, out)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 3)
    print(values.to_string(index=False))
    print(progress.to_string(index=False))
    print(json.dumps({c: int(f.episode.nunique()) for c, f in frames.items()}))


if __name__ == "__main__":
    main()
