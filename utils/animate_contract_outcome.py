"""Render held-out test videos for an outcome-time (contract_outcome) critic.

Each video shows the overhead image next to three causal traces from the run's own
after_test_predictions.csv: predicted contract value vs realized contract return,
P(outcome), and recorded vs predicted team progress. Per task and team size it renders
one success and one failure; within each group the episode with the median value MAE is
chosen, so the examples are representative rather than best cases. Timeouts have no
realized return and are not selected.

    python utils/animate_contract_outcome.py --run-dir <run>/contract_outcome --output <dir>
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["animation.ffmpeg_path"] = os.environ.get("VLCM_FFMPEG", "ffmpeg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from animate_joint_heads import frames  # (sim time, reward, team progress, image) per selected image

TASK_LABEL = {"formation_control": "Formation", "goal_to_goal": "Go-to-goal"}
# Validated reference categorical slots, fixed per role.
BLUE, ORANGE, AQUA, VIOLET, RED, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#666666"


def choose(df, per_outcome):
    done = df[df.termination_reason != "timeout"].copy()
    done["abs_error"] = (done.predicted_value - done.contract_return).abs()
    error = done.groupby("episode").agg(mae=("abs_error", "mean"), task=("task_domain", "first"),
                                        agents=("num_agents", "first"), success=("success", "first"),
                                        reason=("termination_reason", "first"))
    chosen = []
    for (task, agents, success), g in error.groupby(["task", "agents", "success"]):
        g = g.sort_values("mae")
        middle = len(g) // 2
        picks = g.iloc[max(0, middle - per_outcome // 2):][:per_outcome]
        chosen.extend((episode, row) for episode, row in picks.iterrows())
    return chosen


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.grid(axis="y", color="#e6e6e6", lw=.8)


def render(episode, info, rows, image_hz, out, fps):
    data = frames(Path(episode), image_hz)
    rows = rows.sort_values("anchor")
    anchors = rows.anchor.to_numpy()
    if anchors.max() >= len(data):
        raise ValueError(f"Prediction anchors exceed the archive's frames: {episode}")
    times = np.array([data[i][0] for i in anchors])
    fig = plt.figure(figsize=(13, 7), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.25))
    ax_image = fig.add_subplot(grid[:, 0])
    ax_image.axis("off")
    image = ax_image.imshow(data[anchors[0]][3])
    axes = [fig.add_subplot(grid[i, 1]) for i in range(3)]
    series = [
        (0, "Realized contract return", BLUE, "-", rows.contract_return),
        (0, "Predicted value", ORANGE, "-", rows.predicted_value),
        (1, "P(success)", AQUA, "-", rows.p_success),
        (1, "P(collision)", RED, "-", rows.p_collision),
        (1, "P(out of bounds)", VIOLET, "-", rows.p_out_of_bounds),
        (2, "Recorded team progress", BLUE, "-", rows.progress),
        (2, "Predicted team progress", ORANGE, "--", rows.predicted_progress),
    ]
    lines = []
    for panel, label, color, ls, y in series:
        line, = axes[panel].plot([], [], color=color, ls=ls, lw=2, label=label)
        lines.append((line, y.to_numpy()))
    limits = [(-2.15, 1.15), (-.03, 1.03), (-.03, 1.03)]
    titles = ["Contract value (success +1, failure -2)", "Predicted outcome probability", "Team progress"]
    for ax, ylim, title in zip(axes, limits, titles):
        ax.set_xlim(times[0], max(times[-1], times[0] + .1))
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3 if ax is axes[1] else 2)
        style(ax)
    axes[0].axhline(1, color=INK2, lw=.8, ls=":")
    axes[0].axhline(-2, color=INK2, lw=.8, ls=":")
    axes[-1].set_xlabel("Episode time (s)")
    value_text = axes[0].text(.99, .04, "", transform=axes[0].transAxes, ha="right", fontsize=8, color=INK2)
    outcome = "success" if info.success else info.reason
    fig.suptitle(f"contract_outcome critic | {TASK_LABEL[info.task]} | {info.agents} agents | outcome: {outcome} | "
                 f"held-out {Path(episode).stem} | value MAE {info.mae:.3f}", fontsize=10)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    playback = np.arange(times[0], times[-1] + .5 / fps, 1 / fps)
    with writer.saving(fig, str(out), dpi=90):
        for t in playback:
            j = min(max(np.searchsorted(times, t, side="right") - 1, 0), len(anchors) - 1)
            image.set_data(data[anchors[j]][3])
            ax_image.set_title(f"t = {times[j]:.2f} s", fontsize=10)
            for line, y in lines:
                line.set_data(times[:j + 1], y[:j + 1])
            value_text.set_text(f"V = {lines[1][1][j]:+.2f}   G = {lines[0][1][j]:+.2f}")
            writer.grab_frame()
        for _ in range(fps):  # hold the final frame for one second
            writer.grab_frame()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="contract_outcome directory with run.json and after_test_predictions.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-outcome", type=int, default=1, help="episodes per (task, team size, success/failure)")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "run.json").read_text())
    if run["args"].get("head_type") != "outcome_time":
        raise ValueError("This renderer needs an outcome_time critic run")
    image_hz = float(run["args"]["image_hz"])
    df = pd.read_csv(args.run_dir / "after_test_predictions.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for episode, info in choose(df, args.per_outcome):
        outcome = "success" if info.success else info.reason
        out = args.output / f"{info.task}_{info.agents}agents_{outcome}_{Path(episode).stem}.mp4"
        if not out.exists():
            render(episode, info, df[df.episode == episode], image_hz, out, args.fps)
        manifest.append(dict(episode=episode, task=info.task, agents=int(info.agents), outcome=outcome,
                             value_mae=round(float(info.mae), 4), video=out.name,
                             checkpoint=str(args.run_dir / "best.pt"), wandb_run=run["args"].get("wandb_run_name")))
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Created {out}", flush=True)


if __name__ == "__main__":
    main()
