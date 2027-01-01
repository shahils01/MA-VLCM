"""Videos of ood_value_test.py: the changed picture and instruction next to value and team progress.

Solid line: value with the change. Dashed line: the same critic with the original input.
Black: the true contract return (only for episodes that ended) and the recorded progress. Values are means over the seeds.

    python ood_value_videos.py --dataset DATA --marl-root ../MARL_data_collection --scores OUT --output-dir VIDEOS
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ood_value_test as ood

CRITICS = {"state_only": ("States only", "#8a8a8a"), "vlm_state": ("Frozen SmolVLM (vlm_state)", "#2a78d6"),
           "grid_state": ("Frozen image tokens (grid_state)", "#eb6834"), "lora_grid_state": ("SmolVLM + LoRA", "#1a9850")}
TITLES = {"original": "Original input", "text_new_wording": "TEXT: new wording", "text_none": "TEXT: robot-goal sentences removed",
          "text_other_scene": "TEXT: instruction of another scene", "image_white_floor": "IMAGE: white floor",
          "image_square_goals": "IMAGE: square goals", "image_blur": "IMAGE: blurred", "image_dark": "IMAGE: darker",
          "image_extra_goal": "IMAGE: extra orange goal", "image_empty_floor": "IMAGE: robots and goals removed",
          "image_other_scene": "IMAGE: picture of another scene"}


def values(scores, critic, change, name):
    """Mean value over the seeds at every anchor of one episode."""
    if critic == "state_only":
        change = "original"                             # it sees neither text nor picture
    tables = []
    for path in sorted((Path(scores) / critic).glob(f"seed*/{change}_predictions.csv")):
        d = pd.read_csv(path, usecols=["episode", "anchor", "predicted_value", "predicted_progress", "contract_return", "progress", "event"])
        tables.append(d[d.episode.str.endswith("/" + name)].set_index("anchor").sort_index())
    return None if not tables else (sum(t[["predicted_value", "predicted_progress"]] for t in tables) / len(tables), tables[0])


def make(job):
    a, i, change, label = job
    episodes = ood.load_episodes(a.dataset, a.split, None, True)
    for ep in episodes:
        ep["selected_indices"] = list(range(len(ep["poses"])))
    ood.add_donors(episodes)
    changed, ep = ood.ChangedInputs(a.marl_root, episodes), episodes[i]
    name = Path(ep["path"]).name
    curves = {c: (values(a.scores, c, change, name), values(a.scores, c, "original", name)) for c in CRITICS}
    if any(new is None or old is None for new, old in curves.values()):
        return f"skipped {label} {change}: scores missing"
    truth = curves["state_only"][0][1]
    last = int(truth.index.max())
    frames = list(range(last + 1))
    pictures = changed.images(change, i, frames)
    fig = plt.figure(figsize=(14, 7.6), dpi=100)
    picture_ax = fig.add_axes([.015, .2, .385, .7])
    axes = fig.add_axes([.46, .545, .525, .345]), fig.add_axes([.46, .15, .525, .31])
    fig.text(.015, .945, TITLES[change], fontsize=17, weight="bold")
    fig.text(.46, .945, label, fontsize=12)
    text = changed.text(change, i)
    told = text.split("square floor. ")[1].split("Every robot must")[0].strip() or "(no robot is given a goal)"
    fig.text(.015, .18, "\n".join(textwrap.wrap("Instruction: " + told, 74)), fontsize=10.5, va="top")
    shown = picture_ax.imshow(pictures[0])
    clock_text = picture_ax.set_title("", fontsize=10)
    picture_ax.axis("off")
    timed_out = not (truth.event >= 0).all()
    drawn, clocks = [], []
    panels = (("predicted_value", "contract_return", "Value (success +1, failure -2)", (-2.15, 1.15)),
              ("predicted_progress", "progress", "Team progress (0 start, 1 all robots at their goals)", (-.05, 1.05)))
    for ax, (key, true_key, title, ylim) in zip(axes, panels):
        for critic, (_, color) in CRITICS.items():
            (new, _), (old, _) = curves[critic]
            ax.plot(old.index / 10, old[key], color=color, lw=1.1, ls="--", alpha=.5)
            line, = ax.plot([], [], color=color, lw=2.3)
            drawn.append((line, new[key]))
        if key == "predicted_progress" or not timed_out:
            ax.plot(truth.index / 10, truth[true_key], color="black", lw=2)
        else:
            ax.text(.99, .05, "no true value: the episode timed out", transform=ax.transAxes, ha="right", fontsize=9, color="#444444")
        clocks.append(ax.axvline(0, color="#bbbbbb", lw=1))
        ax.set(xlim=(0, max(last / 10, .1)), ylim=ylim)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("Time (s)")
    handles = [plt.Line2D([], [], color=c, lw=2.3, label=t) for t, c in CRITICS.values()]
    handles += [plt.Line2D([], [], color="black", lw=2, label="True (recorded)"),
                plt.Line2D([], [], color="#777777", lw=1.1, ls="--", label="Original input")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.44, .0), ncol=3, frameon=False, fontsize=9.5)
    out = Path(a.output_dir) / label.split(":")[0].lower().replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)
    order = list(ood.CHANGES).index(change)
    target = out / f"{order:02d}_{change}.mp4"
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
                              "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                              str(target)], stdin=subprocess.PIPE)
    for t in frames + [frames[-1]] * 10:
        shown.set_data(pictures[t])
        clock_text.set_text(f"t = {t / 10:.1f} s")
        for clock in clocks:
            clock.set_xdata([t / 10, t / 10])
        for line, new in drawn:
            upto = new[new.index <= t]
            line.set_data(upto.index / 10, upto)
        fig.canvas.draw()
        video.stdin.write(fig.canvas.buffer_rgba())
    video.stdin.close()
    plt.close(fig)
    return f"{target}" if video.wait() == 0 else f"ffmpeg failed for {target}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--marl-root", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--changes", nargs="+", default=list(ood.CHANGES), choices=ood.CHANGES)
    p.add_argument("--list", action="store_true", help="Only print the chosen episodes")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    episodes = ood.load_episodes(a.dataset, a.split, None, True)
    # Chosen by rule, not by score: first scene of each kind, each with another team size.
    wanted = [("Scene 1", 3, "avoid", "success", "3 robots drive to the goals named in the text, success"),
              ("Scene 2", 5, "avoid", "success", "5 robots drive to the goals named in the text, success"),
              ("Scene 3", 4, "wrong_goals", "timeout", "4 robots drive to the WRONG goals, time runs out"),
              ("Scene 4", 6, None, "collision", "6 robots, ends in a collision")]
    jobs = []
    for scene, n, stage, reason, what in wanted:
        found = [i for i, e in enumerate(episodes) if e["num_agents"] == n and e["termination_reason"] == reason
                 and stage in (None, e["stage"])]
        if found:
            jobs += [(a, min(found, key=lambda i: episodes[i]["path"]), change, f"{scene}: {what}") for change in a.changes]
        else:
            print("No episode for", scene, what)
    if a.list:
        print(*dict.fromkeys(Path(episodes[job[1]]["path"]).stem for job in jobs))
        return
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(make, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
