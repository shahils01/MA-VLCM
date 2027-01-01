"""Out-of-distribution test of the coloured-navigation critics: change only the text or only the
picture of the held-out test episodes and see what happens to the value.

The robots' motion, and so the true value, never changes. The critics are not retrained; features
are computed anew for every change. Changes are fixed here, before any score is seen:

  original            nothing (also checks that the reported test scores are reproduced)
  text_new_wording    the two sentence forms that were never used in training
  text_none           the sentences that say which robot goes to which goal are left out
  text_other_scene    the instruction of another layout with the same team size
  image_white_floor   plain white floor instead of the lab floor
  image_square_goals  goals are filled squares instead of plus signs
  image_blur          Gaussian blur, radius 1.5 of 256 pixels
  image_dark          60% brightness
  image_extra_goal    one more goal, in orange, that no robot is sent to
  image_empty_floor   the floor without robots and goals
  image_other_scene   the pictures of another layout with the same team size

A critic that understands the scene keeps its value under new wording and new looks, and loses its
advantage over robot states alone when the text or the picture is removed or belongs to another scene.

    python ood_value_test.py --dataset DATA --marl-root ~/MARL_data_collection --output-dir OUT \
        --critic RUN/vlm_state/seed42/best.pt --critic RUN/vlm_state/seed43/best.pt
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import torch
from torch.utils.data import DataLoader, Dataset

from contract import RewardContract
from contract_eval import evaluate_outcome
from data_utils import FormationClipDataset, prepare_episode, read_episode, read_images
from model import ModelConfig, MultimodalValueModel, SmolVLMBackbone

TEXT_CHANGES = ("text_new_wording", "text_none", "text_other_scene")
IMAGE_CHANGES = ("image_white_floor", "image_square_goals", "image_blur", "image_dark", "image_extra_goal",
                 "image_empty_floor", "image_other_scene")
CHANGES = ("original", *TEXT_CHANGES, *IMAGE_CHANGES)
EXTRA_GOAL_COLOR = "#ff8c00"


def load_rules(marl_root):
    root = Path(marl_root).expanduser()
    sys.path[:0] = [str(root / "dataset_tools"), str(root / "RL_bound_overwatch/envs")]
    import goal_pairs
    import gotogoal_bev_renderer
    return goal_pairs, gotogoal_bev_renderer


def load_episodes(dataset, split, index=None, present_only=False):
    root = Path(dataset)
    names = json.loads((root / "splits.json").read_text())[split]
    episodes = []
    for name in names:
        path = root / name
        if present_only and not path.exists():
            continue                                   # local checks hold only a few episodes
        summary = json.loads(path.with_suffix(".summary.json").read_text())
        episode = read_episode(path.resolve(), path.with_suffix(".summary.json").resolve(), index)
        poses = episode["robot_obs"].numpy().astype(float)        # position, sin, cos, velocity, vector to goal, ...
        goal_of = dict(map(tuple, summary["pairs"]))
        episode.update(pairs=[tuple(p) for p in summary["pairs"]],
                       poses=np.dstack((poses[..., :2], np.arctan2(poses[..., 2], poses[..., 3]))),
                       goals=(poses[..., :2] + poses[..., 6:8])[0],
                       goal_colors=[goal_of[c] for c in episode["robot_colors"]])
        episodes.append(episode)
    return episodes


def add_donors(episodes):
    """The other scene: next layout with the same team size and colour rule, same kind of episode."""
    groups = {}
    for i, ep in enumerate(episodes):
        groups.setdefault((ep["num_agents"], ep["subset"], ep["stage"], ep["assignment"]), []).append(i)
    for members in groups.values():
        members.sort(key=lambda i: episodes[i]["layout"])
        for k, i in enumerate(members):
            episodes[i]["donor"] = members[(k + 1) % len(members)]


class ChangedInputs:
    def __init__(self, marl_root, episodes):
        self.rules, renderer = load_rules(marl_root)
        self.hex = dict(zip(self.rules.COLORS, renderer.HEX_COLORS))
        mark = dict(goal_arm_m=.28, goal_width_m=.07)
        self.floor = renderer.GoToGoalBEVRenderer(**mark)
        self.white = renderer.GoToGoalBEVRenderer(background="white", **mark)
        # A plus whose bars are as wide as they are long is a filled square.
        self.square = renderer.GoToGoalBEVRenderer(goal_arm_m=.18, goal_width_m=.18)
        self.episodes = episodes

    def text(self, change, i):
        ep = self.episodes[i]
        if change == "text_new_wording":
            return self.rules.instruction(ep["pairs"], self.rules.UNSEEN_WORDINGS[ep["layout"] % 2])
        if change == "text_none":
            start, rest = self.rules.instruction(ep["pairs"], "@").split("@", 1)
            return start + rest.replace("@", "").strip()
        return self.episodes[ep["donor"]]["prompt"] if change == "text_other_scene" else ep["prompt"]

    def extra_goal(self, ep):
        """A free place for the extra goal: away from the goals and from the robots' starts."""
        rng = np.random.default_rng(ep["layout"])
        taken = np.vstack((ep["goals"], ep["poses"][0, :, :2]))
        for gap in (.45, .35, .25):
            for xy in rng.uniform(-1.3, 1.3, (400, 2)):
                if np.linalg.norm(taken - xy, axis=1).min() >= gap:
                    return xy
        raise ValueError("No free place")

    def draw(self, renderer, ep, frame, extra=None):
        goals, colors = ep["goals"], [self.hex[c] for c in ep["goal_colors"]]
        if extra is not None:
            goals, colors = np.vstack((goals, extra)), colors + [EXTRA_GOAL_COLOR]
        return Image.fromarray(renderer.render(ep["poses"][frame], goals, [self.hex[c] for c in ep["robot_colors"]], colors))

    def images(self, change, i, frames):
        ep = self.episodes[i]
        if change == "image_other_scene":
            ep = self.episodes[ep["donor"]]
            return read_images(ep, [min(f, len(ep["poses"]) - 1) for f in frames])
        if change == "image_white_floor":
            return [self.draw(self.white, ep, f) for f in frames]
        if change == "image_square_goals":
            return [self.draw(self.square, ep, f) for f in frames]
        if change == "image_extra_goal":
            extra = self.extra_goal(ep)
            return [self.draw(self.floor, ep, f, extra) for f in frames]
        if change == "image_empty_floor":
            return [Image.fromarray(self.floor.render(np.zeros((0, 3)), np.zeros((0, 2)), [], [])) for _ in frames]
        images = read_images(ep, frames)
        if change == "image_blur":
            return [im.filter(ImageFilter.GaussianBlur(1.5)) for im in images]
        if change == "image_dark":
            return [ImageEnhance.Brightness(im).enhance(.6) for im in images]
        return images


def distinct_frames(ep, donor=None):
    """Frames with a different picture, and for every frame which of them shows it. Parked robots
    give the same picture again and again, so this saves about half of the work."""
    poses = ep["poses"][ep["selected_indices"]].reshape(len(ep["selected_indices"]), -1)
    if donor is not None:
        last = len(donor["poses"]) - 1
        poses = donor["poses"][[min(f, last) for f in ep["selected_indices"]]].reshape(len(poses), -1)
    new = np.r_[True, np.any(poses[1:] != poses[:-1], axis=1)]
    return [f for f, n in zip(ep["selected_indices"], new) if n], np.cumsum(new) - 1


class Jobs(Dataset):
    def __init__(self, changed, change, batch, preprocess, use=None):
        self.changed, self.change, self.preprocess, self.jobs, self.where = changed, change, preprocess, [], []
        for i in use if use is not None else range(len(changed.episodes)):
            ep = changed.episodes[i]
            donor = changed.episodes[ep["donor"]] if change == "image_other_scene" else None
            frames, where = distinct_frames(ep, donor)
            if change == "image_empty_floor":
                frames, where = frames[:1], np.zeros_like(where)
            self.where.append(torch.from_numpy(where))
            self.jobs += [(i, frames[s:s + batch]) for s in range(0, len(frames), batch)]

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, k):
        i, frames = self.jobs[k]
        images = self.changed.images(self.change, i, frames)
        return i, self.preprocess(images, [self.changed.text(self.change, i)] * len(images))


def encode(changed, change, encoder, critics, batch, workers, use):
    """Features of every episode, per critic (the token projection is the critic's own)."""
    jobs = Jobs(changed, change, batch, encoder.cpu_preprocessor, use)
    blocks = [{i: [] for i in use} for _ in critics]
    grid = "grid" in critics[0].cfg.parts
    for i, inputs in DataLoader(jobs, batch_size=None, num_workers=workers, pin_memory=True,
                                **({"prefetch_factor": 4} if workers else {})):
        features = encoder.encode_inputs(inputs)
        for c, critic in enumerate(critics):
            blocks[c][i].append((critic.shorten_tokens(features) if grid else features).cpu().half())
    return [[torch.cat(b)[w] for b, w in zip(per_critic.values(), jobs.where)] for per_critic in blocks]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--marl-root", required=True)
    p.add_argument("--critic", action="append", required=True, help="best.pt; all with the same inputs and adapter")
    p.add_argument("--adapter", default="", help="Local copy of the LoRA adapter (its digest is checked)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--changes", nargs="+", choices=CHANGES, default=list(CHANGES))
    p.add_argument("--images", type=int, default=32, help="Pictures per SmolVLM batch")
    p.add_argument("--num-workers", type=int, default=7)
    p.add_argument("--index", default=None, help="Episode index of an earlier run (CACHE_DIR/index), to start faster")
    p.add_argument("--only", nargs="+", default=[], help="Evaluate only these episodes, e.g. episode_301128")
    p.add_argument("--present-only", action="store_true", help="Local check: use only the episodes that are here")
    a = p.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(0)
    critics = []
    for path in a.critic:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = dict(saved["model_config"])
        if config.get("vlm_adapter") and a.adapter:
            config["vlm_adapter"] = a.adapter
        critic = MultimodalValueModel(ModelConfig(**config), device, load_backbone=False)
        critic.load_state_dict(saved["model_state"], strict=True)
        critics.append(critic.to(device).eval())
    cfg = critics[0].cfg
    if any(c.cfg != cfg for c in critics):
        raise ValueError("Give critics with the same configuration")
    episodes = load_episodes(a.dataset, a.split, a.index, a.present_only)
    episodes = [prepare_episode(ep, .99, "control", 10., 20, contract=RewardContract(**cfg.reward_contract),
                                target="contract", state=cfg.robot_state) for ep in episodes]
    add_donors(episodes)                                # donors come from all loaded episodes
    use = [i for i, ep in enumerate(episodes) if not a.only or Path(ep["path"]).stem in a.only]
    changed = ChangedInputs(a.marl_root, episodes)
    worst = max(np.abs(np.asarray(changed.draw(changed.floor, ep, f), int)
                       - np.asarray(read_images(ep, [f])[0], int)).max()
                for ep in episodes[::max(1, len(episodes) // 20)] for f in (0, len(ep["poses"]) // 2))
    print(f"{len(episodes)} episodes; redrawn and recorded pictures differ by at most {worst} of 255", flush=True)
    if worst > 2:
        raise ValueError("Redrawn pictures do not match the recorded ones")
    encoder = SmolVLMBackbone(cfg, device).eval() if cfg.uses_vlm else None
    for change in a.changes if encoder else ["original"]:
        folders = [Path(a.output_dir) / Path(path).parent.name for path in a.critic]
        if all((folder / f"{change}_predictions.csv").exists() for folder in folders):
            continue                                   # finished before an interruption
        features = encode(changed, change, encoder, critics, a.images, a.num_workers, use) if encoder else [None] * len(critics)
        for path, critic, values in zip(a.critic, critics, features):
            clips = FormationClipDataset([episodes[i] for i in use], cfg.clip_len, 1, include_terminal=False, parked_stride=10)
            clips.parts, clips.features = (cfg.parts if values else ("state",)), values
            out = Path(a.output_dir) / Path(path).parent.name
            out.mkdir(parents=True, exist_ok=True)
            with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
                result = evaluate_outcome(critic, clips, 1024, device, out, change)
            swapped = result["paired_instruction"].get("swapped", {}).get("all", {}).get("accuracy", float("nan"))
            print(f"{out.name} {change}: value MAE {result['value']['mae']:.3f}, NLL {result['nll']:.3f}, "
                  f"swapped {100 * swapped:.1f}%", flush=True)
    for i in (0, len(episodes) // 2):
        for change in TEXT_CHANGES:
            print(change, "|", changed.text(change, i))
    (Path(a.output_dir) / "changes.json").write_text(json.dumps(dict(changes=a.changes, critics=a.critic, split=a.split)))


if __name__ == "__main__":
    main()
