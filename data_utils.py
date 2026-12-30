"""Formation episode archives, causal clips, and return targets at recorded times."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import socket
import tarfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


OBSERVATION_NAMES = (
    "position_x", "position_y", "sin_yaw", "cos_yaw", "velocity_0", "velocity_1",
    "relative_goal_x", "relative_goal_y", "distance_to_goal", "nearest_robot_distance",
)
INDEX_VERSION = 8
# Coloured go-to-goal data: which robot is "the red robot" is a state, which goal is its own is not.
ROBOT_COLORS = ("red", "blue", "green", "purple", "cyan", "black")
GOAL_COLUMNS = (6, 7, 8)                # relative_goal_x, relative_goal_y, distance_to_goal
# What the critic knows about each robot. Its goal's colour is never given.
#   full: the 10 numbers above; color: goal numbers hidden, robot colour added;
#   color_and_goal: nothing hidden, robot colour added (the upper limit)
ROBOT_STATE_DIMS = {"full": 10, "color": 7 + 6, "color_and_goal": 10 + 6}
CONTRACT_KEYS = ("tau", "event", "contract_return", "progress", "potential")


def episode_path_key(path):
    """Identify a relocated archive without confusing equal IDs across tasks."""
    parts = Path(path).parts
    for task in ("formation_control", "goal_to_goal"):
        if task in parts:
            return tuple(parts[parts.index(task):])
    return tuple(parts[-3:])


def save_tensor_file(value, path):
    """Publish complete caches/checkpoints without exposing a partially written file."""
    path = Path(path)
    temporary = path.with_name(f"{path.stem}.{socket.gethostname()}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def discover_episodes(source, revision="main", policy_stage="all", num_agents=None):
    root = Path(source).expanduser()
    if not root.exists() and not root.is_absolute() and len(str(source).split("/")) == 2 and not str(source).startswith("."):
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(
            repo_id=str(source), repo_type="dataset", revision=revision,
            allow_patterns=["**/episode_*.tar", "**/episode_*.summary.json", "**/episode_*.json"],
        ))
    paths = [root] if root.is_file() else sorted(root.rglob("episode_*.tar"))
    references = []
    for path in paths:
        summary_path = path.with_suffix(".summary.json")
        if not summary_path.exists():
            summary_path = path.with_suffix(".json")
        summary = json.loads(summary_path.read_text())
        if num_agents is not None:
            if "num_agents" not in summary:
                raise ValueError(f"Missing num_agents in {summary_path}")
            if int(summary["num_agents"]) not in num_agents:
                continue
        if policy_stage == "all" or summary["checkpoint"]["stage"] == policy_stage:
            references.append((path.resolve(), summary_path.resolve()))
    if not references:
        raise ValueError(f"No matching formation episode archives found at {source} for agent counts {num_agents}")
    return references


def _fingerprint(path, summary_path, version=INDEX_VERSION):
    stats = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in (path, summary_path)]
    return hashlib.sha256(json.dumps([version, stats]).encode()).hexdigest()


def read_episode(path, summary_path, cache_dir=None):
    """Index metadata and image byte offsets without loading or decoding PNGs."""
    path, summary_path = Path(path), Path(summary_path)
    # Keep unchanged image-feature identities reusable while refreshing the
    # metadata index to include task domain and correct timeout handling.
    identity = _fingerprint(path, summary_path, version=4)
    cache = Path(cache_dir) / f"{_fingerprint(path, summary_path)}.pt" if cache_dir is not None else None
    if cache is not None and cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=True)
    summary = json.loads(summary_path.read_text())
    frames = defaultdict(dict)
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and "." in name:
                frame_id, field = name.split(".", 1)
                frames[frame_id][field] = member
        ordered = [frames[key] for key in sorted(frames)]
        states = [json.load(archive.extractfile(frame["state.json"])) for frame in ordered]
        adjacency = [np.load(BytesIO(archive.extractfile(frame["adj.npy"]).read())) for frame in ordered]
        rewards = [float(json.load(archive.extractfile(frame["reward.json"]))) for frame in ordered]
        control_present = ["control_rewards.json" in frame for frame in ordered]
        if any(control_present) and not all(control_present):
            raise ValueError(f"Partial control reward stream in {path}")
        control_rewards = [json.load(archive.extractfile(frame["control_rewards.json"])) for frame in ordered] if all(control_present) else None
        with Image.open(archive.extractfile(ordered[0]["overhead.png"])) as image:
            image_size = list(image.size)
    observations = []
    for state in states:
        rows = []
        for agent in state["agents"]:
            relative_goal = np.asarray(agent["goal_pos"]) - np.asarray(agent["pos"])
            rows.append([
                *agent["pos"], np.sin(agent["yaw"]), np.cos(agent["yaw"]),
                *agent["vel"], *relative_goal, agent["dist_to_goal"], agent["min_neighbor_dist"],
            ])
        observations.append(rows)
    first, last = states[0], states[-1]
    task_domain = first.get("task_domain", "formation_control")
    if task_domain in {"go_to_goal", "gtg"}:
        task_domain = "goal_to_goal"
    formation = first.get("formation", {})
    # These are causal state variables, never episode outcome or future progress.
    has_context = task_domain != "formation_control" or all(
        {"stable_team_steps", "formation_hold_steps", "settled_agents"} <= set(s.get("formation", {}))
        for s in states)
    context = []
    for state in states:
        f = state.get("formation", {})
        if task_domain == "formation_control" and has_context:
            hold_fraction = f["stable_team_steps"] / f["formation_hold_steps"]
            settled_fraction = float(np.mean(f["settled_agents"]))
            context.append([hold_fraction, settled_fraction])
        else:
            context.append([0., 0.])
    if task_domain == "formation_control":
        bounds = formation["robot_center_bounds_m"]
    elif task_domain == "goal_to_goal":
        navigation = first["navigation"]
        grid = navigation["grid"] if "grid" in navigation else navigation["arena_bounds_m"]
        bounds = [*grid[0], *grid[1]]
    else:
        raise ValueError(f"Unsupported task domain {task_domain!r} in {path}")
    times = torch.tensor([state["episode_meta"]["sim_time_s"] for state in states], dtype=torch.float64)
    # Recorded team progress p(s) in [0, 1]: a label and the shaping potential, never an input.
    team_progress = torch.tensor([
        float(s["progress"]["target"]) if isinstance(s.get("progress"), dict) and "target" in s["progress"]
        else float(np.mean([a["progress"] for a in s["agents"]])) if all("progress" in a for a in s["agents"])
        else float("nan") for s in states], dtype=torch.float32)
    obs = torch.tensor(np.asarray(observations), dtype=torch.float32)
    if not torch.isfinite(obs).all() or not torch.isfinite(torch.tensor(rewards)).all() or not (times[1:] > times[:-1]).all():
        raise ValueError(f"Invalid states, rewards or timestamps in {path}")
    # Group identical initial scenarios across behavior checkpoints before splitting.
    scenario = {
        "robots": [[round(x, 6) for x in [*a["pos"], a["yaw"], *a["goal_pos"]]] for a in first["agents"]],
        "bounds": bounds,
    }
    if task_domain != "formation_control":
        scenario["task_domain"] = task_domain
        # Different obstacle maps are different scenarios, even for equal starts/goals.
        scenario["obstacles"] = first["navigation"].get("obstacles", [])
    scenario_id = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
    reason = summary["termination_reason"]
    episode = {
        "identity": identity, "path": str(path), "episode_id": str(summary["episode_id"]),
        "frame_ids": sorted(frames),
        "image_offsets": [(f["overhead.png"].offset_data, f["overhead.png"].size) for f in ordered],
        "prompt": first["task_instruction"], "robot_obs": obs,
        "formation_context": torch.tensor(context, dtype=torch.float32),
        "has_formation_context": has_context,
        "adj": torch.tensor(np.asarray(adjacency), dtype=torch.float32),
        "timestamps": times, "rewards": torch.tensor(rewards, dtype=torch.float64),
        "team_progress": team_progress,
        "control_rewards": control_rewards, "capture_hz": float(first["capture_hz"]),
        "control_hz": float(first["control_hz"]), "num_agents": len(first["agents"]),
        "stage": summary["checkpoint"]["stage"], "policy_id": summary["checkpoint"]["sha256"],
        "success": bool(summary["success"]), "termination_reason": reason,
        "complete": bool(last["episode_meta"]["done"]) and reason not in {"timeout", "max_steps"},
        "seed": summary["seed"], "scenario_id": scenario_id,
        "task_domain": task_domain,
        "navigation_condition": ("with_obstacles" if len(first.get("navigation",{}).get("obstacles",[])) else "without_obstacles") if task_domain == "goal_to_goal" else None,
        "noise": summary.get("noise", "unspecified"),
        "formation_pattern": formation.get("pattern"),
        "formation_spacing": formation.get("formation_spacing_m"),
        "bounds": bounds,
        "collision_frames": int(summary.get("collision_frames", 0)), "image_size": image_size,
    }
    if "subset" in summary:              # coloured go-to-goal data
        episode.update({key: summary[key] for key in ("layout", "subset", "assignment")},
                       robot_colors=[agent["color"] for agent in first["agents"]])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        save_tensor_file(episode, cache)
    return episode


def robot_state(episode, kind="full"):
    """Robot observations [frames, robots, ROBOT_STATE_DIMS[kind]]."""
    obs = episode["robot_obs"]
    if kind == "full":
        return obs
    if episode.get("robot_colors") is None:
        raise ValueError(f"No recorded robot colours in {episode['path']}")
    if kind == "color":
        obs = obs[..., [i for i in range(obs.shape[-1]) if i not in GOAL_COLUMNS]]
    elif kind != "color_and_goal":
        raise ValueError(f"Unknown robot state {kind!r}")
    colors = torch.eye(len(ROBOT_COLORS))[[ROBOT_COLORS.index(c) for c in episode["robot_colors"]]]
    return torch.cat((obs, colors.expand(len(obs), -1, -1)), dim=-1)


def frame_indices(episode, image_hz=5.0):
    ratio = episode["capture_hz"] / image_hz
    stride = round(ratio)
    if stride < 1 or abs(ratio - stride) > 1e-5:
        raise ValueError("image_hz must divide the recorded capture rate")
    indices = list(range(0, len(episode["timestamps"]), stride))
    if indices[-1] != len(episode["timestamps"]) - 1:
        indices.append(len(episode["timestamps"]) - 1)
    return indices


def discounted_returns(episode, gamma=0.99, source="sampled", indices=None):
    """V at an image excludes past reward; the terminal state's future return is zero.

    gamma is per control step. A control interval of m steps contributes
    sum(gamma**k * r[k], k=0..m-1). For sampled data only its observed final
    reward is known, so it contributes gamma**(m-1) * r_sample. Missing rewards
    are never interpolated or multiplied by the capture/control-rate ratio.
    """
    indices = list(range(len(episode["timestamps"]))) if indices is None else indices
    times = episode["timestamps"]
    values = torch.zeros(len(indices), dtype=torch.float64)
    if source == "control" and episode["control_rewards"] is None:
        raise ValueError("Full control-step returns require control_rewards.json; use --return-source sampled for the old dataset")
    for i in range(len(indices) - 2, -1, -1):
        left, right = indices[i:i + 2]
        steps = round(float(times[right] - times[left]) * episode["control_hz"])
        if steps < 1:
            raise ValueError("Image interval is shorter than one control step")
        if source == "control":
            interval = [r for frame in range(left + 1, right + 1) for r in episode["control_rewards"][frame]]
            if len(interval) != steps:
                raise ValueError(f"Expected {steps} control rewards, found {len(interval)} in {episode['path']}")
            reward = sum(gamma ** k * r for k, r in enumerate(interval))
        else:
            reward = gamma ** (steps - 1) * float(episode["rewards"][right])
        values[i] = reward + gamma ** steps * values[i + 1]
    return values.float()


def prepare_episode(episode, gamma=0.99, source="sampled", image_hz=5.0, discount_reference_hz=0.,
                    contract=None, target="native", state="full"):
    """Native targets need a complete episode; contract labels also cover timeouts (censored)."""
    # gamma is defined at the reference rate. Never invent missing control rewards.
    control_gamma = gamma ** (discount_reference_hz / episode["control_hz"]) if discount_reference_hz else gamma
    indices = frame_indices(episode, image_hz)
    prepared = dict(episode, selected_indices=indices, control_gamma=control_gamma,
                    robot_obs=robot_state(episode, state))
    if contract is not None:
        from contract import episode_labels
        prepared.update(episode_labels(episode, indices, contract))
    if target == "contract":
        prepared["returns"] = prepared["contract_return"]
    elif episode["complete"]:
        prepared["returns"] = discounted_returns(episode, control_gamma, source, indices)
    else:
        prepared["returns"] = torch.full((len(indices),), float("nan"))
    return prepared


def split_episodes(episodes, seed=42, validation_fraction=0.1, test_fraction=0.1):
    """Stratify whole scenarios by stage, team size and outcome; never split clips."""
    grouped = defaultdict(list)
    for episode in episodes:
        grouped[episode["scenario_id"]].append(episode)
    strata = defaultdict(list)
    for group in grouped.values():
        first = group[0]
        strata[(first.get("task_domain", "formation_control"), first["stage"], first["num_agents"], first["termination_reason"])].append(group)
    splits = {"train": [], "validation": [], "test": []}
    rng = random.Random(seed)
    for groups in strata.values():
        rng.shuffle(groups)
        n = len(groups)
        n_val = max(1, round(n * validation_fraction)) if n >= 3 and validation_fraction else 0
        n_test = max(1, round(n * test_fraction)) if n >= 3 and test_fraction else 0
        n_val = min(n_val, n - 1)
        n_test = min(n_test, n - n_val - 1)
        for name, selected in (
            ("validation", groups[:n_val]), ("test", groups[n_val:n_val + n_test]),
            ("train", groups[n_val + n_test:]),
        ):
            splits[name].extend(episode for group in selected for episode in group)
    return splits


def read_images(episode, indices):
    images = []
    with open(episode["path"], "rb") as archive:
        for index in indices:
            offset, size = episode["image_offsets"][index]
            archive.seek(offset)
            with Image.open(BytesIO(archive.read(size))) as image:
                images.append(image.convert("RGB"))
    return images


def feature_cache_path(episode, cfg, cache_dir, projection=None):
    identity = [1, episode["identity"], episode["prompt"], cfg.model_id, cfg.model_revision, cfg.vl_dtype, cfg.image_size, episode["selected_indices"]]
    if projection is not None:           # shortened 8x8 tokens instead of the last token
        identity += ["grid", projection_digest(projection)]
    if getattr(cfg, "vlm_adapter_sha256", ""):
        identity += ["adapter", cfg.vlm_adapter_sha256]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return Path(cache_dir) / f"{key}.pt"


class FeatureBatches(Dataset):
    """CPU workers decode and preprocess the next image batch while the GPU encodes this one."""
    def __init__(self, episodes, batch_size, preprocess=None):
        self.episodes, self.batch_size, self.preprocess = episodes, batch_size, preprocess
        self.batches = [(i, start) for i, ep in enumerate(episodes)
                        for start in range(0, len(ep["selected_indices"]), batch_size)]

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, index):
        i, start = self.batches[index]
        ep = self.episodes[i]
        images = read_images(ep, ep["selected_indices"][start:start + self.batch_size])
        prompts = [ep["prompt"]] * len(images)
        payload = (images, prompts) if self.preprocess is None else self.preprocess(images, prompts)
        return i, start, len(images), payload


def cache_features(episodes, encoder, cfg, cache_dir, num_workers=0, projection=None):
    """Encoders with cpu_preprocessor/encode_inputs (SmolVLMBackbone) preprocess in the
    workers; one-thread preprocessing in the main process otherwise starves the GPU."""
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    encoder.eval()
    episodes = [ep for ep in episodes if not feature_cache_path(ep, cfg, cache_dir, projection).exists()]
    if projection is not None:
        from model import shorten_tokens
        on_device = {key: projection[key].to(encoder.model.device) for key in ("mean", "basis")}
    split = hasattr(encoder, "encode_inputs") and hasattr(encoder, "cpu_preprocessor")
    batches = FeatureBatches(episodes, cfg.vl_batch_size, encoder.cpu_preprocessor if split else None)
    loader = DataLoader(batches, batch_size=None, num_workers=num_workers,
                        pin_memory=split and torch.cuda.is_available(),
                        **({"prefetch_factor": 4, "persistent_workers": True} if num_workers else {}))
    blocks = []
    for i, start, count, payload in tqdm(loader, desc="SmolVLM feature cache"):
        features = encoder.encode_inputs(payload) if split else encoder(*payload)
        if projection is not None:
            features = shorten_tokens(features, on_device)
        blocks.append(features.detach().cpu().half())
        if start + count == len(episodes[i]["selected_indices"]):
            save_tensor_file(torch.cat(blocks), feature_cache_path(episodes[i], cfg, cache_dir, projection))
            blocks = []


def fit_grid_projection(episodes, encoder, cfg, path, images=2000):
    """Fit and save the token projection once, on images spread evenly over training episodes."""
    from model import fit_token_projection

    frames = [(ep, index) for ep in episodes for index in ep["selected_indices"]]
    frames = frames[::max(1, len(frames) // images)][:images]
    tokens = [encoder([read_images(ep, [index])[0] for ep, index in frames[start:start + cfg.vl_batch_size]],
                      [ep["prompt"] for ep, _ in frames[start:start + cfg.vl_batch_size]])
              for start in range(0, len(frames), cfg.vl_batch_size)]
    projection = fit_token_projection(torch.cat(tokens), cfg.grid_token_dim)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_tensor_file(projection, path)
    return projection


def projection_digest(projection):
    return hashlib.sha256(projection["mean"].numpy().tobytes() + projection["basis"].numpy().tobytes()).hexdigest()


PIXEL_SIZE = 96  # what SmallCNN sees; robots (6 px) and goal crosses are still clear


def pixel_cache_path(episode, cache_dir):
    identity = [1, episode["identity"], PIXEL_SIZE, episode["selected_indices"]]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return Path(cache_dir) / f"{key}.pt"


def cache_episode_pixels(episode, cache_dir):
    """Save an episode's selected images as uint8 [frames, 3, 96, 96]."""
    images = read_images(episode, episode["selected_indices"])
    small = [np.asarray(image.resize((PIXEL_SIZE, PIXEL_SIZE), Image.BILINEAR)) for image in images]
    save_tensor_file(torch.from_numpy(np.stack(small)).permute(0, 3, 1, 2).contiguous(),
                     pixel_cache_path(episode, cache_dir))


def cache_pixels(episodes, cache_dir, num_workers=0):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    missing = [ep for ep in episodes if not pixel_cache_path(ep, cache_dir).exists()]
    # Threads are enough: reading files and decoding PNGs release the interpreter lock.
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for _ in pool.map(lambda ep: cache_episode_pixels(ep, cache_dir), missing):
            pass
    return len(missing)


def moving_anchors(episode, clip_len, parked_stride):
    """Clip ends to use: all of them, but only every parked_stride-th while no robot has
    moved during the whole clip. Clips cut short by the episode start are always used."""
    poses = episode["robot_obs"][episode["selected_indices"]][..., :4].flatten(1)
    moved = torch.cat((torch.ones(1, dtype=torch.bool), (poses[1:] - poses[:-1]).abs().amax(1) > 1e-6)).tolist()
    anchors, still, parked = [], 0, 0
    for anchor, moves in enumerate(moved):
        still = 0 if moves else still + 1
        parked = parked + 1 if still >= clip_len - 1 else 0
        if parked == 0 or (parked - 1) % parked_stride == 0:
            anchors.append(anchor)
    return anchors


class FormationClipDataset(Dataset):
    def __init__(self, episodes, clip_len=6, clip_stride=1, feature_dir=None, cfg=None, include_terminal=True,
                 pixel_dir=None, projection=None, parked_stride=1):
        self.episodes = episodes
        self.parts = ("vlm", "state") if cfg is None else cfg.parts
        self.clip_len = clip_len
        self.samples = [(i, anchor) for i, ep in enumerate(episodes)
                        for anchor in range(0, len(ep["selected_indices"]) - int(not include_terminal and ep["complete"]), clip_stride)]
        if parked_stride > 1:
            kept = [set(moving_anchors(ep, clip_len, parked_stride)) for ep in episodes]
            self.samples = [(i, anchor) for i, anchor in self.samples if anchor in kept[i]]
        self.features = None if feature_dir is None or "vlm" not in self.parts else [
            # Keep cached fp16 features compact in CPU RAM and in transfers.
            torch.load(feature_cache_path(ep, cfg, feature_dir), map_location="cpu", weights_only=True)
            for ep in episodes
        ]
        if "grid" in self.parts:
            # 32 KB per image: memory-mapped like the small images below.
            self.features = [torch.load(feature_cache_path(ep, cfg, feature_dir, projection), map_location="cpu",
                                        weights_only=True, mmap=True) for ep in episodes]
        # Memory-mapped, so all workers and runs on a node share one copy.
        self.pixels = None if "cnn" not in self.parts else [
            torch.load(pixel_cache_path(ep, pixel_dir), map_location="cpu", weights_only=True, mmap=True)
            for ep in episodes
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ep_index, anchor = self.samples[index]
        ep = self.episodes[ep_index]
        positions = torch.arange(anchor - self.clip_len + 1, anchor + 1)
        frame_mask = positions >= 0
        selected = positions.clamp_min(0)
        frame_indices = torch.tensor(ep["selected_indices"])[selected]
        row = {
            "robot_obs": ep["robot_obs"][frame_indices], "adj": ep["adj"][frame_indices],
            "robot_mask": frame_mask[:, None].expand(-1, ep["num_agents"]),
            "frame_mask": frame_mask,
            "times": (ep["timestamps"][frame_indices] - ep["timestamps"][frame_indices[-1]]).float(),
            "target": ep["returns"][anchor],
            **{key: ep[key][anchor] for key in CONTRACT_KEYS if key in ep},
            "metadata": {"episode": ep["path"], "anchor": anchor, "stage": ep["stage"],
                         "num_agents": ep["num_agents"], "success": ep["success"],
                         "task_domain": ep.get("task_domain", "formation_control"),
                         "noise": ep.get("noise", "unspecified"),
                         "termination_reason": ep["termination_reason"],
                         **{key: ep[key] for key in ("layout", "subset", "assignment") if key in ep}},
        }
        if "formation_context" in ep:
            row["formation_context"] = ep["formation_context"][frame_indices]
        if self.features is not None:
            row["vl_features"] = self.features[ep_index][selected]
        elif "vlm" in self.parts or "grid" in self.parts:
            row.update(images=read_images(ep, frame_indices.tolist()), prompt=ep["prompt"])
        if self.pixels is not None:
            row["pixels"] = self.pixels[ep_index][selected]
        return row


def collate_clips(rows):
    batch = {}
    max_robots = max(row["robot_obs"].shape[1] for row in rows)
    for key in ("robot_obs", "adj", "robot_mask"):
        shape = (len(rows), rows[0][key].shape[0], max_robots)
        shape += (max_robots,) if key == "adj" else ((rows[0][key].shape[-1],) if key == "robot_obs" else ())
        batch[key] = torch.zeros(shape, dtype=rows[0][key].dtype)
        for i, row in enumerate(rows):
            n = row["robot_obs"].shape[1]
            if key == "adj":
                batch[key][i, :, :n, :n] = row[key]
            else:
                batch[key][i, :, :n] = row[key]
    for key in ("frame_mask", "times", "target", "vl_features", "pixels", "formation_context", "task_id", *CONTRACT_KEYS):
        if key in rows[0]:
            batch[key] = torch.stack([row[key] for row in rows])
    for key in ("images", "prompt", "metadata"):
        if key in rows[0]:
            batch[key] = [row[key] for row in rows]
    batch["task_domain"] = [row["metadata"]["task_domain"] for row in rows]
    return batch


def training_statistics(episodes, clip_stride=1, include_terminal=True):
    observations = torch.cat([
        ep["robot_obs"][ep["selected_indices"][:len(ep["selected_indices"]) - int(not include_terminal and ep["complete"])]].flatten(0, 1)
        for ep in episodes
    ])
    targets = torch.cat([
        ep["returns"][:len(ep["returns"]) - int(not include_terminal and ep["complete"])][::clip_stride]
        for ep in episodes
    ])
    # Censored (timeout) episodes carry no return target; they only enter hazard heads.
    targets = targets[torch.isfinite(targets)]
    return {
        "obs_mean": observations.mean(0), "obs_std": observations.std(0, unbiased=False).clamp_min(1e-5),
        "target_mean": targets.mean(), "target_std": targets.std(unbiased=False).clamp_min(1e-5),
    }
