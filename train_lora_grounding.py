"""Teach SmolVLM to find the goal that the instruction gives to each coloured robot (LoRA).

The frozen SmolVLM sees colours but does not connect them through the instruction. Here only
low-rank updates of its text layers are trained, on newly drawn random scenes: for every robot
named in the text, the 8x8 image tokens must point at that robot's goal. Afterwards the VLM is
frozen again and the critic is trained on its features like every other critic.

- Scenes are drawn with the dataset's renderer, colours, marks and wordings. They use only the
  colour pairs of the training split; the 12 unseen pairs and 2 unseen wordings are for tests.
- One picture is used with several instructions, so the picture alone never tells the goals.
- The critic's test sets are never used for training or for choosing the adapter (last step).

    python train_lora_grounding.py --marl-root ~/MARL_data_collection --output-dir RUN
"""
import argparse
from itertools import permutations
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from lora import adapter_state, add_lora, lora_parameters, merge_adapter
from model import ModelConfig, SmolVLMBackbone, smolvlm_inputs

GRID = 8
FLOOR_M = 3.048
COLORS = ("red", "blue", "green", "purple", "cyan", "black")


def load_rules(marl_root):
    root = Path(marl_root).expanduser()
    for path in (root, root / "dataset_tools", root / "RL_bound_overwatch/envs"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import goal_pairs
    import gotogoal_bev_renderer
    if goal_pairs.COLORS != COLORS:
        raise ValueError("Colour order differs from the dataset")
    return goal_pairs, gotogoal_bev_renderer


def goal_targets(goals_by_color):
    """Share of each grid cell in each robot's goal [6, 64], and which robots are named [6].
    A goal is spread over the four nearest cell centres, so its exact place is kept."""
    target, named = torch.zeros(len(COLORS), GRID * GRID), torch.zeros(len(COLORS), dtype=torch.bool)
    for color, (x, y) in goals_by_color.items():
        i = COLORS.index(color)
        named[i] = True
        col = min(max((x / FLOOR_M + .5) * GRID - .5, 0), GRID - 1)
        row = min(max((.5 - y / FLOOR_M) * GRID - .5, 0), GRID - 1)
        c, r = min(int(col), GRID - 2), min(int(row), GRID - 2)
        for dr, wr in ((0, 1 - (row - r)), (1, row - r)):
            for dc, wc in ((0, 1 - (col - c)), (1, col - c)):
                target[i, (r + dr) * GRID + c + dc] = wr * wc
    return target, named


def cell_centres():
    k = (torch.arange(GRID) + .5) / GRID
    return torch.stack(((k.repeat(GRID) - .5) * FLOOR_M, (.5 - k.repeat_interleave(GRID)) * FLOOR_M), dim=-1)


def predicted_positions(logits):
    """Metres [..., 2]: mean over the 3x3 cells around the best cell."""
    centres = cell_centres().to(logits)
    best = centres[logits.argmax(-1)]
    near = (centres - best[..., None, :]).abs().amax(-1) < 1.5 * FLOOR_M / GRID
    weights = torch.where(near, logits, torch.full_like(logits, -torch.inf)).softmax(-1)
    return weights @ centres


class Scenes:
    """Random pictures with several instructions each."""

    def __init__(self, marl_root, unseen_pairs=False, unseen_wordings=False):
        self.rules, renderer = load_rules(marl_root)
        self.renderer = renderer.GoToGoalBEVRenderer(goal_arm_m=.28, goal_width_m=.07)
        self.hex = dict(zip(COLORS, renderer.HEX_COLORS))
        self.unseen = unseen_pairs
        self.pairs = self.rules.UNSEEN_PAIRS if unseen_pairs else self.rules.SWAPPED_PAIRS
        self.wordings = self.rules.UNSEEN_WORDINGS if unseen_wordings else self.rules.WORDINGS

    def points(self, rng, n, limit, gap):
        while True:
            xy = rng.uniform(-limit, limit, (n, 2))
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + 9 * np.eye(n)
            if d.min() >= gap:
                return xy

    def colors(self, rng):
        """Robot colours, goal colours and every allowed assignment (robot i -> goal p[i])."""
        while True:
            n = int(rng.choice((4, 6))) if self.unseen else int(rng.integers(3, 7))
            robots = [str(c) for c in rng.permutation(COLORS)[:n]]
            same = not self.unseen and rng.random() < .4
            goals = [str(c) for c in rng.permutation(robots if same else COLORS)[:n]]
            valid = [p for p in permutations(range(n)) if all((robots[i], goals[p[i]]) in self.pairs for i in range(n))]
            if same:
                own = tuple(goals.index(c) for c in robots)
                return robots, goals, [own] + [valid[i] for i in rng.permutation(len(valid))]
            if valid:
                return robots, goals, [valid[i] for i in rng.permutation(len(valid))]

    def draw(self, rng, texts):
        """One picture, and [(instruction, {robot colour: its goal})] * texts."""
        robots, goals, assignments = self.colors(rng)
        n = len(robots)
        places = self.points(rng, n, 1.38, .35)
        poses = np.column_stack((self.points(rng, n, 1.42, .22), rng.uniform(-np.pi, np.pi, n)))
        image = self.renderer.render(poses, places, [self.hex[c] for c in robots], [self.hex[c] for c in goals])
        rows = []
        for k in range(texts):
            p = assignments[k % len(assignments)]
            wording = self.wordings[rng.integers(len(self.wordings))]
            pairs = [(robots[i], goals[p[i]]) for i in rng.permutation(n)]
            rows.append((self.rules.instruction(pairs, wording), {robots[i]: places[p[i]] for i in range(n)}))
        return Image.fromarray(image), rows, places


class Preprocess:
    """Pictures once, instructions separately (as smolvlm_inputs(text_first=True) builds them)."""

    def __init__(self, processor, dtype):
        self.processor, self.dtype = processor, dtype

    def __call__(self, images, texts_per_image):
        first = smolvlm_inputs(self.processor, images, [t[0] for t in texts_per_image], self.dtype, text_first=True)
        tokenizer = self.processor.tokenizer
        if not hasattr(self, "image_part"):      # what the processor puts in place of the picture
            ids = first["input_ids"][0][first["attention_mask"][0].bool()].tolist()
            token = tokenizer.convert_tokens_to_ids("<image>")
            begin, end = ids.index(token), len(ids) - ids[::-1].index(token)
            around = tokenizer.convert_tokens_to_ids("<fake_token_around_image>")
            begin = ids[:begin].index(around)
            end += ids[end:].index(around) + 1
            self.image_part = tokenizer.decode(ids[begin:end])
        texts = []
        for prompts in texts_per_image:
            for prompt in prompts:
                message = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image"}]}]
                texts.append(self.processor.apply_chat_template(message, add_generation_prompt=True)
                             .replace("<image>", self.image_part))
        tokens = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        return dict(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"],
                    **{k: v for k, v in first.items() if k.startswith("pixel")})


class SceneBatches(IterableDataset):
    def __init__(self, marl_root, preprocess, images, texts, seed, batches=None, **scene_options):
        self.args = (marl_root, scene_options)
        self.preprocess, self.images, self.texts, self.seed, self.batches = preprocess, images, texts, seed, batches

    def __iter__(self):
        torch.set_num_threads(1)
        worker = get_worker_info()
        index, count = (worker.id, worker.num_workers) if worker else (0, 1)
        scenes = Scenes(self.args[0], **self.args[1])
        number = index
        while self.batches is None or number < self.batches:
            rng = np.random.default_rng((self.seed, number))
            drawn = [scenes.draw(rng, self.texts) for _ in range(self.images)]
            yield make_batch(self.preprocess, drawn)
            number += count


def make_batch(preprocess, drawn):
    inputs = preprocess([image for image, _, _ in drawn], [[text for text, _ in rows] for _, rows, _ in drawn])
    targets = [goal_targets(goals) for _, rows, _ in drawn for _, goals in rows]
    places = torch.full((len(targets), 6, 2), float("nan"))
    own = torch.full((len(targets), 6, 2), float("nan"))
    k = 0
    for _, rows, goals in drawn:
        for _, by_color in rows:
            places[k, :len(goals)] = torch.as_tensor(np.asarray(goals), dtype=torch.float32)
            for color, xy in by_color.items():
                own[k, COLORS.index(color)] = torch.as_tensor(np.asarray(xy), dtype=torch.float32)
            k += 1
    return dict(inputs, target=torch.stack([t for t, _ in targets]), named=torch.stack([m for _, m in targets]),
                places=places, own=own)


def image_tokens(model, batch, device):
    """The 8x8 image tokens after the instruction [instructions, 64, 960]. One picture serves
    several instructions, so the (never trained) vision encoder runs once per picture."""
    move = lambda key: batch[key].to(device, non_blocking=True)
    with torch.no_grad():
        seen = model.get_image_features(move("pixel_values"), move("pixel_attention_mask"))
    ids = move("input_ids")
    seen = seen.repeat_interleave(len(ids) // len(seen), dim=0)
    hidden = model(input_ids=ids, attention_mask=move("attention_mask"), image_hidden_states=seen,
                   use_cache=False, return_dict=True).last_hidden_state
    return hidden[ids == model.config.image_token_id].reshape(len(ids), GRID * GRID, -1).float()


def score(logits, batch):
    """Per named robot: is the goal nearest to the predicted place the right one, and the error in m."""
    at = predicted_positions(logits.float()).cpu()
    named, own, places = batch["named"], batch["own"], batch["places"]
    gap = (at[:, :, None] - places[:, None]).norm(dim=-1).nan_to_num(9.)
    chosen = torch.gather(places, 1, gap.argmin(-1, keepdim=True).expand(-1, -1, 2))
    right = (chosen - own).norm(dim=-1) < 1e-4
    return right[named], (at - own).norm(dim=-1)[named], (1 / named.sum(1).float())[:, None].expand_as(named)[named]


@torch.no_grad()
def evaluate(model, head, batches, device):
    parts = [score(head(image_tokens(model, batch, device)).transpose(1, 2), batch) for batch in batches]
    right, error, chance = (torch.cat(x) for x in zip(*parts))
    return dict(right_goal=float(right.float().mean()), chance=float(chance.mean()),
                median_error_m=float(error.median()), robots=len(right))


def dataset_batches(dataset, split, preprocess, frames, batch, cache_dir):
    """Recorded pictures and instructions of one split: a frame from the middle of evenly spread episodes."""
    from data_utils import episode_path_key, read_episode, read_images
    paths = json.loads((Path(dataset) / "splits.json").read_text())[split]
    paths = paths[::max(1, len(paths) // frames)][:frames]
    drawn = []
    for relative in paths:
        path = Path(dataset) / relative
        summary = next(p for p in (path.with_suffix(".summary.json"), path.with_suffix(".json")) if p.exists())
        ep = read_episode(path, summary, cache_dir)
        frame = min(len(ep["timestamps"]) // 2, 40)
        obs = ep["robot_obs"][frame].numpy()
        goals = obs[:, :2] + obs[:, 6:8]
        drawn.append((read_images(ep, [frame])[0], [(ep["prompt"], dict(zip(ep["robot_colors"], goals)))], goals))
    return [make_batch(preprocess, drawn[i:i + batch]) for i in range(0, len(drawn), batch)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--marl-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset", default="", help="Coloured dataset, to also test on recorded pictures")
    p.add_argument("--model-revision", default="753c1752602b5e739af7a7fa6947a635051897a3")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--images", type=int, default=24, help="Pictures per step")
    p.add_argument("--texts", type=int, default=4, help="Instructions per picture")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--head-only", action="store_true", help="Control: keep SmolVLM frozen, train only the readout")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="")
    p.add_argument("--wandb-entity", default="")
    p.add_argument("--wandb-run-name", default="")
    a = p.parse_args()
    root = Path(a.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Needs a GPU")
    device = torch.device("cuda")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    cfg = ModelConfig(model_revision=a.model_revision, critic_inputs="grid_state", vl_batch_size=32)
    backbone = SmolVLMBackbone(cfg, device)
    model = backbone.model
    head = nn.Sequential(nn.LayerNorm(cfg.vl_hidden_dim), nn.Linear(cfg.vl_hidden_dim, len(COLORS))).to(device)
    layers = [] if a.head_only else add_lora(model, a.rank)
    weights = lora_parameters(model)
    groups = [dict(params=head.parameters(), lr=a.head_lr)] + ([dict(params=weights, lr=a.lr)] if weights else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    warmup = min(500, a.steps // 10 + 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warmup, 1) * (
        .05 + .95 * .5 * (1 + math.cos(math.pi * min(s / a.steps, 1)))))
    start, resume = 0, root / "latest.pt"
    if resume.exists():                                  # continue after a Slurm requeue
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        for weight, value in zip(weights, saved["lora"]):
            weight.data.copy_(value)
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        start = saved["step"]
    preprocess = Preprocess(backbone.processor, torch.bfloat16)
    tests = {}
    for name, options in (("seen_pairs", {}), ("unseen_pairs", dict(unseen_pairs=True)),
                          ("unseen_wordings", dict(unseen_wordings=True))):
        tests[name] = list(DataLoader(SceneBatches(a.marl_root, preprocess, a.images, a.texts, 10 ** 6 + 1,
                                                   batches=a.eval_batches, **options), batch_size=None,
                                      num_workers=min(a.num_workers, a.eval_batches)))
    recorded = {}
    if a.dataset:
        for split in ("validation", "test", "test_unseen"):
            recorded[f"recorded_{split}"] = dataset_batches(a.dataset, split, preprocess, 240, a.images, root / "index")
    loader = iter(DataLoader(SceneBatches(a.marl_root, preprocess, a.images, a.texts, a.seed + 1000 * start),
                             batch_size=None, num_workers=a.num_workers, pin_memory=True,
                             **({"prefetch_factor": 4} if a.num_workers else {})))
    run = None
    if a.wandb_project:
        import wandb
        run = wandb.init(project=a.wandb_project, entity=a.wandb_entity or None, name=a.wandb_run_name or None,
                         config=vars(a), resume="allow")
    print(f"LoRA layers {len(layers)}, trained weights {sum(p.numel() for p in weights):,}, step {start}", flush=True)
    clock, total = time.monotonic(), 0.
    for step in range(start + 1, a.steps + 1):
        batch = next(loader)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = image_tokens(model, batch, device)
        logits = head(tokens).transpose(1, 2)            # [instructions, 6 robots, 64 cells]
        named = batch["named"].to(device)
        loss = -(batch["target"].to(device) * logits.log_softmax(-1)).sum(-1)[named].mean()
        loss.backward()
        nn.utils.clip_grad_norm_([*head.parameters(), *weights], 1.)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        total += loss.detach()
        if step % 100 == 0 or step == a.steps:
            since = step - start if step - start < 100 else 100
            seconds = time.monotonic() - clock
            line = dict(step=step, loss=float(total) / since, instructions_per_s=since * a.images * a.texts / seconds)
            if step % a.eval_every == 0 or step == a.steps:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    line.update({name: evaluate(model, head, batches, device) for name, batches in tests.items()})
                temporary = root / "latest.tmp"
                torch.save(dict(step=step, lora=[w.detach().cpu() for w in weights], head=head.state_dict(),
                                optimizer=optimizer.state_dict(), schedule=schedule.state_dict()), temporary)
                os.replace(temporary, resume)
            print(json.dumps(line), flush=True)
            with (root / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
            if run:
                run.log({f"{k}/{m}": x for k, v in line.items() if isinstance(v, dict) for m, x in v.items()} |
                        {k: v for k, v in line.items() if not isinstance(v, dict)}, step=step)
            clock, total = time.monotonic(), 0.
    adapter = root / "adapter.pt"
    torch.save(dict(adapter=adapter_state(model), head=head.state_dict(), args=vars(a)), adapter)
    # Final scores with the adapter added to a fresh model, exactly as the critic will use it.
    del model, backbone, optimizer
    torch.cuda.empty_cache()
    plain = SmolVLMBackbone(cfg, device).model
    merge_adapter(plain, adapter)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        final = {name: evaluate(plain, head, batches, device) for name, batches in {**tests, **recorded}.items()}
    (root / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2), flush=True)
    if run:
        run.summary.update({f"final/{k}/{m}": x for k, v in final.items() for m, x in v.items()})
        run.finish()


if __name__ == "__main__":
    main()
