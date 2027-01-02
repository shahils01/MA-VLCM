"""Each critic variant must use exactly the inputs it is named after."""
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import torch

from contract import DEFAULT_BIN_EDGES, OUTCOMES, RewardContract
from data_utils import (cache_features, cache_pixels, collate_clips, feature_cache_path, FormationClipDataset,
                        prepare_episode, read_episode)
from model import (CRITIC_INPUTS, VLM_PARTS, ModelConfig, MultimodalValueModel, fit_token_projection,
                   shorten_tokens, smolvlm_inputs)
from test_multitask_value import fixture_episode
from train_multitask import TASKS, manifest_partitions, parameter_groups, parse_args, start_from_states

torch.set_num_threads(1)


def config(name):
    parts = CRITIC_INPUTS[name]
    return ModelConfig(clip_len=4, critic_inputs=name, formation_context="state" in parts, head_type="outcome_time",
                       time_bin_edges=DEFAULT_BIN_EDGES, num_outcomes=len(OUTCOMES), progress_head=True,
                       reward_contract=RewardContract().to_dict(), task_label_names=() if VLM_PARTS & set(parts) else TASKS)


def random_batch():
    torch.manual_seed(0)
    b, t, n = 4, 4, 3
    return dict(robot_obs=torch.randn(b, t, n, 10), adj=torch.ones(b, t, n, n),
                robot_mask=torch.ones(b, t, n, dtype=torch.bool), frame_mask=torch.ones(b, t, dtype=torch.bool),
                times=torch.linspace(-.3, 0, t).repeat(b, 1), formation_context=torch.rand(b, t, 2),
                pixels=torch.randint(0, 256, (b, t, 3, 96, 96), dtype=torch.uint8),
                task_domain=[TASKS[0], TASKS[1]] * 2)


class VlmAblationTests(unittest.TestCase):
    def test_each_critic_reacts_only_to_its_own_inputs(self):
        for name, parts in CRITIC_INPUTS.items():
            model = MultimodalValueModel(config(name), load_backbone=False).eval()
            batch = random_batch()
            shape = (64, 256) if "grid" in parts else (960,)
            batch["vl_features"] = torch.randn(4, 4, *shape)
            value = model(batch)
            for part, key in (("vlm", "vl_features"), ("cnn", "pixels"), ("state", "robot_obs"),
                              ("state", "formation_context")):
                changed = dict(batch, **{key: batch[key].flip(0)})
                used = part in parts or (part == "vlm" and "grid" in parts)
                self.assertEqual(not torch.equal(model(changed), value), used, (name, key))
            swapped = dict(batch, task_domain=batch["task_domain"][::-1])
            self.assertEqual(not torch.equal(model(swapped), value), not VLM_PARTS & set(parts), name)
            model.train()
            model(batch, return_outputs=True)["logits"].square().mean().backward()
            unused = [k for k, p in model.named_parameters() if p.grad is None and "progress" not in k]
            self.assertEqual(unused, [], name)

    def test_image_only_critics_refuse_robot_state(self):
        with self.assertRaises(ValueError):
            MultimodalValueModel(ModelConfig(critic_inputs="cnn_only", formation_context=True), load_backbone=False)
        base = ["--experiment", "joint", "--formation-dataset", "f", "--gotogoal-dataset", "g", "--output-dir", "o",
                "--formation-context"]
        self.assertFalse(parse_args(base + ["--critic-inputs", "vlm_only"]).formation_context)
        args = parse_args(base + ["--critic-inputs", "state_only", "--seed", "43", "--split-seed", "42"])
        self.assertTrue(args.formation_context)
        self.assertEqual((args.seed, args.split_seed), (43, 42))
        self.assertEqual(parse_args(base + ["--seed", "7"]).split_seed, 7)

    def test_images_are_added_to_a_trained_states_critic(self):
        torch.manual_seed(1)
        states = MultimodalValueModel(config("state_only"), load_backbone=False).eval()
        checkpoint = dict(model_config=asdict(states.cfg), model_state=states.checkpoint_state())
        model = MultimodalValueModel(replace(config("grid_state"), task_label_names=TASKS), load_backbone=False).eval()
        start_from_states(model, checkpoint)
        batch = dict(random_batch(), vl_features=torch.randn(4, 4, 64, 256))
        torch.testing.assert_close(model(batch), states(batch), rtol=0, atol=1e-5)
        # With scale 0 only the image branch and the fusion layer change, and the image then matters.
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer = torch.optim.AdamW(parameter_groups(model, 1e-2, 0.), lr=1e-2, weight_decay=.01)
        for _ in range(3):
            optimizer.zero_grad()
            model(batch, return_outputs=True)["logits"].square().mean().backward()
            optimizer.step()
        changed = {name.split(".")[0] for name, p in model.named_parameters() if not torch.equal(p, before[name])}
        self.assertEqual(changed, {"token_reader", "fuse"})
        self.assertFalse(torch.equal(model(batch), model(dict(batch, vl_features=batch["vl_features"].flip(0)))))
        checkpoint["model_config"]["robot_state"] = "color"
        with self.assertRaises(ValueError):
            start_from_states(model, checkpoint)

    def test_small_images_line_up_with_the_clip(self):
        with tempfile.TemporaryDirectory() as root:
            episode = prepare_episode(read_episode(*fixture_episode(root, 1, "goal_to_goal")), image_hz=10.)
            self.assertEqual(cache_pixels([episode], Path(root) / "pixels"), 1)
            self.assertEqual(cache_pixels([episode], Path(root) / "pixels"), 0)
            data = FormationClipDataset([episode], 4, cfg=config("cnn_only"), pixel_dir=Path(root) / "pixels")
            batch = collate_clips([data[1], data[3]])
            self.assertEqual(tuple(batch["pixels"].shape), (2, 4, 3, 96, 96))
            # Fixture frames have red = 40 * step; the first clip is padded with frame 0.
            self.assertEqual(batch["pixels"][:, :, 0, 0, 0].tolist(), [[0, 0, 0, 40], [0, 40, 80, 120]])
            self.assertNotIn("images", batch)
            self.assertNotIn("vl_features", batch)

    def test_grid_tokens_are_shortened_once_and_line_up_with_the_clip(self):
        basis = torch.randn(300, 960)                       # tokens that really have 300 directions
        projection = fit_token_projection(torch.randn(40, 64, 300) @ basis, 256)
        self.assertTrue(torch.allclose(projection["basis"].T @ projection["basis"], torch.eye(256), atol=1e-4))
        self.assertTrue(0.5 < projection["variance_kept"] < 1.0)

        class Encoder:
            model = torch.zeros(1)
            def eval(self):
                pass
            def __call__(self, images, prompts):            # red channel = 40 * step in the fixture
                return torch.stack([torch.full((64, 960), im.getpixel((0, 0))[0] / 40) for im in images])

        cfg = config("grid_only")
        with tempfile.TemporaryDirectory() as root:
            episode = prepare_episode(read_episode(*fixture_episode(root, 1, "goal_to_goal")), image_hz=10.)
            cache_features([episode], Encoder(), cfg, Path(root) / "grid", projection=projection)
            path = feature_cache_path(episode, cfg, Path(root) / "grid", projection)
            self.assertTrue(path.exists())
            self.assertNotEqual(path.name, feature_cache_path(episode, cfg, Path(root) / "grid").name)
            data = FormationClipDataset([episode], 4, feature_dir=Path(root) / "grid", cfg=cfg, projection=projection)
            features = collate_clips([data[1], data[3]])["vl_features"]
            self.assertEqual(tuple(features.shape), (2, 4, 64, 256))
            for row, steps in enumerate(([0, 0, 0, 1], [0, 1, 2, 3])):     # padded with frame 0
                for t, step in enumerate(steps):
                    expected = shorten_tokens(torch.full((64, 960), float(step)), projection)
                    self.assertTrue(torch.allclose(features[row, t].float(), expected, atol=.05, rtol=.01))
            model = MultimodalValueModel(cfg, load_backbone=False)
            self.assertIn("token_basis", model.checkpoint_state())

    def test_instruction_comes_first_only_for_grid_critics(self):
        class Processor:
            def apply_chat_template(self, messages, add_generation_prompt):
                return "".join(part["type"] for part in messages[0]["content"])
            def __call__(self, text, **_):
                return dict(text=text)
        self.assertEqual(smolvlm_inputs(Processor(), [0], ["p"])["text"], ["imagetext"])
        self.assertEqual(smolvlm_inputs(Processor(), [0], ["p"], text_first=True)["text"], ["textimage"])

    def test_new_episodes_get_their_own_split(self):
        def episode(k, scenario):
            return dict(identity=str(k), path=str(k), task_domain="goal_to_goal", scenario_id=scenario,
                        stage="straight", num_agents=3, termination_reason="collision")
        old = [episode(k, f"old{k}") for k in range(6)]
        new = [episode(100 + k, f"new{k // 4}") for k in range(80)]      # four drivers per layout
        manifest = dict(seed=42, validation_fraction=.1, test_fraction=.1,
                        splits=dict(train=["0", "1", "2", "3"], validation=["4"], test=["5"]))
        with self.assertRaises(ValueError):
            manifest_partitions(old + new, manifest, 42, .1, .1)
        split = manifest_partitions(old + new, manifest, 42, .1, .1, split_new=True)
        self.assertEqual({k: len(v) for k, v in split.items()}, dict(train=4 + 64, validation=1 + 8, test=1 + 8))
        layouts = [{ep["scenario_id"] for ep in refs} for refs in split.values()]
        self.assertFalse(layouts[0] & layouts[1] or layouts[0] & layouts[2] or layouts[1] & layouts[2])


if __name__ == "__main__":
    unittest.main()
