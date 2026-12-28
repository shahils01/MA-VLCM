"""Each critic variant must use exactly the inputs it is named after."""
from pathlib import Path
import tempfile
import unittest

import torch

from contract import DEFAULT_BIN_EDGES, OUTCOMES, RewardContract
from data_utils import cache_pixels, collate_clips, FormationClipDataset, prepare_episode, read_episode
from model import CRITIC_INPUTS, ModelConfig, MultimodalValueModel
from test_multitask_value import fixture_episode
from train_multitask import TASKS, parse_args

torch.set_num_threads(1)


def config(name):
    parts = CRITIC_INPUTS[name]
    return ModelConfig(clip_len=4, critic_inputs=name, formation_context="state" in parts, head_type="outcome_time",
                       time_bin_edges=DEFAULT_BIN_EDGES, num_outcomes=len(OUTCOMES), progress_head=True,
                       reward_contract=RewardContract().to_dict(), task_label_names=() if "vlm" in parts else TASKS)


def random_batch():
    torch.manual_seed(0)
    b, t, n = 4, 4, 3
    return dict(robot_obs=torch.randn(b, t, n, 10), adj=torch.ones(b, t, n, n),
                robot_mask=torch.ones(b, t, n, dtype=torch.bool), frame_mask=torch.ones(b, t, dtype=torch.bool),
                times=torch.linspace(-.3, 0, t).repeat(b, 1), formation_context=torch.rand(b, t, 2),
                vl_features=torch.randn(b, t, 960), pixels=torch.randint(0, 256, (b, t, 3, 96, 96), dtype=torch.uint8),
                task_domain=[TASKS[0], TASKS[1]] * 2)


class VlmAblationTests(unittest.TestCase):
    def test_each_critic_reacts_only_to_its_own_inputs(self):
        for name, parts in CRITIC_INPUTS.items():
            model = MultimodalValueModel(config(name), load_backbone=False).eval()
            batch = random_batch()
            value = model(batch)
            for part, key in (("vlm", "vl_features"), ("cnn", "pixels"), ("state", "robot_obs"),
                              ("state", "formation_context")):
                changed = dict(batch, **{key: batch[key].flip(0)})
                self.assertEqual(not torch.equal(model(changed), value), part in parts, (name, key))
            swapped = dict(batch, task_domain=batch["task_domain"][::-1])
            self.assertEqual(not torch.equal(model(swapped), value), "vlm" not in parts, name)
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


if __name__ == "__main__":
    unittest.main()
