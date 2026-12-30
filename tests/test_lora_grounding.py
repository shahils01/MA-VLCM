"""LoRA on random coloured scenes: correct labels, no held-out pairs, and an exact merge."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from lora import adapter_state, add_lora, lora_parameters, merge_adapter
from train_lora_grounding import COLORS, Scenes, cell_centres, goal_targets, predicted_positions, score

MARL_ROOT = Path(os.environ.get("MARL_ROOT", Path(__file__).resolve().parents[2] / "MARL_data_collection"))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model = nn.ModuleDict(dict(q_proj=nn.Linear(6, 6), other=nn.Linear(6, 6)))
        self.vision = nn.ModuleDict(dict(q_proj=nn.Linear(6, 6)))

    def forward(self, x):
        return self.vision["q_proj"](self.text_model["other"](self.text_model["q_proj"](x)))


class GroundingTests(unittest.TestCase):
    def test_merged_weights_equal_the_trained_layers(self):
        torch.manual_seed(0)
        plain, trained, x = Tiny(), Tiny(), torch.randn(5, 6)
        trained.load_state_dict(plain.state_dict())
        self.assertEqual(add_lora(trained, 2), ["text_model.q_proj"])       # text attention only
        self.assertTrue(torch.allclose(trained(x), plain(x)))               # starts as the plain model
        self.assertEqual(sum(p.requires_grad for p in trained.parameters()), 2)
        for p in lora_parameters(trained):
            p.data.normal_()
        self.assertFalse(torch.allclose(trained(x), plain(x), atol=1e-3))
        with tempfile.TemporaryDirectory() as root:
            torch.save(dict(adapter=adapter_state(trained)), Path(root) / "a.pt")
            merge_adapter(plain, Path(root) / "a.pt")
        self.assertTrue(torch.allclose(trained(x), plain(x), atol=1e-5))

    def test_goal_labels_give_the_position_back(self):
        goals = {"red": (.31, -.77), "cyan": (-1.1, 1.2)}
        target, named = goal_targets(goals)
        self.assertEqual([c for c, m in zip(COLORS, named) if m], ["red", "cyan"])
        self.assertTrue(torch.allclose(target[named].sum(-1), torch.ones(2)))
        for color, xy in goals.items():
            at = target[COLORS.index(color)] @ cell_centres()
            self.assertLess(np.abs(at.numpy() - xy).max(), 1e-4)

    def test_score_counts_the_right_goal(self):
        places = torch.full((1, 6, 2), float("nan"))
        places[0, :2] = torch.tensor([[-1., 1.], [1., -1.]])
        own, named = torch.full((1, 6, 2), float("nan")), torch.zeros(1, 6, dtype=torch.bool)
        own[0, 0], own[0, 1], named[0, :2] = places[0, 0], places[0, 1], True
        target = torch.stack([goal_targets({COLORS[i]: (-1., 1.)})[0][i] for i in range(6)])
        right, _, _ = score(target.clamp_min(1e-9).log()[None], dict(named=named, own=own, places=places))
        self.assertEqual(right.tolist(), [True, False])                     # both point at the first goal

    @unittest.skipUnless((MARL_ROOT / "dataset_tools/goal_pairs.py").exists(), "needs MARL_data_collection")
    def test_held_out_pairs_and_wordings_stay_out_of_training(self):
        rng, train, unseen = np.random.default_rng(0), Scenes(MARL_ROOT), Scenes(MARL_ROOT, unseen_pairs=True)
        held_out = train.rules.UNSEEN_PAIRS
        for _ in range(300):
            robots, goals, options = train.colors(rng)
            for p in options:
                self.assertFalse({(robots[i], goals[p[i]]) for i in range(len(p))} & held_out)
            robots, goals, options = unseen.colors(rng)
            for p in options:
                self.assertTrue({(robots[i], goals[p[i]]) for i in range(len(p))} <= held_out)
        self.assertFalse(set(train.wordings) & set(train.rules.UNSEEN_WORDINGS))


if __name__ == "__main__":
    unittest.main()
