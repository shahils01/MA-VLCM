"""Coloured go-to-goal data: the critic must not be told which goal belongs to which robot."""
import unittest

import torch

from contract_eval import paired_instruction_test
from data_utils import FormationClipDataset, ROBOT_COLORS, ROBOT_STATE_DIMS, moving_anchors, robot_state
from train_multitask import dataset_partitions, parse_args


def episode(goal=(.7, .2), moving=5, frames=40, **extra):
    """Two robots drive for `moving` frames, then stand still."""
    step = torch.arange(frames).clamp_max(moving).float()
    obs = torch.zeros(frames, 2, 10)
    obs[..., 0] = .02 * step[:, None]
    obs[..., 1] = torch.tensor([0., .5])
    obs[..., 6:8] = torch.tensor(goal) - obs[..., :2]
    obs[..., 8] = obs[..., 6:8].norm(dim=-1)
    obs[..., 9] = .5
    return dict(dict(robot_obs=obs, robot_colors=["blue", "red"], path="d/goal_to_goal/agents_02/w/episode_1.tar",
                     selected_indices=list(range(frames)), complete=False, num_agents=2, scenario_id="s"), **extra)


class ColoredNavigationTests(unittest.TestCase):
    def test_critic_state_does_not_depend_on_the_goals(self):
        one, other = episode(goal=(.7, .2)), episode(goal=(-.4, .9))
        self.assertFalse(torch.equal(robot_state(one, "color_and_goal"), robot_state(other, "color_and_goal")))
        self.assertTrue(torch.equal(robot_state(one, "color"), robot_state(other, "color")))
        for kind, width in ROBOT_STATE_DIMS.items():
            self.assertEqual(robot_state(one, kind).shape[-1], width)

    def test_colour_marks_the_right_robot_and_the_rest_is_kept(self):
        ep = episode()
        state = robot_state(ep, "color")
        self.assertTrue(torch.equal(state[..., :6], ep["robot_obs"][..., :6]))
        self.assertTrue(torch.equal(state[..., 6], ep["robot_obs"][..., 9]))
        self.assertEqual([ROBOT_COLORS[i] for i in state[0, :, 7:].argmax(-1)], ["blue", "red"])
        self.assertTrue((state[..., 7:].sum(-1) == 1).all())
        with self.assertRaises(ValueError):
            robot_state(dict(ep, robot_colors=None), "color")

    def test_only_parked_clips_are_thinned(self):
        anchors = moving_anchors(episode(moving=5, frames=40), clip_len=4, parked_stride=10)
        # Robots last move at frame 5; clips of 4 frames are fully still from frame 8.
        self.assertEqual(anchors, list(range(9)) + [18, 28, 38])
        self.assertEqual(moving_anchors(episode(moving=39, frames=40), 4, 10), list(range(40)))

    def test_dataset_splits_are_used_and_layouts_stay_together(self):
        def ep(k, layout):
            return dict(path=f"/data/x/goal_to_goal/agents_03/w/episode_{k}.tar", layout=layout, scenario_id=str(k))
        listed = {"train": ["goal_to_goal/agents_03/w/episode_0.tar", "goal_to_goal/agents_03/w/episode_1.tar"],
                  "test_unseen": ["goal_to_goal/agents_03/w/episode_2.tar"]}
        split = dataset_partitions([ep(0, 5), ep(1, 5), ep(2, 6)], listed)
        self.assertEqual({name: len(refs) for name, refs in split.items()}, {"train": 2, "test_unseen": 1})
        with self.assertRaises(ValueError):
            dataset_partitions([ep(0, 5), ep(2, 5)], listed)          # one layout in two splits
        with self.assertRaises(ValueError):
            dataset_partitions([ep(9, 5)], listed)                    # not listed

    def test_paired_instruction_accuracy(self):
        def rows(value):
            return [dict(stage=stage, subset="swapped", layout=layout, assignment=text, anchor=t,
                         predicted_value=value(stage, text, "AB"[("AB".index(text) + (stage == "wrong_goals")) % 2], t))
                    for layout in range(3) for text in "AB" for stage in ("avoid", "wrong_goals")
                    for t in range(12 if stage == "avoid" else 30)]
        def accuracy(value):
            return {part: r["accuracy"] for part, r in paired_instruction_test(rows(value))["swapped"].items()}
        # Knows only the motion (which goals the robots drive to): exactly chance.
        self.assertEqual(accuracy(lambda stage, text, driven, t: t + (driven == "A")), dict(all=.5, early=.5, late=.5))
        self.assertEqual(accuracy(lambda stage, text, driven, t: float(text == driven)), dict(all=1., early=1., late=1.))
        # Notices the mismatch only during the last third.
        self.assertEqual(accuracy(lambda stage, text, driven, t: float(text == driven and t >= 8))["late"], 1.)
        self.assertEqual(accuracy(lambda stage, text, driven, t: float(text == driven and t >= 8))["early"], .5)

    def test_options(self):
        base = ["--output-dir", "o", "--gotogoal-dataset", "g"]
        a = parse_args(base + ["--experiment", "navigation_only", "--dataset-splits", "--robot-state", "color"])
        self.assertEqual((a.evaluation_tasks, a.num_agents), (["goal_to_goal"], [3, 4, 5, 6]))
        for bad in (["--experiment", "joint", "--formation-dataset", "f", "--robot-state", "color"], ["--experiment", "joint"]):
            with self.assertRaises(SystemExit):
                parse_args(base + bad)


if __name__ == "__main__":
    unittest.main()
