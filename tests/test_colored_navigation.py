"""Coloured go-to-goal data: the critic must not be told which goal belongs to which robot."""
import unittest

import torch

from contract import (DEFAULT_BIN_EDGES, OUTCOMES, RewardContract, collision_bin_weights, hazard_readout,
                      undo_collision_sampling)
from contract_eval import paired_instruction_test
from data_utils import FormationClipDataset, ROBOT_COLORS, ROBOT_STATE_DIMS, moving_anchors, robot_state
from train_multitask import JointClipDataset, dataset_partitions, parse_args, selection_score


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

    def test_clips_before_a_collision_are_drawn_more_often(self):
        def ep(reason, robots):
            e = episode(frames=40, timestamps=torch.arange(40) / 10, returns=torch.zeros(40))
            return dict(e, termination_reason=reason, num_agents=robots, task_domain="goal_to_goal", complete=True)
        episodes = [ep("collision", 3), ep("success", 3), ep("success", 4), ep("collision", 4), ep("success", 4)]
        stats = {"goal_to_goal": dict(target_mean=0., target_std=1.)}
        def dataset(**kwargs):
            return JointClipDataset(episodes, 8, include_terminal=False, task_statistics=stats, balance_agent_counts=True, **kwargs)
        plain, weighted = dataset(), dataset(collision_weight=5., collision_window=2.)
        self.assertTrue(torch.equal(plain.sample_weights, dataset(collision_weight=1.).sample_weights))
        for robots in (3, 4):                           # each team size keeps its share
            group = torch.tensor([episodes[i]["num_agents"] == robots for i, _ in plain.samples])
            self.assertAlmostEqual(weighted.sample_weights[group].sum().item(), .5, places=9)
            near = torch.tensor([weighted.before_collision(*s, 2.) for s in weighted.samples])
            times = {float(episodes[i]["timestamps"][-1] - episodes[i]["timestamps"][t])
                     for (i, t), n in zip(weighted.samples, near) if n}
            self.assertLessEqual(max(times), 2 + 1e-5)
            self.assertGreater(len(times), 15)
            values = weighted.sample_weights[group & near].unique(), weighted.sample_weights[group & ~near].unique()
            self.assertAlmostEqual((values[0].max() / values[1].max()).item(), 5., places=6)
        self.assertTrue(all(episodes[i]["termination_reason"] == "collision" for (i, _), n in zip(weighted.samples, near) if n))

    def test_collision_sampling_is_divided_out_exactly(self):
        torch.manual_seed(0)
        edges, contract = DEFAULT_BIN_EDGES, RewardContract()
        weights = collision_bin_weights(edges, 5., 2.)
        self.assertEqual(weights[:8], (5.,) * 8)        # bins of .25 s up to 2 s
        self.assertAlmostEqual(weights[8], 7 / 3)       # clips at 2.0, 2.1 and 2.2 s, of which only 2.0 was drawn more
        self.assertEqual(set(weights[9:]), {1.})
        true = torch.randn(6, len(edges), 1 + len(OUTCOMES), dtype=torch.float64)
        h = true.log_softmax(-1).exp()
        survive = h[..., 0].cumprod(1)
        before = torch.cat((torch.ones_like(survive[:, :1]), survive[:, :-1]), 1)
        joint, never = before[..., None] * h[..., 1:], survive[:, -1]
        drawn = joint.clone()                           # what a perfect critic learns from the weighted clips
        drawn[..., OUTCOMES.index("collision")] *= torch.tensor(weights, dtype=torch.float64)
        total = drawn.sum((1, 2)) + never
        drawn, never = drawn / total[:, None, None], never / total
        later = torch.cat((drawn.sum(-1), never[:, None]), 1).flip(1).cumsum(1).flip(1)
        learned = torch.cat((later[:, 1:, None], drawn), -1) / later[:, :-1, None]
        fixed = undo_collision_sampling(learned.log(), weights)
        want, got, biased = (hazard_readout(x, edges, contract) for x in (true, fixed, learned.log()))
        for key in want:
            self.assertTrue(torch.allclose(want[key], got[key], atol=1e-5), key)
        self.assertTrue((biased["value"] < want["value"]).all())          # the extra collisions made it pessimistic
        self.assertTrue(torch.allclose(undo_collision_sampling(true, (1.,) * len(edges)), true.log_softmax(-1), atol=1e-9))

    def test_checkpoint_choice_counts_every_ending_equally(self):
        metrics = dict(by_task={"goal_to_goal": dict(nll=9.)}, by_termination_reason=dict(success=dict(nll=1.), collision=dict(nll=3.)))
        self.assertEqual(selection_score(metrics, {"goal_to_goal": {}}, "outcome_time"), 9.)
        self.assertEqual(selection_score(metrics, {"goal_to_goal": {}}, "outcome_time", by_ending=True), 2.)

    def test_options(self):
        base = ["--output-dir", "o", "--gotogoal-dataset", "g"]
        a = parse_args(base + ["--experiment", "navigation_only", "--dataset-splits", "--robot-state", "color"])
        self.assertEqual((a.evaluation_tasks, a.num_agents), (["goal_to_goal"], [3, 4, 5, 6]))
        for bad in (["--experiment", "joint", "--formation-dataset", "f", "--robot-state", "color"], ["--experiment", "joint"]):
            with self.assertRaises(SystemExit):
                parse_args(base + bad)


if __name__ == "__main__":
    unittest.main()
