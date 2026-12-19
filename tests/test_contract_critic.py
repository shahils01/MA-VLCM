"""Common reward contract, censored outcome-time heads and the four-case launcher flow."""
from functools import partial
from io import BytesIO
import os
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import torch

from contract import (DEFAULT_BIN_EDGES, OUTCOMES, RewardContract, hazard_nll, hazard_readout,
                      outcome_index)
from data_utils import cache_features, feature_cache_path, prepare_episode, read_episode
from model import ModelConfig, MultimodalValueModel
from test_multitask_value import fixture_episode

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
TASKS = ("formation_control", "goal_to_goal")


def _pixel_inputs(scale, images, prompts):
    """Stands in for smolvlm_inputs; records which process did the preprocessing."""
    pixels = torch.tensor([image.getpixel((0, 0))[0] for image in images]).float()
    return dict(pixels=pixels * scale, pid=torch.full((len(images),), os.getpid()))


class SplitEncoder(torch.nn.Module):
    """Same interface as SmolVLMBackbone: cpu_preprocessor + encode_inputs."""
    def __init__(self):
        super().__init__()
        self.pids = set()

    @property
    def cpu_preprocessor(self):
        return partial(_pixel_inputs, 1.)

    def encode_inputs(self, inputs):
        self.pids.update(inputs["pid"].tolist())
        return inputs["pixels"][:, None].repeat(1, 8)


def add_progress(path):
    """Give fixture states recorded team progress, as both real collectors do."""
    members = []
    with tarfile.open(path) as archive:
        for member in archive:
            data = archive.extractfile(member).read()
            if member.name.endswith("state.json"):
                state = json.loads(data)
                step = int(member.name.split("_step")[1].split(".")[0])
                state["progress"] = dict(target=step / 4)
                data = json.dumps(state).encode()
            members.append((member.name, data))
    with tarfile.open(path, "w") as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))


class ContractTests(unittest.TestCase):
    def test_reason_mapping_and_failure_must_beat_shaping(self):
        self.assertEqual(outcome_index("timeout"), -1)
        self.assertEqual(outcome_index("max_steps"), -1)
        self.assertEqual(OUTCOMES[outcome_index("out_of_bounds")], "out_of_bounds")
        self.assertEqual(OUTCOMES[outcome_index("weird")], "other_failure")
        with self.assertRaisesRegex(ValueError, "failure"):
            RewardContract(failure_reward=-.5, shaping_scale=1.)

    def test_censoring_only_uses_bins_before_the_cut(self):
        edges = (0., 1., 2., 3.)
        logits = torch.randn(1, 4, 5, requires_grad=True)
        nll = hazard_nll(logits, torch.tensor([1.5]), torch.tensor([-1]), edges)
        nll.backward()
        self.assertTrue(logits.grad[0, 0].abs().sum() > 0)
        self.assertEqual(logits.grad[0, 1:].abs().sum().item(), 0.)

    def test_fitted_hazard_value_matches_monte_carlo_contract_return(self):
        torch.manual_seed(0)
        contract = RewardContract()
        tau = torch.rand(3000) * 20
        event = torch.randint(0, 3, (3000,))
        event[:400] = -1                      # independent censoring keeps the estimate unbiased
        logits = torch.zeros(1, len(DEFAULT_BIN_EDGES), len(OUTCOMES) + 1, requires_grad=True)
        optimizer = torch.optim.Adam([logits], lr=.05)
        for _ in range(600):
            loss = hazard_nll(logits.expand(len(tau), -1, -1), tau, event, DEFAULT_BIN_EDGES).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        readout = hazard_readout(logits.detach(), DEFAULT_BIN_EDGES, contract)
        seen = event >= 0
        mc = contract.outcome_return(tau[seen], contract.terminal_rewards()[event[seen]]).mean()
        self.assertAlmostEqual(readout["value"].item(), mc.item(), delta=.01)
        self.assertAlmostEqual(readout["outcome_prob"][0, 0].item(), 1 / 3, delta=.03)

    def test_labels_include_timeouts_as_censored(self):
        contract = RewardContract()
        with tempfile.TemporaryDirectory() as temp:
            path, summary = fixture_episode(temp, 1, "goal_to_goal", reason="timeout")
            add_progress(path)
            ep = prepare_episode(read_episode(path, summary), .99, "control", 10., 20., contract=contract, target="contract")
            self.assertTrue((ep["event"] == -1).all())
            self.assertTrue(torch.isnan(ep["returns"]).all())
            path, summary = fixture_episode(temp, 3, "goal_to_goal", reason="success")
            add_progress(path)
            ep = prepare_episode(read_episode(path, summary), .99, "control", 10., 20., contract=contract, target="contract")
            torch.testing.assert_close(ep["tau"], torch.tensor([.3, .2, .1, 0.]))
            expected = math.exp(-contract.rho * .3) - .1 * (1 - math.exp(-contract.rho * .3)) / contract.rho
            self.assertAlmostEqual(ep["returns"][0].item(), expected, places=5)
            torch.testing.assert_close(ep["potential"], -(1 - torch.tensor([0., .25, .5, .75])))

    def test_outcome_model_save_reload(self):
        cfg = ModelConfig(vl_hidden_dim=8, d_model=16, dropout=0, formation_context=True, head_type="outcome_time",
                          time_bin_edges=DEFAULT_BIN_EDGES, num_outcomes=len(OUTCOMES), progress_head=True,
                          reward_contract=RewardContract().to_dict())
        batch = dict(vl_features=torch.randn(2, 6, 8), robot_obs=torch.randn(2, 6, 3, 10),
                     adj=torch.ones(2, 6, 3, 3), robot_mask=torch.ones(2, 6, 3, dtype=torch.bool),
                     frame_mask=torch.ones(2, 6, dtype=torch.bool), times=torch.zeros(2, 6),
                     formation_context=torch.zeros(2, 6, 2))
        model = MultimodalValueModel(cfg, load_backbone=False).eval()
        clone = MultimodalValueModel(cfg, load_backbone=False).eval()
        clone.load_state_dict(model.checkpoint_state(), strict=True)
        torch.testing.assert_close(clone(batch), model(batch))
        self.assertEqual(model(batch, return_outputs=True)["logits"].shape, (2, len(DEFAULT_BIN_EDGES), 5))

    def test_cache_manifest_then_native_contract_scalar_and_outcome_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            backbone = root / "backbone"
            backbone.mkdir()
            (backbone / "config.json").write_text(json.dumps(dict(model_type="idefics3", text_config=dict(
                model_type="llama", hidden_size=8, num_attention_heads=2, num_key_value_heads=2,
                num_hidden_layers=1, intermediate_size=16, vocab_size=16))))
            cfg = ModelConfig(model_id=str(backbone), vl_hidden_dim=8, d_model=16, image_size=32,
                              dropout=0, vl_dtype="float32")
            features = root / "cache/features"
            features.mkdir(parents=True)
            reasons = ("success", "collision", "timeout", "out_of_bounds")
            for task in TASKS:
                for n in (3, 4):
                    for i in range(12):
                        ref = fixture_episode(root / "data", i, task, reason=reasons[i % 4], num_agents=n)
                        add_progress(ref[0])
                        ep = prepare_episode(read_episode(*ref), .99, "control", 10., 20.)
                        torch.save(torch.randn(4, 8), feature_cache_path(ep, cfg, features))
            base = [str(ROOT / "train_multitask.py"), "--experiment", "joint", "--num-agents", "3", "4",
                    "--formation-dataset", str(root / "data/formation_control"),
                    "--gotogoal-dataset", str(root / "data/goal_to_goal"), "--model-id", str(backbone),
                    "--cache-dir", str(root / "cache"), "--epochs", "1", "--batch-size", "16",
                    "--mixed-precision", "no", "--image-size", "32", "--d-model", "16", "--dropout", "0",
                    "--clip-len", "8", "--formation-context", "--balance-agent-counts",
                    "--discount-reference-hz", "20", "--expected-capture-hz", "10"]
            outcome = ["--target", "contract", "--head-type", "outcome_time"]

            def run(*args):
                result = subprocess.run([sys.executable, *base, *args], text=True, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout)

            run(*outcome, "--cache-only", "--output-dir", str(root / "cache_build"))
            manifest = json.loads((root / "cache_build/split_manifest.json").read_text())
            self.assertEqual(sum(len(v) for v in manifest["splits"].values()), 48)   # timeouts included
            split = ["--split-manifest", str(root / "cache_build/split_manifest.json")]
            run(*split, "--task-normalization", "--value-head-mode", "task", "--output-dir", str(root / "native_task"))
            run(*split, "--target", "contract", "--output-dir", str(root / "contract_scalar"))
            run(*split, *outcome, "--output-dir", str(root / "contract_outcome"))
            native = json.loads((root / "native_task/run.json").read_text())
            scalar = json.loads((root / "contract_scalar/run.json").read_text())
            hazard = json.loads((root / "contract_outcome/run.json").read_text())
            for name in ("train", "validation", "test"):
                self.assertEqual(native["splits"][name], scalar["splits"][name])
                self.assertTrue(set(native["splits"][name]) <= set(hazard["splits"][name]))
            self.assertTrue(any("episode_000002" in p for p in hazard["splits"]["train"]))   # a timeout
            self.assertFalse(any("episode_000002" in p for p in native["splits"]["train"]))
            stats = scalar["task_statistics"]
            self.assertEqual(stats["formation_control"], stats["goal_to_goal"])
            metrics = json.loads((root / "contract_outcome/after_test_metrics.json").read_text())
            for task in TASKS:
                self.assertIn("nll", metrics["by_task"][task])
                self.assertIn("success_brier", metrics["by_task"][task])
            baseline = json.loads((root / "native_task/after_test_metrics.json").read_text())
            self.assertIn("success_auroc", baseline["by_task"]["goal_to_goal"])
            saved = torch.load(root / "contract_outcome/best.pt", weights_only=True)
            self.assertEqual(saved["model_config"]["head_type"], "outcome_time")


    def test_feature_cache_preprocesses_in_workers_with_identical_features(self):
        with tempfile.TemporaryDirectory() as temp:
            episodes = [prepare_episode(read_episode(*fixture_episode(temp, 1, task)), .99, "control", 10., 20.)
                        for task in TASKS]
            cfg = ModelConfig(vl_hidden_dim=8, vl_batch_size=3)
            for workers in (0, 2):
                directory = Path(temp) / f"cache_{workers}"
                encoder = SplitEncoder()
                cache_features(episodes, encoder, cfg, directory, num_workers=workers)
                self.assertEqual(encoder.pids == {os.getpid()}, workers == 0)
                for ep in episodes:
                    features = torch.load(feature_cache_path(ep, cfg, directory), weights_only=True)
                    torch.testing.assert_close(features[:, 0].float(), torch.tensor([0., 40., 80., 120.]))

if __name__ == "__main__":
    unittest.main()
