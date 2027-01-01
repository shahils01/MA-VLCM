"""Take the extra collision clips of --collision-weight out of trained critics, without training.

    python correct_collision_sampling.py --run-root RUNS --output-dir CORRECTED --dataset DATA

Writes RUNS' <case>/seed*/best.pt again with the correction switched on, and its predictions on the
validation and test episodes under the names of the training runs. The saved predictions of the uncorrected
critics are first reproduced from the same features, so that any difference comes from the correction.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from contract import RewardContract, collision_bin_weights
from contract_eval import evaluate_outcome
from data_utils import FormationClipDataset, prepare_episode, read_episode
from model import ModelConfig, MultimodalValueModel
from train_multitask import save_tensor_file

SPLITS = {"validation": "best_validation", "test": "after_test", "test_unseen": "after_test_unseen"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--num-workers", type=int, default=7)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = json.loads((a.dataset / "splits.json").read_text())
    for case in sorted(path for path in a.run_root.glob("*") if list(path.glob("seed*/best.pt"))):
        data = {}
        for folder in sorted(case.glob("seed*")):
            saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            args, cfg = saved["run"]["args"], ModelConfig(**saved["model_config"])
            weights = collision_bin_weights(cfg.time_bin_edges, args["collision_weight"], args["collision_window"])
            fixed = replace(cfg, collision_bin_weights=weights)
            out = a.output_dir / case.name / folder.name
            out.mkdir(parents=True, exist_ok=True)
            save_tensor_file(dict(saved, model_config=vars(fixed)), out / "best.pt")
            for split in a.splits:
                if split not in data:                    # both seeds use the same episodes and features
                    cache = Path(args["cache_dir"])
                    episodes = []
                    for name in names[split]:
                        path = a.dataset / name
                        episode = read_episode(path.resolve(), path.with_suffix(".summary.json").resolve(), cache / "index")
                        episodes.append(prepare_episode(episode, args["gamma"], "control", args["image_hz"], args["discount_reference_hz"],
                                                        contract=RewardContract(**cfg.reward_contract), target="contract", state=cfg.robot_state))
                    grid = "grid" in cfg.parts
                    projection = torch.load(cache / "grid_features/projection_256.pt", map_location="cpu", weights_only=True) if grid else None
                    data[split] = FormationClipDataset(episodes, cfg.clip_len, args["clip_stride"], cache / ("grid_features" if grid else "features"),
                                                       cfg, include_terminal=False, projection=projection, parked_stride=args["parked_stride"])
                tables = {}
                for label, config in (("as trained", cfg), ("corrected", fixed)):
                    critic = MultimodalValueModel(config, device, load_backbone=False).to(device)
                    critic.load_state_dict(saved["model_state"], strict=True)
                    target = out if label == "corrected" else out / "as_trained"
                    target.mkdir(exist_ok=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        metrics = evaluate_outcome(critic, data[split], args["batch_size"], device, target, SPLITS[split], num_workers=a.num_workers)
                    tables[label] = pd.read_csv(target / f"{SPLITS[split]}_predictions.csv")
                    if label == "corrected":
                        (target / f"{SPLITS[split]}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
                    print(f"{case.name} {folder.name} {split}, {label}: NLL {metrics['nll']:.3f}, value MAE {metrics['value']['mae']:.3f}", flush=True)
                before = pd.read_csv(folder / f"{SPLITS[split]}_predictions.csv").sort_values(["episode", "anchor"])
                again = tables["as trained"].sort_values(["episode", "anchor"])
                if list(before.anchor) != list(again.anchor):
                    raise ValueError(f"Different clips from the training run in {folder}, {split}")
                worst = np.abs(before.predicted_value.to_numpy() - again.predicted_value.to_numpy())
                print(f"    saved values reproduced: mean difference {worst.mean():.4f}, largest {worst.max():.3f}", flush=True)
                if worst.mean() > .01:
                    raise ValueError("The training run's predictions were not reproduced")


if __name__ == "__main__":
    main()
