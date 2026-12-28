#!/usr/bin/env bash
# Submit the VLM ablation: image cache (CPU), then the five critics (one A100 each),
# then the comparison table. Only calls sbatch, so it can run on a login node.
#   bash submit_vlm_ablation.sh [output folder]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export RUN_ROOT="${1:-/scratch/$USER/ma_vlcm/vlm_ablation_$(date +%Y%m%d)}"
job=train_vlm_ablation_palmetto.sbatch
cache=$(STAGE=cache sbatch --parsable --job-name=vlm_abl_cache --time=03:00:00 --export=ALL "$job")
train=$(STAGE=train sbatch --parsable --job-name=vlm_ablation --gpus-per-node=a100:1 --array=0-4 \
  --dependency="afterok:$cache" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=vlm_abl_summary --cpus-per-task=1 --mem=8G --time=00:20:00 \
  --dependency="afterany:$train" --export=ALL "$job")
echo "cache $cache, training $train, summary $summary; output $RUN_ROOT"
