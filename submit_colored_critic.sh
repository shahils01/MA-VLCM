#!/usr/bin/env bash
# Submit the coloured-navigation critics: SmolVLM features (four GPUs), then the critics
# (one GPU each, two seeds together), then the table. Only calls sbatch, so it can run on a login node.
#   bash submit_colored_critic.sh [output folder]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export RUN_ROOT="${1:-/scratch/$USER/ma_vlcm/colored_critic_$(date +%Y%m%d)}"
export CASES="${CASES:-state_only state_goal cnn_state vlm_state grid_state}"
job=train_colored_critic_palmetto.sbatch
# Any GPU with bfloat16 and at least 40 GB, so the jobs do not wait for an A100 only.
gpu=(--gpus-per-node=1 --constraint="${GPU_TYPES:-gpu_type_a100_40gb|gpu_type_a100_80gb|gpu_gen_hopper|gpu_type_l40s_45gb}")
count=$(wc -w <<< "$CASES")
cache=$(STAGE=cache sbatch --parsable "${gpu[@]}" --job-name=colored_cache --array=0-3 --time=03:00:00 --export=ALL "$job")
train=$(STAGE=train sbatch --parsable "${gpu[@]}" --array="0-$((count - 1))" --dependency="afterok:$cache" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=colored_summary --cpus-per-task=1 --mem=8G \
  --time=00:20:00 --dependency="afterany:$train" --export=ALL "$job")
echo "cache $cache, training $train, summary $summary; output $RUN_ROOT"
