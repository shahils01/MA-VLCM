#!/usr/bin/env bash
# Submit the coloured-navigation critics: SmolVLM features (eight GPUs), then the critics
# (one A100 each), then the table. Only calls sbatch, so it can run on a login node.
#   bash submit_colored_critic.sh [output folder]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export RUN_ROOT="${1:-/scratch/$USER/ma_vlcm/colored_critic_$(date +%Y%m%d)}"
export CASES="${CASES:-state_only state_goal cnn_state vlm_state grid_state}"
job=train_colored_critic_palmetto.sbatch
count=$(wc -w <<< "$CASES")
cache=$(STAGE=cache sbatch --parsable --job-name=colored_cache --array=0-7 --time=05:00:00 --export=ALL "$job")
train=$(STAGE=train sbatch --parsable --array="0-$((count - 1))" --dependency="afterok:$cache" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=colored_summary --gpus-per-node=0 --cpus-per-task=1 --mem=8G \
  --time=00:20:00 --dependency="afterany:$train" --export=ALL "$job")
echo "cache $cache, training $train, summary $summary; output $RUN_ROOT"
