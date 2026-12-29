#!/usr/bin/env bash
# Submit the image-grid critic experiment: collect crossing episodes (CPU), cache the
# SmolVLM features (four GPUs), train and test four critics (one A100 each), then the table.
# Only calls sbatch, so it can run on a login node.
#   bash submit_grid_critic.sh [output folder]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export RUN_ROOT="${1:-/scratch/$USER/ma_vlcm/grid_critic_$(date +%Y%m%d)}"
export MARL_ROOT="${MARL_ROOT:-$HOME/MARL_data_collection}"
mkdir -p "$MARL_ROOT/logs"
job=train_grid_critic_palmetto.sbatch
collect=$(cd "$MARL_ROOT" && sbatch --parsable collect_gotogoal_10ft_crossing_palmetto.sbatch)
cache=$(STAGE=cache sbatch --parsable --job-name=grid_cache --array=0-3 --time=08:00:00 \
  --dependency="afterok:$collect" --export=ALL "$job")
train=$(STAGE=train sbatch --parsable --array=0-3 --dependency="afterok:$cache" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=grid_summary --gpus-per-node=0 --cpus-per-task=1 --mem=8G \
  --time=00:20:00 --dependency="afterany:$train" --export=ALL "$job")
echo "collect $collect, cache $cache, training $train, summary $summary; output $RUN_ROOT"
