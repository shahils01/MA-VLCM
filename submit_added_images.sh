#!/usr/bin/env bash
# SmolVLM + LoRA with the goal given, started from the trained state_goal critic of submit_collision_critic.sh
# instead of from nothing (one GPU per case, two seeds together).
#   bash submit_added_images.sh BASELINES STATES_ROOT [output folder]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export BASELINES="${1:?folder of submit_colored_critic.sh}" STATES_ROOT="${2:?folder of submit_collision_critic.sh}"
export RUN_ROOT="${3:-/scratch/$USER/ma_vlcm/added_images_$(date +%Y%m%d)}"
export ADAPTER="$BASELINES/lora_grounding/lora/adapter.pt" LORA_CACHE_DIR="$BASELINES/lora_grounding/cache"
export COLLISION_WEIGHT=5 COLLISION_WINDOW=2 CASES="lora_goal_fixed lora_goal_tuned" LABEL="added_"
ls "$ADAPTER" "$LORA_CACHE_DIR/grid_features/projection_256.pt" "$STATES_ROOT"/state_goal/seed4{2,3}/best.pt > /dev/null
mkdir -p "$RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/git_commit.txt"
job=train_colored_critic_palmetto.sbatch
gpu=(--gpus-per-node=1 --constraint="${GPU_TYPES:-gpu_type_a100_40gb|gpu_type_a100_80gb|gpu_gen_hopper|gpu_type_l40s_45gb}")
train=$(STAGE=train sbatch --parsable "${gpu[@]}" --job-name=added_images --array=0-1 --export=ALL "$job")
summary=$(STAGE=added_summary sbatch --parsable --job-name=added_summary --cpus-per-task=1 --mem=16G \
  --time=00:30:00 --dependency="afterany:$train" --export=ALL "$job")
echo "training $train, summary $summary; output $RUN_ROOT"
