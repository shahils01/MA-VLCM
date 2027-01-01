#!/usr/bin/env bash
# Coloured-navigation critics that see the last seconds before a collision more often, with and
# without SmolVLM + LoRA, and with the goal numbers hidden or given (one GPU each, two seeds together):
#   state_only, lora_state   goal numbers hidden
#   state_goal, lora_goal    goal numbers given
# Reuses the episodes, LoRA adapter and image features of submit_colored_critic.sh / submit_lora_critic.sh.
#   bash submit_collision_critic.sh BASELINES [output folder]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export BASELINES="${1:?folder of submit_colored_critic.sh}"
export RUN_ROOT="${2:-/scratch/$USER/ma_vlcm/collision_critic_$(date +%Y%m%d)}"
export ADAPTER="$BASELINES/lora_grounding/lora/adapter.pt" LORA_CACHE_DIR="$BASELINES/lora_grounding/cache"
export COLLISION_WEIGHT="${COLLISION_WEIGHT:-5}" COLLISION_WINDOW="${COLLISION_WINDOW:-2}"
export CASES="${CASES:-state_only state_goal lora_state lora_goal}" LABEL="collision_"
ls "$ADAPTER" "$LORA_CACHE_DIR/grid_features/projection_256.pt" > /dev/null
mkdir -p "$RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/git_commit.txt"
job=train_colored_critic_palmetto.sbatch
gpu=(--gpus-per-node=1 --constraint="${GPU_TYPES:-gpu_type_a100_40gb|gpu_type_a100_80gb|gpu_gen_hopper|gpu_type_l40s_45gb}")
train=$(STAGE=train sbatch --parsable "${gpu[@]}" --job-name=collision_critic --array="0-$(($(wc -w <<< "$CASES") - 1))" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=collision_summary --cpus-per-task=1 --mem=16G \
  --time=00:30:00 --dependency="afterany:$train" --export=ALL "$job")
echo "training $train, summary $summary; output $RUN_ROOT"
