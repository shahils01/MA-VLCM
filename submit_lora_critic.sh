#!/usr/bin/env bash
# LoRA for the coloured data: train the adapter (and its frozen control), encode the dataset with
# it (four GPUs), train the critic on those features (two seeds on one GPU), then the table.
# Everything goes into the baseline folder. Only calls sbatch.
#   bash submit_lora_critic.sh BASELINE_FOLDER
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
baselines="${1:?folder of submit_colored_critic.sh}"
export LORA_ROOT="${LORA_ROOT:-$baselines/lora_grounding}"
export RUN_ROOT="$baselines/lora_critic" ADAPTER="$LORA_ROOT/lora/adapter.pt" CASES=grid_state LABEL=lora_
export CACHE_DIR="${CACHE_DIR:-$LORA_ROOT/cache}"
job=train_colored_critic_palmetto.sbatch
# Any GPU with bfloat16 and at least 40 GB, so the jobs do not wait for an A100 only.
gpu=(--gpus-per-node=1 --constraint="${GPU_TYPES:-gpu_type_a100_40gb|gpu_type_a100_80gb|gpu_gen_hopper|gpu_type_l40s_45gb}")
lora=$(sbatch --parsable "${gpu[@]}" --array=0-1 --export=ALL train_lora_grounding_palmetto.sbatch)
cache=$(STAGE=cache sbatch --parsable "${gpu[@]}" --job-name=lora_cache --array=0-3 --time=03:00:00 \
  --dependency="afterok:${lora}_0" --export=ALL "$job")
train=$(STAGE=train sbatch --parsable "${gpu[@]}" --job-name=lora_critic --array=0 --dependency="afterok:$cache" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=lora_summary --cpus-per-task=1 --mem=8G \
  --time=00:20:00 --dependency="afterany:$train" --export=ALL "$job")
echo "adapter $lora, cache $cache, critic $train, summary $summary; output $LORA_ROOT and $RUN_ROOT"
