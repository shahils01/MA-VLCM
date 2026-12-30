#!/usr/bin/env bash
# LoRA for the coloured data: train the adapter (and its frozen control), encode the dataset with
# it (eight GPUs), train the critic on those features (three seeds on one GPU), then the table.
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
lora=$(sbatch --parsable --array=0-1 --export=ALL train_lora_grounding_palmetto.sbatch)
cache=$(STAGE=cache sbatch --parsable --job-name=lora_cache --array=0-7 --time=05:00:00 \
  --dependency="afterok:${lora}_0" --export=ALL "$job")
train=$(STAGE=train sbatch --parsable --job-name=lora_critic --array=0 --dependency="afterok:$cache" --export=ALL "$job")
summary=$(STAGE=summary sbatch --parsable --job-name=lora_summary --gpus-per-node=0 --cpus-per-task=1 --mem=8G \
  --time=00:20:00 --dependency="afterany:$train" --export=ALL "$job")
echo "adapter $lora, cache $cache, critic $train, summary $summary; output $LORA_ROOT and $RUN_ROOT"
