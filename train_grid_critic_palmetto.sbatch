#!/usr/bin/env bash
#SBATCH --job-name=grid_critic
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Does the critic see collisions coming once it reads SmolVLM's 8x8 image tokens
# and has seen crossing episodes? Four critics on the same data, three seeds each:
#   0 grid_state   8x8 image tokens + robot states
#   1 grid_only    8x8 image tokens
#   2 vlm_state    SmolVLM's last token + robot states (today's critic design)
#   3 state_only   robot states
# Settings are those of train_vlm_ablation_palmetto.sbatch; the data adds the crossing
# episodes. Original episodes keep their train/validation/test place. After training,
# every critic takes the collision test: 1 s before contact, the colliding run must be
# valued lower than the avoiding run in at least 90% of unseen layouts.
# Submit all stages with submit_grid_critic.sh. STAGE is cache, train or summary.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with submit_grid_critic.sh}"
: "${STAGE:?cache, train or summary}"
: "${RUN_ROOT:?output folder}"
cd "${SLURM_SUBMIT_DIR:?}"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_ENTITY="${WANDB_ENTITY:-i2rLAB}" WANDB_PROJECT="${WANDB_PROJECT:-ma-vlcm-grid-critic}"

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER/ma_vlcm}"
REFERENCE="${REFERENCE:-$SCRATCH_ROOT/contract_h200_22405585}"       # run whose split we extend
MARL_ROOT="${MARL_ROOT:-$HOME/MARL_data_collection}"                  # for the collision test
read -r -a seeds <<< "${SEEDS:-42 43 44}"
cases=(grid_state grid_only vlm_state state_only)
mkdir -p "$RUN_ROOT/logs"

common=(--experiment joint --num-agents 3 4 5 6
  --formation-dataset "${FORMATION_DATASET:-/home/anshuln/Dataset/polygon_formation_python_env}"
  --gotogoal-dataset "${GOTOGOAL_DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_with_crossing_5000}"
  --model-revision 753c1752602b5e739af7a7fa6947a635051897a3 --vl-batch-size 32
  --cache-dir "$SCRATCH_ROOT/cache" --split-seed 42
  --target contract --head-type outcome_time --progress-loss-weight .5
  --formation-context --balance-agent-counts --clip-len 8 --image-hz 10 --expected-capture-hz 10
  --gamma .99 --discount-reference-hz 20 --mixed-precision bf16
  --batch-size 1024 --grad-accum-steps 4 --lr .0001 --epochs "${EPOCHS:-60}" --patience "${PATIENCE:-10}" --checkpoint-every 100)

if [[ "$STAGE" == cache ]]; then
  # The array tasks share the episodes. Finished ones are skipped, so a requeued task
  # continues where it stopped. Task 0 fits the token projection; the others wait for it.
  shard="${SLURM_ARRAY_TASK_ID:?}" shards="${SLURM_ARRAY_TASK_COUNT:?}"
  if (( shard == 0 )); then git rev-parse HEAD > "$RUN_ROOT/git_commit.txt"; fi
  projection="$SCRATCH_ROOT/cache/grid_features/projection_256.pt"
  for (( waited = 0; shard > 0 && waited < 7200; waited += 20 )); do
    if [[ -f "$projection" ]]; then break; fi
    sleep 20
  done
  if (( shard > 0 )) && [[ ! -f "$projection" ]]; then echo "No token projection after 2 h" >&2; exit 1; fi
  for case_name in grid_state vlm_state; do
    python train_multitask.py "${common[@]}" --critic-inputs "$case_name" --cache-only --require-cuda \
      --cache-shard "$shard" "$shards" \
      --split-manifest "$REFERENCE/cache_build/split_manifest.json" --split-new-episodes \
      --num-workers 14 --output-dir "$RUN_ROOT/cache_build/${case_name}_$shard"
  done
  exit
fi
if [[ "$STAGE" == summary ]]; then
  python summarize_grid_critic.py "$RUN_ROOT" | tee "$RUN_ROOT/comparison.md"
  exit
fi

case_name="${cases[${SLURM_ARRAY_TASK_ID:?}]}"

train_and_test() {
  local seed="$1" output="$RUN_ROOT/$case_name/seed$1"
  if [[ ! -f "$output/after_test_metrics.json" ]]; then
    local resume=()                                      # continue after a Slurm requeue
    for checkpoint in best latest; do
      if [[ -f "$output/$checkpoint.pt" ]]; then resume=(--resume "$output/$checkpoint.pt"); fi
    done
    python train_multitask.py "${common[@]}" --critic-inputs "$case_name" --seed "$seed" \
      --split-manifest "$RUN_ROOT/cache_build/grid_state_0/split_manifest.json" \
      --require-cuda --expected-visible-gpus 1 --num-workers 4 --output-dir "$output" \
      --wandb --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY" \
      --wandb-group "$case_name" --wandb-run-name "$case_name-crossing-seed$seed" "${resume[@]}" || return 1
  fi
  if [[ ! -f "$output/collision_probe/summary.json" ]]; then
    VLCM_CODE_ROOT="$PWD" python "$MARL_ROOT/frozen_marl/collision_probe.py" --critic "$output/best.pt" \
      --output "$output/collision_probe" --videos 0 || return 1
  fi
}

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for seed in "${seeds[@]}"; do
  echo "$case_name seed $seed -> $RUN_ROOT/$case_name/seed$seed"
  train_and_test "$seed" > "$RUN_ROOT/logs/$case_name-seed$seed.out" 2> "$RUN_ROOT/logs/$case_name-seed$seed.err" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
exit "$status"
