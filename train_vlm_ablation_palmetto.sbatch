#!/usr/bin/env bash
#SBATCH --job-name=vlm_ablation
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Does the VLM help the critic? Five critics that differ only in what they see:
#   0 state_only   robot states
#   1 cnn_state    small CNN on the images + robot states
#   2 vlm_state    SmolVLM-500M features + robot states (the critic used for MARL)
#   3 vlm_only     SmolVLM-500M features
#   4 cnn_only     small CNN on the images
# Same data split, labels, heads and training settings as contract_outcome. Each array
# task trains one critic with all SEEDS at the same time on one GPU.
# Submit all stages with submit_vlm_ablation.sh. STAGE is cache, train or summary.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with submit_vlm_ablation.sh}"
: "${STAGE:?cache, train or summary}"
: "${RUN_ROOT:?output folder}"
cd "${SLURM_SUBMIT_DIR:?}"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_ENTITY="${WANDB_ENTITY:-i2rLAB}" WANDB_PROJECT="${WANDB_PROJECT:-ma-vlcm-vlm-ablation}"

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER/ma_vlcm}"
REFERENCE="${REFERENCE:-$SCRATCH_ROOT/contract_h200_22405585}"       # run whose split we reuse
read -r -a seeds <<< "${SEEDS:-42 43 44}"
cases=(state_only cnn_state vlm_state vlm_only cnn_only)
mkdir -p "$RUN_ROOT/logs"
git rev-parse HEAD > "$RUN_ROOT/git_commit.txt"

# 4 x 1024 clips per update, like the 4096 of contract_outcome; the CNN needs the smaller batches.
common=(--experiment joint --num-agents 3 4 5 6
  --formation-dataset "${FORMATION_DATASET:-/home/anshuln/Dataset/polygon_formation_python_env}"
  --gotogoal-dataset "${GOTOGOAL_DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_vlcm_3000}"
  --model-revision 753c1752602b5e739af7a7fa6947a635051897a3
  --cache-dir "$SCRATCH_ROOT/cache" --split-manifest "$REFERENCE/cache_build/split_manifest.json" --split-seed 42
  --target contract --head-type outcome_time --progress-loss-weight .5
  --formation-context --balance-agent-counts --clip-len 8 --image-hz 10 --expected-capture-hz 10
  --gamma .99 --discount-reference-hz 20 --mixed-precision bf16
  --batch-size 1024 --grad-accum-steps 4 --lr .0001 --epochs "${EPOCHS:-60}" --patience "${PATIENCE:-10}" --checkpoint-every 100)

if [[ "$STAGE" == cache ]]; then
  # Small images for the CNN. The SmolVLM features are already in the cache.
  exec python train_multitask.py "${common[@]}" --critic-inputs cnn_only --cache-only \
    --num-workers 16 --output-dir "$RUN_ROOT/cache_build_$SLURM_JOB_ID"
fi
if [[ "$STAGE" == summary ]]; then
  python summarize_vlm_ablation.py "$RUN_ROOT" | tee "$RUN_ROOT/comparison.md"
  exit
fi

case_name="${cases[${SLURM_ARRAY_TASK_ID:?}]}"
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for seed in "${seeds[@]}"; do
  output="$RUN_ROOT/$case_name/seed$seed"
  if [[ -f "$output/after_test_metrics.json" ]]; then continue; fi
  resume=()                                              # continue after a Slurm requeue
  for checkpoint in best latest; do
    if [[ -f "$output/$checkpoint.pt" ]]; then resume=(--resume "$output/$checkpoint.pt"); fi
  done
  echo "$case_name seed $seed -> $output"
  python train_multitask.py "${common[@]}" --critic-inputs "$case_name" --seed "$seed" \
    --require-cuda --expected-visible-gpus 1 --num-workers 4 --output-dir "$output" \
    --wandb --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY" \
    --wandb-group "$case_name" --wandb-run-name "$case_name-seed$seed" "${resume[@]}" \
    > "$RUN_ROOT/logs/$case_name-seed$seed.out" 2> "$RUN_ROOT/logs/$case_name-seed$seed.err" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
exit "$status"
