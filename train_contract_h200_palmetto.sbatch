#!/usr/bin/env bash
#SBATCH --job-name=vlcm_contract
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=h200:1
#SBATCH --mem=160gb
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# One H200: cache SmolVLM features once, then train four critics concurrently on the
# same GPU with identical splits (the critic is small; the GPU has room for all four).
#
#   native_shared     native rewards, per-task normalization, one scalar head   (baseline)
#   native_task       native rewards, per-task normalization, one head per task (baseline)
#   contract_scalar   common reward contract, one shared scalar head; timeouts excluded
#   contract_outcome  common contract, shared outcome-time (hazard) heads + progress head;
#                     timeouts kept as censored observations. Value = V_c, shaped V_c - Phi.
#
# Submit from the MA-VLCM checkout:
#   mkdir -p logs && CONDA_ENV=internvl sbatch train_contract_h200_palmetto.sbatch
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'Submit with sbatch.' >&2; exit 2
fi
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load anaconda3
  set +u
  source activate "${CONDA_ENV:-internvl}"
  set -u
  PYTHON_BIN="$(command -v python)"
fi
if [[ -d "$PROJECT_ROOT/outputs/training_dependencies" ]]; then
  export PYTHONPATH="$PROJECT_ROOT/outputs/training_dependencies${PYTHONPATH:+:$PYTHONPATH}"
fi

FORMATION_DATASET="${FORMATION_DATASET:-/home/anshuln/Dataset/polygon_formation_python_env}"
GOTOGOAL_DATASET="${GOTOGOAL_DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_vlcm_3000}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER/ma_vlcm}"
RUN_ROOT="${RUN_ROOT:-$SCRATCH_ROOT/contract_h200_$SLURM_JOB_ID}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH_ROOT/cache}"
export WANDB_ENTITY="${WANDB_ENTITY:-i2rLAB}" WANDB_PROJECT="${WANDB_PROJECT:-ma-vlcm-contract}"

# EDIT TRAINING SETTINGS HERE. Environment variables override these defaults.
CLIP_LEN="${CLIP_LEN:-8}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
VL_BATCH_SIZE="${VL_BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-2}"          # per case; 4 x (2 + 1) = 12 of 16 CPUs
CACHE_WORKERS="${CACHE_WORKERS:-12}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-.0001}"
SEED="${SEED:-42}"
NUM_AGENTS="${NUM_AGENTS:-3 4 5 6}"
read -r -a AGENTS <<< "$NUM_AGENTS"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE="${WANDB_MODE:-online}"
mkdir -p "$RUN_ROOT/logs" "$CACHE_DIR"
printf 'Run root: %s\nCache: %s\nFormation: %s\nGo-to-goal: %s\n' "$RUN_ROOT" "$CACHE_DIR" "$FORMATION_DATASET" "$GOTOGOAL_DATASET"
git -C "$PROJECT_ROOT" rev-parse HEAD > "$RUN_ROOT/git_commit.txt" 2>/dev/null || true

COMMON=(--experiment joint --num-agents "${AGENTS[@]}"
  --formation-dataset "$FORMATION_DATASET" --gotogoal-dataset "$GOTOGOAL_DATASET"
  --model-id "${MODEL_ID:-HuggingFaceTB/SmolVLM-500M-Instruct}"
  --cache-dir "$CACHE_DIR" --formation-context --balance-agent-counts
  --epochs "$EPOCHS" --lr "$LR" --batch-size "$BATCH_SIZE" --mixed-precision bf16
  --image-hz 10 --expected-capture-hz 10 --gamma "${GAMMA:-.99}" --discount-reference-hz 20
  --image-size "${IMAGE_SIZE:-512}" --clip-len "$CLIP_LEN" --vl-batch-size "$VL_BATCH_SIZE"
  --seed "$SEED" --require-cuda --expected-visible-gpus 1)
CONTRACT=(--success-reward "${SUCCESS_REWARD:-1}" --failure-reward "${FAILURE_REWARD:--2}"
  --time-cost-per-s "${TIME_COST_PER_S:-.1}" --shaping-scale "${SHAPING_SCALE:-1}")
OUTCOME=(--target contract --head-type outcome_time --progress-loss-weight "${PROGRESS_LOSS_WEIGHT:-.5}" "${CONTRACT[@]}")

pids=()
MONITOR_PID=''
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  if [[ -n "$MONITOR_PID" ]]; then kill "$MONITOR_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total \
    --format=csv --loop=60 > "$RUN_ROOT/logs/gpu.csv" &
  MONITOR_PID=$!
fi

# Stage 1: index every archive (timeouts included), cache frozen SmolVLM features and
# write one split manifest, so all four cases evaluate on the same held-out scenarios.
echo "Stage 1: feature cache. Log: $RUN_ROOT/logs/cache.out"
"$PYTHON_BIN" train_multitask.py "${COMMON[@]}" "${OUTCOME[@]}" --cache-only \
  --num-workers "$CACHE_WORKERS" --output-dir "$RUN_ROOT/cache_build" \
  > "$RUN_ROOT/logs/cache.out" 2> "$RUN_ROOT/logs/cache.err"
MANIFEST="$RUN_ROOT/cache_build/split_manifest.json"
REVISION="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_config"]["model_revision"])' "$RUN_ROOT/cache_build/cache_report.json")"

CASES=(native_shared native_task contract_scalar contract_outcome)
declare -A FLAGS=(
  [native_shared]="--task-normalization --value-head-mode shared"
  [native_task]="--task-normalization --value-head-mode task"
  [contract_scalar]="--target contract ${CONTRACT[*]}"
  [contract_outcome]="${OUTCOME[*]}"
)
# Stage 2: four concurrent critics on the one GPU.
for case_name in "${CASES[@]}"; do
  read -r -a extra <<< "${FLAGS[$case_name]}"
  tracking=()
  if [[ "${WANDB_ENABLED:-1}" == 1 ]]; then
    tracking=(--wandb --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY"
              --wandb-run-name "$case_name-$SEED-$SLURM_JOB_ID")
  fi
  echo "Stage 2: $case_name. Log: $RUN_ROOT/logs/$case_name.out"
  "$PYTHON_BIN" train_multitask.py "${COMMON[@]}" "${extra[@]}" "${tracking[@]}" \
    --model-revision "$REVISION" --split-manifest "$MANIFEST" --num-workers "$NUM_WORKERS" \
    --output-dir "$RUN_ROOT/$case_name" \
    > "$RUN_ROOT/logs/$case_name.out" 2> "$RUN_ROOT/logs/$case_name.err" &
  pids+=("$!")
done
status=0
for i in "${!CASES[@]}"; do
  if wait "${pids[i]}"; then code=0; else code=$?; status=1; fi
  echo "$code" > "$RUN_ROOT/${CASES[i]}.exitcode"
  echo "${CASES[i]} finished with exit code $code"
done
pids=()
"$PYTHON_BIN" summarize_contract_runs.py "$RUN_ROOT" > "$RUN_ROOT/comparison.md" 2> "$RUN_ROOT/logs/summary.err" || true
echo "Comparison: $RUN_ROOT/comparison.md"
exit "$status"
