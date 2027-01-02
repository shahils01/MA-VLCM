#!/usr/bin/env bash
#SBATCH --job-name=colored_critic
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Coloured navigation: which goal is a robot's own is only in the image and the instruction.
# Five critics, two seeds each; "goals hidden" also adds each robot's own colour:
#   0 state_only    robot states, goals hidden          (cannot know: 50% in the paired test)
#   1 state_goal    robot states with the goal numbers  (upper limit)
#   2 cnn_state     small CNN + states, goals hidden    (sees the image, cannot read)
#   3 vlm_state     frozen SmolVLM, last token + states, goals hidden
#   4 grid_state    frozen SmolVLM, 8x8 image tokens after the text + states, goals hidden
# With ADAPTER (and its CACHE_DIR), see submit_collision_critic.sh:
#     lora_state    grid_state with SmolVLM + LoRA, goals hidden
#     lora_goal     grid_state with SmolVLM + LoRA, states with the goal numbers
#     lora_goal_fixed, lora_goal_tuned   lora_goal that starts as the trained state_goal critic of STATES_ROOT (same
#                   seed), with the image branch added at zero; the copied part stays fixed or learns 10 times slower
# Submit all stages with submit_colored_critic.sh. STAGE is cache, train or summary.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with submit_colored_critic.sh}"
: "${STAGE:?cache, train or summary}"
: "${RUN_ROOT:?output folder}"
cd "${SLURM_SUBMIT_DIR:?}"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_ENTITY="${WANDB_ENTITY:-i2rLAB}" WANDB_PROJECT="${WANDB_PROJECT:-ma-vlcm-colored-critic}"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-900}"   # a slow W&B answer must not end the run (default 90 s)

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER/ma_vlcm}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH_ROOT/cache_colored}"     # its own token projection, fitted on coloured images
read -r -a seeds <<< "${SEEDS:-42 43}"
read -r -a cases <<< "${CASES:-state_only state_goal cnn_state vlm_state grid_state}"
mkdir -p "$RUN_ROOT/logs"

common=(--experiment navigation_only --num-agents 3 4 5 6
  --gotogoal-dataset "${DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_colored_4800}"
  --expected-gotogoal-episodes "${EPISODES:-4800}" --dataset-splits --parked-stride 10
  --model-revision 753c1752602b5e739af7a7fa6947a635051897a3 --vl-batch-size 32 --cache-dir "$CACHE_DIR"
  --target contract --head-type outcome_time --progress-loss-weight .5
  --balance-agent-counts --clip-len 8 --image-hz 10 --expected-capture-hz 10
  --gamma .99 --discount-reference-hz 20 --mixed-precision bf16
  --batch-size 1024 --grad-accum-steps 4 --lr .0001 --epochs "${EPOCHS:-60}" --patience "${PATIENCE:-10}" --checkpoint-every 100)

# A LoRA adapter from train_lora_grounding.py: only for CASES="grid_state", with its own CACHE_DIR.
if [[ -n "${ADAPTER:-}" && -z "${LORA_CACHE_DIR:-}" ]]; then common+=(--vlm-adapter "$ADAPTER"); fi

if [[ "$STAGE" == cache ]]; then
  # The array tasks share the episodes; finished ones are skipped after a requeue.
  shard="${SLURM_ARRAY_TASK_ID:?}" shards="${SLURM_ARRAY_TASK_COUNT:?}"
  if (( shard == 0 )); then
    git rev-parse HEAD > "$RUN_ROOT/git_commit.txt"
    # Task 0 fits the token projection; the others encode last-token features first.
    order=(grid_state vlm_state cnn_state)
  else
    order=(vlm_state grid_state)
  fi
  for case_name in "${order[@]}"; do
    [[ " ${cases[*]} " == *" $case_name "* ]] || continue
    if [[ "$case_name" == grid_state ]] && (( shard > 0 )); then
      projection="$CACHE_DIR/grid_features/projection_256.pt"
      for (( waited = 0; waited < 7200; waited += 20 )); do
        if [[ -f "$projection" ]]; then break; fi
        sleep 20
      done
      if [[ ! -f "$projection" ]]; then echo "No token projection after 2 h" >&2; exit 1; fi
    fi
    python train_multitask.py "${common[@]}" --critic-inputs "$case_name" --robot-state color --cache-only \
      --require-cuda --cache-shard "$shard" "$shards" --num-workers "$((SLURM_CPUS_PER_TASK - 1))" \
      --output-dir "$RUN_ROOT/cache_build/${case_name}_${shard}_$SLURM_JOB_ID"
  done
  exit
fi
if [[ "$STAGE" == added_summary ]]; then                 # submit_added_images.sh
  for split in best_validation after_test; do
    python summarize_added_images.py "${STATES_ROOT:?}" "$RUN_ROOT" "$split" | tee "$RUN_ROOT/$split.md"
  done
  exit
fi
if [[ "$STAGE" == summary ]]; then
  python summarize_colored_critic.py "$RUN_ROOT" | tee "$RUN_ROOT/comparison.md"
  if [[ -n "${COLLISION_WEIGHT:-}" ]]; then
    python summarize_collision_critic.py "${BASELINES:?}" "$RUN_ROOT" | tee "$RUN_ROOT/collisions.md"
  fi
  exit
fi

case_name="${cases[${SLURM_ARRAY_TASK_ID:?}]}"
inputs="$case_name" state=color label="${LABEL:-}$case_name"
if [[ "$case_name" == state_goal ]]; then inputs=state_only state=color_and_goal; fi
if [[ "$case_name" == lora_* ]]; then                     # the last --cache-dir counts
  common+=(--vlm-adapter "${ADAPTER:?}" --cache-dir "${LORA_CACHE_DIR:?}")
  inputs=grid_state
  if [[ "$case_name" == lora_goal* ]]; then state=color_and_goal; fi
fi
if [[ -n "${COLLISION_WEIGHT:-}" ]]; then
  common+=(--collision-weight "$COLLISION_WEIGHT" --collision-window "${COLLISION_WINDOW:-2}" --select-by-ending)
fi
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for seed in "${seeds[@]}"; do
  output="$RUN_ROOT/$case_name/seed$seed"
  if [[ -f "$output/after_test_unseen_metrics.json" ]]; then continue; fi
  resume=()                                              # continue after a Slurm requeue
  for checkpoint in best latest; do
    if [[ -f "$output/$checkpoint.pt" ]]; then resume=(--resume "$output/$checkpoint.pt"); fi
  done
  init=()
  case "$case_name" in
    lora_goal_fixed) init=(--init-states "${STATES_ROOT:?}/state_goal/seed$seed/best.pt" --state-lr-scale 0) ;;
    lora_goal_tuned) init=(--init-states "${STATES_ROOT:?}/state_goal/seed$seed/best.pt" --state-lr-scale .1) ;;
  esac
  # A run that stopped before its first checkpoint cannot be resumed: set it aside, start again.
  if [[ ${#resume[@]} == 0 && -f "$output/run.json" ]]; then mv "$output" "$output.stopped_$(date +%s)"; fi
  echo "$case_name seed $seed -> $output"
  python train_multitask.py "${common[@]}" --critic-inputs "$inputs" --robot-state "$state" --seed "$seed" \
    --require-cuda --expected-visible-gpus 1 --num-workers 3 --output-dir "$output" \
    --wandb --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY" \
    --wandb-group "$label" --wandb-run-name "$label-seed$seed" "${init[@]}" "${resume[@]}" \
    > "$RUN_ROOT/logs/$case_name-seed$seed.out" 2> "$RUN_ROOT/logs/$case_name-seed$seed.err" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
exit "$status"
