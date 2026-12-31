#!/usr/bin/env bash
#SBATCH --job-name=lora_grounding
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# SmolVLM learns to find the goal the instruction gives to each robot (train_lora_grounding.py).
#   0 lora     LoRA on the text layers
#   1 frozen   control: SmolVLM unchanged, only the linear readout is trained
# Submit with submit_lora_critic.sh. A requeued task continues from its last checkpoint.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with submit_lora_critic.sh}"
: "${LORA_ROOT:?output folder}"
cd "${SLURM_SUBMIT_DIR:?}"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-900}"   # a slow W&B answer must not end the run (default 90 s)
names=(lora frozen)
name="${names[${SLURM_ARRAY_TASK_ID:?}]}"
options=(--steps "${STEPS:-20000}")
if [[ "$name" == frozen ]]; then options=(--steps "${FROZEN_STEPS:-6000}" --head-only); fi
mkdir -p "$LORA_ROOT/$name"
git rev-parse HEAD > "$LORA_ROOT/$name/git_commit.txt"
exec python train_lora_grounding.py --marl-root "${MARL_ROOT:-$HOME/MARL_data_collection}" \
  --dataset "${DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_colored_4800}" \
  --output-dir "$LORA_ROOT/$name" --images 24 --texts 4 --num-workers 15 "${options[@]}" \
  --wandb-project "${WANDB_PROJECT:-ma-vlcm-colored-critic}" --wandb-entity "${WANDB_ENTITY:-i2rLAB}" \
  --wandb-run-name "grounding-$name"
