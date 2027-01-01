#!/usr/bin/env bash
#SBATCH --job-name=ood_value
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --constraint=gpu_type_a100_40gb|gpu_type_a100_80gb|gpu_gen_hopper|gpu_type_l40s_45gb
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Change only the text or only the picture of the test episodes (ood_value_test.py); both seeds.
#   0 vlm_state and state_only   1 grid_state   2 lora_grid_state
#   RUN_ROOT=/scratch/$USER/ma_vlcm/RUN sbatch ood_value_palmetto.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${RUN_ROOT:?folder of submit_colored_critic.sh}"
cd "${SLURM_SUBMIT_DIR:?}"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
out="${OOD_ROOT:-$RUN_ROOT/ood_value}"
mkdir -p "$out"
git rev-parse HEAD > "$out/git_commit_$SLURM_ARRAY_TASK_ID.txt"

run() {   # name, folder of the critic
  python ood_value_test.py --dataset "${DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_colored_4800}" \
    --marl-root "${MARL_ROOT:-$HOME/MARL_data_collection}" --index "${CACHE_DIR:-/scratch/$USER/ma_vlcm/cache_colored}/index" \
    --critic "$RUN_ROOT/$2/seed42/best.pt" --critic "$RUN_ROOT/$2/seed43/best.pt" \
    --output-dir "$out/$1" --images 32 --num-workers 15
}
case "$SLURM_ARRAY_TASK_ID" in
  0) run state_only state_only; run vlm_state vlm_state ;;
  1) run grid_state grid_state ;;
  2) run lora_grid_state lora_critic/grid_state ;;
esac
