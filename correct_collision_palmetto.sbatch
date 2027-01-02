#!/usr/bin/env bash
#SBATCH --job-name=correct_collision
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus-per-node=1
#SBATCH --constraint=gpu_type_a100_40gb|gpu_type_a100_80gb|gpu_gen_hopper|gpu_type_l40s_45gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Take the extra collision clips out of the critics of submit_collision_critic.sh; compare with them (RUN_ROOT)
# and with the earlier training (BASELINES). Validation decides whether to keep the correction.
set -euo pipefail
: "${RUN_ROOT:?}" "${BASELINES:?}"
cd "${SLURM_SUBMIT_DIR:?}"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
out="${RUN_ROOT}_corrected"
python correct_collision_sampling.py --run-root "$RUN_ROOT" --output-dir "$out" \
  --dataset "${DATASET:-/scratch/anshuln/manyagent_gotogoal_10ft_colored_4800}"
for split in best_validation after_test; do     # unseen pairs: see the metrics files, they have no swapped layouts
  python summarize_collision_critic.py "$RUN_ROOT" "$out" "$split" > "$out/${split}_against_uncorrected.md" &
  python summarize_collision_critic.py "$BASELINES" "$out" "$split" > "$out/${split}_against_old_training.md" &
done
wait
