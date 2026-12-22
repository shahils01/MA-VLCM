#!/bin/bash
#SBATCH --job-name=vlcm_contract_videos
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Videos for the contract_outcome critic (W&B contract_outcome-42-22405585, trained on one A100).
# Rendering reads the run's saved test predictions, so no GPU is requested.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/home/anshuln/MA_VLCM/MA-VLCM}"
RUN_DIR="${RUN_DIR:-/scratch/anshuln/ma_vlcm/contract_h200_22405585/contract_outcome}"
cd "$PROJECT_ROOT"
module load anaconda3
set +u
source activate "${CONDA_ENV:-internvl}"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export VLCM_FFMPEG="${VLCM_FFMPEG:-$HOME/.conda/envs/ma-vlcm/bin/ffmpeg}"
exec python "$PROJECT_ROOT/utils/animate_contract_outcome.py" \
  --run-dir "$RUN_DIR" --output "$RUN_DIR/videos" --per-outcome 1 --fps 10
