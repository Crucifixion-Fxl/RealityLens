#!/bin/bash
# Real-look quality, step 0: clean the DrivingForward chase render, then re-run the 1 Dec VACE (aligned, 3k) on it.
# Submit from ~/mini-reality-view (code copies in scripts_realook/ so the older runs stay reproducible):
#   f=$(sbatch --parsable --gres=gpu:nvidia_geforce_rtx_2080_ti:1 slurm/realook_step0.sh ffgs)
#   sbatch --dependency=afterok:$f --gres=gpu:nvidia_rtx_a6000:1 slurm/realook_step0.sh vace keep10 0.10 0
#   sbatch --dependency=afterok:$f --gres=gpu:nvidia_rtx_a6000:1 slurm/realook_step0.sh vace strict65 0.65 4
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-s0
#SBATCH --time=3:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/realook
mkdir -p "$run/tmp"
export TMPDIR="$PWD/$run/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/scripts_realook:$PWD/scripts:$PWD"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
case "$1" in
  ffgs)
    exec ext/DrivingForward/.venv/bin/python scripts_realook/ffgs_chase.py --out "$run/ffgs-clean" --full-alpha --clean
    ;;
  vace)
    name=${2:?arm name}
    export MRV_ALPHA_THRESHOLD=${3:?threshold} MRV_COVER_ERODE=${4:?erode px}
    exec .venv/bin/python -u scripts_realook/train_vace_sim.py render --aligned-sim runs/vace_aligned/sim --first 22 \
      --seed 0 --revision ec4d2cb062b548996b179d493fdd05340de702a1 --verify-transformer \
      --checkpoint runs/vace_aligned/fit/checkpoint-03000.pt --out "$run/eval-$name" --ffgs-control "$run/ffgs-clean"
    ;;
  *) exit 2 ;;
esac
