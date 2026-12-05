#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-aligned-alpha
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
run=runs/vace_aligned
mkdir -p "$run"
exec 9>"$run/alpha.lock"
flock -n 9
exec ext/DrivingForward/.venv/bin/python scripts/ffgs_chase.py --out "$run/ffgs" --full-alpha
