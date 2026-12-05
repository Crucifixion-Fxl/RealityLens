#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=8:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
code=runs/vace_aligned/big/code
export PYTHONPATH="$code" OPENBLAS_NUM_THREADS=1
exec envs/sim/bin/python -u "$code/scripts/verify_parallel.py" "$1"
