#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=3:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run=runs/vace_aligned/big
code=$run/code
export PYTHONPATH="$code" OPENBLAS_NUM_THREADS=1
exec 9>"$run/verify.lock"
flock -n 9
exec envs/sim/bin/python -u "$code/scripts/vace_aligned_big.py" verify "$1"
