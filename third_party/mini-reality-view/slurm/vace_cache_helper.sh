#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/vace_mix
big=runs/vace_aligned/big
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/$run/code" TMPDIR="$PWD/$run/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" SHARD="$1" NSHARDS="$2"
.venv/bin/python -u "$run/code/scripts/vace_cache_helper.py" train \
    --aligned-sim "$big" --aligned-windows "$big/windows.json" --real-train "$run" \
    --init-checkpoint runs/vace_aligned/fit/checkpoint-03000.pt \
    --revision ec4d2cb062b548996b179d493fdd05340de702a1 --verify-transformer --out "$run/fit" \
    --steps 20000 --save_every 500 --preview-after-fit "$run/previews" \
    --preview-steps 2000 4000 6000 8000 10000 12000 14000 16000 18000 20000
