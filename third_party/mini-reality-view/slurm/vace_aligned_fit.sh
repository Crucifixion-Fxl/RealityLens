#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-aligned-fit
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
run=runs/vace_aligned
archive=runs/vace_nov30/sim-train.tar
test -s "$archive"
test -s "$run/sim/control.sha256"
mkdir -p "$run/fit"
exec 9>"$run/fit.lock"
flock -n 9
shopt -s nullglob
checkpoints=("$run/fit"/checkpoint-*.pt)
resume=()
if (( ${#checkpoints[@]} )); then
    resume=(--checkpoint "${checkpoints[-1]}")
fi
exec .venv/bin/python -u scripts/train_vace_sim.py train --aligned-sim "$run/sim" \
    --revision ec4d2cb062b548996b179d493fdd05340de702a1 --stage-transformer \
    --train-archive "$archive" --out "$run/fit" "${resume[@]}" \
    --steps 3000 --save_every 100 --preview-steps 100 500 --preview-after-fit "$run/previews"
