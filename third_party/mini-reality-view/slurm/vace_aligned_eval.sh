#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-aligned-eval
#SBATCH --time=3:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
arm=${1:?Choose sim or real}
run=runs/vace_aligned
out="$run/$arm-eval"
mkdir -p "$out"
export TMPDIR="$PWD/$out"
exec 9>"$out/eval.lock"
flock -n 9
render_args=()
score_args=()
case "$arm" in
    sim) render_args=(--aligned-swap) ;;
    real)
        render_args=(--ffgs-control "$run/ffgs")
        score_args=(--ffgs "$run/ffgs")
        ;;
    *) exit 2 ;;
esac
.venv/bin/python -u scripts/train_vace_sim.py render --aligned-sim "$run/sim" --first 22 --seed 0 \
    --revision ec4d2cb062b548996b179d493fdd05340de702a1 --verify-transformer \
    --checkpoint "$run/fit/checkpoint-03000.pt" --out "$out" "${render_args[@]}"
exec .venv/bin/python -u scripts/vace_aligned_score.py "$out" "${score_args[@]}"
