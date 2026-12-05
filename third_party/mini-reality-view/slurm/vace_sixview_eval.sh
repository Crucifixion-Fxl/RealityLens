#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-sixview-eval
#SBATCH --time=3:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

step="${1:?Pass the checkpoint update number}"
[[ "$step" =~ ^[1-9][0-9]*$ ]]
tag=$(printf '%05d' "$step")
run=runs/vace_sixview
checkpoint="$run/fit/checkpoint-$tag.pt"
renders="$run/previews/step-$tag"
out="$run/eval/step-$tag"
mkdir -p "$out"
exec 9>"$out/eval.lock"
flock -n 9
if [[ ! -s "$renders/scene-0468_s0.pt" || ! -s "$renders/scene-0043_s0.pt" ]]; then
    renders="$out/render"
    .venv/bin/python -u scripts/train_vace_sim.py render --sixview --scene both --first 22 --seed 0 \
        --revision ec4d2cb062b548996b179d493fdd05340de702a1 --stage-transformer \
        --checkpoint "$checkpoint" --out "$renders"
fi
exec .venv/bin/python -u scripts/vace_sixview_eval.py --step "$step" --checkpoint "$checkpoint" \
    --renders "$renders" --out "$out"
