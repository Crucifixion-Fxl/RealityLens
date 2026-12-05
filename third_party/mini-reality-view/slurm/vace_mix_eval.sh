#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-mix-eval
#SBATCH --time=1:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/vace_mix
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/$run/code" TMPDIR="$PWD/$run/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$TMPDIR"
checkpoint=${1:?Pass a mixed checkpoint}
part=${2:?Pass a real drive, sim, merge, probe or video}
out="$run/previews"
render_part=$part
if [[ $part == probe ]]; then
    out="$TMPDIR/turing-probe"
    render_part=scene-0043
fi
if [[ $part != merge && $part != video ]]; then
    .venv/bin/python -u "$run/code/scripts/train_vace_sim.py" mix-preview \
        --aligned-sim runs/vace_aligned/sim --checkpoint "$checkpoint" \
        --revision ec4d2cb062b548996b179d493fdd05340de702a1 --out "$out" \
        --preview-part "$render_part" --preview-cache "$run/preview-conditions"
fi
exec .venv/bin/python -u "$run/code/scripts/vace_mix_eval_parts.py" "$part" "$checkpoint" "$out"
