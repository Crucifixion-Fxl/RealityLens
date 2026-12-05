#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=00:18:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/mini-reality-view"
root="$PWD/runs/path3_mesh_s2/eval/step-02000-ablation"
sealed="$PWD/runs/path3_s2/code-sealed"
export PYTHONPATH="$root/code:$sealed:$sealed/scripts:$PWD:$PWD/scripts"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TMPDIR="$root/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
exec .venv/bin/python "$root/code/path3_mesh_ablation.py" "$@"
