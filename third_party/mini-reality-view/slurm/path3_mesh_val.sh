#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=00:35:00
#SBATCH --mem=14G
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii07
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/mini-reality-view"
export PYTHONPATH="$PWD/runs/path3_s2/code-sealed:$PWD/runs/path3_s2/code-sealed/scripts:$PWD:$PWD/scripts" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PATH3_MESH_ROOT="${PATH3_MESH_ROOT:-$PWD/runs/path3_mesh_val}"
export TMPDIR="$PATH3_MESH_ROOT/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
scene="$1"
shift
.venv/bin/python -m path3_mesh_control prepare "$scene"
if [[ $# -gt 0 ]]; then
  for _ in {1..75}; do
    [[ ! -s "$PATH3_MESH_ROOT/road/$scene/$(printf 't%04d.png' "$1")" ]] || break
    sleep 4
  done
  envs/sim/bin/python -m path3_mesh_control render "$scene" --tick "$1"
  .venv/bin/python -m path3_mesh_eval geometry "$scene" "$1"
else
  envs/sim/bin/python -m path3_mesh_control render "$scene"
  .venv/bin/python -m path3_mesh_eval score "$scene"
fi
