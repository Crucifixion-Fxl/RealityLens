#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=00:20:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source_run="$PWD/runs/path3_empty_s2"
run="$source_run/unanchored-smooth"
code="$run/code"
export PATH3_MESH_ROOT="$run" TMPDIR="$run/tmp"
export PYTHONPATH="$code:$source_run/code-v2:$source_run/code:$PWD/runs/path3_mesh_s2/code/scripts:$PWD/runs/path3_s2/code-sealed/scripts:$PWD:$PWD/scripts"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$run/poses"
ln -sfn "$source_run/fit" "$run/fit"
if [[ "$1" == merge ]]; then
  exec .venv/bin/python "$code/path3_empty_smooth.py"
fi
scenes=(scene-0560 scene-0098 scene-0274 scene-0925 scene-0346)
scene="${scenes[$SLURM_ARRAY_TASK_ID]}"
case "$1" in
  render)
    .venv/bin/python "$code/path3_mesh_control.py" prepare "$scene"
    exec envs/sim/bin/python "$code/path3_mesh_control.py" render "$scene" --hybrid --road-input "$source_run/val-sealed/road"
    ;;
  score)
    exec .venv/bin/python "$code/path3_empty_smooth.py" "$scene"
    ;;
  *) exit 2 ;;
esac
