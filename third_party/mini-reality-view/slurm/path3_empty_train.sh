#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=02:30:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$PWD/runs/path3_empty_s2"
code="$run/code-v2"
mesh="$PWD/runs/path3_mesh_s2/code"
sealed="$PWD/runs/path3_s2/code-sealed"
export PATH3_MESH_ROOT="$run" TMPDIR="$run/tmp"
export PYTHONPATH="$code:$run/code:$mesh/scripts:$sealed/scripts:$mesh:$sealed:$PWD:$PWD/scripts"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
python="$PWD/.venv/bin/python"
mode="$1"
shift
case "$mode" in
  train-road)
    exec "$python" "$code/path3_control.py" --root runs/path3_s2/train --scenes "$1" --road "$run/train/road"
    ;;
  val-road)
    "$python" "$code/path3_control.py" --root runs/path3_m1 --scenes "$1" --road "$run/val-sealed/road"
    while IFS= read -r scene; do
      "$python" "$code/path3_mesh_control.py" prepare "$scene"
      envs/sim/bin/python "$code/path3_mesh_control.py" render "$scene" --hybrid --road-input "$run/val-sealed/road"
    done < "$1"
    ;;
  fit)
    exec 9>"$run/fit.lock"
    flock -n 9
    exec "$python" "$code/path3_empty_fit.py" fit "$@"
    ;;
  prove|cache|merge|eval)
    exec "$python" "$code/path3_empty_fit.py" "$mode" "$@"
    ;;
  crossfade-eval|crossfade-merge)
    exec "$python" "$code/path3_empty_crossfade.py" "$@"
    ;;
  *) exit 2 ;;
esac
