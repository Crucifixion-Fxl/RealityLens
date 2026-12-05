#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "$HOME/mini-reality-view"
repo="$PWD"
root="$repo/runs/path3_mesh_s2"
code="$root/code"
scripts="$code/scripts"
python="$repo/.venv/bin/python"
sealed="$repo/runs/path3_s2/code-sealed"
export PATH3_MESH_ROOT="$root" PYTHONPATH="$scripts:$code:$sealed:$sealed/scripts:$repo:$repo/scripts"
export HF_HOME="$repo/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TMPDIR="$root/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
mode="$1"
shift
case "$mode" in
  preview)
    if [[ ! -s "$root/poses/$1.json" ]]; then
      "$python" "$scripts/path3_mesh_control.py" prepare "$1"
    fi
    exec envs/sim/bin/python "$scripts/path3_mesh_control.py" render "$1" --hybrid --tick "$2"
    ;;
  train-render|val-render)
    args=()
    if [[ "$mode" == train-render ]]; then args=(--train); fi
    while IFS= read -r scene; do
      "$python" "$scripts/path3_mesh_control.py" prepare "$scene" "${args[@]}"
      envs/sim/bin/python "$scripts/path3_mesh_control.py" render "$scene" --hybrid "${args[@]}"
    done < "$1"
    ;;
  prove|cache|merge|panels)
    exec "$python" "$scripts/path3_mesh_s2.py" "$mode" "$@"
    ;;
  eval)
    "$python" "$scripts/path3_mesh_s2.py" rollout "$@"
    exec "$python" "$scripts/path3_mesh_s2.py" score "$@"
    ;;
  fit)
    exec 9>"$root/fit.lock"
    flock -n 9
    exec "$python" "$scripts/path3_mesh_s2.py" fit "$@"
    ;;
  *) exit 2 ;;
esac
