#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=00:30:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$1"
code="$run/code"
mode="$2"
export TMPDIR="$run/tmp"
export PYTHONPATH="$code:$PWD/runs/path3_empty_s2/code-v2:$PWD/runs/path3_empty_s2/code:$PWD/runs/path3_mesh_s2/code/scripts:$PWD/runs/path3_s2/code-sealed/scripts:$PWD:$PWD/scripts"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=4
mkdir -p "$TMPDIR" "$run/poses"
ln -sfn "$PWD/runs/path3_empty_s2/fit" "$run/fit"
if [[ "$mode" == merge ]]; then
  exec .venv/bin/python "$code/path3_v2_eval.py" "$run"
fi
scenes=(scene-0560 scene-0098 scene-0274 scene-0925 scene-0346)
scene="${scenes[${SLURM_ARRAY_TASK_ID:-2}]}"
case "$mode" in
  render|smoke|all)
    .venv/bin/python -c 'import sys; from pathlib import Path; from path3_v2_poses import prepare; prepare(sys.argv[1], Path(sys.argv[2]))' "$scene" "$run"
    options=()
    if [[ "$mode" == smoke ]]; then options=(--tick 35); fi
    envs/sim/bin/python "$code/path3_v2_render.py" "$scene" "$run" "${options[@]}"
    if [[ "$mode" == all ]]; then
      exec .venv/bin/python "$code/path3_v2_eval.py" "$run" "$scene"
    fi
    ;;
  score)
    exec .venv/bin/python "$code/path3_v2_eval.py" "$run" "$scene"
    ;;
  *) exit 2 ;;
esac
