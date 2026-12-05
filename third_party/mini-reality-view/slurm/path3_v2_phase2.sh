#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=01:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="$PWD"
run="$root/runs/v2_phase2"
code="$run/code"
mode="$1"
scenes=(scene-0560 scene-0098 scene-0274 scene-0925 scene-0346)
scene="${scenes[${SLURM_ARRAY_TASK_ID:-2}]}"
export TMPDIR="$run/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=4
export HF_HOME="$root/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
export PYTHONPATH="$code:$run/deps:$root/runs/v2_phase1/code:$root/runs/path3_empty_s2/code-v2:$root/runs/path3_empty_s2/code:$root/runs/path3_mesh_s2/code/scripts:$root/runs/path3_s2/code-sealed/scripts:$root:$root/scripts"
case "$mode" in
  vectors)
    repo="$root/maptr/MapTR"
    export PYTHONPATH="$repo:$PYTHONPATH"
    cd "$repo"
    exec "$root/envs/maptr/bin/python" "$code/maptr_v2_smoke.py" "$root" \
      "$root/maptr/ckpts/maptrv2_nusc_r50_24e.pth" --scene "$scene" --output "$run/vectors/$scene"
    ;;
  evidence)
    exec .venv/bin/python "$code/path3_v2_ground.py" "$scene" "$run" "${@:2}"
    ;;
  render)
    exec envs/sim/bin/python "$code/path3_v2_render.py" "$scene" "$run" --pure-3d "${@:2}"
    ;;
  all)
    envs/sim/bin/python "$code/path3_v2_render.py" "$scene" "$run" --pure-3d
    exec .venv/bin/python "$code/path3_v2_score.py" "$run" "$scene"
    ;;
  score)
    exec .venv/bin/python "$code/path3_v2_score.py" "$run" "$scene" "${@:2}"
    ;;
  merge)
    exec .venv/bin/python "$code/path3_v2_score.py" "$run"
    ;;
  *) exit 2 ;;
esac
