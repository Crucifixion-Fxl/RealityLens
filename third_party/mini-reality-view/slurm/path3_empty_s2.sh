#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=00:40:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii07,damnii08,damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$PWD/runs/path3_empty_s2"
export TMPDIR="$run/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mesh="$PWD/runs/path3_mesh_s2/code"
sealed="$PWD/runs/path3_s2/code-sealed"
export PYTHONPATH="$run/code:$mesh/scripts:$mesh:$sealed:$sealed/scripts:$PWD:$PWD/scripts"
if [[ "$1" == aligned-* ]]; then
  code="$run/code-aligned"
  export PATH3_MESH_ROOT="$run/gate0-aligned"
  export TMPDIR="$PATH3_MESH_ROOT/tmp" PYTHONPATH="$code:$PYTHONPATH"
fi
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"

case "$1" in
  aligned-render|aligned-pack|aligned-score)
    mapfile -t scenes < <(python3 -c 'import json; print(*json.load(open("runs/path3_m1/split.json"))["scenes"], sep="\n")')
    scene="${scenes[$SLURM_ARRAY_TASK_ID]}"
    if [[ "$1" == aligned-render ]]; then
      .venv/bin/python "$code/path3_mesh_control.py" prepare "$scene"
      envs/sim/bin/python "$code/path3_mesh_control.py" render "$scene" --hybrid
    fi
    if [[ "$1" == aligned-score ]]; then
      exec .venv/bin/python "$code/path3_empty_gate.py" aligned-score "$scene" "$2"
    fi
    exec .venv/bin/python "$code/path3_empty_gate.py" aligned-pack "$scene"
    ;;
  aligned-merge)
    exec .venv/bin/python "$code/path3_empty_gate.py" aligned-merge
    ;;
  train-keys)
    shard="${SLURM_ARRAY_TASK_ID:-${2:?missing replay shard}}"
    envs/sim/bin/python -u "$run/code/sim_render.py" data/scn_8k data/nuscenes_full v1.0-trainval "$run/train" \
      --view tpv --dense --full_replay --keys_only --split train --empty_ticks "$run/train.json" \
      --shard "$shard/12"
    touch "$run/train/replay-shard-$shard.done"
    ;;
  render)
    shift
    output="$1"; split="$2"; scenarios="$3"; manifest="$4"
    shift 4
    exec envs/sim/bin/python -u "$run/code/sim_render.py" "$scenarios" data/nuscenes_full v1.0-trainval "$run/$output" \
      --view tpv --dense --full_replay --keys_only --split "$split" --empty_ticks "$manifest" "$@"
    ;;
  gate|merge|road|road-merge)
    exec .venv/bin/python "$run/code/path3_empty_gate.py" "$@"
    ;;
  *) exit 2 ;;
esac
