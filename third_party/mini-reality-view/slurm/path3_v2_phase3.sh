#!/bin/bash
#SBATCH --job-name=mrv-v2p3-infer
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$HOME/mini-reality-view"
repo="$PWD"
run="$(realpath "$1")"
mode="${2:-infer}"
scenes=(scene-0560 scene-0098 scene-0274 scene-0925 scene-0346)
scene="${scenes[${SLURM_ARRAY_TASK_ID:-2}]}"
export TMPDIR="$run/tmp/$scene" HF_HOME="$repo/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=4
mkdir -p "$TMPDIR"
case "$mode" in
  infer)
    clean="$run/camera-inputs/$scene"
    vendor="$repo/bev/BEVFormer"
    mkdir -p "$clean"/rgb/{samples,sweeps}
    for group in samples sweeps; do
      for cam in CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT; do
        ln -sfn "$repo/data/nuscenes_full/$group/$cam" "$clean/rgb/$group/$cam"
      done
    done
    .venv/bin/python - "$scene" "$clean" <<'PY'
import json, sys
from pathlib import Path
scene, clean = sys.argv[1], Path(sys.argv[2])
def read(path):
    return json.loads(Path(path).read_text())
rows = read("runs/path3_s2/val-sealed/stage1_manifest.json")[scene]
calib = read(f"runs/path3_m1/{scene}_calib.json")
(clean / "rows.json").write_text(json.dumps([
    {k: row[k] for k in ("tick", "t_us", "files", "off_ms", "token")} for row in rows
]))
(clean / "rig.json").write_text(json.dumps({
    name: {k: sensor[k] for k in ("rotation", "translation", "camera_intrinsic")} for name, sensor in calib.items()
}))
PY
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "$repo/envs/bev"
    export PYTHONPATH="$vendor:$run/code:$run/code/scripts"
    cd "$clean"
    exec python "$run/code/scripts/path3_v2_bev.py" "$scene" "$clean" "$run" \
      --config "$vendor/projects/configs/bevformer/bevformer_base.py" \
      --checkpoint "$repo/bev/ckpts/bevformer_r101_dcn_24ep.pth"
    ;;
  evaluate|diagnose|merge)
    export PYTHONPATH="$run/code/scripts:$repo/runs/v2_phase1/code:$repo/runs/path3_empty_s2/code-v2:$repo/runs/path3_empty_s2/code:$repo/runs/path3_mesh_s2/code/scripts:$repo/runs/path3_s2/code-sealed/scripts:$repo:$repo/scripts"
    exec .venv/bin/python "$run/code/scripts/path3_v2_phase3_eval.py" "$run" "$mode" "$scene"
    ;;
  *) exit 2 ;;
esac
