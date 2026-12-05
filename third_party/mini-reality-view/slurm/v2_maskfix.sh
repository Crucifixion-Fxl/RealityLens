#!/bin/bash
# Truck-mask experiment (scene-0560 ticks 39-46). Submit from ~/mini-reality-view:
#   e=$(sbatch --parsable --gres=gpu:nvidia_geforce_rtx_2080_ti:1 slurm/v2_maskfix.sh evidence)
#   r=$(sbatch --parsable --dependency=afterok:$e --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --array=0-15%8 slurm/v2_maskfix.sh render)
#   sbatch --dependency=afterok:$r slurm/v2_maskfix.sh sheets
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-v2-maskfix
#SBATCH --time=01:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="$PWD"
phase2="$root/runs/v2_phase2"
code="$phase2/code"
mine="$root/runs/v2_maskfix/code"
export TMPDIR="$root/runs/v2_maskfix/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=4
export HF_HOME="$root/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
export PYTHONPATH="$mine:$code:$phase2/deps:$root/runs/v2_phase1/code:$root/runs/path3_empty_s2/code-v2:$root/runs/path3_empty_s2/code:$root/runs/path3_mesh_s2/code/scripts:$root/runs/path3_s2/code-sealed/scripts:$root:$root/scripts"
case "$1" in
  evidence) exec .venv/bin/python "$mine/v2_maskfix.py" evidence ;;
  render)
    arms=(baseline clipped)
    i=${SLURM_ARRAY_TASK_ID:?}
    arm=${arms[$((i / 8))]}
    tick=$((39 + i % 8))
    exec envs/sim/bin/python "$code/path3_v2_render.py" scene-0560 \
      "runs/v2_maskfix/$arm/$(printf 't%04d' "$tick")" --pure-3d --tick "$tick"
    ;;
  sheets) exec .venv/bin/python "$mine/v2_maskfix.py" sheets ;;
  *) exit 2 ;;
esac
