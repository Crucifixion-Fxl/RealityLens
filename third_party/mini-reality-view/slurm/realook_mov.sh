#!/bin/bash
# sbatch [--array=0-3] scripts_mov/realook_mov.sh sample RUN_ROOT [--shards 4]
# Launch from the MRV cluster root. Use a fresh RUN_ROOT for every sample.
#SBATCH --job-name=mrv-realook-mov
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=saxa,damnii10,damnii11
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export MRV_CARFT_WH=832x480
export PYTHONPATH="$PWD/scripts_mov:$PWD/scripts:$PWD"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
stage=$1
out=$2
shift 2
case "$stage" in
  sample|self-test) python=ext/DrivingForward/.venv/bin/python ;;
  report|encode) python=.venv/bin/python ;;
  *) exit 2 ;;
esac
exec "$python" -u scripts_mov/realook_mov.py "$stage" --out "$out" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
