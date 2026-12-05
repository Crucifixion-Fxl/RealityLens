#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-ffgs-train
#SBATCH --time=3:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run=runs/vace_mix
shard=${1:?Pass a dense train shard}
mkdir -p "$run/shards/$shard-tmp"
export PYTHONPATH="$PWD/$run/code" TMPDIR="$PWD/$run/shards/$shard-tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
exec 9>"$run/shards/$shard.lock"
flock -n 9
exec ext/DrivingForward/.venv/bin/python -u "$run/code/scripts/ffgs_train.py" "$shard"
