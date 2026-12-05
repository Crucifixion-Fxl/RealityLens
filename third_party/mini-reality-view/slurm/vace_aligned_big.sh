#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=3:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii07,damnii08,damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run=runs/vace_aligned/big
code=$run/code
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 PYTHONPATH="$code"
shard=$1
exec 9>"$run/shards/$shard.lock"
flock -n 9
time envs/sim/bin/python -u "$code/scripts/sim_render.py" \
    data/scn_8k data/nuscenes_full v1.0-trainval "$run/train" \
    --view tpv --dense --resume_aligned --aligned_ticks "$run/shards/$shard.json"
touch "$run/shards/$shard.done"
