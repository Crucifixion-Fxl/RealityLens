#!/bin/bash
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH -J s1-preview
#SBATCH -o logs2/%x-%j.out
# Owner PREVIEW video of one Stage-1 checkpoint (no verdict, no gate, NO ledger). damnii10 / damnii11 are the SRM thread's.
# Arg 1 = a COPIED checkpoint (runs/previews/<run>/ckpt_<k>.pt; never the live run folder), arg 2 = output folder; any further
# args go to scripts/stage1_preview.py (e.g. --drives scene-a,scene-b --seconds 4). Submit from the repo root:
#   sbatch -J s1prev-u4000 slurm/stage1_preview.sh runs/previews/wan_s1/ckpt_4000.pt runs/previews/wan_s1
cd $HOME/mini-reality-view || exit 1
CK=${1:?copied checkpoint path}; OUT=${2:?output folder}; shift 2
case $CK in /dev/shm/*) echo "refused: never read /dev/shm"; exit 2 ;; esac
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
mkdir -p "$OUT" $TMPDIR logs2
echo "PREVIEW job ${SLURM_JOB_ID:-manual} on $(hostname) ckpt $CK -> $OUT"
exec .venv/bin/python scripts/stage1_preview.py --ckpt "$CK" --out_dir "$OUT" "$@"
