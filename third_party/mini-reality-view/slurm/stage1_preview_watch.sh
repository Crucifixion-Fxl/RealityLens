#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=2-00:00:00
#SBATCH -J s1-preview-watch
#SBATCH -o logs2/%x-%j.out
# CPU-only preview watcher for the Stage-1 production run (PREVIEW ONLY: no verdict, no gate, no ledger, never blocks anything).
# Every 10 min: first numbered ckpt_<k>.pt at or past each 3,000-update target -> copied to runs/previews/<run>/ (sha-verified)
# -> sbatch slurm/stage1_preview.sh on the copy (2080 Ti, excludes damnii10 / damnii11). Reads the run folder only; never cancels
# or signals a job. Exits after the production job leaves squeue (+ one final pass). See council/preview-README.md.
#   sbatch slurm/stage1_preview_watch.sh <production job id> [run dir, default runs/wan_s1] [extra watcher args]
# MODE (env, default sbatch): sbatch | inproc | auto. inproc / auto render inside this job, so submit WITH a GPU then:
#   MODE=inproc sbatch --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --exclude=damnii10,damnii11 --cpus-per-task=4 --mem=48G \
#        slurm/stage1_preview_watch.sh <production job id>
cd $HOME/mini-reality-view || exit 1
PJ=${1:?production job id}; RUN=${2:-runs/wan_s1}; shift; [ $# -gt 0 ] && shift
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
mkdir -p $TMPDIR logs2 runs/previews
echo "PREVIEW_WATCH job ${SLURM_JOB_ID:-manual} on $(hostname): run $RUN until job $PJ mode ${MODE:-sbatch}"
exec .venv/bin/python scripts/stage1_preview_watch.py --run "$RUN" --until_job "$PJ" --every 3000 --mode "${MODE:-sbatch}" "$@"
