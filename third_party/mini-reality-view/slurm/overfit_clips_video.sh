#!/bin/bash
# Owner video, OFF the S1 ledger: sample the exact aligned S1 overfit clips directly (no unaligned rollout window seam).
#   sbatch --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --exclude=damnii10,damnii11 --cpus-per-task=4 --mem=48G --time=0:30:00 -J ovf-vid2 -o logs2/%x-%j.out slurm/overfit_clips_video.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
mkdir -p runs/overfit_vid $TMPDIR
.venv/bin/python scripts/overfit_clips_video.py \
  --run runs/wan_ctest_overfit_3757187 \
  --out runs/overfit_vid/overfit_clips_aligned.mp4 \
  --clips scene-0192,scene-0684,scene-0402,scene-0251
