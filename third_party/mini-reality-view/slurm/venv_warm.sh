#!/bin/bash
#SBATCH -J venv-warm
#SBATCH -w saxa
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:15:00
#SBATCH -o logs2/%x-%j.out
# Venv warmer (Fable 00:30 (c)1; trimmed per Fable / guard 01:30): a CPU job on saxa, OUTSIDE every pin set, no GPU, no ledger, no
# heartbeat. Each pass repeats `import torch, diffusers, peft` + the trainer's imports in a fresh process (IMPORTS ONLY by default;
# a file re-read is opt-in: --reread so | all), logging each pass's timings. Passes start every --every_s (240 s) but never back to
# back: at least --rest_s (120 s) after the previous pass ended; start-to-start gaps over --max_gap_s (480 s) are recorded. It is
# insurance, not a proven cache: the mechanism of the 676 -> 105 s gain is unknown (guard 01:30 W2). --until_job is REQUIRED (the
# default stop; --no_until to run on --max_h alone); it also stops after --max_h (default 3 h) or at its Slurm limit (3:15:00; for a
# longer run raise both: sbatch --time=H:MM:00 slurm/venv_warm.sh --until_job J --max_h H). Writes ONLY runs/venv_warm/<this job>.json (scripts/venv_warm.py). The job name venv-warm is
# what the billed jobs' budget stop lists into their budget.json (venv_warm_jobs), the record the forecasts' warmed-start rule needs.
# Start it AFTER the billed job is queued (its id is --until_job) and before that job's first trainer process:
#   sbatch slurm/venv_warm.sh --until_job <billed job> [--max_h 3] [--every_s 240] [--rest_s 120] [--reread none|so|all]
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
mkdir -p logs2
PY=.venv/bin/python
echo "VENV_WARM start $(date -u) on $(hostname) job ${SLURM_JOB_ID:-manual} args: $*"
exec $PY scripts/venv_warm.py --job "${SLURM_JOB_ID:-manual}" "$@"
