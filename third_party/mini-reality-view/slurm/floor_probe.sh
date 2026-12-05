#!/bin/bash
#SBATCH -w saxa
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:40:00
#SBATCH --signal=B:TERM@120
#SBATCH -J floor-probe
#SBATCH -o logs2/%x-%j.out
# Floor probe (Fable 01:30 (d), council/review-20261129-0130-fable.md): CPU only (no GPU requested, CUDA hidden), off every ledger,
# no heartbeat, touches no gate file; OUTSIDE every pin set. Three facts for Astra's page (scripts/floor_probe.py has the detail):
#   A  is the ~100 s `import torch, diffusers, peft` floor CPU work or waiting on the disk? (3x back to back, CPU vs wall per run)
#   B  does a copy of the venv (+ its uv base interpreter) on /disk/scratch import in <= 30 s? (copy timed, 3 imports, then removed)
#   C  does a file on /disk/scratch outlive the job that wrote it? (1 GB + sha marker left in mrv_persist_<job>; checked later by
#      slurm/persist_check.sh, which then removes exactly that folder)
# Fable's predictions are written verbatim into the record before any measurement. Folders: only <scratch root>/mrv_venvprobe_<job>
# and mrv_persist_<job> (never another name there). --signal: TERM 2 min before the limit, so the venv copy is removed even if cut short.
# Record: runs/floor_probe/<job>.json + one FLOOR_PROBE line in the log. Reading guide: council/probe-floor-README.md.
#   sbatch slurm/floor_probe.sh
#   sbatch --dependency=afterany:<this job> slurm/persist_check.sh <this job>
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES=
mkdir -p $TMPDIR logs2 runs/floor_probe
echo "FLOOR_PROBE job ${SLURM_JOB_ID:-manual} start $(date -u) on $(hostname) (CPU only, no ledger) venv=$(readlink -f .venv)"
echo "FS venv: $(stat -f -c %T .venv 2>&1) | scratch: $(stat -f -c %T /disk/scratch 2>&1) | $(df -h /disk/scratch 2>&1 | tail -1)"
exec .venv/bin/python scripts/floor_probe.py run --job "${SLURM_JOB_ID:?run under sbatch}" "$@"
