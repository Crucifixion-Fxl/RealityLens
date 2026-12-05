#!/bin/bash
#SBATCH -w saxa
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:45:00
#SBATCH -J persist-check
#SBATCH -o logs2/%x-%j.out
# Fact C of the floor probe (Fable 01:30 (d)): does a file on /disk/scratch outlive the job that wrote it? CPU only, no ledger.
# Run on saxa (node-local disk) after the floor-probe job has ended. It waits (sleeps) until >= 30 min after that job ended (end time
# from the probe's record, else sacct), then checks <scratch root>/mrv_persist_<probe job>/{marker,blob}: both present with the
# recorded sha256 -> KEPT, else LOST; then removes EXACTLY that folder (same folder rules as the probe; nothing else is touched). A
# leftover mrv_venvprobe_<probe job> is only reported, with its rm line. If more than 30 min of waiting is still needed it exits 3
# (TOO EARLY) and leaves the folder for a later run.
# Record: runs/floor_probe/<probe job>_persist.json + one FLOOR_PERSIST line (exit 0 = KEPT or LOST measured, 3 = not checked).
#   sbatch --dependency=afterany:<probe job> slurm/persist_check.sh <probe job>
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=
mkdir -p logs2 runs/floor_probe
P=${1:?usage: sbatch slurm/persist_check.sh <floor-probe job id>}
echo "FLOOR_PERSIST check of probe $P, job ${SLURM_JOB_ID:-manual} start $(date -u) on $(hostname)"
exec .venv/bin/python scripts/floor_probe.py persist_check --probe_job "$P"
