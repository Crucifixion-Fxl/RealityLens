#!/bin/bash
#SBATCH --job-name=mrv-vace1130-sixview-input
#SBATCH --time=0:30:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
exec .venv/bin/python -u scripts/vace_sixview_input.py check --out "runs/vace_nov30/sixview-input-$SLURM_JOB_ID"
