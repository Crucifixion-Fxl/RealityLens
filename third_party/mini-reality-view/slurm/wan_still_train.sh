#!/bin/bash
#SBATCH -J wan-still
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=72G
#SBATCH --time=02:30:00
#SBATCH --signal=B:USR1@300
#SBATCH -o logs2/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 TMPDIR="$PWD/tmp"
root=${1:?experiment directory}
shift
sha256sum -c "$root/teacher.sha256"
exec .venv/bin/python scripts/wan_still.py train --teacher "$root/teacher_14086.pt" --out "$root/dino" "$@"
