#!/bin/bash
#SBATCH --job-name=mrv-ffgs-difix
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=logs/%x-%j.out
# The difix-deps overlay uses the upstream requirements for Difix3D c76edc5.
# Install on the login node: uv pip install --no-deps --target envs/difix-deps \
#   diffusers==0.25.1 huggingface-hub==0.25.1 transformers==4.38.0 \
#   tokenizers==0.15.2 accelerate==0.27.2 peft==0.9.0
set -euo pipefail
cd "$HOME/mini-reality-view"
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 TMPDIR="$PWD/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
arm=${1:?difix or inpaint required}
out=${2:?output directory required}
alpha=${3:-}
python=.venv/bin/python
args=()
test -z "$alpha" || args+=(--alpha "$alpha")
case "$arm" in
    difix)
        PYTHONPATH="$PWD/envs/difix-deps:$PWD/ext/Difix3D/src:$PYTHONPATH" \
            "$python" scripts/ffgs_difix.py infer "$arm" --out "$out"
        ;;
    inpaint)
        "$python" scripts/ffgs_difix.py infer "$arm" --out "$out" "${args[@]}"
        ;;
    *)
        exit 2
        ;;
esac
"$python" scripts/score_rgb.py --rgb "$out/rgb" --out "$out/score.json"
"$python" scripts/ffgs_difix.py summary "$arm" --out "$out" "${args[@]}"
media=()
test "$arm" != inpaint || media+=(--video)
"$python" scripts/ffgs_difix.py panels "$arm" --out "$out" "${media[@]}"
