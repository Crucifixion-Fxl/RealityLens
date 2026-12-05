#!/bin/bash
# Real-look quality track (overnight 2-3 Dec). Code copies live in scripts_realook/. Modes:
#   pairs K N     real-photo pairs, shard K of N           (DrivingForward venv; --gres=gpu:nvidia_geforce_rtx_2080_ti:1)
#   encode K N    Wan latents for the pairs, shard K of N  (.venv; A6000 or H200 slice)
#   train NAME STEPS [LR] [warm|fresh]  fine-tune (warm: from checkpoint-03000) on the pairs, resumable
#   eval NAME CKPT [DRIVES] [blend] [SEED]  render dev drives from the cleaned splat control (blend: no window seams)
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/realook
mkdir -p "$run/tmp"
export TMPDIR="$PWD/$run/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/scripts_realook:$PWD/scripts:$PWD"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
rev=ec4d2cb062b548996b179d493fdd05340de702a1
default_cache=$run/cache; [[ "${MRV_REPAINT:-0}" == 1 ]] && default_cache=$run/cache-repaint
cache=${MRV_CACHE:-$default_cache}  # keep and repaint conditioning never share a cache
case "$1" in
  pairs)
    exec ext/DrivingForward/.venv/bin/python scripts_realook/realook_pairs.py --shard "$2" --shards "$3"
    ;;
  encode)
    exec .venv/bin/python -u scripts_realook/realook_encode.py --shard "$2" --shards "$3" --out "$cache"
    ;;
  train)
    out="$run/fit-$2"
    shopt -s nullglob
    ckpts=("$out"/checkpoint-*.pt)
    resume=()
    (( ${#ckpts[@]} )) && resume=(--checkpoint "${ckpts[-1]}")
    init=(--init-checkpoint runs/vace_aligned/fit/checkpoint-03000.pt)
    [[ "${5:-warm}" == fresh ]] && init=()
    .venv/bin/python -u scripts_realook/train_vace_sim.py train --aligned-sim runs/vace_aligned/sim \
      --photo-cache "$cache" "${init[@]}" "${resume[@]}" --lr "${4:-3e-5}" --warmup 100 --grad-accum 4 \
      --revision "$rev" --out "$out" --steps "$3" --save_every 250 --skip-previews &
    pid=$!
    trap 'kill -USR1 "$pid"; wait "$pid"; exit 0' USR1
    wait "$pid"
    ;;
  eval)
    [[ -n "${4:-}" ]] && export MRV_DRIVES="$4"
    blend=(); [[ "${5:-}" == blend ]] && blend=(--blend-windows)
    text=()  # sharpness probe: MRV_TEXT=pos.pt [MRV_NEG=neg.pt MRV_CFG=3.5]
    [[ -n "${MRV_TEXT:-}" ]] && text=(--text-embeds "$MRV_TEXT")
    [[ -n "${MRV_NEG:-}" ]] && text+=(--neg-embeds "$MRV_NEG")
    [[ -n "${MRV_CFG:-}" ]] && text+=(--cfg "$MRV_CFG")  # invalid combinations are refused by the parser
    case "${MRV_TEXT_REGION:-}" in seen) text+=(--text-region) ;; ""|all) ;; *) echo "bad MRV_TEXT_REGION" >&2; exit 2 ;; esac
    echo "EVAL_ARM text=${MRV_TEXT:-zeros} neg=${MRV_NEG:-none} cfg=${MRV_CFG:-1} region=${MRV_TEXT_REGION:-all}"
    exec .venv/bin/python -u scripts_realook/train_vace_sim.py render --aligned-sim runs/vace_aligned/sim --first 22 \
      --seed "${6:-0}" --revision "$rev" --checkpoint "$3" --out "$run/eval-$2" --ffgs-control "$run/ffgs-clean" \
      --noise-file "$run/noise_seed0_a6000.pt" "${blend[@]}" "${text[@]}"  # fixed noise: same look on every GPU type
    ;;
  *) exit 2 ;;
esac
