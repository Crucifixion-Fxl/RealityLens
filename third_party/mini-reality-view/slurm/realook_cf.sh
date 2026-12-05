#!/bin/bash
# Live track, CAUSAL prototype (scripts/live_cf.py): Causal Forcing++ frame-wise 2-step backbone + OUR VACE branch/LoRA,
# K/V cache with a 1-plane sink + sliding window, held vs buffered control, streaming VAE; causality test, end-to-end
# timing, renders of scene-0234 / scene-0043 (ego KEEP, noises 0/1) and the report against the bidirectional CausVid
# ego-control renders (runs/realook/live_step1_egoctl).
#
# Code on mlp (a NEW dir; other tracks' scripts_* are not touched):
#   scripts_cf/live_cf.py          <- scripts/live_cf.py
#   scripts_cf/wan_causal_vace.py  <- mrv/wan_causal_vace.py
#   scripts_cf/live_egoctl.py      <- scripts/live_egoctl.py
#   scripts_cf/live_step1.py       <- scripts/live_step1.py
#   slurm/realook_cf.sh            <- this file
# Baseline code (train_vace_sim.py, vace_aligned.py, realook_composite.py) is read from scripts_realook/.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_cf.sh selftest           CPU self-test (tiny models, synthetic drives)
#   bash slurm/realook_cf.sh verify             sha256 + payload check of the downloaded CF++ checkpoint (login node)
#   bash slurm/realook_cf.sh submit a6000|1g [stages]  one job mrv-realook-cf-<gpu>[-<stages>] -> runs/realook/live_cf/<gpu>/
#                                               (stages e.g. "diag": transfer-gap diagnostic + speed-lever timing)
#   bash slurm/realook_cf.sh cancel             scancel this user's mrv-realook-cf* jobs
#   bash slurm/realook_cf.sh report a6000|1g    rebuild compare/ (CPU detector if no GPU: slow)
# Pull: rsync -a --timeout=60 mlp:mini-reality-view/runs/realook/live_cf/<gpu>/compare/ pulled/realook/live_cf/<gpu>/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-cf
#SBATCH --time=03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m scripts_cf)"
mkdir -p logs runs/realook/live_cf
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py() { .venv/bin/python -u "$code/live_cf.py" "$@"; }

need_code() {
  for f in live_cf.py wan_causal_vace.py live_egoctl.py live_step1.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/*.py; fi
}

target_gres() {
  case "${1:-}" in
    a6000) echo gpu:nvidia_rtx_a6000:1 ;;
    1g) echo gpu:h200_1g.18gb:1 ;;   # 1g slices live on saxa; 3g / full H200 are never requested here
    *) echo "target must be a6000 or 1g" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  selftest)
    need_code
    CUDA_VISIBLE_DEVICES= py self-test
    ;;
  verify)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "verify on the login node" >&2; exit 2; }
    need_code
    py verify
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    target="${2:-}"
    gres=$(target_gres "$target")
    [[ -s runs/realook/live_cf/cf_verified.json ]] || { echo "run 'bash slurm/realook_cf.sh verify' first" >&2; exit 2; }
    root="runs/realook/live_cf/$target"
    mkdir -p "$root"
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    stages="${3:-}"   # optional stage list, e.g. diag (default: causality,timing,render,report)
    name="mrv-realook-cf-$target${stages:+-${stages//,/-}}"
    if awk -v n="$name" '$2 == n {found = 1} END {exit !found}' <<< "$queue"; then
      echo "$name is already queued or running" >&2; exit 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    (( used + 1 <= 16 )) || { echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; }
    id=$(sbatch --parsable --export=ALL,CF_TARGET="$target",CF_STAGES="$stages" --partition=Teaching --gres="$gres" -J "$name" \
      --cpus-per-task=6 --mem=64G --time=03:00:00 slurm/realook_cf.sh run)
    id=${id%%;*}
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> runs/realook/live_cf/submitted_jobs.tsv
    echo "SUBMITTED $id $name root=$root"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-cf/ {print $1}' | xargs -r scancel
    ;;
  run)
    need_code
    target="${CF_TARGET:?CF_TARGET}"
    nvidia-smi -L || true
    py run --root "runs/realook/live_cf/$target" ${CF_STAGES:+--stages "$CF_STAGES"} &
    pid=$!
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "USR1: stopped" >&2; exit 75' USR1
    wait "$pid"
    ;;
  report)
    need_code
    target_gres "${2:-}" > /dev/null
    py report --root "runs/realook/live_cf/$2"
    ;;
  *) echo "usage: $0 selftest|verify|submit a6000|1g|cancel|run|report a6000|1g" >&2; exit 2 ;;
esac
