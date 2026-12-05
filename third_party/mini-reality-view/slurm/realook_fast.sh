#!/bin/bash
# Live track: make the splat front end fast (scripts/ffgs_fast.py, scripts/fast_bench.py).
#
# Code on mlp lives in its own dir (default scripts_fast/; scripts_realook/, scripts_carft/, scripts_live*/ are not
# touched, running jobs use them):
#   scripts_fast/ffgs_fast.py, fast_bench.py              <- scripts/
#   scripts_fast/ffgs_chase.py, live_splat_profile.py     <- scripts/ (pinned copies: the reference --clean path)
#   slurm/realook_fast.sh                                 <- this file
#   rsync -a --timeout=60 scripts/{ffgs_fast,fast_bench,ffgs_chase,live_splat_profile}.py mlp:mini-reality-view/scripts_fast/
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_fast.sh selftest-cpu        GpuLanczos == Pillow LANCZOS on the CPU (DrivingForward venv, real JPEGs)
#   bash slurm/realook_fast.sh submit GPU...       one job per GPU (a6000 | 2080ti): GPU equivalence self-test, then the
#                                                  speed-up ladder -> runs/realook/fast_frontend/{profile,table}_GPU.*
#                                                  Job names mrv-realook-fast-GPU; refuses past 16 mrv-* jobs.
#   bash slurm/realook_fast.sh export GPU WxH      fast export of the five drives (= ffgs_chase --clean --full-alpha)
#                                                  -> runs/realook/ffgs-fast-WxH (job mrv-realook-fast-export-WxH)
#   bash slurm/realook_fast.sh tf32                A6000: reference and fast path with cuDNN TF32 on / off (how much of the
#                                                  fast-vs-reference difference is TF32 noise) -> tf32_study_a6000.json
#   bash slurm/realook_fast.sh cancel              scancel this user's mrv-realook-fast* jobs only
# Pull: rsync -a --timeout=60 mlp:mini-reality-view/runs/realook/fast_frontend/ pulled/realook/fast_frontend/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-fast
#SBATCH --time=01:30:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --exclude=damnii10,damnii11,saxa
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m "${MRV_FAST_CODE:-scripts_fast}")"
out="$(realpath -m "${MRV_FAST_OUT:-runs/realook/fast_frontend}")"  # MRV_FAST_OUT: another results dir
py=ext/DrivingForward/.venv/bin/python
mkdir -p "$out" logs
export PYTHONPATH="$code:$PWD/scripts:$PWD" PYTHONUNBUFFERED=1
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"

gres_for() {
  case "$1" in
    a6000) echo gpu:nvidia_rtx_a6000:1 ;;
    2080ti) echo gpu:nvidia_geforce_rtx_2080_ti:1 ;;
    *) echo "unknown GPU '$1' (a6000 | 2080ti; DrivingForward's torch 1.12 does not run on H200)" >&2; exit 2 ;;
  esac
}

need_code() {
  for f in ffgs_fast.py fast_bench.py ffgs_chase.py live_splat_profile.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
}

guard() {  # NEED: refuse past the 16 mrv-* job cap (array tasks expanded)
  local queue used
  queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
  used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
  if (( used + $1 > 16 )); then echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; fi
}

case "${1:-}" in
  selftest-cpu)
    need_code
    for f in ffgs_fast.py fast_bench.py; do $py -m py_compile "$code/$f"; done
    CUDA_VISIBLE_DEVICES= $py "$code/ffgs_fast.py" --self-test-cpu
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    shift
    (( $# )) || { echo "usage: $0 submit a6000|2080ti..." >&2; exit 2; }
    guard $#
    for gpu in "$@"; do
      id=$(sbatch --parsable --job-name="mrv-realook-fast-$gpu" --gres="$(gres_for "$gpu")" \
        --export=ALL,MRV_FAST_CODE="$code",MRV_FAST_OUT="$out" slurm/realook_fast.sh job "$gpu")
      echo "SUBMITTED $id mrv-realook-fast-$gpu"
      printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$id" "mrv-realook-fast-$gpu" "$code" >> "$out/submitted_jobs.tsv"
    done
    ;;
  export)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    gpu=${2:?usage: $0 export GPU WxH}; wh=${3:?usage: $0 export GPU WxH}
    guard 1
    id=$(sbatch --parsable --job-name="mrv-realook-fast-export-$wh" --gres="$(gres_for "$gpu")" \
      --export=ALL,MRV_FAST_CODE="$code" slurm/realook_fast.sh export-job "$wh" ${MRV_FAST_PRECISION:-fp32})
    echo "SUBMITTED $id mrv-realook-fast-export-$wh"
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$id" "mrv-realook-fast-export-$wh" "$code" >> "$out/submitted_jobs.tsv"
    ;;
  job)
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo "job runs under sbatch" >&2; exit 2; }
    need_code
    tag=$2
    echo "CODE $code"; sha256sum "$code"/*.py
    if cmp -s "$code/ffgs_chase.py" scripts_realook/ffgs_chase.py; then echo "REFERENCE ffgs_chase.py == scripts_realook/ffgs_chase.py"
    else echo "REFERENCE ffgs_chase.py differs from scripts_realook/ffgs_chase.py (the git main version is used)"; fi
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv || true
    status=0
    $py -u "$code/ffgs_fast.py" --self-test --scene scene-0468 --report "$out/selftest_$tag.json" || status=$?
    $py -u "$code/fast_bench.py" --scene scene-0468 --out "$out" --tag "$tag" --no-final || status=$?
    # final numbers in a fresh process: after the whole ladder the 2080 Ti has no memory left for them
    $py -u "$code/fast_bench.py" --scene scene-0468 --out "$out" --tag "$tag" --only-final || status=$?
    exit "$status"
    ;;
  tf32-job)
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo "job runs under sbatch" >&2; exit 2; }
    need_code
    $py -u "$code/ffgs_fast.py" --tf32-study --scene scene-0468 --test-ticks 8 --report "$out/tf32_study_$2.json"
    ;;
  tf32)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    guard 1
    id=$(sbatch --parsable --job-name="mrv-realook-fast-tf32" --gres="$(gres_for a6000)" --time=00:30:00 \
      --export=ALL,MRV_FAST_CODE="$code",MRV_FAST_OUT="$out" slurm/realook_fast.sh tf32-job a6000)
    echo "SUBMITTED $id mrv-realook-fast-tf32"
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$id" "mrv-realook-fast-tf32" "$code" >> "$out/submitted_jobs.tsv"
    ;;
  export-job)
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo "job runs under sbatch" >&2; exit 2; }
    need_code
    $py -u "$code/ffgs_fast.py" --out "runs/realook/ffgs-fast-$2" --chase-wh "$2" --precision "$3"
    ;;
  cancel)
    ids=$(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^mrv-realook-fast/ {print $1}')
    [[ -z "$ids" ]] && { echo "no mrv-realook-fast* jobs"; exit 0; }
    scancel $ids && echo "CANCELLED $ids"
    ;;
  *)
    sed -n '2,24p' "$0"; exit 2 ;;
esac
