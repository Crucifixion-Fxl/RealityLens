#!/bin/bash
# From the cluster root, with the code and this launcher deployed in scripts_round2/.
#   bash scripts_round2/realook_round2.sh submit-sample-prep
#   bash scripts_round2/realook_round2.sh submit-sample-encode PREP_JOB
#   bash scripts_round2/realook_round2.sh arm 3772115
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-round2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
umask 077
code="$(realpath "${MRV_ROUND2_CODE:-$(dirname "$(realpath "${BASH_SOURCE[0]}")")}")"
script="$code/realook_round2.sh"
root=runs/realook/round2
job=mrv-realook-round2
mode=${1:?submit-sample-prep|submit-sample-encode PREP_JOB|arm PAIRS_JOB|launch|wave|prep|encode|finish}
shards=${2:-1}
sample=0
if [[ "${3:-}" == sample || "$mode" == submit-sample-* ]]; then
  root="$root/sample-verified"
  sample=1
fi
mkdir -p logs "$root/tmp"
threads=${SLURM_CPUS_PER_TASK:-2}
export MRV_CARFT_WH=832x480 PYTHONPATH="$code:$PWD" PYTHONUNBUFFERED=1
export TMPDIR="$PWD/$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_CARFT_DEVICE

py() {
  local python=$1
  shift
  if (( sample )); then set -- "$@" --sample; fi
  "$python" -u "$code/realook_round2.py" "$@" --root "$root"
}
capacity() {
  local lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}" queue
  mkdir -p "$(dirname "$lock")"
  exec 9>>"$lock"
  flock -w 120 9
  queue=$(squeue -u "$USER" -r -h -o '%i %j')
  if awk -v name="$1" '$2 ~ name {found=1} END {exit !found}' <<< "$queue"; then
    echo "round2 already has matching jobs in the queue" >&2
    exit 3
  fi
  free=$((16 - $(awk '$2 ~ /^mrv-/ {n++} END {print n+0}' <<< "$queue")))
}
submit() {
  local name=$1 id
  shift
  id=$(sbatch --parsable --export="ALL,MRV_ROUND2_CODE=$code" -J "$job-$name" "$@") || return
  id=${id%%;*}
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "unexpected sbatch response for $name: $id" >&2; return 4; }
  if ! printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$root/jobs.tsv"; then
    scancel "$id"
    return 4
  fi
  echo "$id"
}
dispatch() {
  local stage=$1 first=$2 last array launcher next_stage first_next
  capacity '^mrv-realook-round2-(prep|encode|finish)$'
  (( free >= 2 )) || { echo "need slots for $stage and its continuation; available=$free" >&2; exit 3; }
  # Reserve one slot for the continuation. Pending array elements count too.
  last=$((first + free - 2))
  (( last < shards )) || last=$((shards - 1))
  if [[ "$stage" == prep ]]; then
    array=$(submit prep --array="$first-$last" --exclude=saxa,damnii10,damnii11 \
      --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --time=10:00:00 --signal=B:USR1@300 \
      --requeue --open-mode=append "$script" prep "$shards")
  else
    array=$(submit encode --array="$first-$last%5" --gres=gpu:h200_1g.18gb:1 --time=12:00:00 \
      "$script" encode "$shards")
  fi
  local depends=(--dependency="afterok:$array" --kill-on-invalid-dep=yes)
  if (( last + 1 == shards )) && [[ "$stage" == encode ]]; then
    launcher=$(submit finish "${depends[@]}" --mem=8G --time=02:00:00 "$script" finish "$shards") || {
      scancel "$array"
      exit 4
    }
  else
    next_stage=$stage
    first_next=$((last + 1))
    if (( first_next == shards )); then
      next_stage=encode
      first_next=0
    fi
    launcher=$(submit launch "${depends[@]}" --cpus-per-task=1 --mem=4G --time=00:10:00 \
      "$script" wave "$shards" "$next_stage" "$first_next") || {
      scancel "$array"
      exit 4
    }
  fi
  echo "production $stage=$array shards=$first-$last/$shards continuation=$launcher"
}

case "$mode" in
  submit-sample-prep)
    capacity '^mrv-realook-round2-sample-'
    (( free >= 1 )) || { echo "sample prep requires 1 slot; available=$free" >&2; exit 3; }
    prep=$(submit sample-prep --exclude=saxa,damnii10,damnii11 \
      --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --time=02:00:00 --signal=B:USR1@300 \
      --requeue --open-mode=append "$script" prep 1 sample)
    echo "sample prep=$prep"
    ;;
  submit-sample-encode)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "requires the sample prep job ID" >&2; exit 2; }
    capacity '^mrv-realook-round2-sample-encode$'
    (( free >= 1 )) || { echo "sample encode requires 1 slot; available=$free" >&2; exit 3; }
    state=$(sacct -j "$2" -X -n -P -o State)
    after_job=$2
    set --
    case "$state" in
      COMPLETED) ;;
      PENDING|RUNNING|COMPLETING) set -- --dependency="afterok:$after_job" --kill-on-invalid-dep=yes ;;
      *) echo "sample prep $after_job: ${state:-no accounting state}" >&2; exit 3 ;;
    esac
    encode=$(submit sample-encode "$@" --gres=gpu:h200_1g.18gb:1 --time=02:00:00 \
      "$script" encode 1 sample)
    echo "sample encode=$encode"
    ;;
  arm)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "arm requires the pairs2 job ID" >&2; exit 2; }
    dependency="afterok:$2"
    [[ -s "$root/sample-verified/cache_manifest.json" ]] || { echo "complete the verified sample first" >&2; exit 2; }
    capacity '^mrv-realook-round2-(launch|prep|encode|finish)$'
    (( free >= 1 )) || { echo "need one slot for the dependent launcher" >&2; exit 3; }
    launcher=$(submit launch --dependency="$dependency" --kill-on-invalid-dep=yes \
      --cpus-per-task=1 --mem=4G --time=00:10:00 "$script" launch)
    echo "launcher=$launcher"
    ;;
  launch)
    [[ -s "$root/sample-verified/cache_manifest.json" ]] || { echo "missing verified sample manifest" >&2; exit 2; }
    shards=$(py .venv/bin/python plan)
    dispatch prep 0
    ;;
  wave) dispatch "${3:?stage}" "${4:?first shard}" ;;
  prep)
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    on_prep_timeout() {
      if (( ${SLURM_RESTART_COUNT:-0} >= 3 )); then
        echo "prep exceeded three time-limit requeues" >&2
        exit 75
      fi
      # The allocation can stop at any point: each completed clip is already on disk.
      echo "prep time limit approaching; requeueing $SLURM_JOB_ID from completed clips"
      scontrol requeue "${SLURM_JOB_ID:?}"
      exit 0
    }
    trap on_prep_timeout USR1
    if (( sample )); then
      py .venv/bin/python self-test
      py .venv/bin/python plan
    fi
    prep_args=(prep --root "$root" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards")
    if (( sample )); then prep_args+=(--sample); fi
    ext/DrivingForward/.venv/bin/python -u "$code/realook_round2.py" "${prep_args[@]}" &
    wait "$!"
    ;;
  encode)
    py .venv/bin/python encode --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards"
    if (( sample )); then py .venv/bin/python finish --shards "$shards"; fi
    ;;
  finish) py .venv/bin/python finish --shards "$shards" ;;
  *) exit 2 ;;
esac
