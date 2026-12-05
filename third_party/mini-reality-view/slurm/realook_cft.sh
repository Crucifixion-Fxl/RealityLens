#!/bin/bash
# Run from ~/mini-reality-view. Deploy this file and the CFT Python files into scripts_cft.
# bash scripts_cft/realook_cft.sh submit probe 1g [832x480|512x288]
# bash scripts_cft/realook_cft.sh submit pilot 1g [832x480|512x288]
# If only one Slurm slot is free, use submit train and run watch TRAIN_ID TARGET WH on the login host.
# For an OOM or over-budget 1g probe, run the same commands with a6000.
#SBATCH --partition=Teaching
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$PWD/scripts_cft"
runner="$code/realook_cft.sh"
mode="${1:?selftest|submit|probe|train|watch|eval}"
target="${3:-1g}"
wh="${4:-832x480}"
case "$target" in
    1g) gres=gpu:h200_1g.18gb:1 ;;
    a6000) gres=gpu:nvidia_rtx_a6000:1 ;;
    *) exit 2 ;;
esac
case "$wh" in 832x480|512x288) ;; *) exit 2 ;; esac
root="runs/realook/live_cft/$wh"
probe="$root/probe-$target"
ledger="$root/jobs.tsv"
prefix="mrv-realook-cft-$wh"
mkdir -p "$root" logs
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
python="$PWD/.venv/bin/python"
py() { "$python" -u "$code/live_cft.py" "$@"; }
job_state() { sacct -j "$1" -X -n -P -o State | awk 'NR==1 {print $1}'; }
terminal() {
    case "$1" in COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*|PREEMPTED*|BOOT_FAIL*|DEADLINE*) return 0 ;; esac
    return 1
}

submit() (
    local mode=$1 arg=$2 name=$3 walltime=$4 need=${5:-1}
    local lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}" queue used id
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 90 9 || return 3
    queue=$(squeue -r -h -u "$USER" -o '%i %j') || return 3
    if awk -v n="$name" '$2 == n {found=1} END {exit !found}' <<< "$queue"; then
        echo "$name is already queued or running" >&2
        return 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {used++} END {print used + 0}' <<< "$queue")
    if (( used + need > 16 )); then
        echo "MRV cap: $used jobs already active, $need needed" >&2
        return 3
    fi
    local resources=(--gres="$gres" --cpus-per-task=6 --mem=64G)
    if [[ "$mode" == watch ]]; then
        resources=(--cpus-per-task=1 --mem=1G)
    fi
    id=$(sbatch --parsable --export=ALL --partition=Teaching -J "$name" --time="$walltime" "${resources[@]}" \
        "$runner" "$mode" "$arg" "$target" "$wh") || return 4
    id=${id%%;*}
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$ledger"
    echo "$id"
)

report_ok() {
    local checkpoint="$root/checkpoint-$1.pt" report="$root/eval/$1/report.json"
    [[ -s "$checkpoint" && -s "$report" && -s "$root/eval/$1/scene-0234.mp4" && -s "$root/eval/$1/scene-0043.mp4" ]] || return 1
    "$python" -I - "$checkpoint" "$report" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

with open(sys.argv[1], "rb") as checkpoint:
    sha = hashlib.file_digest(checkpoint, "sha256").hexdigest()
report = json.loads(Path(sys.argv[2]).read_text())
sys.exit(0 if report["checkpoint_sha256"] == sha and report["causality_pass"] else 1)
PY
}

watch() {
    local train_job=$1 step id state attempts stamp train_queue
    exec 8>"$root/watch.lock"
    flock -n 8 || exit 3
    for step in 0 250 500; do
        stamp=$(printf '%05d' "$step")
        while ! report_ok "$stamp"; do
            if [[ -s "$root/checkpoint-$stamp.pt" ]]; then
                id=$(awk -v name="$prefix-eval-$step" '$2 == name {id=$3} END {print id}' "$ledger")
                if [[ -n "$id" ]]; then
                    state=$(job_state "$id") || state=""
                    if ! terminal "$state"; then sleep 30; continue; fi
                    attempts=$(awk -v name="$prefix-eval-$step" '$2 == name {n++} END {print n+0}' "$ledger")
                    (( attempts < 2 )) || { echo "Eval $step failed twice (last $id $state)" >&2; exit 4; }
                fi
                if id=$(submit eval "$step" "$prefix-eval-$step" 02:00:00); then
                    echo "$(date -u +%FT%TZ) EVAL step=$step job=$id"
                fi
            else
                train_queue=$(squeue -h -j "$train_job" -o '%T' 2>/dev/null) || train_queue=""
                state=$(job_state "$train_job") || state=""
                if [[ -z "$train_queue" ]] && terminal "$state"; then
                    echo "Training $train_job ended ($state); missing checkpoint $stamp" >&2
                    exit 4
                fi
            fi
            sleep 30
        done
        echo "$(date -u +%FT%TZ) EVAL_DONE step=$step"
    done
}

case "$mode" in
    selftest) CUDA_VISIBLE_DEVICES= py self-test ;;
    submit)
        [[ -s runs/realook/live_cf/cf_verified.json ]]
        case "${2:-}" in
            probe)
                [[ ! -s "$probe/memory.json" ]] || { echo "Existing probe result: $probe/memory.json"; exit 3; }
                id=$(submit probe run "$prefix-probe-$target" 00:40:00)
                echo "PROBE $id"
                ;;
            pilot|train)
                if [[ ! -s "$probe/memory.json" ]] || ! "$python" -I -c \
                    'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "pass")' "$probe/memory.json"; then
                    echo "No passing memory check at $probe/memory.json" >&2
                    exit 4
                fi
                slots=1
                if [[ "$2" == pilot ]]; then slots=2; fi
                id=$(submit train run "$prefix-train" 04:00:00 "$slots")
                echo "TRAIN $id"
                if [[ "$2" == pilot ]]; then
                    wid=$(submit watch "$id" "$prefix-watch" 12:00:00)
                    echo "WATCH $wid"
                fi
                ;;
            *) exit 2 ;;
        esac
        ;;
    probe) py probe --wh "$wh" --out "$probe" --target "$target" ;;
    train)
        py train --wh "$wh" --out "$root" --target "$target" --gate "$probe/memory.json" &
        pid=$!
        trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1
        rc=0
        wait "$pid" || rc=$?
        if (( rc == 138 )); then
            rc=0
            wait "$pid" || rc=$?
        fi
        if (( rc == 75 )); then
            scontrol requeue "${SLURM_JOB_ID:?}"
        else
            exit "$rc"
        fi
        ;;
    eval) py eval --wh "$wh" --out "$root" --step "${2:?step}" --target "$target" ;;
    watch) watch "${2:?training job id}" ;;
    *) exit 2 ;;
esac
