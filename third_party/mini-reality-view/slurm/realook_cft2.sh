#!/bin/bash
# Deploy into scripts_cft2 with live_cft2.py, its original CFT dependencies, and the pairs2 renderer.
# Login node: bash scripts_cft2/realook_cft2.sh self-test
# Then run chain, or submit pairs, check, pilot in that order. Submits enforce the shared cap.
#SBATCH --partition=Teaching
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077

code="$PWD/scripts_cft2"
root="runs/realook/live_cft2"
pair_out="$root/check/pairs"
mkdir -p "$root" logs
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py="$PWD/.venv/bin/python"
legacy="$PWD/ext/DrivingForward/.venv/bin/python"
runner="scripts_cft2/realook_cft2.sh"

submit() {
    local stage=$1 name="mrv-realook-cft2-$1" queue used id
    local lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    local gres=gpu:nvidia_rtx_a6000:1 walltime=00:30:00
    local extra=()
    case "$stage" in
        pairs)
            gres=gpu:nvidia_geforce_rtx_2080_ti:1
            extra=(--exclude=saxa,damnii10,damnii11)
            ;;
        check) [[ -f "$pair_out/plan.jsonl" && $(find "$pair_out/clips" -name 'scene-*.npz' ! -name '*.partial.npz' | wc -l) -eq 2 ]] ;;
        pilot)
            [[ -s "$root/check/tiny_check.json" ]]
            walltime=06:00:00
            ;;
        *) return 2 ;;
    esac
    [[ -s runs/realook/live_cf/cf_verified.json ]]
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 90 9
    queue=$(squeue -r -h -u "$USER" -o '%i %j')
    if awk -v n="$name" '$2 == n {found=1} END {exit !found}' <<< "$queue"; then
        echo "$name is already active" >&2
        return 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {used++} END {print used + 0}' <<< "$queue")
    if (( used + 1 > 16 )); then
        echo "16-job MRV cap: $used mrv-* jobs active, this submit needs 1" >&2
        return 3
    fi
    touch "$root/jobs.tsv"
    id=$(sbatch --parsable --export=ALL --gres="$gres" -J "$name" --time="$walltime" \
        --cpus-per-task=6 --mem=64G "${extra[@]}" "$runner" "$stage")
    id=${id%%;*}
    echo "SUBMITTED $name $id"
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$root/jobs.tsv"
}

# Login-node coordinator. Progress and capacity checks survive a dropped SSH connection.
chain() (
    [[ -z "${SLURM_JOB_ID:-}" ]]
    local stage id state queued rc
    local deadline=$((SECONDS + 18 * 3600))
    exec 8>>"$root/chain.lock"
    flock -n 8
    for stage in pairs check pilot; do
        id=""
        if [[ -s "$root/jobs.tsv" ]]; then
            id=$(awk -v n="mrv-realook-cft2-$stage" '$2 == n {id=$3} END {print id}' "$root/jobs.tsv")
        fi
        while (( SECONDS < deadline )); do
            if [[ -z "$id" ]]; then
                rc=0
                bash "$runner" submit "$stage" || rc=$?
                case "$rc" in
                    0|3) ;;
                    *) exit "$rc" ;;
                esac
                if [[ -s "$root/jobs.tsv" ]]; then
                    id=$(awk -v n="mrv-realook-cft2-$stage" '$2 == n {id=$3} END {print id}' "$root/jobs.tsv")
                fi
            fi
            if [[ -n "$id" ]]; then
                queued=$(squeue -h -j "$id" -o %T 2>/dev/null) || queued=""
                if [[ -z "$queued" ]]; then
                    state=$(sacct -X -j "$id" -n -P -o State | awk 'NR==1 {print $1}')
                    case "$state" in
                        COMPLETED) echo "DONE $stage $id"; break ;;
                        FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*|PREEMPTED*|BOOT_FAIL*|DEADLINE*)
                            echo "FAILED $stage $id $state" >&2
                            exit 4 ;;
                    esac
                fi
            fi
            sleep 60
        done
        if (( SECONDS >= deadline )); then
            echo "CFT2 coordinator deadline elapsed during $stage" >&2
            exit 5
        fi
    done
)

run_python() {
    local child rc=0
    "$py" -u "$code/live_cft2.py" "$@" &
    child=$!
    trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
    wait "$child" || rc=$?
    if (( rc == 138 )); then
        rc=0
        wait "$child" || rc=$?
    fi
    trap - USR1
    if (( rc == 75 )); then
        scontrol requeue "${SLURM_JOB_ID:?}"
        exit 0
    fi
    return "$rc"
}

case "${1:-}" in
    self-test) CUDA_VISIBLE_DEVICES= "$py" -u "$code/live_cft2.py" self-test ;;
    submit) submit "${2:?pairs, check or pilot}" ;;
    chain) chain ;;
    pairs)
        unset PYTORCH_CUDA_ALLOC_CONF
        export TMPDIR="$PWD/$pair_out/tmp"
        mkdir -p "$TMPDIR"
        pair_args=(--holdout-diagnostic --out "$pair_out")
        if [[ ! -s "$pair_out/plan.jsonl" ]]; then
            "$legacy" -u "$code/realook_pairs2.py" plan "${pair_args[@]}"
        fi
        "$legacy" -u "$code/realook_pairs2.py" render "${pair_args[@]}"
        ;;
    check) run_python check ;;
    pilot)
        if [[ ! -s "$root/832x480/training.json" ]]; then
            run_python train
        fi
        for step in 0 150 300; do
            printf -v stamp '%05d' "$step"
            report="$root/832x480/eval/$stamp/report.json"
            if [[ -s "$report" ]] && "$py" -I -c 'import sys,json; sys.exit(not json.load(open(sys.argv[1])).get("cft2"))' "$report"; then
                continue
            fi
            run_python eval --step "$step"
        done
        ;;
    *) exit 2 ;;
esac
