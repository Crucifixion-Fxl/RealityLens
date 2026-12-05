#!/bin/bash
# Real-look car-redraw fine-tune (scripts/realook_carft.py): car-zone pairs -> mesh hints -> encode -> fine-tune from
# runs/realook/fit-warm3e5/checkpoint-03000.pt (same LoRA, lr 3e-5) -> probe arms b1 / c2 + baseline per checkpoint.
#
# Code on mlp (upload by hand into a NEW directory; scripts_realook/, scripts_carprobe/, scripts_live*/ stay untouched):
#   scripts_carft/realook_carft.py, realook_car_probe.py, path3_mesh_control.py, train_vace_sim.py, vace_aligned.py,
#   realook_encode.py, realook_pairs.py (self-test source checks)          <- scripts/ at the commit in CODE_SHA256
#   scripts_carft/probe_env/vace_aligned.py   <- scripts_carprobe/vace_aligned.py (the file the probe renders used:
#                                                real_inputs returns 4 values; eval and report only)
#   scripts_carft/probe_env/train_vace_sim.py <- scripts_realook/train_vace_sim.py (the trainer the probe renders
#                                                imported; eval-preflight checks the render digest equals theirs)
# Every python runs with -P (Python 3.11: the script's own directory is NOT put first on sys.path), so PYTHONPATH
# decides: probe_env/ first for eval + report, scripts_carft/ first for everything else.
#   slurm/realook_carft.sh, slurm/realook_carft_watch.sh                  <- this file and the watcher
# Usage (login node, ~/mini-reality-view):
#   bash slurm/realook_carft.sh selftest                 CPU self-tests (carft + probe) with the cluster .venv
#   bash slurm/realook_carft.sh submit prep              zones (CPU) -> mesh (2080 Ti) -> encode x2 (GPU): 4 jobs
#   bash slurm/realook_carft.sh submit train [STEPS]     fine-tune (resumable; default 3000 steps): 1 job
#   bash slurm/realook_carft.sh submit all [STEPS]       prep chain + train after it: 5 jobs
#   bash slurm/realook_carft.sh submit eval STEP         probe arms baseline / b1 / c2 with checkpoint STEP + report
#   bash slurm/realook_carft.sh preflight                eval import / render-digest check on the login node (CPU)
#   bash slurm/realook_carft.sh cancel                   scancel this user's mrv-realook-carft-* jobs
# Every job is named mrv-realook-carft-*, on Teaching, <= 8 CPUs; submit refuses when the 16-job cap on this user's
# mrv-* jobs (array tasks expanded; other projects do not count) would be exceeded. Ids go to runs/realook/carft2/jobs.tsv.
# carft2: fresh roots (runs/realook/carft2, cache-carft2, fit-carft2); nothing from the cancelled carft prep is used.
# GPU for encode / train / eval: $MRV_CARFT_GPU (default h200_1g.18gb; nvidia_rtx_a6000 also allowed). Renders use the
# fixed A6000 starting noise, so the look does not depend on the GPU type.
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-carft
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
run=runs/realook
tag=carft2
root="$run/$tag"
code="$PWD/scripts_carft"
mkdir -p "$root/tmp" logs
export TMPDIR="$PWD/$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
eval_path="$code/probe_env:$PYTHONPATH"   # with python -P: probe_env/vace_aligned.py + train_vace_sim.py win
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE MRV_CACHE
rev=ec4d2cb062b548996b179d493fdd05340de702a1
fit="$run/fit-$tag"
cache="$run/cache-$tag"
init="$run/fit-warm3e5/checkpoint-03000.pt"
gpu="${MRV_CARFT_GPU:-h200_1g.18gb}"
case "$gpu" in h200_1g.18gb|nvidia_rtx_a6000) ;; *) echo "MRV_CARFT_GPU must be h200_1g.18gb or nvidia_rtx_a6000" >&2; exit 2 ;; esac
paths=(--root "$root" --cache "$cache" --fit "$fit" --eval-root "$root/eval")
py() { .venv/bin/python -P -u "$code/realook_carft.py" "$1" "${paths[@]}" "${@:2}"; }  # explicit flags win

need_code() {
  for f in realook_carft.py realook_car_probe.py path3_mesh_control.py train_vace_sim.py vace_aligned.py \
           realook_encode.py realook_pairs.py probe_env/vace_aligned.py probe_env/train_vace_sim.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (deploy it first)" >&2; exit 2; }
  done
  [[ -s "$init" ]] || { echo "missing warm start $init" >&2; exit 2; }
}

case "${1:-}" in
  selftest)
    need_code
    py self-test
    .venv/bin/python -P -u "$code/realook_car_probe.py" self-test
    ;;
  preflight)
    need_code
    PYTHONPATH="$eval_path" py eval-preflight
    ;;
  submit)
    need_code
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    what="${2:-}"
    case "$what" in prep) need=4 ;; train) need=1 ;; all) need=5 ;; eval) need=1 ;; *)
      echo "submit prep|train [STEPS]|all [STEPS]|eval STEP" >&2; exit 2 ;; esac
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    if ! queue=$(squeue -u "$USER" -r -h -o "%i %j"); then echo "squeue failed: not submitting" >&2; exit 3; fi
    if [[ "$what" != eval ]] && awk '$2 ~ /^mrv-realook-carft-(zones|mesh|encode|train)/ {f = 1} END {exit !f}' <<< "$queue"; then
      echo "carft prep/train jobs are already queued or running:" >&2
      awk '$2 ~ /^mrv-realook-carft-/' <<< "$queue" >&2
      exit 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    if (( used + need > 16 )); then
      echo "16-job MRV cap: $used mrv-* jobs queued/running, this submit needs $need" >&2; exit 3
    fi
    ledger="$root/jobs.tsv"
    : >> "$ledger" || { echo "cannot write $ledger" >&2; exit 4; }
    stamp="carft-$(date -u +%Y%m%dT%H%M%SZ)"
    submit_job() {  # NAME SBATCH-ARGS...: prints the id, records it the moment sbatch accepts it; never retries
      local name=$1 id
      shift
      [[ "$name" == mrv-realook-carft-* ]] || { echo "refusing job name $name" >&2; return 4; }
      if ! id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 -J "$name" "$@"); then
        echo "sbatch refused $name (accepted ids are in $ledger; bash slurm/realook_carft.sh cancel)" >&2; return 4
      fi
      id=${id%%;*}
      printf '%s\t%s\t%s\t%s\n' "$stamp" "$(date -u +%FT%TZ)" "$name" "$id" >> "$ledger" || {
        echo "ACCEPTED $id ($name) but the ledger write failed: stopping" >&2; return 4; }
      echo "$id"
    }
    if [[ "$what" == eval ]]; then
      step=$(printf '%05d' "$((10#${3:?step}))")
      [[ -s "$fit/checkpoint-$step.pt" ]] || { echo "no $fit/checkpoint-$step.pt" >&2; exit 2; }
      id=$(submit_job "mrv-realook-carft-eval-$step" --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G --time=06:00:00 \
        slurm/realook_carft.sh eval "$step")
      echo "SUBMITTED eval $step $id"
      exit 0
    fi
    after=()
    if [[ "$what" == prep || "$what" == all ]]; then
      zones=$(submit_job mrv-realook-carft-zones --cpus-per-task=8 --mem=48G --time=03:00:00 slurm/realook_carft.sh zones)
      mesh=$(submit_job mrv-realook-carft-mesh --dependency=afterok:"$zones" --gres=gpu:nvidia_geforce_rtx_2080_ti:1 \
        --cpus-per-task=4 --mem=32G --time=04:00:00 slurm/realook_carft.sh mesh)
      enc0=$(submit_job mrv-realook-carft-encode-0 --dependency=afterok:"$mesh" --gres="gpu:$gpu:1" --cpus-per-task=4 \
        --mem=48G --time=04:00:00 slurm/realook_carft.sh encode 0 2)
      enc1=$(submit_job mrv-realook-carft-encode-1 --dependency=afterok:"$mesh" --gres="gpu:$gpu:1" --cpus-per-task=4 \
        --mem=48G --time=04:00:00 slurm/realook_carft.sh encode 1 2)
      echo "SUBMITTED prep zones=$zones mesh=$mesh encode=$enc0,$enc1"
      after=(--dependency=afterok:"$enc0":"$enc1")
    fi
    if [[ "$what" == train || "$what" == all ]]; then
      steps="${3:-3000}"
      # --requeue: on the pre-timeout USR1 the job saves a partial checkpoint and requeues itself (same id, resumes)
      train=$(submit_job mrv-realook-carft-train "${after[@]}" --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G \
        --time=12:00:00 --requeue --open-mode=append slurm/realook_carft.sh train "$steps")
      echo "SUBMITTED train=$train steps=$steps (watcher: nohup bash slurm/realook_carft_watch.sh $train $steps > $root/watch.log 2>&1 &)"
    fi
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-carft-/ {print $1}' | xargs -r scancel
    ;;
  zones)  # CPU: GT boxes at the target time in the target camera, selection, contact sheet
    need_code
    py self-test
    py zones --workers "$threads"
    py select
    py sheet
    ;;
  mesh)   # 2080 Ti: MetaDrive meshes at the GT boxes, target camera, then the alignment sheet
    need_code
    envs/sim/bin/python -P -u "$code/realook_carft.py" mesh "${paths[@]}"
    py mesh-sheet
    ;;
  encode)
    need_code
    py encode --shard "${2:?shard}" --shards "${3:?shards}"
    ;;
  train)
    need_code
    py cache-check
    shopt -s nullglob
    steps="${2:-3000}"
    latest_step() { local c=("$fit"/checkpoint-*.pt); (( ${#c[@]} )) || { echo 0; return; }
                    c=${c[-1]##*/checkpoint-}; echo $((10#${c%.pt})); }
    ckpts=("$fit"/checkpoint-*.pt)
    resume=()
    (( ${#ckpts[@]} )) && resume=(--checkpoint "${ckpts[-1]}")
    from=$(latest_step)
    echo "train: start at step $from of $steps (restart ${SLURM_RESTART_COUNT:-0}) $(date -u +%FT%TZ)"
    .venv/bin/python -P -u "$code/train_vace_sim.py" train --aligned-sim runs/vace_aligned/sim \
      --photo-cache "$cache" --bind-cache-content --init-checkpoint "$init" "${resume[@]}" --lr 3e-5 --warmup 100 --grad-accum 4 \
      --revision "$rev" --out "$fit" --steps "$steps" --save_every 250 --skip-previews &
    pid=$!
    on_usr1() {  # pre-timeout: the trainer saves checkpoint-<current step>.pt and exits 0; then requeue to resume
      local rc=0 now
      kill -USR1 "$pid" 2>/dev/null || true
      wait "$pid" || rc=$?
      now=$(latest_step)
      if (( rc != 0 )); then echo "USR1: trainer exited $rc (no clean partial save): not requeueing" >&2; exit "$rc"; fi
      (( now >= steps )) && { echo "USR1: training reached $now/$steps"; exit 0; }
      if (( now <= from )); then echo "USR1: no progress past step $from: not requeueing" >&2; exit 75; fi
      if (( ${SLURM_RESTART_COUNT:-0} >= ${MRV_CARFT_MAX_REQUEUES:-6} )); then
        echo "USR1: already requeued ${SLURM_RESTART_COUNT} times: not requeueing" >&2; exit 75; fi
      echo "USR1: partial checkpoint $now/$steps saved; requeueing $SLURM_JOB_ID $(date -u +%FT%TZ)"
      scontrol requeue "$SLURM_JOB_ID" && exit 0
      # requeue refused: submit a continuation and record it; the watcher follows the newest train id in the ledger
      local id
      if id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 -J mrv-realook-carft-train \
              --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G --time=12:00:00 --requeue --open-mode=append \
              slurm/realook_carft.sh train "$steps"); then
        id=${id%%;*}
        printf '%s\t%s\t%s\t%s\n' "continue-$SLURM_JOB_ID" "$(date -u +%FT%TZ)" mrv-realook-carft-train "$id" \
          >> "$root/jobs.tsv"
        echo "USR1: requeue refused; continuation $id submitted"
        exit 0
      fi
      echo "USR1: requeue and continuation both failed: resubmit train by hand" >&2
      exit 75
    }
    trap on_usr1 USR1
    wait "$pid"
    ;;
  eval)   # the probe's render stage on its own hints / tracks / meshes, with checkpoint STEP; then the 6-panel report
    need_code
    step=$(printf '%05d' "$((10#${2:?step}))")
    ck="$fit/checkpoint-$step.pt"
    eroot="$root/eval/step-$step"
    mkdir -p "$eroot"
    for d in tracks hints mesh; do
      [[ -e "$eroot/$d" ]] || ln -s "$(realpath "$run/car_probe/$d")" "$eroot/$d"
    done
    PYTHONPATH="$eval_path" py eval-preflight   # probe_env imports + render digest == the probe's, before any GPU work
    PYTHONPATH="$eval_path" .venv/bin/python -P -u "$code/realook_car_probe.py" render --root "$eroot" --checkpoint "$ck" \
      --arms baseline b1_u3000_splat c2_u3000_mesh3d --allow-unmatched-reference &
    pid=$!
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "eval interrupted" >&2; exit 75' USR1
    wait "$pid"
    trap - USR1
    PYTHONPATH="$eval_path" py report --step "$((10#$step))"
    ;;
  *) echo "usage: $0 selftest|preflight|submit prep|train [STEPS]|all [STEPS]|eval STEP|cancel" >&2; exit 2 ;;
esac
