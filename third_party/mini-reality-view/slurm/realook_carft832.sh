#!/bin/bash
# Real-look car-redraw fine-tune at 832x480 (scripts/realook_carft.py with MRV_CARFT_WH=832x480; owner 3 Dec: 832 only).
# Training examples on the 832x480 grid of the eval chase camera: real CAM_FRONT photos cropped 1600x900 -> 1560x900
# and resized x8/15 (sharp targets, never upscaled), the 512 pair splat renders upscaled through the same crop (as the
# pilot's upscaled control), zones / weights recomputed at 832 (latent 5x60x104), mesh hints rendered at 832; old pairs
# re-encoded at 832 the same way (1:1 mix). Fine-tune from runs/realook/fit-warm3e5/checkpoint-03000.pt (512 LoRA,
# same lr). Eval at 832 only: chase camera, native camera-only control of the 832 pilot, the probe's tracks.
#
# Code on mlp: scripts_carft/ (deployed atomically from scripts/ at the commit), plus the pilot's scripts_realook/
# (realook_composite.py, ffgs_chase.py) behind it on PYTHONPATH.
# Usage (login node, ~/mini-reality-view):
#   bash slurm/realook_carft832.sh selftest              CPU self-tests (512 carft, 832 geometry, probe)
#   bash slurm/realook_carft832.sh submit prep           zones -> mesh -> encode x4 (+ eval zones / meshes): 7 jobs
#   bash slurm/realook_carft832.sh submit memtest        20 updates on synthetic 832 latents: step time + peak memory
#   bash slurm/realook_carft832.sh submit train STEPS    fine-tune after the encodes (requeues itself on USR1): 1 job
#   bash slurm/realook_carft832.sh submit eval STEP      arms baseline / b1 / c2 at 832 + side-by-side MP4s: 1 job
#   bash slurm/realook_carft832.sh cancel                scancel this user's mrv-realook-carft832-* jobs
# Jobs are named mrv-realook-carft832-*, Teaching; the 16-job cap counts this user's mrv-* jobs only.
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-carft832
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
tag=carft832
root="$run/$tag"
code="$PWD/scripts_carft"
mkdir -p "$root/tmp" logs
export MRV_CARFT_WH=832x480
export TMPDIR="$PWD/$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE MRV_CACHE
rev=ec4d2cb062b548996b179d493fdd05340de702a1
fit="$run/fit-$tag"
cache="$run/cache-$tag"
init="$run/fit-warm3e5/checkpoint-03000.pt"
gpu=h200_1g.18gb
shards=4
paths=(--root "$root" --cache "$cache" --fit "$fit" --eval-root "$root/eval")
py() { .venv/bin/python -P -u "$code/realook_carft.py" "$1" "${paths[@]}" "${@:2}"; }
train_args=(--aligned-sim runs/vace_aligned/sim --photo-cache "$cache" --bind-cache-content --train-wh 832x480
            --init-checkpoint "$init" --lr 3e-5 --warmup 100 --grad-accum 4 --revision "$rev" --save_every 250
            --skip-previews)

need_code() {
  for f in realook_carft.py realook_car_probe.py path3_mesh_control.py train_vace_sim.py vace_aligned.py \
           realook_encode.py realook_pairs.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (deploy it first)" >&2; exit 2; }
  done
  [[ -s "$PWD/scripts_realook/realook_composite.py" ]] || { echo "missing scripts_realook/realook_composite.py" >&2; exit 2; }
  [[ -s "$init" ]] || { echo "missing warm start $init" >&2; exit 2; }
}

case "${1:-}" in
  selftest)
    need_code
    MRV_CARFT_WH=512x288 py self-test
    py self-test-832
    MRV_CARFT_WH=512x288 .venv/bin/python -P -u "$code/realook_car_probe.py" self-test
    ;;
  submit)
    need_code
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    what="${2:-}"
    case "$what" in prep) need=$((shards + 3)) ;; memtest|train|eval) need=1 ;; *)
      echo "submit prep|memtest|train STEPS|eval STEP" >&2; exit 2 ;; esac
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    if ! queue=$(squeue -u "$USER" -r -h -o "%i %j"); then echo "squeue failed: not submitting" >&2; exit 3; fi
    if [[ "$what" == prep || "$what" == train ]] && \
       awk -v w="$what" '($2 ~ /^mrv-realook-carft832-(zones|mesh|encode|evalprep)/ && w == "prep") ||
                         ($2 ~ /^mrv-realook-carft832-train/ && w == "train") {f = 1} END {exit !f}' <<< "$queue"; then
      echo "carft832 $what jobs are already queued or running" >&2; exit 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    if (( used + need > 16 )); then
      echo "16-job MRV cap: $used mrv-* jobs queued/running, this submit needs $need" >&2; exit 3
    fi
    ledger="$root/jobs.tsv"
    : >> "$ledger" || { echo "cannot write $ledger" >&2; exit 4; }
    stamp="carft832-$(date -u +%Y%m%dT%H%M%SZ)"
    submit_job() {  # NAME SBATCH-ARGS...: prints the id, records it the moment sbatch accepts it; never retries
      local name=$1 id
      shift
      [[ "$name" == mrv-realook-carft832-* ]] || { echo "refusing job name $name" >&2; return 4; }
      if ! id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 -J "$name" "$@"); then
        echo "sbatch refused $name (accepted ids are in $ledger)" >&2; return 4
      fi
      id=${id%%;*}
      printf '%s\t%s\t%s\t%s\n' "$stamp" "$(date -u +%FT%TZ)" "$name" "$id" >> "$ledger" || {
        echo "ACCEPTED $id ($name) but the ledger write failed: stopping" >&2; return 4; }
      echo "$id"
    }
    case "$what" in
      prep)
        zones=$(submit_job mrv-realook-carft832-zones --cpus-per-task=8 --mem=64G --time=03:00:00 \
          slurm/realook_carft832.sh zones)
        mesh=$(submit_job mrv-realook-carft832-mesh --dependency=afterok:"$zones" \
          --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --cpus-per-task=4 --mem=48G --time=04:00:00 slurm/realook_carft832.sh mesh)
        encs=()
        for ((i = 0; i < shards; i++)); do
          encs+=("$(submit_job "mrv-realook-carft832-encode-$i" --dependency=afterok:"$mesh" --gres="gpu:$gpu:1" \
            --cpus-per-task=4 --mem=64G --time=04:00:00 slurm/realook_carft832.sh encode "$i" "$shards")")
        done
        evalprep=$(submit_job mrv-realook-carft832-evalprep --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --cpus-per-task=4 \
          --mem=64G --time=03:00:00 slurm/realook_carft832.sh evalprep)
        echo "SUBMITTED prep zones=$zones mesh=$mesh encode=$(IFS=,; echo "${encs[*]}") evalprep=$evalprep"
        ;;
      memtest)
        id=$(submit_job mrv-realook-carft832-memtest --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G --time=01:00:00 \
          slurm/realook_carft832.sh memtest)
        echo "SUBMITTED memtest $id"
        ;;
      train)
        steps="${3:?steps}"
        # afterok only on encode jobs still known to Slurm (finished ones are purged and refuse as a dependency)
        encs=""
        for id in $(awk -F'\t' '$3 ~ /^mrv-realook-carft832-encode-/ {last[$3] = $4} END {for (k in last) print last[k]}' "$ledger"); do
          st=$(sacct -j "$id" -X -n -o State | head -1 | tr -d " ")
          case "$st" in COMPLETED*) ;; PENDING*|RUNNING*) encs="$encs:$id" ;;
            *) echo "encode $id is $st: rerun prep before training" >&2; exit 3 ;; esac
        done
        after=()
        [[ -n "$encs" ]] && after=(--dependency="afterok$encs")
        train=$(submit_job mrv-realook-carft832-train "${after[@]}" --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G \
          --time=12:00:00 --requeue --open-mode=append slurm/realook_carft832.sh train "$steps")
        echo "SUBMITTED train=$train steps=$steps after=${encs#:}"
        ;;
      eval)
        step=$(printf '%05d' "$((10#${3:?step}))")
        [[ -s "$fit/checkpoint-$step.pt" ]] || { echo "no $fit/checkpoint-$step.pt" >&2; exit 2; }
        id=$(submit_job "mrv-realook-carft832-eval-$step" --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G \
          --time=04:00:00 slurm/realook_carft832.sh eval "$step")
        echo "SUBMITTED eval $step $id"
        ;;
    esac
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-carft832-/ {print $1}' | xargs -r scancel
    ;;
  zones)   # CPU: GT boxes / lidar evidence at the target time on the 832 grid, selection, contact sheet
    need_code
    py self-test-832
    py zones --workers "$threads"
    py select
    py sheet
    ;;
  mesh)    # 2080 Ti: meshes at the GT boxes through the 832 target camera, then the alignment sheet
    need_code
    envs/sim/bin/python -P -u "$code/realook_carft.py" mesh "${paths[@]}"
    py mesh-sheet
    ;;
  evalprep)  # 2080 Ti: eval meshes through the 832 chase camera, then eval zones / hints (CPU)
    need_code
    envs/sim/bin/python -P -u "$code/realook_carft.py" eval-mesh "${paths[@]}"
    py eval-hints
    ;;
  encode)
    need_code
    py encode --shard "${2:?shard}" --shards "${3:?shards}"
    ;;
  memtest)  # synthetic 832 latents (shapes of the real cache), the real trainer and warm start: time + memory
    need_code
    mt="$root/memtest"
    rm -rf "$mt"
    mkdir -p "$mt/cache"
    .venv/bin/python -P - "$mt/cache" <<'PY'
import sys, torch
from pathlib import Path
g = torch.Generator().manual_seed(0)
for n in range(50):
    torch.save({"x0": torch.randn(1, 16, 5, 60, 104, generator=g).to(torch.bfloat16),
                "context": torch.randn(1, 96, 5, 60, 104, generator=g).to(torch.bfloat16),
                "weight": torch.ones(1, 1, 5, 60, 104), "meta": {"synthetic": True}}, Path(sys.argv[1]) / f"m{n:03d}.pt")
PY
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    .venv/bin/python -P -u "$code/train_vace_sim.py" train --aligned-sim runs/vace_aligned/sim --photo-cache "$mt/cache" \
      --bind-cache-content --train-wh 832x480 --init-checkpoint "$init" --lr 3e-5 --warmup 100 --grad-accum 4 \
      --revision "$rev" --save_every 1000 --skip-previews --out "$mt/fit" --steps 20
    ;;
  train)
    need_code
    py cache-check
    shopt -s nullglob
    steps="${2:?steps}"
    latest_step() { local c=("$fit"/checkpoint-*.pt); (( ${#c[@]} )) || { echo 0; return; }
                    c=${c[-1]##*/checkpoint-}; echo $((10#${c%.pt})); }
    ckpts=("$fit"/checkpoint-*.pt)
    resume=()
    (( ${#ckpts[@]} )) && resume=(--checkpoint "${ckpts[-1]}")
    from=$(latest_step)
    echo "train: start at step $from of $steps (restart ${SLURM_RESTART_COUNT:-0}) $(date -u +%FT%TZ)"
    .venv/bin/python -P -u "$code/train_vace_sim.py" train "${train_args[@]}" "${resume[@]}" --out "$fit" \
      --steps "$steps" &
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
      local id
      if id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 \
              -J mrv-realook-carft832-train --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=64G --time=12:00:00 \
              --requeue --open-mode=append slurm/realook_carft832.sh train "$steps"); then
        id=${id%%;*}
        printf '%s\t%s\t%s\t%s\n' "continue-$SLURM_JOB_ID" "$(date -u +%FT%TZ)" mrv-realook-carft832-train "$id" \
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
  eval)
    need_code
    step="$((10#${2:?step}))"
    py eval --step "$step" &
    pid=$!
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "eval interrupted" >&2; exit 75' USR1
    wait "$pid"
    ;;
  *) echo "usage: $0 selftest|submit prep|memtest|train STEPS|eval STEP|cancel" >&2; exit 2 ;;
esac
