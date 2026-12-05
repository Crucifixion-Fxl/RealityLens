#!/bin/bash
# Login-host watcher for the 832x480 car-redraw fine-tune (carft832): one eval job (arms baseline / b1 / c2 at 832 on
# scene-0234 and scene-0043, then the side-by-side MP4s) per evaluated checkpoint as soon as it is saved: every 500
# steps and the final step (an eval is ~1 h on a 1g slice; a 500-step stretch trains ~2.3 h at 16.6 s/update).
#   Usage: nohup bash slurm/realook_carft832_watch.sh TRAIN_JOB_ID STEPS > runs/realook/carft832/watch.log 2>&1 &
# Ground truth is the submit ledger runs/realook/carft832/jobs.tsv (slurm/realook_carft832.sh writes each id the moment
# sbatch accepts it) plus squeue, never local marks: a restarted watcher sees every accepted eval and does not
# resubmit one that is queued, running or done.
# A step is DONE only when its latest eval job COMPLETED and eval/step-N/report/metrics.json names the sha256 of
# fit-carft832/checkpoint-N.pt. A failed eval (or a COMPLETED one without that report) is resubmitted once; a step
# that failed twice is EXHAUSTED, never success. At most $MRV_CARFT_EVALS (default 2) evals open at a time.
# Exit 0 only when training COMPLETED and every step 500..STEPS is DONE; otherwise exit 1 listing missing, open
# (drain poll timeout), exhausted and not-yet-evaluated steps. Exit 3 (CARFT_WATCH_PREP_FAILED) as soon as a prep job
# submitted with the train job (same ledger stamp: zones / mesh / encode-*) ends in anything but COMPLETED, or the
# train job is stuck on DependencyNeverSatisfied: training would never start.
# The train job is followed through requeues (same id) and continuations (a newer mrv-realook-carft832-train row in the
# ledger after TRAIN_JOB_ID's row: slurm/realook_carft832.sh writes one when a USR1 requeue is refused).
cd ~/mini-reality-view || exit 2
train_job=${1:?training job id}
steps=${2:?final step}
every=500
root=runs/realook/carft832
fit=runs/realook/fit-carft832
eval_step() { local n=$((10#$1)); (( n % every == 0 || n == steps )); }
ledger=$root/jobs.tsv
mkdir -p "$root"
exec 8>"$root/watch.lock"
flock -n 8 || { echo "another carft832 watcher is running"; exit 1; }
state() { sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | tr -d " "; }
terminal() { case "$1" in COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*|PREEMPTED*|BOOT_FAIL*|DEADLINE*) return 0 ;; *) return 1 ;; esac; }
ids_for() { awk -F'\t' -v n="mrv-realook-carft832-eval-$1" '$3 == n {print $4}' "$ledger" 2>/dev/null; }
checkpoint_sha() {  # cached by size + mtime in $root/watch-sha/STEP (status runs in subshells; no shell state)
  local f="$fit/checkpoint-$1.pt" c="$root/watch-sha/$1" key
  key=$(stat -c '%s %Y' "$f" 2>/dev/null) || return 1
  if [[ ! -s "$c" || "$(head -1 "$c")" != "$key" ]]; then
    mkdir -p "$root/watch-sha"
    { echo "$key"; sha256sum "$f" | cut -d' ' -f1; } > "$c.tmp" && mv "$c.tmp" "$c" || return 1
  fi
  sed -n 2p "$c"
}
report_ok() {  # the step's report exists and was made from exactly this checkpoint
  local step=$1 want got
  [[ -s "$root/eval/step-$step/report/metrics.json" ]] || return 1
  want=$(checkpoint_sha "$step") || return 1
  got=$(.venv/bin/python -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' \
        "$root/eval/step-$step/report/metrics.json" 2>/dev/null)
  [[ -n "$want" && "$got" == "$want" ]]
}
queue=""
refresh_queue() { queue=$(squeue -u "$USER" -h -o "%j" 2>/dev/null) || queue="SQUEUE_FAILED"; }
status() {  # STEP -> todo | open | done | retry | exhausted
  local step=$1 ids last st
  [[ "$queue" == SQUEUE_FAILED ]] && { echo open; return; }  # never submit blind
  grep -qx "mrv-realook-carft832-eval-$step" <<< "$queue" && { echo open; return; }  # in squeue, ledger or not
  mapfile -t ids < <(ids_for "$step")
  (( ${#ids[@]} )) || { echo todo; return; }
  last=${ids[-1]}
  st=$(state "$last")
  terminal "$st" || { echo open; return; }
  if [[ "$st" == COMPLETED* ]] && report_ok "$step"; then echo done; return; fi
  (( ${#ids[@]} >= 2 )) && echo exhausted || echo retry
}
saved_steps() {
  local ck step
  for ck in "$fit"/checkpoint-*.pt; do
    [[ -e "$ck" ]] || continue
    step=$(basename "$ck" .pt); step=${step#checkpoint-}
    eval_step "$step" && echo "$step"
  done
}
scan() {  # submit todo / retry steps while fewer than MRV_CARFT_EVALS are open; prints nothing when idle
  local step st open=0 out
  refresh_queue
  declare -A now=()
  for step in $(saved_steps); do now[$step]=$(status "$step"); [[ "${now[$step]}" == open ]] && open=$((open + 1)); done
  for step in $(saved_steps); do
    [[ "${now[$step]}" == todo || "${now[$step]}" == retry ]] || continue
    (( open < ${MRV_CARFT_EVALS:-2} )) || return 0
    if out=$(bash slurm/realook_carft832.sh submit eval "$step" 2>&1); then
      echo "$(date -u +%FT%TZ) ${now[$step]} $out"
      open=$((open + 1))
    else
      echo "$(date -u +%FT%TZ) submit eval $step refused: $out"
      open=$((open + 1))  # do not hammer sbatch; the next poll re-reads ledger + squeue
    fi
  done
}
current_train() {  # the newest mrv-realook-carft832-train id at or after TRAIN_JOB_ID's ledger row (else TRAIN_JOB_ID)
  awk -F'\t' -v id="$1" '$3 == "mrv-realook-carft832-train" { if ($4 == id) seen = 1; if (seen) last = $4 }
    END { print (last ? last : id) }' "$ledger" 2>/dev/null || echo "$1"
}
prep_failed() {  # prints "NAME ID STATE" of the first failed predecessor; returns 1 when none
  local stamp name id st
  stamp=$(awk -F'\t' -v id="$1" '$4 == id {print $1; exit}' "$ledger" 2>/dev/null)
  if [[ -n "$stamp" ]]; then
    while IFS=$'\t' read -r name id; do
      st=$(state "$id")
      if terminal "$st" && [[ "$st" != COMPLETED* ]]; then echo "$name $id $st"; return 0; fi
    done < <(awk -F'\t' -v s="$stamp" '$1 == s && $3 ~ /^mrv-realook-carft832-(zones|mesh|encode)/ {print $3 "\t" $4}' "$ledger")
  fi
  [[ "$(squeue -j "$1" -h -o %r 2>/dev/null)" == *DependencyNeverSatisfied* ]] && { echo "dependency $1 DependencyNeverSatisfied"; return 0; }
  return 1
}
echo "$(date -u +%FT%TZ) watching train $train_job, evals every $every and at $steps; ledger $ledger"
while :; do
  now_train=$(current_train "$train_job")
  [[ "$now_train" != "$train_job" ]] && { echo "$(date -u +%FT%TZ) following continuation $now_train (was $train_job)"; train_job=$now_train; }
  terminal "$(state "$train_job")" && break
  if failed=$(prep_failed "$train_job"); then
    echo "$(date -u +%FT%TZ) CARFT_WATCH_PREP_FAILED $failed: train $train_job will never start; fix and resubmit"
    exit 3
  fi
  scan
  sleep 180
done
train_state=$(state "$train_job")
echo "$(date -u +%FT%TZ) training $train_job ended: $train_state"
drained=0
for _ in $(seq 1 "${MRV_CARFT_DRAIN_POLLS:-200}"); do
  scan
  refresh_queue
  pending=0
  for step in $(saved_steps); do
    case "$(status "$step")" in todo|retry|open) pending=1 ;; esac
  done
  (( pending )) || { drained=1; break; }
  sleep 180
done
refresh_queue
problems=()
for n in $(seq 500 500 "$steps"); do
  eval_step "$n" || continue
  step=$(printf '%05d' "$n")
  if [[ ! -s "$fit/checkpoint-$step.pt" ]]; then problems+=("$step:no-checkpoint"); continue; fi
  st=$(status "$step")
  [[ "$st" == done ]] || problems+=("$step:$st")
done
(( drained )) || problems+=("drain-timeout")
[[ "$train_state" == COMPLETED* ]] || problems+=("train:$train_state")
if (( ${#problems[@]} )); then
  echo "$(date -u +%FT%TZ) CARFT_WATCH_INCOMPLETE ${problems[*]}"
  exit 1
fi
echo "$(date -u +%FT%TZ) CARFT_WATCH_DONE every evaluated step to $steps checked against its checkpoint sha256"
