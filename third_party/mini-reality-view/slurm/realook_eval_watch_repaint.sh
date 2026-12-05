#!/bin/bash
# Login-host watcher: one eval job per (checkpoint step, dev drive) of the real-look fit.
# A drive is marked only after its sbatch succeeds; failed jobs are resubmitted once; exits after training ends.
cd ~/mini-reality-view
fit=runs/realook/fit-repaint5e5
train_job=${1:?training job id}
marks=runs/realook/eval-marks-repaint
mkdir -p "$marks"
exec 9>runs/realook/eval_watch_repaint.lock
flock -n 9 || { echo "another watcher is running"; exit 1; }
scan() {
  for ck in "$fit"/checkpoint-*.pt; do
    [ -e "$ck" ] || continue
    step=$(basename "$ck" .pt | sed "s/checkpoint-//")
    case $((10#$step)) in 250|500|1000|1500|2000|2500|3000) ;; *) continue ;; esac
    for s in scene-0285 scene-0396 scene-0234 scene-0468 scene-0043; do
      name=repaint5e5-$step-$s
      mark=$marks/$name
      if [ -s "$mark" ]; then
        job=$(tail -1 "$mark")
        state=$(sacct -j "$job" -X -n -o State 2>/dev/null | head -1 | tr -d " ")
        case "$state" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*)
          [ "$(wc -l < "$mark")" -ge 2 ] && continue  # retried once already
          ;;
          *) continue ;;
        esac
      fi
      # Slurm lets an inherited variable beat --export=NAME=, so set the environment on sbatch itself.
      job=$(env -u MRV_TEXT -u MRV_NEG -u MRV_CFG -u MRV_TEXT_REGION -u MRV_CACHE MRV_REPAINT=1 sbatch --parsable --export=ALL --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=2 --time=4:00:00 -J mrv-realook-eval \
            slurm/realook.sh eval "$name" "$ck" "$s") && echo "$job" >> "$mark" && echo "$(date -u +%H:%M) submitted $name $job"
    done
  done
}
finished() {  # only a terminal state from sacct counts; a failed query means keep watching
  case "$(sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | tr -d " ")" in
    COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*) return 0 ;; *) return 1 ;; esac
}
until finished "$train_job"; do scan; sleep 120; done
# Drain: keep retrying until every submitted eval reached a terminal state (Astra review).
for i in $(seq 1 120); do
  scan
  open=0
  for m in "$marks"/*; do [ -s "$m" ] && ! finished "$(tail -1 "$m")" && open=1; done
  [ $open -eq 0 ] && break
  sleep 120
done
scan
echo "$(date -u +%H:%M) training $train_job ended; watcher exiting"
