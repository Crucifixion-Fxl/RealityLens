#!/bin/bash
# Live track, CausVid 3-step ego-in-control renders (scripts/live_egoctl.py) at native 832x480, joined windows, zero
# text, VACE x1.3, our car composited into the control as KEEP content. Modes (MODE below):
#   egoctl     the 03 Dec test: 4 arms (ego / no ego x noise 0 / 1) on scene-0234 + scene-0043 -> live_step1_egoctl
#   more       ego KEEP, seeds 0 + 1, checkpoint 03000, on more drives (default scene-0396,scene-0285,scene-0468)
#              -> live_egoctl_more, then the track report (scripts/live_tracks.py)
#   carft-ref  ego KEEP, seeds 0 + 1, checkpoint 03000 on scene-0234 + scene-0043 -> live_egoctl_carft (render only;
#              the carft job reuses these by identity)
#   carft      ego KEEP, seeds 0 + 1, carft832 checkpoint-00500 on the same drives, controls, ticks and noises
#              -> live_egoctl_carft, then the track report over the 03000 and carft arms
#
# Code on mlp: scripts_live3/{live_egoctl.py, live_step1.py, live_tracks.py} <- scripts/; slurm/realook_live3.sh.
# Baseline code (train_vace_sim.py, vace_aligned.py, realook_composite.py) is read from scripts_realook/.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_live3.sh selftest          CPU self-tests (tiny models, synthetic drives) with the cluster .venv
#   bash slurm/realook_live3.sh prefetch          detector weights into hf/torch + the CausVid hash record into each root
#   bash slurm/realook_live3.sh submit egoctl     the 03 Dec job
#   bash slurm/realook_live3.sh submit more [SCENES]   one job mrv-realook-live3-more (SCENES: comma-separated)
#   bash slurm/realook_live3.sh submit carft      three jobs: mrv-realook-live3-carftref (render 03000 now),
#       mrv-realook-live3-carftwait (CPU: waits for a complete fit-carft832/checkpoint-00500.pt) and
#       mrv-realook-live3-carft (afterok:wait, afterany:ref, --kill-on-invalid-dep=yes)
#   bash slurm/realook_live3.sh submit-report more [SCENES] | carft  score existing renders on GPU
#     Under the shared submission lock: refuses if squeue fails, if a job of the same name is queued or running, or if
#     the 16-job MRV cap would be exceeded. Ids go to runs/realook/live3_jobs.tsv.
#   bash slurm/realook_live3.sh cancel            scancel only this user's mrv-realook-live3* jobs
#   bash slurm/realook_live3.sh report MODE [SCENES]  rebuild that mode's report inside a GPU allocation
# Pull: rsync -a --timeout=60 mlp:mini-reality-view/runs/realook/live_egoctl_more/compare/ pulled/realook/live_egoctl_more/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-live3
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m scripts_live3)"
gres=gpu:h200_1g.18gb:1   # 1g slices live on saxa; 3g / full H200 are HALO's and never requested here
ledger=runs/realook/live3_jobs.tsv
carft_checkpoint=runs/realook/fit-carft832/checkpoint-00500.pt
ego_arms=c_cv3_zeros_s13_egoctl,c_cv3_zeros_s13_egoctl_n1
carft_arms=carft500_egoctl,carft500_egoctl_n1
carft_scenes=scene-0234,scene-0043
more_scenes_default=scene-0396,scene-0285,scene-0468
mkdir -p logs
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE

# mode [SCENES] -> root, render args, report command (empty = no report)
setup() {
  local mode=$1 scenes=${2:-}
  case "$mode" in
    egoctl) root=runs/realook/live_step1_egoctl; render=(); report=(egoctl report) ;;
    more) scenes=${scenes:-$more_scenes_default}; root=runs/realook/live_egoctl_more
          render=(--scenes "$scenes" --arms "$ego_arms"); report=(tracks --scenes "$scenes" --arms "$ego_arms") ;;
    carft-ref) root=runs/realook/live_egoctl_carft; render=(--scenes "$carft_scenes" --arms "$ego_arms"); report=() ;;
    carft) root=runs/realook/live_egoctl_carft; render=(--scenes "$carft_scenes" --arms "$carft_arms")
           report=(tracks --scenes "$carft_scenes" --arms "$ego_arms,$carft_arms") ;;
    *) echo "unknown mode $mode (egoctl|more|carft-ref|carft)" >&2; exit 2 ;;
  esac
  root="$(realpath -m "$root")"
  mkdir -p "$root/tmp"
  export TMPDIR="$root/tmp"
}
egoctl() { .venv/bin/python -u "$code/live_egoctl.py" "$1" "${render[@]}" --root "$root"; }
tracks() { .venv/bin/python -u "$code/live_tracks.py" "$@" --root "$root"; }

write_report() {
  if [[ "${report[0]:-}" == egoctl ]]; then egoctl report
  elif (( ${#report[@]} )); then tracks "${report[@]}"
  else echo "mode $mode has no report" >&2; exit 2
  fi
}

need_code() {
  for f in live_egoctl.py live_step1.py "$@"; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/*.py; fi
}

checkpoint_ready() {  # complete, loadable, step 500, 832x480 warm-started identity, file size stable for 30 s
  local f=$carft_checkpoint s1 s2
  [[ -s "$f" ]] || return 1
  s1=$(stat -c %s "$f"); sleep 30; s2=$(stat -c %s "$f" 2>/dev/null) || return 1
  [[ "$s1" == "$s2" ]] || return 1
  .venv/bin/python -I -c '
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
i = c["identity"]
assert c["step"] == 500, c["step"]
assert list(i["size"]) == [832, 480] and list(i["init_size"]) == [512, 288], i
assert len(c["lora"]) > 0
print("CHECKPOINT_OK", sys.argv[1], "step", c["step"], "size", list(i["size"]), "lora tensors", len(c["lora"]))
' "$f"
}

case "${1:-}" in
  selftest)
    need_code
    CUDA_VISIBLE_DEVICES= .venv/bin/python -u "$code/live_egoctl.py" self-test
    if [[ -s "$code/live_tracks.py" ]]; then CUDA_VISIBLE_DEVICES= .venv/bin/python -u "$code/live_tracks.py" self-test; fi
    ;;
  prefetch)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "prefetch on the login node" >&2; exit 2; }
    need_code
    for d in live_step1_egoctl live_egoctl_more live_egoctl_carft; do
      mkdir -p "runs/realook/$d"
      cp -p runs/realook/live_step1/causvid_verified.json "runs/realook/$d/causvid_verified.json"
    done
    HF_HUB_OFFLINE=0 .venv/bin/python -c '
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as W, fasterrcnn_resnet50_fpn_v2
fasterrcnn_resnet50_fpn_v2(weights=W.COCO_V1)
print("DETECTOR_CACHED", W.COCO_V1.url)'
    ;;
  submit|submit-report)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    what=${2:?submit egoctl|more [SCENES]|carft}
    action=$1
    case "$action:$what" in
      submit:egoctl) names=(mrv-realook-live3-egoctl); need_code ;;
      *:more|submit-report:carft) names=("mrv-realook-live3-$what"); need_code live_tracks.py ;;
      submit:carft) names=(mrv-realook-live3-carftref mrv-realook-live3-carftwait mrv-realook-live3-carft)
                    need_code live_tracks.py ;;
      *) echo "submit egoctl|more [SCENES]|carft, or submit-report more [SCENES]|carft" >&2; exit 2 ;;
    esac
    for d in live_step1_egoctl live_egoctl_more live_egoctl_carft; do
      [[ -s "runs/realook/$d/causvid_verified.json" ]] || { echo "run 'bash $0 prefetch' first" >&2; exit 2; }
    done
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    for n in "${names[@]}"; do
      if awk -v n="$n" '$2 == n {found = 1} END {exit !found}' <<< "$queue"; then
        echo "$n is already queued or running" >&2; exit 3
      fi
    done
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    (( used + ${#names[@]} <= 16 )) || { echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; }
    : >> "$ledger" || { echo "cannot write $ledger" >&2; exit 4; }
    sub() {  # NAME SBATCH-ARGS... -> id, recorded the moment sbatch accepts it
      local name=$1 id
      shift
      id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 -J "$name" "$@") || {
        echo "sbatch refused $name" >&2; return 4; }
      id=${id%%;*}
      printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$ledger"
      echo "$id"
    }
    gpu=(--gres="$gres" --cpus-per-task=6 --mem=64G --time=04:00:00)
    if [[ "$action" == submit-report ]]; then
      id=$(sub "${names[0]}" "${gpu[@]}" slurm/realook_live3.sh report "$what" "${3:-}")
      echo "SUBMITTED report $what $id"
      exit 0
    fi
    case "$what" in
      egoctl) echo "SUBMITTED egoctl $(sub mrv-realook-live3-egoctl "${gpu[@]}" slurm/realook_live3.sh run egoctl)" ;;
      more) echo "SUBMITTED more $(sub mrv-realook-live3-more "${gpu[@]}" slurm/realook_live3.sh run more "${3:-}")" ;;
      carft)
        ref=$(sub mrv-realook-live3-carftref "${gpu[@]}" slurm/realook_live3.sh run carft-ref)
        wait_id=$(sub mrv-realook-live3-carftwait --cpus-per-task=1 --mem=8G --time=10:00:00 \
          slurm/realook_live3.sh wait-checkpoint)
        main=$(sub mrv-realook-live3-carft "${gpu[@]}" --dependency="afterok:$wait_id,afterany:$ref" \
          --kill-on-invalid-dep=yes slurm/realook_live3.sh run carft)
        echo "SUBMITTED carft-ref $ref wait $wait_id carft $main"
        ;;
    esac
    ;;
  wait-checkpoint)  # a CPU job: exit 0 once the step-500 checkpoint is complete; 1 if training is gone without it
    train_listed() { local q; q=$(squeue -u "$USER" -h -o "%j") || return 0; grep -qx 'mrv-realook-carft832-train' <<< "$q"; }
    while true; do
      if checkpoint_ready; then exit 0; fi
      if ! train_listed && [[ ! -s "$carft_checkpoint" ]]; then
        sleep 300  # a requeue / continuation can leave a short gap in squeue
        if ! train_listed && [[ ! -s "$carft_checkpoint" ]]; then
          echo "carft832 training is not queued or running and $carft_checkpoint does not exist" >&2; exit 1
        fi
      fi
      echo "$(date -u +%FT%TZ) waiting for $carft_checkpoint"
      sleep 120
    done
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-live3/ {print $1}' | xargs -r scancel
    ;;
  run)
    mode=${2:?run MODE}
    setup "$mode" "${3:-}"
    if [[ "${report[0]:-}" == tracks ]]; then need_code live_tracks.py; else need_code; fi
    [[ "$mode" != carft ]] || checkpoint_ready
    nvidia-smi -L || true
    egoctl render &
    pid=$!
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "USR1: render stopped" >&2; exit 75' USR1
    status=0
    wait "$pid" || status=$?
    trap - USR1
    (( status == 0 )) || exit "$status"
    if (( ${#report[@]} )); then write_report; fi
    ;;
  report)
    mode=${2:?report MODE}
    setup "$mode" "${3:-}"
    if [[ "${report[0]:-}" == tracks ]]; then need_code live_tracks.py; else need_code; fi
    write_report
    ;;
  *) echo "usage: $0 selftest|prefetch|submit|submit-report|cancel|run|report|wait-checkpoint" >&2; exit 2 ;;
esac
