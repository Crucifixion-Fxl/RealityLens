#!/bin/bash
# Real-look car-clarity probe, Step 1 (scripts/realook_car_probe.py). Camera-only car + pedestrian masks (BEVFormer
# on causal six-camera rigs + our causal tracker), 3-zone VACE conditioning, five arms on the exact realook baseline
# settings
# (u3000 = runs/realook/fit-warm3e5/checkpoint-03000.pt, fixed A6000 noise, joined windows, stitched decode, ego paste).
#
# Code on mlp (upload by hand, nothing else is touched):
#   scripts_carprobe/realook_car_probe.py      <- scripts/realook_car_probe.py
#   scripts_carprobe/path3_mesh_control.py     <- scripts/path3_mesh_control.py (repo version: track_frames, matte_pass;
#                                                 mlp's scripts/ copy is older and stays untouched)
#   slurm/realook_car_probe.sh                 <- this file
# The baseline code (vace_aligned.py, train_vace_sim.py, ffgs_chase.py, realook_composite.py) is read from
# scripts_realook/, exactly as slurm/realook.sh eval does.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_car_probe.sh submit      chain: prep (2080 Ti) -> mesh (2080 Ti) -> render (A6000, + report)
#       Under an account-wide submission lock ($MRV_SUBMIT_LOCK, default ~/.cache/mrv-slurm-submit.lock; share it with
#       other mrv-* launchers): refuses if squeue fails, if any mrv-realook-carprobe-* job is queued or running, or if
#       fewer than 3 of the 16 Mini Reality View slots are free (the cap counts only $USER's jobs named mrv-*, every
#       directory, array tasks expanded; other projects on the shared account (dd-*, halo-*, srm-*, ...) do not count).
#       Every job this launcher submits is named mrv-realook-carprobe-*. Each accepted job id is appended to
#       runs/realook/car_probe/submitted_jobs.tsv at once; no blind retries.
#   bash slurm/realook_car_probe.sh selftest    CPU self-test with the cluster .venv
#   bash slurm/realook_car_probe.sh cancel      scancel only this user's mrv-realook-carprobe-* jobs
# Stages (run inside the jobs; also resubmittable one by one with the same sbatch flags as `submit`):
#   prep    causal manifest -> BEVFormer boxes (reused only when bound to the current manifest, extractor, checkpoint,
#           config and flags; unverified files are moved aside and re-extracted) -> tracks
#   mesh    Panda3D meshes in the FF-GS chase frame -> hints + alignment sheets
#   render  five arms (cached arms reused only with a matching identity; baseline parity vs the matched 0234
#           reference) -> report (exits nonzero unless every scene x arm and every report file verifies)
#   report  report only
# The redraw mask holds vehicles AND pedestrians by default (python default; "--no-pedestrians" for vehicles only).
# Optional env: MRV_PROBE_ARGS (extra flags for every python stage, e.g. "--box-dilate-px 6"; --bev-extractor is
#   refused there: set MRV_BEV_EXTRACTOR instead, so the file prep executes is the file provenance binds),
#   MRV_PROBE_ARMS (subset of: baseline b1_u3000_splat b2_base_splat c1_base_mesh3d c2_u3000_mesh3d).
# Pull: rsync -a mlp:mini-reality-view/runs/realook/car_probe/report/ pulled/realook/car_probe/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-carprobe
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
root="$(realpath -m runs/realook/car_probe)"
code="$PWD/scripts_carprobe"
mkdir -p "$root/tmp" logs
export TMPDIR="$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
# The baseline keep rule must not be changed by an inherited variable (the probe refuses these too).
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
read -r -a extra <<< "${MRV_PROBE_ARGS:-}"
for word in "${extra[@]}"; do
  # argparse also takes unique prefixes (--bev-e, --bev-ext=...), and the last occurrence wins.
  if [[ "$word" == --bev-e* ]]; then
    echo "MRV_PROBE_ARGS must not set --bev-extractor ('$word'): use MRV_BEV_EXTRACTOR," \
      "so prep runs and binds one file" >&2
    exit 2
  fi
done
arms=()
if [[ -n "${MRV_PROBE_ARMS:-}" ]]; then read -r -a arms <<< "--arms ${MRV_PROBE_ARMS}"; fi
scenes=(scene-0234 scene-0043)
# One resolved extractor path: the file prep executes is the file boxes-bind / boxes-check / tracks hash.
extractor="$(realpath -m "${MRV_BEV_EXTRACTOR:-scripts/bev_extract.py}")"
# The resolved extractor goes last, after the extra flags, so it always wins even if the refusal above were bypassed.
probe() {
  .venv/bin/python -u "$code/realook_car_probe.py" "$@" --root "$root" "${extra[@]}" --bev-extractor "$extractor"
}

references() {  # matched joined-window u3000 baselines already rendered on mlp (0234 is mandatory)
  reference=()
  for s in "${scenes[@]}"; do
    f="runs/realook/eval-warm3e5-03000-blend-scene-${s#scene-}/rgb/${s}_s0.pt"
    # 0234 is always passed, present or not: the probe refuses a missing or unmatched one unless
    # --allow-unmatched-reference is given in MRV_PROBE_ARGS. Other drives have no joined-window reference yet.
    if [[ "$s" == scene-0234 || -s "$f" ]]; then reference+=("$f"); fi
  done
}

need_code() {
  for f in realook_car_probe.py path3_mesh_control.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
}

case "${1:-}" in
  submit)
    need_code
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    if ! queue=$(squeue -u "$USER" -r -h -o "%i %j"); then
      echo "squeue failed: not submitting" >&2; exit 3
    fi
    if awk '$2 ~ /^mrv-realook-carprobe-/ {found = 1} END {exit !found}' <<< "$queue"; then
      echo "mrv-realook-carprobe-* jobs are already queued or running:" >&2
      awk '$2 ~ /^mrv-realook-carprobe-/' <<< "$queue" >&2
      exit 3
    fi
    # Owner's cap: at most 16 Mini Reality View jobs (names mrv-*) after this submit. The account is shared with
    # other projects, whose jobs do not count. -r above lists each array task on its own line.
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    need=3
    if (( used + need > 16 )); then
      echo "16-job MRV cap: $used mrv-* jobs of $USER queued/running (array tasks expanded), this chain needs $need" >&2
      exit 3
    fi
    ledger="$root/submitted_jobs.tsv"
    if ! { mkdir -p "$root" && : >> "$ledger" && [[ -w "$ledger" ]]; }; then
      echo "cannot write the job ledger $ledger: not submitting" >&2; exit 4
    fi
    chain="carprobe-$(date -u +%Y%m%dT%H%M%SZ)"
    submit_job() {  # NAME SBATCH-FLAGS...: prints the id; records it the moment sbatch accepts; never retries
      local name=$1 id
      shift
      if [[ "$name" != mrv-* ]]; then  # an unprefixed job would escape the MRV cap
        echo "refusing to submit '$name': MRV job names must start with mrv-" >&2
        return 4
      fi
      if ! id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 -J "$name" "$@"); then
        echo "sbatch refused $name; ids already accepted for $chain are in $ledger (bash slurm/realook_car_probe.sh cancel)" >&2
        return 4
      fi
      id=${id%%;*}
      if ! printf '%s\t%s\t%s\t%s\n' "$chain" "$(date -u +%FT%TZ)" "$name" "$id" >> "$ledger"; then
        echo "ACCEPTED job $id ($name, chain $chain) but failed to write the ledger $ledger: stopping before dependants" >&2
        return 4
      fi
      echo "$id"
    }
    prep=$(submit_job mrv-realook-carprobe-prep --gres=gpu:nvidia_geforce_rtx_2080_ti:1 \
      --cpus-per-task=4 --mem=48G --time=02:00:00 slurm/realook_car_probe.sh prep)
    mesh=$(submit_job mrv-realook-carprobe-mesh --dependency=afterok:"$prep" \
      --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --cpus-per-task=2 --mem=24G --time=01:30:00 slurm/realook_car_probe.sh mesh)
    render=$(submit_job mrv-realook-carprobe-render --dependency=afterok:"$mesh" \
      --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=4 --mem=64G --time=04:00:00 slurm/realook_car_probe.sh render)
    echo "SUBMITTED $chain prep=$prep mesh=$mesh render=$render (ledger $ledger)"
    ;;
  selftest)
    need_code
    .venv/bin/python -u "$code/realook_car_probe.py" self-test
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-carprobe-/ {print $1}' | xargs -r scancel
    ;;
  prep)
    need_code
    probe self-test
    probe manifest
    status=$(probe boxes-check)
    echo "$status"
    unverified=()
    while read -r tag scene _; do
      if [[ "$tag" == BOXES_UNVERIFIED ]]; then unverified+=("$scene"); fi
    done <<< "$status"
    if (( ${#unverified[@]} )); then
      # Never reuse boxes that are not bound to this manifest / extractor / checkpoint / config / flags: move them
      # aside and extract again. Camera-only BEVFormer on each tick's six causal exposures: fixed rig calibration
      # (no recorded ego poses), zeroed CAN bus, no previous BEV (single frame), boxes only (train split drives).
      stale="$root/boxes/unverified-$(date -u +%Y%m%dT%H%M%SZ)"
      mkdir -p "$stale"
      for s in "${unverified[@]}"; do
        for f in "$root/boxes/$s-boxes.json" "$root/boxes/$s-boxes.provenance.json"; do
          if [[ -e "$f" ]]; then mv "$f" "$stale/"; fi
        done
      done
      printf '%s\n' "${unverified[@]}" > "$root/bev_scenes.txt"
      line=$(probe bev-args)
      read -r -a bevargs <<< "$line"
      (
        set +u
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate "$PWD/envs/bev"
        set -u
        export PYTHONPATH="$PWD"
        cd bev/BEVFormer
        python "$extractor" "${bevargs[@]}" --scenes_file "$root/bev_scenes.txt" --workers 2 \
          --out "$root/boxes" --boxes_out "$root/boxes"
      )
      probe boxes-bind --scenes "${unverified[@]}"
    fi
    probe tracks  # refuses any scene whose boxes are not verified
    ;;
  mesh)
    need_code
    envs/sim/bin/python -u "$code/realook_car_probe.py" mesh --root "$root" "${extra[@]}"
    probe hints
    ;;
  render)
    need_code
    references
    .venv/bin/python -u "$code/realook_car_probe.py" render --root "$root" "${arms[@]}" \
      --reference "${reference[@]}" "${extra[@]}" &
    pid=$!
    # Time limit: let the sampler stop, reap it, and fail the job; an interrupted chain is never a success.
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "render interrupted by USR1: failing the job" >&2; exit 75' USR1
    wait "$pid"
    trap - USR1
    probe report "${arms[@]}" --reference "${reference[@]}"
    ;;
  report)
    need_code
    references
    probe report "${arms[@]}" --reference "${reference[@]}"
    ;;
  *) echo "usage: $0 submit|selftest|cancel|prep|mesh|render|report" >&2; exit 2 ;;
esac
