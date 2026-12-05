#!/bin/bash
# Real-look sharpness rank 1 (council/PLAN-realook-sharpness.md): native 832x480 splat controls + 832x480 VACE.
# Same checkpoint (fit-warm3e5 update 3000, keep conditioning), --blend-windows stitched decode, fixed noise, 4 drives.
# Every arm uses fresh CAMERA-ONLY controls (fixed rig calibration, no ego_pose; ffgs_chase.py) exported here, never the
# old ego_pose-compensated runs/realook/ffgs-clean. One output folder per (arm, drive):
#   base512      512x288 control -> 512x288 VACE (noise_seed0_a6000.pt)              shown x1.625 at display time
#   upscaled832  512x288 control letterboxed into the 832x480 camera -> 832x480 VACE (noise_seed0_832x480.pt)
#   native832    832x480 control (--chase-wh 832x480) -> 832x480 VACE (noise_seed0_832x480.pt)
# Camera at 832x480: same pose, 60 deg HFOV, square pixels, fx = fy = 720.533, (cx, cy) = (416, 240) (mrv/chase_wh.py).
#
# Manifest (regenerate after any change, from the repo root on the dev machine; scripts/ deploy to scripts_realook/):
#   F="ffgs_chase vace_aligned train_vace_sim realook_composite realook_compare path3_mesh_control"
#   (for f in $F; do shasum -a 256 scripts/$f.py; done; shasum -a 256 mrv/chase_wh.py slurm/realook_832.sh) |
#     sed 's#  scripts/#  scripts_realook/#' > slurm/realook_832.sha256
# Login host, after copying the reviewed files to the paths in slurm/realook_832.sha256 (checked by SHA-256):
#   bash slurm/realook_832.sh submit --pilot-one-drive   ffgs + sprite + eval scene-0234 (3 jobs): check 832 VRAM first
#   bash slurm/realook_832.sh submit-rest                after a verified pilot: 3 more evals + compare (4 jobs)
#   bash slurm/realook_832.sh submit                     the whole chain (7 jobs); other drives wait on the pilot drive
# Job modes (submitted by the above): ffgs | sprite | eval SCENE | compare
# Results: runs/realook/native832/compare/ -> pulled/realook/native832/:
#   rsync -a mlp:mini-reality-view/runs/realook/native832/compare/ pulled/realook/native832/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-832
#SBATCH --time=4:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
run=runs/realook
out=$run/native832
code=scripts_realook
wh=832x480
ffgs512=$out/ffgs-512x288
ffgs832=$out/ffgs-$wh
noise512=$run/noise_seed0_a6000.pt
noise832=$run/noise_seed0_$wh.pt
sprite_old=$run/composite/sprite.npz  # in use today (key camera, 0.537 m higher): reported against, never used here
sprite512=$out/sprite_512x288.npz
sprite832=$out/sprite_$wh.npz
# Written only when the sprite regression and Panda lens checks pass; it holds the sprites' SHA-256, so re-rendered
# sprites invalidate an older stamp.
sprite_stamp=$out/sprite_check.json
ckpt=$run/fit-warm3e5/checkpoint-03000.pt
rev=ec4d2cb062b548996b179d493fdd05340de702a1
manifest=slurm/realook_832.sha256
scenes=(scene-0234 scene-0043 scene-0396 scene-0285)
pilot=scene-0234
arms=(base512 upscaled832 native832)
cap=16
mkdir -p "$out/tmp" logs
export TMPDIR="$PWD/$out/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/$code:$PWD/scripts:$PWD"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
# Keep conditioning with the default keep rule: nothing inherited from other real-look experiments.
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_CACHE MRV_DRIVES

# The deployed code must be exactly the reviewed code, at submit time and again when each job starts.
sha256sum --quiet -c "$manifest" || { echo "deployed files differ from $manifest" >&2; exit 1; }

child=
# A pre-timeout USR1 stops the child cooperatively, but the job then exits NONZERO so afterok never fires on
# missing drives or arms. Rerun the job to resume: finished outputs are reused only if their identity matches.
trap 'echo "USR1: stopping early" >&2; [[ -n "$child" ]] && kill -USR1 "$child" 2>/dev/null; wait "$child" || true; exit 99' USR1
run_child() {
  "$@" &
  child=$!
  wait "$child"
  child=
}

verify_controls() {  # all four drives, camera-only geometry, the right size
  .venv/bin/python - "$1" "$2" "${scenes[@]}" <<'EOF'
import json, sys
from pathlib import Path
import torch
folder, wh, scenes = Path(sys.argv[1]), [int(v) for v in sys.argv[2].split("x")], sys.argv[3:]
timing = json.loads((folder / "timing.json").read_text())
assert timing.get("geometry_mode") == "fixed_rig_camera_only", timing.get("geometry_mode")
assert timing.get("chase_wh") == wh and timing["crop_top"] == 0 and timing["clean"], folder
for scene in scenes:
    assert scene in timing["drives"], f"{folder}: {scene} missing"
    saved = torch.load(folder / "rgb" / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
    assert saved["geometry_mode"] == "fixed_rig_camera_only" and saved["chase_wh"] == wh, scene
    n = len(saved["ticks"])
    assert tuple(saved["rgb"].shape) == (n, 3, wh[1], wh[0]) and tuple(saved["alpha"].shape) == (n, wh[1], wh[0])
    print(f"CONTROL_OK {folder} {scene} rig={saved['rig_sha256'][:12]} "
          f"coverage={timing['drives'][scene]['coverage_ge_0p10']:.4f}")
EOF
}

arm_args() {  # arm -> train_vace_sim.py arguments
  case "$1" in
    base512) echo "--ffgs-control $ffgs512 --noise-file $noise512" ;;
    upscaled832) echo "--ffgs-control $ffgs512 --render-wh $wh --control-mode upscaled512 --noise-file $noise832" ;;
    native832) echo "--ffgs-control $ffgs832 --render-wh $wh --control-mode native --noise-file $noise832" ;;
  esac
}
arm_verify() {  # arm scene -> vace_aligned.py --verify arguments, including today's inputs (stale renders fail)
  local common="--expect-checkpoint $ckpt --expect-revision $rev --seed 0 --expect-steps 24"
  case "$1" in
    base512) echo "$out/eval-$1-$2 $2 512x288 native --expect-control $ffgs512 --expect-noise $noise512 $common" ;;
    upscaled832) echo "$out/eval-$1-$2 $2 $wh upscaled512 --expect-control $ffgs512 --expect-noise $noise832 $common" ;;
    native832) echo "$out/eval-$1-$2 $2 $wh native --expect-control $ffgs832 --expect-noise $noise832 $common" ;;
  esac
}
verify_peak() {  # the pilot's 832 renders finished on the GPU and recorded their peak memory
  .venv/bin/python - "$@" <<'EOF'
import json, sys
for path in sys.argv[1:]:
    try:
        peak = json.load(open(path))
    except FileNotFoundError:
        sys.exit(f"missing {path}: no pilot peak recorded, not releasing")
    assert not peak["stopped"] and peak["render_wh"] == [832, 480], path
    assert peak.get("rendered_frames", 0) > 0, f"{path}: not from a run that sampled frames"
    assert 0 < peak["reserved_gib"] < peak["total_gib"], path
    print(f"PILOT_PEAK {path} reserved={peak['reserved_gib']:.2f}/{peak['total_gib']:.1f} GiB on {peak['device']}")
EOF
}

case "${1:-}" in
  ffgs)  # 2080 Ti: camera-only 512x288 and 832x480 controls, then the 832 noise
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    .venv/bin/python -m mrv.chase_wh
    .venv/bin/python "$code/ffgs_chase.py" --self-test
    .venv/bin/python "$code/vace_aligned.py" --self-test
    df=ext/DrivingForward/.venv/bin/python
    for size in 512x288 $wh; do
      "$df" "$code/ffgs_chase.py" --scene "$pilot" --tick 90 --clean --alpha --chase-wh "$size" \
        --out "$out/ffgs-smoke-$size"  # one tick: render works, peak memory and coverage at each size
      folder=$out/ffgs-$size
      if [[ -f "$folder/timing.json" ]] && verify_controls "$folder" "$size"; then
        echo "FFGS_EXISTS $folder"
        continue
      fi
      [[ -e "$folder" ]] && { echo "refusing to overwrite incomplete $folder; move it aside" >&2; exit 1; }
      run_child "$df" "$code/ffgs_chase.py" --out "$folder" --full-alpha --clean --chase-wh "$size" \
        --require-drives "${scenes[@]}"
      verify_controls "$folder" "$size"
    done
    .venv/bin/python "$code/vace_aligned.py" --make-noise "$wh" --seed 0 --out "$noise832"
    ;;
  sprite)  # MetaDrive env: our car alone in the splat chase camera (2.4 m above the road) at both sizes
    for size in 512x288 $wh; do
      envs/sim/bin/python "$code/path3_mesh_control.py" ego-sprite --wh "$size" --out "$out/sprite"
      .venv/bin/python "$code/realook_composite.py" sprite "$out/sprite/ego_$size.png" \
        "$out/sprite/ego_$size.matte.png" "$out/sprite_$size.npz" --ego "$out/sprite/ego_$size.json"
    done
    .venv/bin/python -m mrv.chase_wh
    .venv/bin/python "$code/realook_composite.py" self-test
    # Regression: the native 832 sprite is the 512 sprite's car, same place, after the letterbox (IoU >= 0.90, <= 1 px).
    .venv/bin/python "$code/realook_composite.py" check "$sprite832" "$sprite512" --stamp "$sprite_stamp" \
      --lens "$out/sprite/ego_512x288.json" "$out/sprite/ego_$wh.json"
    # Report only: today's sprite came from the key camera 0.537 m higher, so it is expected to differ.
    .venv/bin/python "$code/realook_composite.py" check "$sprite512" "$sprite_old" || echo "OLD_SPRITE_DIFFERS (expected)"
    ;;
  eval)  # A6000: three arms for one drive, same checkpoint and window rule; every arm verified before exit 0
    scene="${2:?scene}"
    [[ " ${scenes[*]} " == *" $scene "* ]] || { echo "unknown drive $scene" >&2; exit 2; }
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    verify_controls "$ffgs512" 512x288 >/dev/null
    verify_controls "$ffgs832" "$wh" >/dev/null
    export MRV_DRIVES="$scene"
    common=(render --aligned-sim runs/vace_aligned/sim --first 22 --seed 0 --revision "$rev" --checkpoint "$ckpt"
            --blend-windows --camera-only-control)
    for arm in "${arms[@]}"; do
      echo "EVAL_ARM $arm $scene $(date -u +%H:%M:%S)"
      # shellcheck disable=SC2046
      run_child .venv/bin/python -u "$code/train_vace_sim.py" "${common[@]}" $(arm_args "$arm") \
        --out "$out/eval-$arm-$scene"
    done
    for arm in "${arms[@]}"; do
      # shellcheck disable=SC2046
      .venv/bin/python "$code/vace_aligned.py" --verify $(arm_verify "$arm" "$scene")
    done
    ;;
  compare)  # our car per size, then side-by-side MP4s and detail crops
    .venv/bin/python "$code/realook_composite.py" verify-stamp "$sprite_stamp"
    for scene in "${scenes[@]}"; do
      for arm in "${arms[@]}"; do
        # shellcheck disable=SC2046
        .venv/bin/python "$code/vace_aligned.py" --verify $(arm_verify "$arm" "$scene")
      done
    done
    for arm in "${arms[@]}"; do
      panels="$out/panels-$arm"
      mkdir -p "$panels"
      for scene in "${scenes[@]}"; do
        ln -sfn "$PWD/$out/eval-$arm-$scene/panels/$scene.mp4" "$panels/$scene.mp4"
      done
      sprite=$sprite832
      [[ "$arm" == base512 ]] && sprite=$sprite512
      .venv/bin/python "$code/realook_composite.py" video "$sprite" "$panels" "$out/composite-$arm"
    done
    raw=()
    for arm in "${arms[@]}"; do raw+=(--raw "$arm=$out/eval-$arm-{scene}" --arm "$arm=$out/composite-$arm"); done
    .venv/bin/python "$code/realook_compare.py" --scenes "${scenes[@]}" --out "$out/compare" --blind "${raw[@]}"
    .venv/bin/python - "$out" "${scenes[@]}" <<'EOF'
import json, sys
from pathlib import Path
out, scenes = Path(sys.argv[1]), sys.argv[2:]
rows = {}
for arm in ("base512", "upscaled832", "native832"):
    for scene in scenes:
        rows[f"{arm} {scene}"] = json.loads((out / f"eval-{arm}-{scene}" / "timing.json").read_text())[scene]
(out / "compare" / "timing.json").write_text(json.dumps(rows, indent=2) + "\n")
for name, row in rows.items():
    print(f"TIMING {name} s/frame={row['seconds_per_accepted_frame']:.3f} windows={row['windows']}")
EOF
    cp "$out/provenance.json" "$out/compare/" 2>/dev/null || true
    ;;
  submit|submit-rest)  # login host only
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit runs on the login host" >&2; exit 2; }
    mode=$1
    pilot_only=0
    [[ "${2:-}" == --pilot-one-drive ]] && pilot_only=1
    [[ "$mode" == submit-rest && $pilot_only == 1 ]] && { echo "submit-rest has no --pilot-one-drive" >&2; exit 2; }
    # One lock for every checkout and launcher of this user: same variable and default as realook_car_probe.sh.
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -n 9 || { echo "another Slurm submission holds $lock" >&2; exit 1; }
    for path in "$ckpt" "$noise512" "$sprite_old"; do
      [[ -f "$path" ]] || { echo "missing $path" >&2; exit 1; }
    done
    if ! jobs_now=$(squeue -u "$USER" -r -h -o "%i %j"); then
      echo "squeue failed: not submitting" >&2; exit 1
    fi
    if grep -q ' mrv-realook-832-' <<<"$jobs_now"; then
      echo "mrv-realook-832-* jobs are already queued" >&2; exit 1
    fi
    # The cap is on Mini Reality View jobs only (names mrv-*): this account is shared with other projects, whose
    # jobs do not count. squeue -r lists every array task on its own line, so array tasks count one each.
    queued=$(grep -cE '^[^ ]+ +mrv-' <<<"$jobs_now" || true)
    rest=("${scenes[@]:1}")
    if [[ "$mode" == submit-rest ]]; then
      need=$(( ${#rest[@]} + 1 ))
      for arm in "${arms[@]}"; do  # the pilot drive must be complete before the rest is released
        # shellcheck disable=SC2046
        .venv/bin/python "$code/vace_aligned.py" --verify $(arm_verify "$arm" "$pilot")
      done
      .venv/bin/python "$code/realook_composite.py" verify-stamp "$sprite_stamp"
      verify_peak "$out/eval-upscaled832-$pilot/peak_memory.json" "$out/eval-native832-$pilot/peak_memory.json"
    elif (( pilot_only )); then
      need=3
    else
      need=$(( 3 + ${#rest[@]} + 1 ))
    fi
    if (( queued + need > cap )); then  # at most cap (16) mrv-* jobs once these are submitted
      echo "$cap-job MRV cap: $queued mrv-* jobs queued for $USER, this needs $need (at most $cap)" >&2; exit 1
    fi
    s() {  # sbatch options -> job id, running this script with ARGS. No retries: an ambiguous receipt must be
      # reconciled by hand, never resubmitted blindly (it could duplicate jobs past the cap).
      sbatch --parsable --export=ALL --partition=Teaching "$@" slurm/realook_832.sh "${ARGS[@]}"
    }
    t2080=--gres=gpu:nvidia_geforce_rtx_2080_ti:1
    ta6000=--gres=gpu:nvidia_rtx_a6000:1
    ids=()
    if [[ "$mode" == submit ]]; then
      ARGS=(ffgs);   ffgs=$(s $t2080 --cpus-per-task=4 --mem=32G --time=3:00:00 -J mrv-realook-832-ffgs)
      ARGS=(sprite); sprite=$(s $t2080 --cpus-per-task=4 --mem=16G --time=1:00:00 -J mrv-realook-832-sprite)
      ARGS=(eval "$pilot")
      first=$(s $ta6000 --cpus-per-task=4 --mem=64G --time=3:00:00 -d "afterok:$ffgs" \
              -J "mrv-realook-832-eval-${pilot#scene-}")
      ids+=(ffgs="$ffgs" sprite="$sprite" "$pilot=$first")
      echo "SUBMITTED ffgs=$ffgs sprite=$sprite pilot=$first"
    fi
    if [[ "$mode" == submit-rest ]] || (( ! pilot_only )); then
      after=; [[ "$mode" == submit ]] && after="-d afterok:$first"
      evals=()
      for scene in "${rest[@]}"; do
        ARGS=(eval "$scene")
        # shellcheck disable=SC2086
        job=$(s $ta6000 --cpus-per-task=4 --mem=64G --time=3:00:00 $after -J "mrv-realook-832-eval-${scene#scene-}")
        evals+=("$job"); ids+=("$scene=$job")
      done
      deps=$(IFS=:; echo "${evals[*]}")
      [[ "$mode" == submit ]] && deps="$deps:$first:$sprite"
      ARGS=(compare); compare=$(s $t2080 --cpus-per-task=4 --mem=32G --time=1:00:00 -d "afterok:$deps" \
                                -J mrv-realook-832-compare)
      ids+=(compare="$compare")
      echo "SUBMITTED evals=${evals[*]} compare=$compare"
    fi
    label=$mode; (( pilot_only )) && label="$mode --pilot-one-drive"
    .venv/bin/python - "$out/provenance.json" "$label" "$manifest" "${ids[@]}" <<EOF
import hashlib, json, sys, time
from pathlib import Path
path, mode, manifest, ids = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
record = json.loads(path.read_text()) if path.exists() else {"submissions": []}
record.update(
    code_sha256=dict(line.split()[::-1] for line in Path(manifest).read_text().splitlines() if line.strip()),
    checkpoint="$ckpt", checkpoint_sha256=hashlib.sha256(Path("$ckpt").read_bytes()).hexdigest(), revision="$rev",
    controls={"512x288": "$ffgs512", "$wh": "$ffgs832"}, noise={"512x288": "$noise512", "$wh": "$noise832"},
    sprites={"512x288": "$sprite512", "$wh": "$sprite832"}, scenes="${scenes[*]}".split(), pilot="$pilot")
record["submissions"].append({"mode": mode, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "jobs": dict(item.split("=", 1) for item in ids)})
path.write_text(json.dumps(record, indent=2) + "\n")
print(f"PROVENANCE {path}")
EOF
    ;;
  *) echo "usage: $0 submit [--pilot-one-drive] | submit-rest | ffgs | sprite | eval SCENE | compare" >&2; exit 2 ;;
esac
