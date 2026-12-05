#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/mini-reality-view"
root="${PATH3_ROOT:-runs/path3_m1}"
root="$(realpath "$root")"
export PYTHONPATH="$PWD" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TMPDIR="$root/tmp" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$TMPDIR"
python="$PWD/.venv/bin/python"

case "$1" in
  bev)
    scene="$2"
    split=val
    scenes_file="$root/$scene.txt"
    boxes_out="$root/$scene-boxes.json"
    extra=()
    if [[ "${3:-}" == train ]]; then
      split=train
      exec 9>"$root/$scene.lock"
      flock -n 9
      assigned="$root/$scene.txt"
      scenes_file="$TMPDIR/$scene-pending.txt"
      "$python" scripts/path3_train_manifest.py check "$root" "$assigned" > "$scenes_file"
      [[ -s "$scenes_file" ]] || exit 0
      boxes_out="$root"
      extra+=(--boxes_per_scene)
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    else
      printf '%s\n' "$scene" > "$scenes_file"
    fi
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "$PWD/envs/bev"
    cd bev/BEVFormer
    python ../../scripts/bev_extract.py --split "$split" --scenes_file "$scenes_file" \
      --fixed_calib --zero_canbus --no_prev --no_feats --workers 2 --out "$root" \
      --sweep_manifest "$root/stage1_manifest.json" --boxes_out "$boxes_out" "${extra[@]}"
    if [[ "$split" == train ]]; then
      cd ../..
      "$python" scripts/path3_train_manifest.py check "$root" "$assigned" > "$scenes_file"
      [[ ! -s "$scenes_file" ]]
    fi
    ;;
  control)
    "$python" scripts/path3_control.py --root "$root" --scene "$2" --boxes "$root/$2-boxes.json"
    ;;
  judge)
    "$python" scripts/path3_judge.py --root "$root" --scene "$2"
    ;;
  evaluate)
    "$python" scripts/path3_control.py --root "$root" --scene "$2" --boxes "$root/$2-boxes.json"
    "$python" scripts/path3_judge.py --root "$root" --scene "$2"
    ;;
  model-a)
    "$python" scripts/temporal_encode.py --manifest "$root/model_a_manifest.json" \
      --out "$root/a-inputs" --inputs_only --image_workers 4
    "$python" scripts/temporal_rollout.py --ckpt runs/longA/ckpt_20000.pt --method independent \
      --split dev --lists "$root/model_a_lists.json" --enc "$root/a-inputs" \
      --seeds 0 --fp16 --batch 5 --out "$root/a-latents"
    ;;
  signed)
    test "$(sha1sum scripts/temporal_metrics.py | cut -c1-12)" = 764dd3ec95db
    test "$(sha256sum scripts/score_rgb.py | cut -d' ' -f1)" = a99309e3d39ae08f9bc8d567a3c318974f9b4bfd14638e2ccfeea52b714a6d7f
    mkdir -p "$root/signed/data/sim"
    ln -sfnT "$PWD/scripts" "$root/signed/scripts"
    ln -sfnT "$root/keys" "$root/signed/data/sim/keys_tpv10"
    cd "$root/signed"
    "$python" scripts/score_rgb.py --from_lat "$root/a-latents" --out "$root/model_a_signed.json"
    ;;
  panels)
    "$python" scripts/path3_panels.py --root "$root" --scene "$2"
    ;;
  *) exit 2 ;;
esac
