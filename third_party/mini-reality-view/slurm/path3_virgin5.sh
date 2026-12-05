#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=02:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$PWD/runs/path3_virgin5"
repo="$PWD"
frozen="$run/frozen"
empty="$PWD/runs/path3_empty_s2"
smoothed="$empty/unanchored-smooth/code"
mesh="$PWD/runs/path3_mesh_s2/code"
sealed="$PWD/runs/path3_s2/code-sealed"
export TMPDIR="$run/tmp" PATH3_ROOT="$run" PATH3_MESH_ROOT="$run"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$frozen:$smoothed:$empty/code-v2:$empty/code:$mesh/scripts:$mesh:$sealed/scripts:$sealed:$repo:$repo/scripts"
mkdir -p "$TMPDIR" "$run/poses" "$run/val-sealed"
python="$PWD/.venv/bin/python"

mapfile -t scenes < <(/usr/bin/python3 -c 'import json, sys; s=json.load(open(sys.argv[1])); assert s["status"] == "frozen" and len(s["scenes"]) == 5; print(*s["scenes"], sep="\n")' "$run/selection.json")
[[ ${#scenes[@]} == 5 ]]
mode="$1"
case "$mode" in
  manifest)
    exec 9>"$run/manifest.lock"
    flock -n 9
    if [[ ! -s "$run/split.json" ]]; then
      PYTHONPATH="$repo:$repo/scripts" "$python" "$repo/scripts/path3_manifest.py" --out "$run" --scenes "${scenes[@]}"
    fi
    /usr/bin/python3 -m path3_virgin5 preflight
    ;;
  controls)
    scene="${scenes[$SLURM_ARRAY_TASK_ID]}"
    printf '%s\n' "$scene" > "$run/$scene.txt"
    if [[ ! -f "$run/keys/$scene/DONE" ]]; then
      scenario=$(/usr/bin/python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["per_drive"][sys.argv[2]]["scenario_dir"])' "$run/split.json" "$scene")
      envs/sim/bin/python "$frozen/sim_render.py" "$scenario" data/nuscenes_full v1.0-trainval "$run" \
        --split val --view tpv --keys_only --dense --full_replay --only "$scene"
    fi
    if [[ ! -s "$run/$scene-boxes.json" ]]; then
      (
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate "$repo/envs/bev"
        cd bev/BEVFormer
        python "$frozen/bev_extract.py" --split val --scenes_file "$run/$scene.txt" \
          --fixed_calib --zero_canbus --no_prev --no_feats --workers 2 --out "$run" \
          --sweep_manifest "$run/stage1_manifest.json" --boxes_out "$run/$scene-boxes.json"
      )
    fi
    if [[ ! -s "$run/val-sealed/road/$scene/ready.json" ]]; then
      "$python" "$empty/code-v2/path3_control.py" --root "$run" --scenes "$run/$scene.txt" --road "$run/val-sealed/road"
    fi
    "$python" -m path3_virgin5 prepare "$scene"
    envs/sim/bin/python -m path3_virgin5 render "$scene"
    ;;
  model-a)
    exec bash "$frozen/path3_m1.sh" "$mode"
    ;;
  signed)
    test "$(sha1sum scripts/temporal_metrics.py | cut -c1-12)" = 764dd3ec95db
    test "$(sha256sum scripts/score_rgb.py | cut -d' ' -f1)" = a99309e3d39ae08f9bc8d567a3c318974f9b4bfd14638e2ccfeea52b714a6d7f
    "$python" -m path3_virgin5 prepare-baseline
    mkdir -p "$run/signed/data/sim"
    ln -sfnT "$repo/scripts" "$run/signed/scripts"
    ln -sfnT "$run/keys" "$run/signed/data/sim/keys_tpv10"
    cd "$run/signed"
    for pair in common-latents:model_a_signed unmasked-latents:model_a_unmasked_scene-0558; do
      signed="$run/${pair#*:}.json"
      if [[ ! -s "$signed" ]]; then
        "$python" scripts/score_rgb.py --from_lat "$run/${pair%:*}" --out "$signed.pending"
        mv "$signed.pending" "$signed"
      fi
    done
    ;;
  evaluate)
    scene="${scenes[$SLURM_ARRAY_TASK_ID]}"
    "$python" -m path3_virgin5 rollout "$scene"
    exec "$python" -m path3_virgin5 score "$scene"
    ;;
  merge)
    exec "$python" -m path3_virgin5 merge
    ;;
  *)
    exit 2
    ;;
esac
