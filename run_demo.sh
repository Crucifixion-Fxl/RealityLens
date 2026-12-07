#!/usr/bin/env bash
# Replay the retained AV2 reference drive in a fresh output directory.
# Modes:
#   realtime (default): Single-process 32+ FPS native 832x480 FP8 distilled 2-step CausVid + FastAV2Frontend + SR-832 LightTAE v2
#   3 / 24            : Legacy offline CausVid 3-step / Wan VACE 24-step replay
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
if [[ ${1:-} == mini ]]; then shift; fi
mode=${1:-realtime}
if [[ $# -gt 1 || ( "$mode" != realtime && "$mode" != 3 && "$mode" != 24 ) ]]; then
    echo "Usage: $0 [mini] [realtime|3|24]" >&2
    exit 2
fi

assets="$root/tmp/mini-reality-view-runtime"
capture=$(mktemp -d "$assets/replay-mini.XXXXXXXX")
echo "Output directory: $capture"
pipeline="$root/pipeline"
# Git moves the code on upgrade, but ignored runtime assets may still be in the old checkout layout.
asset_path() {
    local name=$1
    local previous="$root/pipelines/mini-reality-view/$name"
    if [[ ! -e "$pipeline/$name" && -e "$previous" ]]; then
        echo "$previous"
    else
        echo "$pipeline/$name"
    fi
}
models=$(asset_path models)
deps=$(asset_path deps)
generator=$(asset_path generator.pt)
rig="$root/data/av2-reference/d5fa4d54-74ba-369c-a758-636441ad7f07"

default_rt_lora="$root/outputs/mini-reality-view-rt/av2_base_664/checkpoint-00250.pt"
default_rt_lora2_tpv="$root/outputs/mini-reality-view-rt/v4_joint_refine/v4_joint_lora_best.pt"
default_rt_lora2_aerial="$root/outputs/mini-reality-view-rt/aerial_v6_joint_refine/v4_joint_lora_best.pt"
default_rt_tae_aerial="$root/outputs/mini-reality-view-rt/aerial_v6_joint_refine/v4_joint_tae_best.safetensors"

lora_path="${AV2_LORA:-}"
if [[ $mode == realtime && -z $lora_path && -f $default_rt_lora ]]; then
    lora_path="$default_rt_lora"
fi
if [[ $lora_path == none ]]; then
    lora_path=""
fi

adapter=()
if [[ -n $lora_path ]]; then
    if [[ ! -r $lora_path || ! -f $lora_path ]]; then
        echo "AV2_LORA requires a readable LoRA checkpoint file (or 'none')." >&2
        exit 2
    fi
    adapter=(-v "$(realpath "$lora_path"):/adapter.pt:ro")
fi

if [[ $mode == realtime ]]; then
    engine=${ENGINE:-causvid}
    wh=${WH:-640x368}
    out_wh=${OUT_WH:-832x480}
    control=${CONTROL:-half}
    vae_mode=${VAE_MODE:-tae}
    steps=${STEPS:-1000,522}
    frames=${FRAMES:-65}
    start=${START:-48}
    view=${VIEW:-aerial}
    inductor_cache="$root/tmp/inductor_cache"
    mkdir -p "$inductor_cache"

    default_rt_lora2="$default_rt_lora2_tpv"
    if [[ $view == aerial && -f $default_rt_lora2_aerial ]]; then
        default_rt_lora2="$default_rt_lora2_aerial"
    fi

    lora2_path="${LORA2:-}"
    if [[ -z $lora2_path && $engine == causvid && $steps == 1000,522 && -f $default_rt_lora2 ]]; then
        lora2_path="$default_rt_lora2"
    fi
    if [[ $lora2_path == none ]]; then
        lora2_path=""
    fi
    adapter2=()
    if [[ -n $lora2_path ]]; then
        if [[ ! -r $lora2_path || ! -f $lora2_path ]]; then
            echo "LORA2 requires a readable LoRA checkpoint file (or 'none')." >&2
            exit 2
        fi
        adapter2=(-v "$(realpath "$lora2_path"):/adapter2.pt:ro")
    fi

    tae_override="${TAE_PATH:-}"
    if [[ -z $tae_override && $view == aerial && $vae_mode == tae && -f $default_rt_tae_aerial ]]; then
        tae_override="$default_rt_tae_aerial"
    fi
    tae_mount=()
    if [[ -n $tae_override ]]; then
        tae_mount=(-v "$(realpath "$tae_override"):/tae_override.safetensors:ro")
    fi

    rt_args=(--engine "$engine" --wh "$wh" --out-wh "$out_wh" --view "$view" --control "$control" --vae-mode "$vae_mode"
             --start "$start" --frames "$frames" --out /work)
    if [[ -n ${CAM_BACK:-} ]]; then rt_args+=(--cam-back "$CAM_BACK"); fi
    if [[ -n ${CAM_UP:-} ]]; then rt_args+=(--cam-up "$CAM_UP"); fi
    if [[ -n ${CAM_PITCH:-} ]]; then rt_args+=(--cam-pitch "$CAM_PITCH"); fi
    if [[ -n ${CAM_HFOV:-} ]]; then rt_args+=(--cam-hfov "$CAM_HFOV"); fi
    if [[ -n $steps && $engine == causvid ]]; then rt_args+=(--steps "$steps"); fi
    if [[ -n ${SCALE:-} ]]; then rt_args+=(--scale "$SCALE"); fi
    if [[ -n ${WINDOW:-} ]]; then rt_args+=(--window "$WINDOW"); fi
    if [[ ${FP8:-1} == 1 ]]; then rt_args+=(--fp8); fi
    if [[ ${COMPILE:-1} == 1 ]]; then rt_args+=(--compile); fi
    if [[ ${TONE_FINISH:-1} == 0 ]]; then rt_args+=(--no-tone-finish); fi
    if [[ ${VERIFY_CAUSALITY:-0} == 1 ]]; then rt_args+=(--verify-causality); fi
    if [[ -n $lora_path ]]; then rt_args+=(--lora /adapter.pt); fi
    if [[ -n $lora2_path ]]; then rt_args+=(--lora2 /adapter2.pt); fi
    if [[ -n $tae_override ]]; then rt_args+=(--tae-path /tae_override.safetensors); fi

    docker run --rm --network=none --gpus "device=${GPU:-3}" --shm-size=6g --user "$(id -u):$(id -g)" \
        -e HOME=/work -e USER=orv -e LOGNAME=orv \
        -e TORCHINDUCTOR_CACHE_DIR=/inductor -e TRITON_CACHE_DIR=/inductor/triton \
        -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
        -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
        -e PYTHONPATH=/repo:/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
        -v "$root/realitylens:/repo/realitylens:ro" -v "$root/scripts:/repo/scripts:ro" \
        -v "$root/.venv:/workspace/.venv:ro" -v "$assets/deps:/orvdeps:ro" -v "$assets/lib:/local-libs:ro" \
        -v "$root/third_party/mini-reality-view:/mini:ro" -v "$root/third_party/mini-av2-support:/rv:ro" \
        -v "$rig/sensors/cameras:/av2/cameras:ro" -v "$rig/calibration:/av2/calibration:ro" \
        -v "$pipeline:/pipeline:ro" "${adapter[@]}" "${adapter2[@]}" "${tae_mount[@]}" -v "$capture:/work" \
        -v "$models:/work/models:ro" -v "$deps:/work/deps:ro" \
        -v "$pipeline/frontend_src:/work/frontend_src:ro" -v "$generator:/work/generator.pt:ro" \
        -v "$inductor_cache:/inductor" -w /work --entrypoint /bin/bash local/orv-full:25.10 \
        -ec 'export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
             /workspace/.venv/bin/python /repo/scripts/run_realtime.py "$@"' bash "${rt_args[@]}"

    vid_wh=$(python3 -c 'import numpy as np,sys; f=np.load(sys.argv[1],mmap_mode="r"); print(f"{f.shape[2]}x{f.shape[1]}")' "$capture/generated.npy")
    python3 -c 'import numpy as np,sys; frames=np.load(sys.argv[1],mmap_mode="r"); sys.stdout.buffer.writelines(memoryview(f) for f in frames)' "$capture/generated.npy" |
        ffmpeg -y -nostdin -loglevel error -f rawvideo -pix_fmt rgb24 -s "$vid_wh" -framerate 10 -i pipe:0 \
            -c:v libx264 -threads 4 -crf 17 -pix_fmt yuv420p -movflags +faststart "$capture/mini.mp4"
    echo "$capture/mini.mp4"
    exit 0
fi

# Legacy offline modes: 3 (CausVid 3-step joined windows) or 24 (Wan VACE 24-step)
docker run --rm --network=none --gpus "device=${GPU:-3}" --shm-size=6g --user "$(id -u):$(id -g)" \
    -e HOME=/work -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH=/pipeline:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
    -v "$root/.venv:/workspace/.venv:ro" -v "$assets/deps:/orvdeps:ro" -v "$assets/lib:/local-libs:ro" \
    -v "$root/third_party/mini-reality-view:/mini:ro" -v "$root/third_party/mini-av2-support:/rv:ro" \
    -v "$rig/sensors/cameras:/av2/cameras:ro" -v "$rig/calibration:/av2/calibration:ro" \
    -v "$pipeline/frontend.py:/pipeline/frontend.py:ro" -v "$pipeline/backend.py:/pipeline/backend.py:ro" \
    "${adapter[@]}" -v "$pipeline/av2_lora.py:/pipeline/av2_lora.py:ro" \
    -v "$pipeline/reference_vace.py:/pipeline/reference_vace.py:ro" -v "$capture:/work" -v "$models:/work/models:ro" \
    -v "$deps:/work/deps:ro" -v "$pipeline/frontend_src:/work/frontend_src:ro" \
    -v "$generator:/work/generator.pt:ro" -w /work --entrypoint /bin/bash local/orv-full:25.10 \
    -ec 'export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH
         py=/workspace/.venv/bin/python
         "$py" /pipeline/frontend.py
         "$py" /pipeline/backend.py encode
         if [[ $1 == 24 ]]; then
             checkpoint=()
             if [[ -f /adapter.pt ]]; then checkpoint=(--checkpoint /adapter.pt); fi
             "$py" /pipeline/reference_vace.py "${checkpoint[@]}"
         elif [[ -f /adapter.pt ]]; then
             "$py" /pipeline/av2_lora.py replay --checkpoint /adapter.pt --out /work/generated.npy
         else "$py" /pipeline/backend.py denoise; "$py" /pipeline/backend.py decode; fi' bash "$mode"
array=generated.npy
if [[ $mode == 24 ]]; then array=unipc.npy; fi
python3 -c 'import numpy as np,sys; frames=np.load(sys.argv[1],mmap_mode="r"); sys.stdout.buffer.writelines(memoryview(f) for f in frames)' "$capture/$array" |
    ffmpeg -y -nostdin -loglevel error -f rawvideo -pix_fmt rgb24 -s 832x480 -framerate 10 -i pipe:0 \
        -c:v libx264 -threads 4 -crf 17 -pix_fmt yuv420p -movflags +faststart "$capture/mini.mp4"
echo "$capture/mini.mp4"
