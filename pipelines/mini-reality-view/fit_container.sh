#!/usr/bin/env bash
# Run a fine-tuning stage in the same offline environment as the mini replay.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
scratch=${AV2_FIT_SCRATCH:-"$root/tmp/mini-reality-view-av2"}
out=${AV2_FIT_OUT:-"$root/outputs/open-reality-view/mini-av2-finetune"}
assets="$root/pipelines/mini-reality-view"
mkdir -p "$scratch" "$out"
network=none
if [[ ${1:-} == --download ]]; then network=bridge; shift; fi
sensor_mount=()
if [[ -n ${AV2_SENSOR_ROOT:-} ]]; then
    sensor_mount=(-v "$AV2_SENSOR_ROOT:/av2-full")
fi
exec docker run --rm --network="$network" --gpus "device=${GPU:-3}" --shm-size=6g \
    --user "$(id -u):$(id -g)" -e HOME=/scratch -e HF_HUB_OFFLINE=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 \
    -e OPENBLAS_NUM_THREADS=2 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH=/work:/work/deps:/mini:/mini/scripts:/rv:/orvdeps \
    -v "$assets:/work:ro" -v "$assets:/pipeline:ro" -v "$root/.venv:/workspace/.venv:ro" \
    -v "$root/tmp/mini-reality-view-runtime/lib:/local-libs:ro" -v "$root/tmp/mini-reality-view-runtime/deps:/orvdeps:ro" \
    -v "$root/third_party/mini-reality-view:/mini:ro" -v "$root/third_party/mini-av2-support:/rv:ro" \
    -v "$root/data/av2-reference:/val:ro" \
    "${sensor_mount[@]}" -v "$scratch:/scratch" -v "$out:/fit" -w /scratch \
    --entrypoint /bin/bash local/orv-full:25.10 -c \
    'export LD_LIBRARY_PATH=/local-libs:$LD_LIBRARY_PATH; exec /workspace/.venv/bin/python "$@"' bash "$@"
