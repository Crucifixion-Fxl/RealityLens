#!/bin/bash
# Launch or reattach to the AV2 full mirror, supervised-preparation lanes, and progressive fit.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$root"
raw="$root/data/av2-sensor"
scratch="$root/tmp/mini-reality-view-av2"
state="$scratch/full"
out="$root/outputs/open-reality-view/mini-av2-full"
mkdir -p "$raw" "$state" "$out"
export AV2_SENSOR_ROOT="$raw" AV2_FIT_OUT="$out" GPU=${GPU:-3}
mode=${1:-start}
case "$mode" in
    start)
        for job in index mirror stage render train; do
            tmux has-session -t "=av2full-$job" 2>/dev/null || tmux new-session -d -s "av2full-$job" -c "$root" "bash pipelines/mini-reality-view/run_av2_full.sh supervise-$job >> tmp/mini-reality-view-av2/full/$job.log 2>&1"
        done ;;
    supervise-*)
        job=${mode#supervise-}
        until bash "$0" "$job"; do echo "Retrying $job after failure at $(date -Is)"; sleep 45; done ;;
    index|mirror) python3 -u pipelines/mini-reality-view/av2_full_source.py "$mode" --raw "$raw" --scratch "$scratch" --fit "$out" --legacy "$root/data/av2-reference" ;;
    stage) bash pipelines/mini-reality-view/fit_container.sh --download /work/av2_full_pairs.py stage ;;
    render) bash pipelines/mini-reality-view/fit_container.sh /work/av2_full_pairs.py render ;;
    train) python3 -u pipelines/mini-reality-view/av2_full_fit.py ;;
    status) python3 pipelines/mini-reality-view/av2_full_status.py ;;
    *) exit 2 ;;
esac
