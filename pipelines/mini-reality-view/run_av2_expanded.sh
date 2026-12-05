#!/usr/bin/env bash
# From repo-local model assets, reproduce the expanded AV2 run or a single stage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
export AV2_FIT_OUT=${AV2_FIT_OUT:-"$root/outputs/open-reality-view/mini-av2-expanded"}
stage=${1:-all}
if (($#)); then shift; fi
run() { bash "$here/fit_container.sh" "$@"; }
case "$stage" in all|prepare|train|evaluate|replay) ;; *) echo "Usage: $0 [all|prepare|train|evaluate|replay] [trainer options]" >&2; exit 2;; esac
if [[ $stage == all || $stage == prepare ]]; then
    run --download /work/stage_av2_scaled.py --root /scratch
    run /work/prepare_av2_scale.py
    bash "$here/prepare_av2_eval.sh"
fi
if [[ $stage == all || $stage == train ]]; then
    run /work/prepare_av2_scale.py --verify /fit/dataset.json
    run /work/av2_lora.py train --cache /scratch/scaled/cache/train --val-cache /scratch/scaled/cache/val \
        --out /fit --steps 600 --grad-accum 4 --lr 5e-6 --warmup 30 --sampling shuffled-epochs --save-every 100 --save-at 12 25 50 "$@"
fi
if [[ $stage == all || $stage == evaluate ]]; then
    run /work/av2_select.py --fit /fit --pairs /scratch/scaled/pairs --cache /scratch/scaled/cache \
        --out /fit/evaluation --steps 12 25 50 100 200 300 400 500 600
fi
if [[ $stage == all || $stage == replay ]]; then
    bash "$here/replay_av2_expanded.sh"
fi
