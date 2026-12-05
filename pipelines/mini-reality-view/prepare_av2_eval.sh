#!/usr/bin/env bash
# Stage the two disjoint evaluation partitions and encode each with its observed coverage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
scratch=${AV2_FIT_SCRATCH:-"$root/tmp/mini-reality-view-av2"}
run() { bash "$here/fit_container.sh" "$@"; }

run --download /work/stage_av2_eval.py --root /scratch/scaled
for split in val test; do
    while IFS= read -r log; do
        run /work/av2_pairs.py --log "/scratch/scaled/val/$log" --out "/scratch/scaled/pairs/$split" --clips 2
    done < "$scratch/scaled/$split-logs.txt"
    run /work/av2_lora.py encode --pairs "/scratch/scaled/pairs/$split" --out "/scratch/scaled/cache/$split" --validation
done
