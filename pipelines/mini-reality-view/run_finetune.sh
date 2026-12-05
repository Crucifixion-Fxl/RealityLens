#!/usr/bin/env bash
# Reproduce the 48-update AV2 pilot. Additional arguments are passed to the trainer.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
scratch=${AV2_FIT_SCRATCH:-"$root/tmp/mini-reality-view-av2"}
validation=a7636fca-4d9e-3052-bef2-af0ce5d1df74
run() { bash "$here/fit_container.sh" "$@"; }

run --download /work/stage_av2_train.py --root /scratch
while IFS= read -r log; do
    run /work/av2_pairs.py --log "/scratch/train/$log" --out /scratch/pairs/train --clips 4
done < "$scratch/train-logs.txt"
run /work/av2_pairs.py --log "/val/$validation" --out /scratch/pairs/val --clips 2
run /work/av2_lora.py encode --pairs /scratch/pairs/train --out /scratch/cache/train
run /work/av2_lora.py encode --validation --pairs /scratch/pairs/val --out /scratch/cache/val
run /work/av2_lora.py train --cache /scratch/cache/train --val-cache /scratch/cache/val \
    --out /fit --steps "${STEPS:-48}" --save-every 12 "$@"
