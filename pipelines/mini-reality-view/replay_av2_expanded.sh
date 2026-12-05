#!/usr/bin/env bash
# Export the turn replay and compare the frozen selection with the previous AV2 pilot on unseen drives.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
export AV2_FIT_OUT=${AV2_FIT_OUT:-"$root/outputs/open-reality-view/mini-av2-expanded"}
scratch=${AV2_FIT_SCRATCH:-"$root/tmp/mini-reality-view-av2"}
pilot="$root/outputs/open-reality-view/mini-av2-finetune"
step=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_tuned_step"])' "$AV2_FIT_OUT/evaluation/selection.json")
ck=$(printf 'checkpoint-%05d.pt' "$step")
run() { bash "$here/fit_container.sh" "$@"; }
# The comparison includes the strongest tuned candidate even if the validation selector preferred step zero.
if [[ ! -s "$scratch/turn/contexts.pt" ]]; then
    run /work/frontend.py --log /val/a7636fca-4d9e-3052-bef2-af0ce5d1df74 --output /scratch/turn --start 166
    run /work/backend.py encode --control-dir /scratch/turn
fi
if [[ ! -s "$scratch/turn/base.npy" ]]; then
    run /work/av2_lora.py replay --contexts /scratch/turn/contexts.pt --out /scratch/turn/base.npy
fi
run /work/av2_lora.py replay --contexts /scratch/turn/contexts.pt --checkpoint "/fit/$ck" --out /scratch/scaled/turn-selected.npy
mid=()
if [[ $step != 600 ]]; then
    run /work/av2_lora.py replay --contexts /scratch/turn/contexts.pt --checkpoint /fit/checkpoint-00600.pt --out /scratch/scaled/turn-final.npy
    mid=(--intermediate "扩量微调 · 第 $step 步" "$scratch/scaled/turn-selected.npy")
    last="$scratch/scaled/turn-final.npy"
else
    last="$scratch/scaled/turn-selected.npy"
fi
python3 "$here/compare_av2_lora.py" --base "$scratch/turn/base.npy" "${mid[@]}" --tuned "$last" --step 600 \
    --ticks "$scratch/turn/ticks-mini.json" --out "$AV2_FIT_OUT/turn-checkpoints.mp4"
if [[ -s "$pilot/checkpoint-00012.pt" ]]; then
    # Bind the fixed pilot checkpoint without copying its optimizer state.
    mkdir -p "$scratch/scaled/pilot"
    if [[ ! -e "$scratch/scaled/pilot/checkpoint-00012.pt" ]]; then
        ln "$pilot/checkpoint-00012.pt" "$scratch/scaled/pilot/checkpoint-00012.pt"
    fi
    run /work/av2_photo_eval.py --pairs /scratch/scaled/pairs/test --cache /scratch/scaled/cache/test \
        --checkpoint /scratch/scaled/pilot/checkpoint-00012.pt --out /fit/evaluation/previous-pilot-test
fi
run /work/av2_photo_eval.py --sampler vace24 --pairs /scratch/scaled/pairs/test --cache /scratch/scaled/cache/test \
    --checkpoint "/fit/$ck" --out /fit/evaluation/native-vace24-test
python3 "$here/summarize_av2_expanded.py" --run "$AV2_FIT_OUT" --scratch "$scratch"
