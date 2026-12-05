#!/bin/bash
#SBATCH -J wan-still-eval
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11,opencast
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH -o logs2/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 TMPDIR="$PWD/tmp"
root=${1:?experiment directory}
step=${2:?numbered still checkpoint step}
out="$root/eval_$step"
sha256sum -c "$root/teacher.sha256"
.venv/bin/python scripts/wan_still.py eval --teacher "$root/teacher_14086.pt" \
    --checkpoint "$root/dino/ckpt_$step.pt" --out "$out/still" --drives "$root/dev2.txt" --batch 4

# Score every arm on exactly the still model's accepted placement ticks.
.venv/bin/python - "$root" "$out" <<'PY'
from pathlib import Path
import sys
import torch

root, out = map(Path, sys.argv[1:])
references = {"teacher": root / "baseline/rgb", "a20k": Path("runs/troll/A20k_indep_dev")}
for path in sorted((out / "still").glob("*.pt")):
    still = torch.load(path, map_location="cpu", weights_only=True)
    ticks = still["ticks"]
    for name, source in references.items():
        reference = torch.load(source / path.name, map_location="cpu", weights_only=True)
        ref_ticks = reference["ticks"]
        idx = torch.searchsorted(ref_ticks, ticks)
        if (idx >= len(ref_ticks)).any() or not torch.equal(ref_ticks[idx], ticks):
            raise ValueError(f"{name}/{path.name} does not cover every still tick")
        if not (reference["ok"][idx] & ~reference["hard"][idx]).all():
            raise ValueError(f"{name}/{path.name} has rejected reference ticks")
        for key in ("rgb", "lat", "ticks", "src_ticks", "ok", "hard", "restart", "recv_ok", "recv_hard"):
            if key in reference:
                reference[key] = reference[key][idx]
        (out / name).mkdir(exist_ok=True)
        torch.save(reference, out / name / path.name)
PY
.venv/bin/python scripts/score_rgb.py --rgb "$out/still" --out "$out/still.json"
.venv/bin/python scripts/score_rgb.py --rgb "$out/teacher" --out "$out/teacher.json"
.venv/bin/python scripts/score_rgb.py --from_lat "$out/a20k" --out "$out/a20k.json"
.venv/bin/python - "$out" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
arms = {arm: json.loads((out / f"{arm}.json").read_text())["drives"]
        for arm in ("still", "teacher", "a20k")}
if len(arms["still"]) != 4 or any(arm.keys() != arms["still"].keys() for arm in arms.values()):
    raise ValueError("Expected the same two drives and two seeds for all arms")
summary = {}
for run, still in arms["still"].items():
    ticks = still["placement_ticks"]
    if not ticks or len(ticks) != still["accepted"]:
        raise ValueError(f"{run}: scorer skipped accepted placement ticks")
    summary[run] = {"placement_ticks": ticks}
    for label, arm in arms.items():
        score = arm[run]
        if score["placement_ticks"] != ticks or score["accepted"] != len(ticks):
            raise ValueError(f"{run}/{label}: scorer used a different set of frames")
        summary[run][label] = {key: score[key] for key in ("car_f1", "recall", "road_iou", "ghosts")}
(out / "matched_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
