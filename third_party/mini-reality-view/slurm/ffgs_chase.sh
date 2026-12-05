#!/bin/bash
#SBATCH --job-name=mrv-ffgs-render
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Score with: sbatch --job-name=mrv-ffgs-score --gres=gpu:nvidia_geforce_rtx_2080_ti:1 \
#   slurm/ffgs_chase.sh score runs/ffgs/render-RENDER_JOB_ID
set -euo pipefail
cd "$HOME/mini-reality-view"
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 TMPDIR="$PWD/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

case "${1:-render}" in
    render)
        out="runs/ffgs/render-$SLURM_JOB_ID"
        ext/DrivingForward/.venv/bin/python scripts/ffgs_chase.py --out "$out"
        .venv/bin/python scripts/ffgs_chase.py --out "$out" --panels
        ;;
    alpha)
        out="runs/ffgs/alpha-$SLURM_JOB_ID"
        ext/DrivingForward/.venv/bin/python scripts/ffgs_chase.py --out "$out" --alpha
        ;;
    score)
        out=${2:?render directory required}
        .venv/bin/python scripts/score_rgb.py --rgb "$out/rgb" --out "$out/score.json"
        .venv/bin/python - "$out" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
ours = json.loads((out / "score.json").read_text())
reference = json.loads(Path("runs/troll/m_A20k_indep_dev.json").read_text())
timing = json.loads((out / "timing.json").read_text())
assert timing["chase"] == "tpv", "The signed A@20k comparison requires TPV renders"
expected = {f"{scene}_s0" for scene in timing["drives"]}
assert expected == ours["drives"].keys()
summary = {}
fields = ("car_f1", "recall", "road_iou", "ghosts")
for run, recent in ours["drives"].items():
    signed = reference["drives"][run]
    scene = run.rsplit("_s", 1)[0]
    for field in ("scorer_sha", "ticks", "accepted", "placement_ticks"):
        assert recent[field] == signed[field], (run, field)
    assert recent["ghost_per_tick"].keys() == signed["ghost_per_tick"].keys(), run
    assert recent["placement_ticks"] == timing["drives"][scene]["placement_ticks"], run
    summary[scene] = {
        "accepted": recent["accepted"],
        "placement_ticks": recent["placement_ticks"],
        "ffgs": {field: recent[field] for field in fields},
        "a20k": {field: signed[field] for field in fields},
    }
(out / "matched_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
        ;;
    *)
        echo "Expected render, alpha or score" >&2
        exit 2
        ;;
esac
