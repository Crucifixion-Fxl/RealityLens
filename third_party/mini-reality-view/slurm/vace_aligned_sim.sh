#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-aligned-sim
#SBATCH --time=3:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii07,damnii08,damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
run=runs/vace_aligned/sim
mkdir -p "$run"
exec 9>"$run/export.lock"
flock -n 9
python3 - "$run" <<'PY'
from collections import defaultdict
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
windows = json.loads(Path("runs/vace_sixview/fit/windows.json").read_text())["windows"]
assert len(windows) == 88 and len({scene for scene, _ in windows}) == 8
requested = defaultdict(set)
for scene, start in windows:
    requested[scene].update(range(start, start + 17))
dev = {scene: list(range(22, 39)) for scene in ("scene-0468", "scene-0043")}
assert not requested.keys() & dev.keys()
for name, scenes in (("train", requested), ("dev", dev)):
    (run / f"{name}.json").write_text(json.dumps({scene: sorted(ticks) for scene, ticks in scenes.items()}))
PY
for split in dev train; do
    envs/sim/bin/python -u scripts/sim_render.py data/scn_8k data/nuscenes_full v1.0-trainval "$run/$split" \
        --view tpv --dense --aligned_ticks "$run/$split.json"
done
python3 - "$run" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
digest = hashlib.sha256()
for split in ("train", "dev"):
    requested = json.loads((run / f"{split}.json").read_text())
    for scene, ticks in sorted(requested.items()):
        for tick in ticks:
            path = run / split / "control" / scene / f"t{tick:04d}.png"
            digest.update(path.relative_to(run).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    print(split, len(requested), sum(map(len, requested.values())), flush=True)
staged = run / "control.sha256.partial"
staged.write_text(digest.hexdigest() + "\n")
staged.replace(run / "control.sha256")
PY
