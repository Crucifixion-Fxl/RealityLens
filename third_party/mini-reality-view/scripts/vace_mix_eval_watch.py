"""Dispatch independent mixed-fit dev previews from the Teaching login host."""

from collections import defaultdict
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

from vace_aligned_big_queue import CAP, slurm

RUN = Path("runs/vace_mix")
NAME = "mrv-vace-mix-eval"
STEPS = tuple(range(2000, 20001, 2000))
DRIVES = ("scene-0285", "scene-0396", "scene-0234", "scene-0468", "scene-0043")
MIG = "h200_1g.18gb"
A6000 = "nvidia_rtx_a6000"
TURING = "nvidia_geforce_rtx_2080_ti"
HELD = {"JobHeldUser", "JobHeldAdmin"}


def capacity():
    nodes = slurm("sinfo", "-p", "Teaching", "-N", "-h", "-O",
                  "NodeList:20,StateLong:20,CPUsState:20,Gres:100,GresUsed:200")
    slots = defaultdict(int)
    for line in nodes.splitlines():
        node, state, cpus, gres, *used = line.split(maxsplit=4)
        if state not in {"idle", "mixed", "mixed-"}:
            continue
        for gpu in (A6000, MIG, TURING):
            if (gpu == A6000 and node != "landonia11") or (gpu == MIG and node != "saxa"):
                continue
            total = re.search(rf"gpu:{re.escape(gpu)}:(\d+)", gres)
            if total:
                assigned = re.search(rf"gpu:{re.escape(gpu)}:(\d+)", " ".join(used))
                free = int(total[1]) - (int(assigned[1]) if assigned else 0)
                slots[gpu] += min(int(cpus.split("/")[1]) // 2, free)
    return slots


def submit(ledger, step, part, gpu):
    suffix = part.removeprefix("scene-")
    name = f"{NAME}-{step:05d}-{suffix}"
    resources = [f"--gres=gpu:{gpu}:1"] if gpu != "cpu" else [
        f"--cpus-per-task={4 if part == 'video' else 1}", "--mem=8G", "--time=00:15:00",
    ]
    job = slurm("sbatch", "--parsable", f"--job-name={name}", *resources,
                str(RUN / "code/slurm/vace_mix_eval.sh"),
                str(RUN / "fit" / f"checkpoint-{step:05d}.pt"), part).split(";")[0]
    with ledger.open("a") as stream:
        print(step, part, job, gpu, file=stream)
    print(f"Preview step {step} {part}: submitted {job} on {gpu}", flush=True)


def poll(ledger, reported):
    history = defaultdict(list)
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            step, *entry = line.split()
            part, job, gpu = ("legacy", *entry) if len(entry) == 2 else entry
            history[int(step), part].append((job, gpu))

    missing = {}
    for step in STEPS:
        root = RUN / "previews" / f"step-{step:05d}"
        real, sim = (root / "real" / "summary.json").is_file(), (root / "sim" / "summary.json").is_file()
        videos = all((root / "real" / "panels" / f"{drive}.mp4").is_file() for drive in DRIVES)
        if not (real and sim and videos):
            missing[step] = (root, real, sim, videos)
    probe = RUN / "tmp/turing-probe/parity.json"
    if not missing and (probe.is_file() or not history[2000, "probe"]):
        return True

    active = {job: (name, state, reason, gres) for job, name, state, reason, gres in
              (line.split("|") for line in slurm("squeue", "--me", "--array", "-h",
                                               "-o", "%i|%j|%t|%r|%b").splitlines())
              if name.startswith("mrv-") and reason not in HELD}
    if not missing and not any(job in active for job, _ in history[2000, "probe"]):
        return True
    slots = CAP - len(active)
    if slots <= 0:
        return False
    names = {name for name, *_ in active.values()}
    available = capacity()
    pending = {}
    for gpu in (A6000, MIG, TURING):
        pending[gpu] = sum(state in {"PD", "CF"} and f"gpu:{gpu}:1" in gres
                           for _, state, _, gres in active.values())
        available[gpu] -= pending[gpu]
    mig_slots = max(0, 2 - sum(f"gpu:{MIG}:" in gres for *_, gres in active.values()))
    available[MIG] = min(available[MIG], mig_slots)
    qualified = probe.is_file() and json.loads(probe.read_text())["approved"]

    ref = RUN / "previews/step-02000/real"
    if (not history[2000, "probe"] and (ref / "summary.json").is_file() and available[TURING] > 0):
        submit(ledger, 2000, "probe", TURING)
        slots -= 1
        available[TURING] -= 1

    for step, (root, real, sim, videos) in missing.items():
        if not (RUN / "fit" / f"checkpoint-{step:05d}.pt").is_file():
            continue
        parts = []
        if not any(job in active for job, _ in history[step, "legacy"]):
            if not real:
                parts = [drive for drive in DRIVES if not
                         (root / "real" / "parts" / drive / "receipt.json").is_file()] or ["merge"]
            if not sim:
                parts.append("sim")
        if not videos and (real or all(
            (root / "real" / "parts" / drive / "rgb" / f"{drive}_s0.pt").is_file() for drive in DRIVES
        )):
            parts.append("video")
        for part in parts:
            if slots <= 0:
                return False
            jobs = history[step, part]
            if (f"{NAME}-{step:05d}-{part.removeprefix('scene-')}" in names or
                    any(job in active for job, _ in jobs)):
                continue
            if len(jobs) >= 2:
                if (step, part) not in reported:
                    print(f"Preview step {step} {part}: exhausted retries {jobs}", flush=True)
                    reported.add((step, part))
                continue
            gpu = "cpu"
            if part not in {"merge", "video"}:
                mig_oom = any(
                    gpu == MIG and (log := Path("logs") / f"{NAME}-{step:05d}-{part.removeprefix('scene-')}-{job}.out").is_file()
                    and ("cuda_oom" in (output := log.read_text(errors="replace").lower()) or "out of memory" in output)
                    for job, gpu in jobs
                )
                eligible = [A6000] + ([] if mig_oom else [MIG]) + ([TURING] if qualified else [])
                gpu = next((device for device in eligible if available[device] > 0), None)
                if gpu is None:
                    # Keep one request queued per GPU type so Slurm can assign the next CPU slot.
                    gpu = next((device for device in eligible if pending[device] == 0
                                and (device != MIG or mig_slots > 0)), None)
                    if gpu is None:
                        continue
                    pending[gpu] += 1
                available[gpu] -= 1
                if gpu == MIG:
                    mig_slots -= 1
            submit(ledger, step, part, gpu)
            slots -= 1
    return False


if __name__ == "__main__":
    with (RUN / "eval-watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reported = set()
        while True:
            try:
                if poll(RUN / "eval-jobs.tsv", reported):
                    break
            except subprocess.CalledProcessError as exc:
                print(f"Slurm query or submission failed: {exc}", flush=True)
            time.sleep(15)
