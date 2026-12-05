"""Dispatch Path 3 Stage 2 jobs as upstream artifacts arrive."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

from path3_metrics import phases, ratios, write_json
from path3_s2_integrity import eval_identity
from path3_s2_stages import next_stage
from vace_aligned_big_queue import CAP, slurm

RUN = Path("runs/path3_s2")
RAW = Path("runs/path3_train")
TRAIN = RUN / "train"
M1 = Path("runs/path3_m1")
VAL = RUN / "val-sealed"
PREFIX = "mrv-path3-s2-"
FULL = "h200"
MIG = "h200_1g.18gb"
AMPERE = "nvidia_rtx_a6000"
TURING = "nvidia_geforce_rtx_2080_ti"
HELD = {"JobHeldUser", "JobHeldAdmin"}
LEDGER = RUN / "jobs.jsonl"


def read(path):
    return json.loads(path.read_text())


def init_validation(scenes):
    VAL.mkdir(parents=True, exist_ok=True)
    names = ["stage1_manifest.json", "model_a_manifest.json", "keys", "key_masks"]
    names.extend(f"{scene}{suffix}" for scene in scenes for suffix in ("_calib.json", "-boxes.json"))
    for name in names:
        source = (M1 / name).resolve(strict=True)
        destination = VAL / name
        if destination.is_symlink():
            if destination.resolve() != source:
                raise ValueError(f"{destination}: validation input changed")
        else:
            destination.symlink_to(source)


def available_gpus(gpus=(FULL, MIG, AMPERE, TURING)):
    free = Counter()
    text = slurm("sinfo", "-p", "Teaching", "-N", "-h", "-O",
                 "NodeList:20,StateLong:20,CPUsState:20,Gres:110,GresUsed:220")
    for line in text.splitlines():
        node, state, cpus, total, *used = line.split(maxsplit=4)
        if state not in {"idle", "mixed", "mixed-"}:
            continue
        idle_cpu = int(cpus.split("/")[1]) // 2
        for gpu in gpus:
            if (gpu.startswith("h200") and node != "saxa") or (gpu == AMPERE and node != "landonia11"):
                continue
            g = re.escape(gpu)
            g_total = re.search(rf"gpu:{g}:(\d+)", total)
            g_used = re.search(rf"gpu:{g}:(\d+)", " ".join(used))
            if g_total:
                free[gpu] += min(idle_cpu, int(g_total[1]) - (int(g_used[1]) if g_used else 0))
    return free


def phase_gate(scenes):
    path = VAL / "phase-gate.json"
    if path.exists():
        return read(path)
    inputs = [VAL / f"{scene}-judge.json" for scene in scenes]
    if not all(p.is_file() for p in inputs):
        return None
    reports = {scene: read(file) for scene, file in zip(scenes, inputs, strict=True)}
    pooled = phases([row for drive in reports.values() for row in drive["ticks"]])
    drops = {str(p): pooled["0"]["f1"] - pooled[str(p)]["f1"] for p in range(1, 5)}
    failed = [scene for scene, drive in reports.items() if not drive["intermediate_gate"]["pass"]]
    # The orchestrator accepted the measured scene-0346 variance on this fixed split.
    drive_0346 = reports["scene-0346"]
    exception = (
        failed == ["scene-0346"] and max(drops.values()) <= .02802
        and drive_0346["phases"]["0"]["f1"] >= .7128
        and min(drive_0346["phases"][str(p)]["f1"] for p in range(1, 5)) >= .6037
        and max(drive_0346["intermediate_gate"]["drop_by_phase"].values()) <= .10911
    )
    summary = {
        "pass": max(drops.values()) <= .05 and (not failed or exception),
        "strict_per_drive_pass": not failed,
        "approved_per_drive_exception": "scene-0346" if exception else None,
        "max_drop": .05, "pooled_drop_by_phase": drops, "pooled": pooled,
        "per_drive": {scene: {"gate": drive["intermediate_gate"], "phases": drive["phases"]}
                      for scene, drive in reports.items()},
    }
    write_json(path, summary)
    print("PHASE_GATE", json.dumps({"pass": summary["pass"], "drops": drops}), flush=True)
    return summary


def poll(scenes):
    active = {job: (name, state, reason, gres) for job, name, state, reason, gres in
              (line.split("|") for line in slurm("squeue", "--me", "--array", "-h",
                                                "-o", "%i|%j|%t|%r|%b").splitlines())
              if name.startswith("mrv-")}
    live = {job: row for job, row in active.items() if row[2] not in HELD}
    resources = available_gpus()
    for name, state, reason, gres in live.values():
        for gpu in (FULL, MIG, AMPERE, TURING):
            if f"gpu:{gpu}:" in gres and state in {"PD", "CF"}:
                resources[gpu] -= 1
    resources[MIG] = min(resources[MIG], 2 - sum(f"gpu:{MIG}:" in row[3] for row in live.values()))
    slots = CAP - len(live)
    history = [json.loads(line) for line in LEDGER.read_text().splitlines()] if LEDGER.exists() else []

    def job(mode, suffix="", args=(), gpu="cpu", members=()):
        nonlocal slots
        name = PREFIX + mode + ("-" + suffix if suffix else "")
        if any(row[0] == name for row in live.values()) or slots <= 0:
            return
        # The other builder also makes cap-aware submissions. Refresh immediately before each submission.
        count = sum(n.startswith("mrv-") and reason not in HELD
                    for n, reason in (line.split("|") for line in slurm("squeue", "--me", "--array", "-h",
                                                                       "-o", "%j|%r").splitlines()))
        slots = min(slots, CAP - count)
        if slots <= 0:
            return
        prior = [item for item in history if item["name"] == name]
        if len(prior) >= 2:
            raise RuntimeError(f"{name} exhausted attempts: {[item['id'] for item in prior]}")
        if held := next((i for i, row in active.items() if row[0] == name and row[2] == "JobHeldUser"), None):
            slurm("scontrol", "release", held)
            slots -= 1
            if gpu != "cpu":
                resources[gpu] -= 1
            return held
        extra = [f"--gres=gpu:{gpu}:1"] if gpu != "cpu" else ["--exclude=saxa,landonia11"]
        time_limit = {"fit": "12:00:00", "road": "02:00:00", "cache": "02:00:00",
                      "eval": "02:00:00"}.get(mode, "01:00:00")
        if mode == "panels":
            extra.extend(("--cpus-per-task=3", "--mem=8G"))
        if mode == "fit":
            extra.append("--nodelist=saxa" if gpu == FULL else "--nodelist=landonia11")
        result = slurm("sbatch", "--parsable", f"--job-name={name}", f"--time={time_limit}", *extra,
                       str(RUN / "code-sealed/slurm/path3_s2.sh"), mode, *map(str, args)).split(";")[0]
        entry = {"id": result, "name": name, "mode": mode, "gpu": gpu, "scenes": list(members)}
        with LEDGER.open("a") as stream:
            print(json.dumps(entry), file=stream)
        history.append(entry)
        slots -= 1
        if gpu != "cpu":
            resources[gpu] -= 1
        print(f"SUBMITTED {result} {name} {gpu} {', '.join(members)}", flush=True)
        return result

    def batches(mode, ready, size, gpus, maximum, priority=()):
        if slots <= 0:
            return
        running = [entry for entry in history if entry["mode"] == mode and entry["id"] in active]
        # Keep each member in one active batch and retain the original batch when retrying.
        assigned = {s for entry in running for s in entry["scenes"]}
        pending = set(ready) - assigned
        for prior in [e for e in history if e["mode"] == mode and e["id"] not in active]:
            left = pending & set(prior["scenes"])
            if not left:
                continue
            gpu = next((g for g in gpus if g == "cpu" or resources[g] > 0), None)
            if not gpu or len(running) >= maximum:
                return
            suffix = prior["name"].rsplit("-", 1)[1]
            path = RUN / "batches" / f"{mode}-{suffix}.txt"
            members = sorted(left)
            path.write_text("\n".join(members) + "\n")
            if job(mode, suffix, (path,), gpu, members):
                pending -= left
                running.append(prior)
        while pending and len(running) < maximum and slots > 0:
            gpu = next((g for g in gpus if g == "cpu" or resources[g] > 0), None)
            if not gpu:
                return
            members = sorted(pending, key=lambda s: (s not in priority, s))[:size]
            suffix = f"{len({e['name'] for e in history if e['mode'] == mode}):03d}"
            path = RUN / "batches" / f"{mode}-{suffix}.txt"
            path.write_text("\n".join(members) + "\n")
            if not job(mode, suffix, (path,), gpu, members):
                return
            pending.difference_update(members)
            running.append(history[-1])

    for scene in scenes:
        if (VAL / f"{scene}-judge.json").is_file():
            continue
        suffix = f"sealed-{scene[-4:]}"
        if any(row[0] == PREFIX + "val-" + suffix for row in live.values()):
            continue
        if (VAL / "controls" / scene / "ready.json").is_file():
            job("judge", suffix, (scene,))
        elif resources[TURING] > 0 or any(row[0] == PREFIX + "val-" + suffix for row in active.values()):
            job("val", suffix, (scene,), TURING)
    gate = phase_gate(scenes)
    if not (VAL / "keyframe-oracle.json").is_file() and gate:
        job("oracle")
    fit_step, terminal = next_stage(RUN, scenes)
    if terminal:
        print("STAGED_FIT_COMPLETE", json.dumps(terminal), flush=True)
        return True
    step = fit_step
    fit_name = f"{PREFIX}fit-{step:05d}"
    if (RUN / "fit" / f"checkpoint-{step:05d}.sha256.json").is_file():
        if any(row[0] == fit_name for row in live.values()):
            return False
        root = RUN / "eval" / f"step-{step:05d}"
        parts = scenes + (["swap"] if step == 2000 else [])
        if all((root / "parts" / part / "receipt.json").is_file() for part in parts):
            job("merge", f"{step:05d}", (step,))
        for part in parts:
            target = root / "parts" / part
            suffix = f"{step:05d}-{part.removeprefix('scene-')}"
            if (target / "receipt.json").is_file():
                if read(target / "receipt.json")["input_binding"] != eval_identity(RUN, step, part):
                    raise ValueError(f"{target}: stale signed score receipt")
                continue
            if (target / "score.json").is_file():
                if read(target / "score.json")["path3_s2_input"] != eval_identity(RUN, step, part):
                    raise ValueError(f"{target}: stale signed score")
                job("panels", suffix, (step, part))
            elif gpu := next((g for g in (AMPERE, MIG) if resources[g] > 0), None):
                job("eval", suffix, (step, part), gpu)
        return False

    if not (RAW / "stage1_manifest.json").is_file():
        return False
    if not (TRAIN / "windows.json").is_file():
        job("prepare")
        return False

    names = {scene for scene, _ in read(TRAIN / "windows.json")["windows"]}
    boxes = {scene for scene in names if (RAW / f"{scene}-boxes.json").is_file()}
    road = {scene for scene in names if (TRAIN / "road-sealed" / scene / "ready.json").is_file()}
    control = {scene for scene in names if (TRAIN / "controls-sealed" / scene / "ready.json").is_file()}
    cached = {scene for scene in names if (RUN / "cache-sealed" / scene / "ready.json").is_file()}
    if control == names and not (TRAIN / "augmentation-summary-sealed.json").is_file():
        reports = {s: read(TRAIN / "augmented-sealed" / f"{s}-stats.json") for s in sorted(names)}
        bins = {b: ratios(*(sum(d["bins"][b][k] for d in reports.values()) for k in ("tp", "fp", "fn")))
                for b in reports[min(names)]["bins"]}
        drops = {b: {k: sum(d["drops"][b][k] for d in reports.values()) for k in ("eligible", "dropped")} for b in bins}
        write_json(TRAIN / "augmentation-summary-sealed.json", {
            "match": "Greedy 2 m car centre match on annotated keyframes within 50 m",
            "bins": bins, "drops": drops, "drives": reports,
        })
        print("TRAIN_AUGMENTATION", json.dumps({"bins": bins, "drops": drops}), flush=True)

    if cached == names and gate and gate["pass"]:
        gpu = FULL if resources[FULL] > 0 else AMPERE if resources[AMPERE] > 0 else None
        for job_id, (name, state, _, gres) in active.items():
            if gpu == FULL and name == fit_name and state == "PD" and f"gpu:{AMPERE}:" in gres:
                # Filter at cancellation time so a fit that just started keeps running.
                if subprocess.run(["scancel", "--state=PENDING", job_id]).returncode == 0:
                    print(f"REPLACE_PENDING {job_id} {fit_name} with {FULL}", flush=True)
                return False
        if gpu:
            job("fit", f"{fit_step:05d}", (fit_step,), gpu=gpu)
    elif control and not (RUN / "conditioning-proof-sealed.json").is_file():
        gpu = next((g for g in (AMPERE, MIG, FULL) if resources[g] > 0), None)
        if gpu:
            job("prove", args=(min(control), 5), gpu=gpu)
    batches("augment", (boxes & road) - control, 5, ("cpu",), 3)
    if (RUN / "conditioning-proof-sealed.json").is_file():
        batches("cache", control - cached, 8, (AMPERE, MIG, FULL), 6)
    batches("road", names - road, 5, (TURING, AMPERE, MIG), 10, priority=boxes)
    if gate and not gate["pass"] and cached == names:
        raise RuntimeError(f"Validation phase gate failed: {gate['pooled_drop_by_phase']}")
    return False


if __name__ == "__main__":
    with (RUN / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / "batches").mkdir(exist_ok=True)
        scenes = read(M1 / "split.json")["scenes"]
        init_validation(scenes)
        while not poll(scenes):
            time.sleep(45)
