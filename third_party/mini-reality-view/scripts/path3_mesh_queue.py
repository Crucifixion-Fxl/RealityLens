"""Run the bounded Teaching pipeline through the signed 2,000-update evaluation."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

from path3_metrics import write_json
from path3_s2_queue import AMPERE, FULL, HELD, MIG, TURING, available_gpus
from vace_aligned_big_queue import CAP, slurm

RUN = Path("runs/path3_mesh_s2")
PREFIX = "mrv-path3-mesh-"
LEDGER = RUN / "jobs.jsonl"
SLURM = RUN / "code/slurm/path3_mesh_s2.sh"
VALIDATION = ("scene-0560", "scene-0098", "scene-0274", "scene-0925", "scene-0346")
WIDE_MIG = "h200_3g.71gb"
WORK = (AMPERE, WIDE_MIG, MIG, FULL)
STEP = 2000


def read(path):
    return json.loads(path.read_text())


def jobs():
    return {job: (name, state, reason, gres)
            for job, name, state, reason, gres in
            (line.split("|") for line in slurm("squeue", "--me", "--array", "-h",
                                               "-o", "%i|%j|%t|%r|%b").splitlines())
            if name.startswith("mrv-") and reason not in HELD}


def poll(shards, train_scenes):
    live = jobs()
    resources = available_gpus((*WORK, TURING))
    for _, state, _, gres in live.values():
        if state in ("PD", "CF"):
            for gpu in (*WORK, TURING):
                resources[gpu] -= f"gpu:{gpu}:" in gres
    resources[MIG] = min(resources[MIG], 2 - sum(f"gpu:{MIG}:" in row[3] for row in live.values()))
    history = [json.loads(line) for line in LEDGER.read_text().splitlines()] if LEDGER.exists() else []
    active = {row[0] for row in live.values()}
    slots = CAP - len(live)

    def submit(mode, suffix, args, gpu=None, members=()):
        nonlocal slots
        name = PREFIX + mode + (f"-{suffix}" if suffix else "")
        if name in active or slots <= 0 or (gpu and resources[gpu] <= 0):
            return False
        prior = [item for item in history if item["name"] == name]
        if len(prior) >= 2:
            raise RuntimeError(f"{name} stopped after two unsuccessful jobs: {[item['id'] for item in prior]}")
        current = jobs()
        if len(current) >= CAP or name in {row[0] for row in current.values()}:
            return False
        if gpu == MIG and sum(f"gpu:{MIG}:" in row[3] for row in current.values()) >= 2:
            return False
        extra = [f"--gres=gpu:{gpu}:1"] if gpu else ["--exclude=saxa,landonia11"]
        if gpu == TURING:
            extra += ["--exclude=damnii07,opencast"]
        if mode == "fit":
            extra += ["--nodelist=saxa" if gpu == FULL else "--nodelist=landonia11", "--time=08:00:00"]
        result = slurm("sbatch", "--parsable", f"--job-name={name}", *extra, str(SLURM), mode,
                       *map(str, args)).split(";")[0]
        entry = {"id": result, "name": name, "mode": mode, "gpu": gpu, "scenes": list(members)}
        with LEDGER.open("a") as stream:
            print(json.dumps(entry), file=stream)
        history.append(entry)
        slots -= 1
        active.add(name)
        if gpu:
            resources[gpu] -= 1
        print("SUBMITTED", result, name, gpu, ",".join(members), flush=True)
        return True

    val_done = {s for s in VALIDATION if (RUN / "val-sealed/controls" / s / "ready.json").is_file()}
    rendered = {s for s in train_scenes if (RUN / "train/controls" / s / "ready.json").is_file()}
    cached = {s for s in train_scenes if (RUN / "cache" / s / "ready.json").is_file()}
    proved = (RUN / "conditioning-proof.json").is_file()
    eval_root = RUN / "eval" / f"step-{STEP:05d}"
    completed_fit = (RUN / "fit" / f"checkpoint-{STEP:05d}.sha256.json").is_file()
    status = {"validation_controls": len(val_done), "train_controls": len(rendered),
              "train_cached": len(cached), "conditioning_proved": proved, "fit_complete": completed_fit,
              "eval_receipts": sum((eval_root / "parts" / s / "receipt.json").is_file() for s in VALIDATION)}
    write_json(RUN / "status.json", status)
    if (eval_root / "summary.json").is_file():
        print("COMPLETED", status, flush=True)
        return True

    fit_name = f"{PREFIX}fit-{STEP:05d}"
    if completed_fit and fit_name not in active:
        for scene in VALIDATION:
            target = eval_root / "parts" / scene
            if (target / "receipt.json").is_file():
                continue
            suffix = f"{STEP:05d}-{scene[-4:]}"
            if (target / "score.json").is_file():
                submit("panels", suffix, (STEP, scene))
            elif gpu := next((g for g in WORK if resources[g] > 0), None):
                submit("eval", suffix, (STEP, scene), gpu)
        if status["eval_receipts"] == len(VALIDATION):
            submit("merge", f"{STEP:05d}", (STEP,))
        return False

    if cached == train_scenes and val_done == set(VALIDATION) and proved:
        for job, (name, state, _, gres) in live.items():
            if name == fit_name and state == "PD" and resources[FULL] > 0 and f"gpu:{AMPERE}:" in gres:
                subprocess.run(["scancel", "--state=PENDING", job], check=True)
                print("REPLACE_PENDING_FIT", job, AMPERE, FULL, flush=True)
                return False
        if gpu := next((g for g in (FULL, AMPERE) if resources[g] > 0), None):
            submit("fit", f"{STEP:05d}", (STEP,), gpu)
        return False

    if "scene-0098" in val_done and not proved:
        if gpu := next((g for g in WORK if resources[g] > 0), None):
            submit("prove", "", ("scene-0098", 95), gpu)

    if proved:
        assigned = {s for item in history if item["mode"] == "cache" and item["name"] in active
                    for s in item["scenes"]}
        pending = rendered - cached - assigned
        for previous in history[:]:
            if previous["mode"] != "cache" or previous["name"] in active:
                continue
            remaining = sorted(pending & set(previous["scenes"]))
            gpu = next((g for g in WORK if resources[g] > 0), None)
            if remaining and gpu:
                suffix = previous["name"].rsplit("-", 1)[-1]
                batch = RUN / "batches" / f"cache-{suffix}.txt"
                batch.write_text("\n".join(remaining) + "\n")
                if submit("cache", suffix, (batch,), gpu, remaining):
                    pending.difference_update(remaining)
        while pending and slots > 0 and (gpu := next((g for g in WORK if resources[g] > 0), None)):
            batch_id = len({item["name"] for item in history if item["mode"] == "cache"})
            suffix = f"{batch_id:03d}"
            members = sorted(pending)[:8]
            batch = RUN / "batches" / f"cache-{suffix}.txt"
            batch.write_text("\n".join(members) + "\n")
            if not submit("cache", suffix, (batch,), gpu, members):
                break
            pending.difference_update(members)

    for kind, shard, scenes in shards:
        done = val_done if kind == "val" else rendered
        if not set(scenes) <= done:
            submit(f"{kind}-render", shard.stem, (shard,), TURING, scenes)
    return False


def run():
    train = {scene for scene, _ in read(Path("runs/path3_s2/train/windows.json"))["windows"]}
    assert len(train) == 144 and not (train & set(VALIDATION))
    batches = RUN / "batches"
    batches.mkdir(exist_ok=True)
    shards = [("val", [scene], scene[-4:]) for scene in VALIDATION]
    names = sorted(train)
    shards.extend(("train", names[i:i + 4], f"train-{i // 4:02d}") for i in range(0, len(names), 4))
    inputs = []
    for kind, scenes, name in shards:
        path = batches / f"{name}.txt"
        contents = "\n".join(scenes) + "\n"
        if path.is_file():
            assert path.read_text() == contents
        else:
            path.write_text(contents)
        inputs.append((kind, path, scenes))
    while not poll(inputs, train):
        time.sleep(30)


if __name__ == "__main__":
    with (RUN / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
