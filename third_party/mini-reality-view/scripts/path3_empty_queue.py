"""Dispatch the gated empty-road experiment on the Teaching partition."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import time

from path3_mesh_queue import CAP, jobs, slurm, WIDE_MIG
from path3_metrics import write_json
from path3_s2_integrity import read
from path3_s2_queue import AMPERE, FULL, MIG, TURING, available_gpus

ROOT = Path("runs/path3_empty_s2")
CODE = ROOT / "code-v2"
PREFIX = "mrv-path3-empty-"
FIT_GPUS = (FULL, WIDE_MIG, AMPERE)
WORK_GPUS = (*FIT_GPUS, MIG)
CACHE_GPUS = (*WORK_GPUS, TURING)
LEDGER = ROOT / "v2-jobs.jsonl"


def attempt(shards, val, train):
    live = jobs()
    resources = available_gpus((*WORK_GPUS, TURING))
    for _, state, _, gres in live.values():
        if state in {"PD", "CF"}:
            for gpu in (*WORK_GPUS, TURING):
                resources[gpu] -= f"gpu:{gpu}:" in gres
    resources[MIG] = min(resources[MIG], 2 - sum(f"gpu:{MIG}:" in row[3] for row in live.values()))
    active = {row[0] for row in live.values()}
    slots = CAP - len(live)
    ledger = [json.loads(line) for line in LEDGER.read_text().splitlines()] if LEDGER.exists() else []
    attempts = Counter(item["name"] for item in ledger)

    def submit(mode, suffix, args, gpus=WORK_GPUS):
        nonlocal slots
        name = PREFIX + mode + (f"-{suffix}" if suffix else "")
        if slots <= 0 or name in active:
            return
        gpu = next((gpu for gpu in gpus if resources[gpu] > 0), None)
        if gpus and gpu is None:
            return
        current = jobs()
        if len(current) >= CAP or any(row[0] == name for row in current.values()):
            return
        if gpu == MIG and sum(f"gpu:{MIG}:" in row[3] for row in current.values()) >= 2:
            return
        if attempts[name] >= 3:
            raise RuntimeError(f"{name} failed in three attempts: {[row['id'] for row in ledger if row['name'] == name]}")
        extra = [f"--gres=gpu:{gpu}:1"] if gpu else ["--gres=none", "--exclude=saxa,landonia11"]
        if gpu == TURING:
            extra += ["--exclude=damnii07,damnii08,damnii10,damnii11"]
        if mode == "fit":
            extra += [f"--nodelist={'landonia11' if gpu == AMPERE else 'saxa'}", "--time=08:00:00"]
        script = "path3_empty_s2.sh" if mode == "train-keys" else "path3_empty_train.sh"
        job = slurm("sbatch", "--parsable", "-J", name, *extra, str(CODE / script), mode, *map(str, args)).split(";")[0]
        with LEDGER.open("a") as stream:
            print(json.dumps({"id": job, "name": name, "gpu": gpu, "args": list(map(str, args))}), file=stream)
        print("SUBMITTED", job, name, gpu, *args, flush=True)
        active.add(name)
        attempts[name] += 1
        slots -= 1
        if gpu:
            resources[gpu] -= 1
        return True

    keys = {s for s in train if (ROOT / "train/keys" / s / "DONE").is_file()}
    roads = {s for s in train if (ROOT / "train/road" / s / "ready.json").is_file()}
    cached = {s for s in train if (ROOT / "cache" / s / "ready.json").is_file()}
    val_ready = {s for s in val if (ROOT / "val-sealed/controls" / s / "ready.json").is_file()}
    proof = (ROOT / "conditioning-proof.json").is_file()
    completed = [step for step in (2000, 4000, 6000)
                 if (ROOT / "fit" / f"checkpoint-{step:05d}.sha256.json").is_file()]
    evaluated = {}
    for step in completed:
        root = ROOT / "eval" / f"step-{step:05d}"
        if (root / "summary.json").is_file():
            evaluated[step] = read(root / "summary.json")
            continue
        remaining = [s for s in val if not (root / "parts" / s / "receipt.json").is_file()]
        for scene in remaining:
            submit("eval", f"{step:05d}-{scene[-4:]}", (step, scene))
        if not remaining:
            submit("merge", f"{step:05d}", (step,), ())
    crossfade = ROOT / "unanchored/eval/step-04000"
    crossfade_ready = (crossfade / "summary.json").is_file()
    write_json(ROOT / "v2-status.json", {"empty_train_keys": len(keys), "train_road_controls": len(roads),
                                        "validation_controls": len(val_ready), "cached_drives": len(cached),
                                        "conditioning_proved": proof, "checkpoint_steps": completed,
                                        "evaluated_steps": list(evaluated), "unanchored_4k_ready": crossfade_ready})
    if 4000 in evaluated and not crossfade_ready:
        remaining = [s for s in val if not (crossfade / "parts" / s / "receipt.json").is_file()]
        for scene in remaining:
            submit("crossfade-eval", scene[-4:], (scene,))
        if not remaining:
            submit("crossfade-merge", "", (), ())
        return False
    if 6000 in evaluated:
        return True
    if 2000 in evaluated and 4000 in evaluated:
        a, b = (evaluated[step]["macro"] for step in (2000, 4000))
        climb = b["road_iou"] > a["road_iou"] and b["ghosts"] < a["ghosts"] and b["car_f1"] >= a["car_f1"]
        if not climb:
            return True
        if 6000 not in completed:
            submit("fit", "06000", (4000, 6000), FIT_GPUS)
    if cached == train and val_ready == set(val) and proof:
        if 4000 not in completed:
            submit("fit", "04000", (0, 4000), FIT_GPUS)
        return False

    if "scene-0098" in val_ready and not proof:
        submit("prove", "", ("scene-0098", 95))
    for scene in val:
        if scene not in val_ready:
            submit("val-road", scene[-4:], (shards["val", scene],), (TURING,))
    if proof:
        batches = {row["name"]: Path(row["args"][0]) for row in ledger if row["name"].startswith(PREFIX + "cache-")}
        pending = (keys & roads) - cached
        for name, batch in batches.items():
            members = set(batch.read_text().split())
            if pending.intersection(members):
                submit("cache", name.removeprefix(PREFIX + "cache-"), (batch,), CACHE_GPUS)
                pending.difference_update(members)
        while slots > 0 and (len(pending) >= 4 or (roads == train and pending)):
            suffix = f"{len(batches):03d}"
            batch = ROOT / "batches" / f"cache-{suffix}.txt"
            members = sorted(pending)[:6]
            batch.write_text("\n".join(members) + "\n")
            if not submit("cache", suffix, (batch,), CACHE_GPUS):
                break
            batches[PREFIX + f"cache-{suffix}"] = batch
            pending.difference_update(members)
    for index in range(12):
        batch = shards["train", index]
        members = set(batch.read_text().split())
        if members - roads:
            submit("train-road", f"{index:02d}", (batch,), (TURING,))
    if keys != train and PREFIX + "train-keys" not in active:
        original = (ROOT / "train/replay-job-id").read_text().strip()
        states = slurm("sacct", "-X", "-n", "-P", "-j", original, "-o", "JobID,State")
        finished = {i: state for line in states.splitlines() for job, state in [line.split("|")[:2]]
                    if job.startswith(original + "_") for i in [int(job.split("_")[1])]}
        if len(finished) != 12:
            return False
        failed = [i for i, state in finished.items() if state != "COMPLETED"
                  and not (ROOT / "train" / f"replay-shard-{i}.done").is_file()]
        if not failed:
            raise RuntimeError("All replay shards completed without producing all 144 empty-key drives")
        for index in failed:
            submit("train-keys", f"{index:02d}", (index,), (TURING,))
    return False


def run():
    assert read(ROOT / "gate0-aligned/summary.json")["passed"]
    train = set(read(ROOT / "train.json"))
    val = read(Path("runs/path3_m1/split.json"))["scenes"]
    assert len(train) == 144 and len(val) == 5 and not train.intersection(val)
    batches = ROOT / "batches"
    batches.mkdir(exist_ok=True)
    shards = {}
    batches_by_kind = [("val", scene, [scene]) for scene in val]
    batches_by_kind += [("train", i, sorted(train)[i::12]) for i in range(12)]
    for kind, index, scenes in batches_by_kind:
        path = batches / f"{kind}-{index}.txt"
        data = "\n".join(scenes) + "\n"
        if path.exists():
            assert path.read_text() == data
        else:
            path.write_text(data)
        shards[kind, index] = path
    while not attempt(shards, val, train):
        time.sleep(30)


if __name__ == "__main__":
    with (ROOT / "v2-queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
