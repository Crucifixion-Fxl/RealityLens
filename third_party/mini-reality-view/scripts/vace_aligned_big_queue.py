"""Release held aligned export jobs as account slots open and retry failed shards."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

RUN = Path("runs/vace_aligned/big")
PREFIX = "mrv-vace-aligned-big-"
CAP = 16
RETRY_NODE = "landonia25"  # Completed aligned export 3763168.


def slurm(*args):
    return subprocess.check_output(args, text=True).strip()


def queue():
    return dict((job, (name, reason)) for job, name, reason in
                (line.split("|") for line in slurm("squeue", "-u", os.environ["USER"],
                                                  "-h", "-o", "%i|%j|%r").splitlines()))


def manage(shards):
    ledger = RUN / "jobs.tsv"
    names = [f"{shard:02d}" for shard in range(shards)] + ["verify"]
    history = {name: [] for name in names}
    if ledger.exists():
        for name, job in (line.split() for line in ledger.read_text().splitlines()):
            history[name].append(job)

    def submit(name, retry=False):
        script = "vace_aligned_big_verify.sh" if name == "verify" else "vace_aligned_big.sh"
        extra = [f"--nodelist={RETRY_NODE}"] if retry and name != "verify" else []
        arg = str(shards) if name == "verify" else name
        job = slurm("sbatch", "--parsable", "--hold", f"--job-name={PREFIX}{name}", *extra,
                    str(RUN / "code" / "slurm" / script), arg).split(";")[0]
        with ledger.open("a") as stream:
            print(name, job, file=stream)
        history[name].append(job)
        print(f"Queued {name} {job} retry={retry}", flush=True)

    active = queue()
    for name in names:
        if not history[name]:
            if any(job_name == PREFIX + name for job_name, _ in active.values()):
                raise RuntimeError(f"Already queued without a ledger entry: {name}")
            submit(name)

    while True:
        active = queue()
        slots = CAP - sum(reason != "JobHeldUser" or not job_name.startswith(PREFIX)
                          for job_name, reason in active.values())
        ready = {name for name in names[:-1] if (RUN / "shards" / f"{name}.done").is_file()}
        if (RUN / "windows.json").is_file():
            return
        exhausted = []
        for name in names:
            job = history[name][-1]
            if name in ready:
                continue
            if name == "verify" and len(ready) != shards:
                continue
            if job not in active:
                if len(history[name]) == 2:
                    exhausted.append(name)
                else:
                    submit(name, retry=True)
            elif slots > 0 and active[job] == (PREFIX + name, "JobHeldUser"):
                slurm("scontrol", "release", job)
                slots -= 1
                print(f"Released {name} {job}", flush=True)
        if exhausted and all(name in ready or name in exhausted for name in names[:-1]):
            raise RuntimeError(f"Retry limit reached for {exhausted}")
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    with (RUN / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manage(args.shards)
