"""Start held jobs as shared-account slots open and retry incomplete mix stages."""
import argparse
import fcntl
from pathlib import Path
import time

from vace_aligned_big_queue import CAP, queue, slurm

RUN = Path("runs/vace_mix")
FIT = "mrv-vace-mix-fit"


def manage(stage):
    if stage == "render":
        shards = Path("runs/vace_aligned/big/shards")
        names = {f"mrv-ffgs-train-{path.stem}": (RUN / "shards" / f"{path.stem}.done",
                 "ffgs_train.sh", [path.stem]) for path in sorted(shards.glob("[0-9][0-9].json"))}
    else:
        names = {FIT: (RUN / "fit.done", "vace_mix_fit.sh", [])}
    if not names:
        raise ValueError("No jobs in stage plan")
    ledger = RUN / f"{stage}-jobs.tsv"
    previous = [line.split() for line in ledger.read_text().splitlines()] if ledger.exists() else []
    history = {name: [job for old_name, job in previous if old_name == name] for name in names}
    active = queue()
    while True:
        finished = {name for name, (marker, _, _) in names.items() if marker.is_file()}
        if len(finished) == len(names):
            return
        # Count every unrelated job, even when held. Only our own held jobs get deferred.
        slots = CAP - sum(name not in names or reason != "JobHeldUser" for name, reason in active.values())
        ready = stage == "render" or (
            (RUN / "shards").is_dir()
            and len(list((RUN / "shards").glob("[0-9][0-9].done"))) ==
            len(list(Path("runs/vace_aligned/big/shards").glob("[0-9][0-9].json")))
            and Path("runs/vace_aligned/big/windows.json").is_file()
        )
        for name, (_, script, args) in names.items():
            if name in finished:
                continue
            jobs = history[name]
            live = [job for job, (job_name, _) in active.items() if job_name == name]
            if len(live) > 1 or live and (not jobs or live[0] != jobs[-1]):
                raise RuntimeError(f"Job without a matching ledger entry: {name} {live}")
            if live:
                job = live[0]
            elif len(jobs) < 3:
                job = slurm("sbatch", "--parsable", "--hold", f"--job-name={name}",
                            str(RUN / "code" / "slurm" / script), *args).split(";")[0]
                jobs.append(job)
                with ledger.open("a") as stream:
                    print(name, job, file=stream)
                active[job] = (name, "JobHeldUser")
                print(f"Queued {name} {job}", flush=True)
            else:
                raise RuntimeError(f"{name} failed three attempts: {jobs}")
            if ready and slots > 0 and active[job][1] == "JobHeldUser":
                slurm("scontrol", "release", job)
                slots -= 1
                print(f"Released {name} {job}", flush=True)
        time.sleep(45)
        active = queue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "fit"))
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / f"{args.stage}-queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manage(args.stage)
