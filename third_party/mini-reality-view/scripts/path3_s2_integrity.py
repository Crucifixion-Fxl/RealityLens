"""Bind resumable Stage 2 artifacts to their exact input series."""
import hashlib
import json
from pathlib import Path

from path3_metrics import write_json

SWAP_RECEIVER, SWAP_DONOR = "scene-0274", "scene-0925"


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def bind(root, identity):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "input.json"
    if path.is_file():
        if read(path) != identity:
            raise ValueError(f"{root}: artifact identity changed")
    else:
        if any(root.iterdir()):
            raise ValueError(f"{root}: existing files lack provenance")
        write_json(path, identity)


def seal(root, files):
    write_json(root / "ready.json", {
        "input_sha256": sha256(root / "input.json"),
        "files": {path.name: file_record(path) for path in files},
    })


def verify_series(root, names=None, *, check_contents=True):
    receipt = root / "ready.json"
    ready = read(receipt)
    if ready["input_sha256"] != sha256(root / "input.json"):
        raise ValueError(f"{root}: series identity changed")
    if names is not None and set(ready["files"]) != set(names):
        raise ValueError(f"{root}: series membership changed")
    for name, record in ready["files"].items():
        check_record(root / name, record, check_contents)
    return sha256(receipt)


def file_record(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)}


def seal_file(path):
    write_json(path.with_suffix(".sha256.json"), file_record(path))


def check_record(path, receipt, check_contents):
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (receipt["size"], receipt["mtime_ns"]):
        raise ValueError(f"{path}: file stat changed")
    if check_contents and sha256(path) != receipt["sha256"]:
        raise ValueError(f"{path}: file contents changed")
    return receipt["sha256"]


def verify_file(path, *, check_contents=True):
    return check_record(path, read(path.with_suffix(".sha256.json")), check_contents)


def eval_identity(run, step, part, *, check_contents=False):
    checkpoint = run / "fit" / f"checkpoint-{step:05d}.pt"
    source = SWAP_DONOR if part == "swap" else part
    return {
        "checkpoint_sha256": verify_file(checkpoint, check_contents=check_contents),
        "control_sha256": verify_series(run / "val-sealed" / "controls" / source, check_contents=check_contents),
        "source": source,
    }


def verified_summary(run, step, scenes):
    path = run / "eval" / f"step-{step:05d}" / "summary.json"
    if not path.is_file():
        return False
    parts = scenes + (["swap"] if step == 2000 else [])
    expected = {part: eval_identity(run, step, part) for part in parts}
    summary = read(path)
    if summary["input_bindings"] != expected or summary["checkpoint_sha256"] != expected[scenes[0]]["checkpoint_sha256"]:
        raise ValueError(f"{path}: checkpoint or control digest changed")
    return True
