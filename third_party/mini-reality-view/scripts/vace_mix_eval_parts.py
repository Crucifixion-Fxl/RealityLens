"""Score mixed-fit preview parts and publish the usual summary files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch

from ffgs_chase import DRIVES, KEYS, manifest_rows, rgb_image, sheet
from mrv.guide import CROP, key_image
from vace_aligned import ALPHA_THRESHOLD, SCENES, camera_grid
from vace_aligned_score import matched, read, real_summary, score, sim_summary

RUN = Path("runs/vace_mix")
FFGS = Path("runs/vace_aligned/ffgs")
BASELINE = Path("runs/vace_aligned/real-eval")
PROBE_DRIVE = "scene-0043"


def write(path, result):
    staged = path.with_suffix(".partial")
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(path)


def render_digest(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["checkpoint_sha256"]


def score_part(root, part):
    if part == "sim":
        out = root / "sim"
        digests = {render_digest(out / arm / f"{scene}_s0.pt")
                   for arm in ("aligned", "wrong") for scene in SCENES}
        if len(digests) != 1:
            raise ValueError("Sim outputs come from different checkpoints")
        result = sim_summary(out)
        write(out / "summary.json", result | {"checkpoint_sha256": digests.pop()})
        return
    out = root / "real" / "parts" / part
    digest = render_digest(out / "rgb" / f"{part}_s0.pt")
    result = score(out / "rgb", out / "score.json")
    if set(result["drives"]) != {f"{part}_s0"}:
        raise ValueError(f"{part}: expected one signed score")
    write(out / "receipt.json", {"checkpoint_sha256": digest})


def publish_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_suffix(".publish")
    staged.unlink(missing_ok=True)
    os.link(source, staged)
    staged.replace(destination)


def checkpoint_digest(checkpoint):
    with checkpoint.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def merge_real(root, checkpoint):
    digest = checkpoint_digest(checkpoint)
    out = root / "real"
    drives, inputs, timing, bindings = {}, {}, {}, []
    roll = out / "score-roll"
    for scene in sorted(DRIVES):
        part = out / "parts" / scene
        stem = f"{scene}_s0"
        if read(part / "receipt.json")["checkpoint_sha256"] != digest:
            raise ValueError(f"{scene}: score belongs to another checkpoint")
        signed = read(part / "score.json")
        binding = signed["binding"]
        if set(signed["drives"]) != {stem} or set(binding["inputs"]) != {f"{stem}.pt"}:
            raise ValueError(f"{scene}: unexpected signed score inputs")
        drives.update(signed["drives"])
        inputs.update(binding["inputs"])
        bindings.append(binding)
        timing[scene] = read(part / "timing.json")[scene]
        publish_file(part / "rgb" / f"{stem}.pt", out / "rgb" / f"{stem}.pt")
        publish_file(Path(signed["roll"]) / f"{stem}.pt", roll / f"{stem}.pt")
        for panel in (part / "panels").glob("*.png"):
            publish_file(panel, out / "panels" / panel.name)

    for field in ("score_rgb", "temporal_metrics", "wan_score", "sd_vae", "weights"):
        if any(binding[field] != bindings[0][field] for binding in bindings):
            raise ValueError(f"Signed shards differ at {field}")
    devices = sorted({binding["device"] for binding in bindings})
    aligned = {
        "roll": str(roll), "cold": None, "drives": drives,
        "binding": bindings[0] | {
            "device": devices[0] if len(devices) == 1 else devices,
            "src": str(out / "rgb"), "inputs": inputs,
            "inputs_sha": hashlib.sha256("".join(k + v for k, v in sorted(inputs.items())).encode()).hexdigest(),
            "ticks": sum(binding["ticks"] for binding in bindings),
            "wall_s": round(sum(binding["wall_s"] for binding in bindings), 1),
            "shards": bindings,
        },
    }
    result = real_summary(out, FFGS, aligned)
    matched(aligned, read(BASELINE / "score.json"))
    baseline = read(BASELINE / "summary.json")
    for row, reference in [(result["mean"], baseline["mean"])] + [
        (row, baseline["drives"][name]) for name, row in result["drives"].items()
    ]:
        row["mixed"] = row.pop("aligned")
        row["aligned_sim"] = reference["aligned"]
    write(out / "timing.json", timing)
    write(out / "score.json", aligned)
    write(out / "summary.json", result | {"checkpoint_sha256": digest})
    print(f"MIX_PREVIEW {checkpoint.stem} real {result['mean']}", flush=True)


def drive_video(root, scene, manifest, digest, merged):
    out = root / "real"
    destination = out / "panels" / f"{scene}.mp4"
    if destination.is_file():
        return
    rgb_dir = out / "rgb" if merged else out / "parts" / scene / "rgb"
    name = f"{scene}_s0.pt"
    flags = dict(map_location="cpu", weights_only=True, mmap=True)
    run = torch.load(rgb_dir / name, **flags)
    control = torch.load(FFGS / "rgb" / name, **flags)
    if (run["checkpoint_sha256"] != digest or
            any(not torch.equal(run[field], control[field]) for field in ("ticks", "ok", "hard"))):
        raise ValueError(f"{scene}: mismatched video timeline or checkpoint")
    ticks = run["ticks"].tolist()
    selected = (run["ok"] & ~run["hard"]).tolist()
    first = selected.index(True)
    labels = ("Real cameras", "FF-GS control · opacity ≥ 0.10", "Game key", "VACE mixed")

    def frame(i):
        tick = ticks[i]
        paths = [Path("data/nuscenes_full") / name for name in manifest[tick]["files"]]
        rgb = control["rgb"][i, :, CROP:].permute(1, 2, 0).numpy()
        covered = control["alpha"][i, CROP:].numpy() >= ALPHA_THRESHOLD
        cells = (camera_grid(paths), Image.fromarray(np.where(covered[..., None], rgb, 0)),
                 key_image(KEYS, scene, tick), rgb_image(run["rgb"][i]))
        return sheet(cells, labels, f"{scene} | tick {tick:04d}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_suffix(".partial.mp4")
    panel = frame(first)
    assert panel.size == (1024, 578)
    with subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1024x578", "-r", "10", "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "19", str(staged)],
        stdin=subprocess.PIPE,
    ) as video:
        for i in range(len(ticks)):
            if i != first and selected[i]:
                panel = frame(i)
            video.stdin.write(panel.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError(f"ffmpeg failed for {scene}")
    staged.replace(destination)
    print(f"MIX_VIDEO {root.name} {scene} {len(ticks)} frames", flush=True)


def drive_videos(root, checkpoint):
    merged = (root / "real" / "summary.json").is_file()
    manifest = manifest_rows()
    digest = checkpoint_digest(checkpoint)
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        futures = [pool.submit(drive_video, root, scene, manifest[scene], digest, merged) for scene in DRIVES]
        for future in futures:
            future.result()


def probe_turing(root, reference, report):
    part = root / "real" / "parts" / PROBE_DRIVE
    stem = f"{PROBE_DRIVE}_s0"
    actual = torch.load(part / "rgb" / f"{stem}.pt", map_location="cpu", weights_only=True)
    expected = torch.load(reference / "rgb" / f"{stem}.pt", map_location="cpu", weights_only=True)
    if actual["checkpoint_sha256"] != expected["checkpoint_sha256"]:
        raise ValueError("Turing probe requires the same checkpoint")
    same_rgb = torch.equal(actual["rgb"], expected["rgb"])
    same_score = json.dumps(read(part / "score.json")["drives"][stem], sort_keys=True) == json.dumps(
        read(reference / "score.json")["drives"][stem], sort_keys=True)
    result = {"approved": same_rgb and same_score, "identical_rgb": same_rgb, "identical_score": same_score}
    write(report, result)
    print(f"TURING_PARITY {result}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=(*DRIVES, "sim", "merge", "probe", "video"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.out / args.checkpoint.stem.replace("checkpoint-", "step-", 1)
    if args.part == "merge":
        merge_real(root, args.checkpoint)
    elif args.part == "video":
        drive_videos(root, args.checkpoint)
    elif args.part == "probe":
        score_part(root, PROBE_DRIVE)
        probe_turing(root, RUN / "previews" / root.name / "real", args.out / "parity.json")
    else:
        score_part(root, args.part)
