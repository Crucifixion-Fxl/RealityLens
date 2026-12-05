"""Preview, score and package the five-drive raw mesh validation run."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from mrv.carmap import CROP
from mrv.wan_plan import weights_resolved
from path3_mesh_control import H, M1, RUN, SEALED, W, read
from path3_metrics import write_json
from path3_panels import montage, open_rgb, sheet
from path3_s2_integrity import sha256

LABELS = ("6 Real Cameras", "Camera-Only 3D Mesh", "MetaDrive Ground Truth Key", "Model A")
METRICS = ("car_f1", "recall", "road_iou", "ghosts", "flips")
RGB_SHA = "a99309e3d39ae08f9bc8d567a3c318974f9b4bfd14638e2ccfeea52b714a6d7f"
SCORER_SHA = "764dd3ec95db"
DATA = Path("data/nuscenes_full")


def geometry(scene, tick):
    stem = f"t{tick:04d}"
    row = read(SEALED / "stage1_manifest.json")[scene][tick]
    frames = (montage(DATA, row["files"]),
              open_rgb(RUN / "geometry" / scene / f"{stem}.png"),
              open_rgb(M1 / "keys" / scene / f"{stem}.jpg"),
              open_rgb(RUN / "road" / scene / f"{stem}.png"))
    sheet(frames, scene, tick, True, (*LABELS[:3], "SegFormer Road Canvas"), "").save(
        RUN / "geometry" / f"{scene}_{stem}.png"
    )


def key_path(scene, tick):
    return M1 / "keys" / scene / f"t{tick:04d}.jpg"


def control_path(scene, tick):
    return RUN / "controls" / scene / f"t{tick:04d}.png"


def validate_score(scene):
    payload = read(RUN / f"{scene}-score.json")
    baseline = read(M1 / "model_a_signed.json")
    binding = payload["binding"]
    assert binding["score_rgb"] == RGB_SHA and binding["bound_before_scoring"]
    assert weights_resolved(binding["weights"]) and binding["weights"] == baseline["binding"]["weights"]
    name = f"{scene}_s0"
    assert binding["inputs"][f"{name}.pt"] == sha256(RUN / "rgb" / scene / f"{name}.pt")
    assert set(payload["drives"]) == {name}
    result, reference = payload["drives"][name], baseline["drives"][name]
    assert result["scorer_sha"] == reference["scorer_sha"] == SCORER_SHA
    for field in ("ticks", "accepted", "placement_ticks"):
        assert result[field] == reference[field]
    return result, reference


def score(scene):
    repo = Path.cwd()
    scorer = repo / "scripts"
    assert sha256(scorer / "score_rgb.py") == RGB_SHA
    assert hashlib.sha1((scorer / "temporal_metrics.py").read_bytes()).hexdigest()[:12] == SCORER_SHA
    rows = read(SEALED / "stage1_manifest.json")[scene]
    name = f"{scene}_s0"
    reference = torch.load(M1 / "a-latents" / f"{name}.pt", map_location="cpu", weights_only=True)
    assert reference["ticks"].tolist() == [r["tick"] for r in rows]
    full = np.stack([np.asarray(open_rgb(control_path(scene, r["tick"]))) for r in rows])
    assert full.shape == (len(rows), H, W, 3)
    metadata = {k: reference[k] for k in ("ticks", "ok", "hard", "restart")}
    rgb_dir = (RUN / "rgb" / scene).absolute()
    rgb_dir.mkdir(parents=True, exist_ok=True)
    torch.save(metadata | {"method": "camera-only-mesh",
                           "rgb": torch.from_numpy(full[:, CROP:]).permute(0, 3, 1, 2).contiguous()},
               rgb_dir / f"{name}.pt")
    cwd = (RUN / "signed").absolute()
    (cwd / "data/sim").mkdir(parents=True, exist_ok=True)
    for target, source in ((cwd / "scripts", scorer), (cwd / "data/sim/keys_tpv10", (M1 / "keys").absolute())):
        try:
            target.symlink_to(source, target_is_directory=True)
        except FileExistsError:
            assert target.resolve() == source.resolve()
    subprocess.run([sys.executable, "scripts/score_rgb.py", "--rgb", rgb_dir,
                    "--out", (RUN / f"{scene}-score.json").absolute()], cwd=cwd, check=True)
    result, _ = validate_score(scene)
    panels(scene, rows, reference, result["placement_ticks"])


@torch.inference_mode()
def panels(scene, rows, reference, score_ticks):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", local_files_only=True).cuda().eval()
    assert reference["snapshot_step"] == 20000 and reference["method"] == "independent"
    out = RUN / "panels"
    out.mkdir(exist_ok=True)
    stills = {score_ticks[int(q * len(score_ticks))] for q in (.2, .5, .8)}
    pending = out / f".{scene}.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1024x578", "-r", "10", "-i", "-", "-threads", "2", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "19", str(pending)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i, row in enumerate(rows):
            tick = row["tick"]
            available = not bool(reference["hard"][i])
            model = Image.new("RGB", (W, H), (16, 21, 27))
            if available:
                latent = reference["lat"][i][None].cuda().float() / .18215
                rgb = ((vae.decode(latent).sample[0].clamp(-1, 1) + 1) * 127.5).round().byte()
                model.paste(Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy()), (0, CROP))
            cards = (montage(DATA, row["files"]), open_rgb(control_path(scene, tick)),
                     open_rgb(key_path(scene, tick)), model)
            frame = sheet(cards, scene, tick, available, LABELS)
            encoder.stdin.write(frame.tobytes())
            if tick in stills:
                frame.save(out / f"{scene}_t{tick:04d}.png")
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"ffmpeg failed for {scene}")
    pending.replace(out / f"{scene}.mp4")


def merge():
    scenes = read(M1 / "split.json")["scenes"]
    expected = read(SEALED / "stage1_manifest.json")
    drives = {}
    for scene in scenes:
        result, reference = validate_score(scene)
        length = len(expected[scene])
        assert len(list((RUN / "controls" / scene).glob("t*.png"))) == length
        assert len(list((RUN / "panels").glob(f"{scene}_t*.png"))) == 3
        mp4 = RUN / "panels" / f"{scene}.mp4"
        video, = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,duration,nb_frames", "-of", "json", str(mp4),
        ]))["streams"]
        assert (video["width"], video["height"], video["avg_frame_rate"]) == (1024, 578, "10/1")
        assert float(video["duration"]) >= 10 and int(video["nb_frames"]) == length
        drives[scene] = {
            **{k: result[k] for k in METRICS},
            "model_a": {k: reference[k] for k in METRICS},
            "placement_ticks": result["placement_ticks"],
            "rendered_ticks": length,
        }
    render_count = sum(d["rendered_ticks"] for d in drives.values())
    placement_count = sum(len(d["placement_ticks"]) for d in drives.values())
    assert render_count == 975 and placement_count == 199
    write_json(RUN / "summary.json", {
        "rendered_ticks": render_count, "signed_placement_ticks": placement_count,
        "seed": 0, "score_rgb_sha256": RGB_SHA, "scorer_sha1_prefix": SCORER_SHA, "top_crop_rows": CROP,
        "macro": {k: mean(d[k] for d in drives.values()) for k in METRICS},
        "model_a_macro": {k: mean(d["model_a"][k] for d in drives.values()) for k in METRICS},
        "drive_wins": sum(d["car_f1"] > d["model_a"]["car_f1"] for d in drives.values()),
        "drives": drives,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["geometry", "score", "merge"])
    p.add_argument("scene", nargs="?")
    p.add_argument("tick", type=int, nargs="?")
    a = p.parse_args()
    if a.mode == "geometry":
        geometry(a.scene, a.tick)
    elif a.mode == "score":
        score(a.scene)
    else:
        merge()
