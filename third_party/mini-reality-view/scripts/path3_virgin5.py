"""Bind the frozen Path 3 evaluation to the independently sealed validation split."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path("runs/path3_virgin5")
STEP = 4000
TARGET = ROOT / "eval/step-04000"
LABELS = ("6 Real Cameras", "Model A", "MetaDrive Game Key", "Smoothed VACE Composite 4k")
SYSTEMS = ("model_a", "smoothed_raw", "smoothed_vace")
LATE_START = "scene-0558"
TICK_FIELDS = ("ticks", "ok", "hard", "restart")


def preflight():
    selection = json.loads((ROOT / "selection.json").read_bytes())
    manifest = json.loads((ROOT / "split.json").read_bytes())
    assert selection["scenes"] == manifest["scenes"]
    for filename in ("model_a_manifest.json", "stage1_manifest.json"):
        rows = json.loads((ROOT / filename).read_bytes())
        for scene in selection["scenes"]:
            first = int(scene == LATE_START and filename == "stage1_manifest.json")
            expected = list(range(first, manifest["per_drive"][scene]["ticks"]))
            actual = [row["tick"] for row in rows[scene]]
            if actual != expected:
                missing = sorted(set(expected) - set(actual))
                raise SystemExit(f"{scene}: {filename} does not cover the frozen tick grid; missing {missing}")
            if filename == "stage1_manifest.json":
                assert all(max(row["off_ms"]) <= 0 for row in rows[scene])


def prepare_baseline():
    import torch
    from path3_s2_integrity import read
    from train_vace_sim import atomic_save

    common = ROOT / "common-latents"
    unmasked = ROOT / "unmasked-latents"
    common.mkdir(exist_ok=True)
    unmasked.mkdir(exist_ok=True)
    causal = read(ROOT / "stage1_manifest.json")
    for scene, rows in causal.items():
        name = f"{scene}_s0.pt"
        original = (ROOT / "a-latents" / name).resolve(strict=True)
        target = common / name
        reference = torch.load(original, map_location="cpu", weights_only=True)
        ticks = [row["tick"] for row in rows]
        first = ticks[0]
        assert reference["ticks"].tolist()[first:] == ticks
        assert reference["src_ticks"].tolist() == reference["ticks"].tolist()
        if first:
            assert scene == LATE_START and first == 1
            link = unmasked / name
            if not link.is_symlink():
                link.symlink_to(original)
            assert link.resolve() == original
            for key in TICK_FIELDS + ("lat", "src_ticks"):
                reference[key] = reference[key][first:].clone()
            if not target.exists():
                atomic_save(reference, target)
            else:
                saved = torch.load(target, map_location="cpu", weights_only=True)
                assert all(torch.equal(reference[key], saved[key]) for key in TICK_FIELDS + ("lat", "src_ticks"))
        else:
            if not target.is_symlink():
                target.symlink_to(original)
            assert target.resolve() == original


def bind_mesh(mesh, destination):
    mesh.M1 = mesh.SEALED = ROOT
    mesh.RUN = destination


def controls(scene, mode):
    import path3_mesh_control as mesh

    bind_mesh(mesh, ROOT)
    if mode == "render":
        mesh.render(scene, None, hybrid=True, road_input=ROOT / "val-sealed/road")
        return

    mesh.prepare(scene)
    # Replay the prior association pass only to measure the paired tracker statistics.
    spec = importlib.util.spec_from_file_location("prior_mesh", ROOT / "frozen/prior_path3_mesh_control.py")
    previous = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = previous
    spec.loader.exec_module(previous)
    before = ROOT / "prior-tracker"
    (before / "poses").mkdir(parents=True, exist_ok=True)
    bind_mesh(previous, before)
    previous.prepare(scene)


def rollout(scene):
    import path3_empty_crossfade as crossfade

    crossfade.base.M1 = ROOT
    crossfade.anchored.VAL = ROOT / "val-sealed"
    crossfade.RUN = ROOT
    part = TARGET / "parts" / scene
    part.mkdir(parents=True, exist_ok=True)
    crossfade.rollout(scene, part, reference_root=ROOT / "common-latents")


def panels(scene, part, reference, score):
    from PIL import Image
    import torch
    from diffusers import AutoencoderKL

    from mrv.carmap import CROP, H, W
    from path3_panels import montage, open_rgb, sheet

    rows = json.loads((ROOT / "stage1_manifest.json").read_bytes())[scene]
    full = torch.load(part / "full.pt", map_location="cpu", weights_only=True).numpy()
    ticks = [row["tick"] for row in rows]
    assert ticks == reference["ticks"].tolist() and full.shape == (len(rows), H, W, 3)
    placement = score["placement_ticks"]
    stills = {placement[int(q * len(placement))] for q in (.2, .5, .8)}
    assert len(stills) == 3
    out = ROOT / "panels"
    out.mkdir(exist_ok=True)
    temporary = out / f".{scene}.{os.getpid()}.mp4"
    video = out / f"{scene}.mp4"
    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{2 * W}x{2 * H + 2}", "-r", "10", "-i", "-", "-threads", "2",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(temporary)]
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", local_files_only=True).cuda().eval()
    with torch.inference_mode(), subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
        try:
            for index, (row, vace) in enumerate(zip(rows, full, strict=True)):
                tick = row["tick"]
                key = open_rgb(ROOT / "keys" / scene / f"t{tick:04d}.jpg")
                model = Image.new("RGB", (W, H), (16, 21, 27))
                if reference["hard"][index]:
                    frame_labels = (LABELS[0], LABELS[1] + " · input unavailable", *LABELS[2:])
                else:
                    x = vae.decode(reference["lat"][index][None].to("cuda").float() / .18215).sample[0].clamp(-1, 1)
                    array = ((x + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
                    model.paste(Image.fromarray(array), (0, CROP))
                    frame_labels = LABELS
                frame = sheet((montage(Path("data/nuscenes_full"), row["files"]), model, key, Image.fromarray(vace)),
                              scene, tick, True, frame_labels, "")
                encoder.stdin.write(frame.tobytes())
                if tick in stills:
                    frame.save(out / f"{scene}_t{tick:04d}.png")
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"Panel encoding failed for {scene}")
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(temporary)])
    stream, = json.loads(probe)["streams"]
    assert (stream["width"], stream["height"], stream["avg_frame_rate"]) == (1024, 578, "10/1")
    assert int(stream["nb_frames"]) == len(rows)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(temporary), "-f", "null", "-"], check=True)
    temporary.replace(video)


def score(scene):
    import torch

    import path3_empty_smooth as smooth
    import path3_mesh_ablation as ablation
    from path3_empty_fit import frames_from
    from path3_metrics import write_json
    from path3_s2_integrity import read, sha256

    base = smooth.base
    base.M1 = ablation.M1 = ROOT
    bind_mesh(sys.modules["path3_mesh_control"], ROOT)
    smooth.SOURCE, smooth.RUN = ROOT / "prior-tracker", ROOT
    assert base.CROP == 32
    part = TARGET / "parts" / scene
    raw = part / "raw"
    name = f"{scene}_s0"
    common = ROOT / "common-latents" / f"{name}.pt"
    reference = torch.load(common, map_location="cpu", weights_only=True)
    assert reference["snapshot_step"] == 20000 and reference["method"] == "independent"
    ticks = reference["ticks"].tolist()
    assert ticks == [row["tick"] for row in read(ROOT / "stage1_manifest.json")[scene]]
    assert all((ROOT / "keys" / scene / f"t{tick:04d}.jpg").is_file() for tick in ticks)
    raw_path = raw / "rgb" / f"{name}.pt"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not (raw / "score.json").is_file():
        source = torch.from_numpy(frames_from(ROOT / "val-sealed/controls", scene, ticks))
        metadata = {key: reference[key] for key in TICK_FIELDS}
        base.vace.atomic_save(metadata | {"rgb": source[:, base.CROP:].permute(0, 3, 1, 2).contiguous()}, raw_path)
        ablation.score(raw, scene, raw_path)
    composite_path = part / "rgb" / f"{name}.pt"
    for path in (raw_path, composite_path):
        candidate = torch.load(path, map_location="cpu", weights_only=True)
        assert all(torch.equal(candidate[key], reference[key]) for key in TICK_FIELDS), path
        del candidate
    if not (part / "score.json").is_file():
        base.score(STEP, scene, run=ROOT)

    baseline = read(ROOT / "model_a_signed.json")
    m1 = read(Path("runs/path3_m1/model_a_signed.json"))
    assert baseline["binding"]["weights"] == m1["binding"]["weights"]
    assert baseline["binding"]["inputs"][f"{name}.pt"] == sha256(common)
    accepted = [tick for tick, ok in zip(ticks, (reference["ok"] & ~reference["hard"]).tolist(), strict=True) if ok]
    assert baseline["drives"][name]["accepted"] == len(accepted)
    assert baseline["drives"][name]["placement_ticks"] == [tick for tick in accepted if tick % 5 == 0]
    scored = {"model_a": baseline, "smoothed_raw": base.signed_score(raw / "score.json", scene, raw_path),
              "smoothed_vace": base.signed_score(part / "score.json", scene, composite_path)}
    receipt = part / "receipt.json"
    root = ROOT / "receipts"
    root.mkdir(exist_ok=True)
    for system, payload in scored.items():
        assert payload["binding"]["score_rgb"] == base.SCORE_RGB_SHA and payload["binding"]["bound_before_scoring"]
        assert payload["drives"][name]["scorer_sha"] == base.SCORER_SHA
        assert all(payload["drives"][name][field] == baseline["drives"][name][field]
                   for field in ("ticks", "accepted", "placement_ticks"))
        write_json(root / f"{scene}-{system}.json",
                   {key: value for key, value in payload.items() if key != "drives"} | {"drives": {name: payload["drives"][name]}})
    write_json(part / "tracker.json", smooth.stability(scene))
    write_json(part / "accepted-ticks.json", accepted)
    if not (ROOT / "panels" / f"{scene}.mp4").is_file():
        panels(scene, part, reference, baseline["drives"][name])
    write_json(receipt, {system: payload["drives"][name] for system, payload in scored.items()})


def merge():
    import path3_empty_smooth as smooth
    from path3_metrics import write_json
    from path3_s2_integrity import read, sha256

    selection = ROOT / "selection.json"
    scenes = read(selection)["scenes"]
    base = smooth.base
    drives, tracker = {}, {}
    for scene in scenes:
        part = TARGET / "parts" / scene
        receipts = read(part / "receipt.json")
        ref = receipts["model_a"]
        assert all(row["accepted"] == ref["accepted"] and row["placement_ticks"] == ref["placement_ticks"]
                   for row in receipts.values())
        drives[scene] = {system: {key: row[key] for key in base.METRICS} for system, row in receipts.items()}
        drives[scene]["placement_ticks"] = ref["placement_ticks"]
        drives[scene]["accepted"] = ref["accepted"]
        drives[scene]["accepted_ticks"] = read(part / "accepted-ticks.json")
        tracker[scene] = read(part / "tracker.json")
        assert len(list((ROOT / "panels").glob(f"{scene}_*.png"))) == 3
        assert (ROOT / "panels" / f"{scene}.mp4").is_file()
    unmasked = read(ROOT / "model_a_unmasked_scene-0558.json")
    original = unmasked["drives"][f"{LATE_START}_s0"]
    assert original["scorer_sha"] == base.SCORER_SHA and original["ticks"] == 201
    assert unmasked["binding"]["inputs"][f"{LATE_START}_s0.pt"] == sha256(ROOT / "a-latents" / f"{LATE_START}_s0.pt")
    assert original["accepted"] == drives[LATE_START]["accepted"] + 1
    assert original["placement_ticks"] == [0, *drives[LATE_START]["placement_ticks"]]
    summary = {
        "split_sha256": sha256(selection), "seed": 0, "top_crop_rows": base.CROP,
        "score_rgb_sha256": base.SCORE_RGB_SHA, "scorer_sha1_prefix": base.SCORER_SHA,
        "signed_placement_ticks": sum(len(row["placement_ticks"]) for row in drives.values()),
        "metric_definitions": {"recall": "edge recall"},
        "macro": {system: {metric: mean(row[system][metric] for row in drives.values()) for metric in base.METRICS}
                  for system in SYSTEMS},
        "drive_wins_vs_model_a_car_f1": {
            system: sum(row[system]["car_f1"] > row["model_a"]["car_f1"] for row in drives.values())
            for system in SYSTEMS[1:]
        },
        "drives": drives,
        "scene-0558_model_a_unmasked_note": {
            "input_ticks": [0, 200], "excluded_from_comparison": True,
            **{key: original[key] for key in (*base.METRICS, "accepted", "placement_ticks")},
        },
        "tracker_stability": {"aggregate": smooth.summarize_stability(tracker),
                              "drives": {scene: smooth.summarize_stability({scene: row}) for scene, row in tracker.items()}},
    }
    write_json(ROOT / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "prepare-baseline", "prepare", "render", "rollout", "score", "merge"))
    parser.add_argument("scene", nargs="?")
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight()
    elif args.mode == "prepare-baseline":
        prepare_baseline()
    elif args.mode in {"prepare", "render"}:
        controls(args.scene, args.mode)
    elif args.mode == "merge":
        merge()
    elif args.mode == "rollout":
        rollout(args.scene)
    else:
        score(args.scene)
