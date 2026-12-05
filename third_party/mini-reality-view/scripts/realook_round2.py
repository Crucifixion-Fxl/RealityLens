"""Build one native 832x480 VACE cache from pairs2, including carft, moving hints and lidar trust."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("MRV_CARFT_WH", "832x480")
import realook_carft as carft
import realook_mov as mov

probe = carft.probe
TRUST_ALPHA = 128  # uint8 alpha >= 0.5
TRUST_MIN = .25
CELLS = (5, carft.H // 8, carft.W // 8)
COUNTS = ("static_cells", "moving_cells", "trust_weighted_cells", "zero_cells")
SUPPORT_COUNTS = (*COUNTS[:-1], "static_car_cells")
RING_CLIP = "scene-0164_back_102"
MIN_WEIGHT_MASS = 1e-6
MANIFEST_VERSION = 2
PREP_SECONDS_PER_CLIP = 40.7
PREP_TARGET_S = 8 * 3600
PREP_HEADROOM = 1.2


def read_pair(path):
    with np.load(path) as source:
        meta = json.loads(str(source["meta"]))
        if not mov.native_pair(meta) or meta["clip"] != path.stem:
            raise ValueError(f"{path}: expected named pairs2-v1 clip")
        pair = mov.pair_arrays(source, meta)
        for key, dtype in (("trust", np.uint8), ("trust_seen", np.bool_)):
            pair[key] = source[key]
            if pair[key].shape != pair["alpha"].shape or pair[key].dtype != dtype:
                raise ValueError(f"{path}: invalid {key}")
    return pair, meta


def trust_multiplier(pair, kept):
    eligible = kept & pair["trust_seen"] & (pair["alpha"] >= TRUST_ALPHA)
    pixel = np.ones(kept.shape, np.float32)
    pixel[eligible] = TRUST_MIN + (1 - TRUST_MIN) * (pair["trust"][eligible].astype(np.float32) / 255)
    # Wan slot 0 uses just frame 0. Each subsequent slot covers four frames.
    return np.stack([group.reshape(len(group), carft.H // 8, 8, carft.W // 8, 8).mean((0, 2, 4))
                     for group in (pixel[:1], *np.split(pixel[1:], 4))])


def example(a, clip, pair, zones, motion, motion_meta):
    augmented = mov.coverage_choice(clip)
    rgb, coverage, redraw, hint, valid = carft.moving_inputs(pair, zones, motion, augmented, 0)
    base, moving = carft.combined_moving(a, zones, motion, motion_meta)
    static = (base == a.static_weight) & ~moving
    if not carft.eligible(carft.weight_support(base, a), a):
        base[static] = 1
        static[:] = False
    multiplier = trust_multiplier(pair, coverage & ~redraw)
    weight = base * multiplier
    masks = dict(static_cells=static, moving_cells=moving, trust_weighted_cells=(base > 0) & (multiplier < 1),
                 zero_cells=weight == 0)
    counts = {key: int(mask.sum()) for key, mask in masks.items()}
    counts["static_car_cells"] = int((static & carft.latent_cells(zones["high_veh"])).sum())
    return (rgb, coverage, redraw, hint, valid), weight, masks, counts


def plan(a):
    if a.sample:
        pool = sorted(set(a.sample_list.read_text().split()))
        if len(pool) < 30 or RING_CLIP not in pool:
            raise ValueError("expected the pairs2 sample including the ring clip")
        clips = sorted([RING_CLIP, *random.Random(0).sample([c for c in pool if c != RING_CLIP], 29)])
    else:
        with a.plan.open() as source:
            clips = [json.loads(line)["clip"] for line in source]
    if not clips or len(clips) != len(set(clips)) or any(Path(c).name != c for c in clips):
        raise ValueError("empty, duplicate or invalid pairs2 clip names")
    missing = [c for c in clips if not (a.pairs / f"{c}.npz").is_file()]
    if missing:
        raise ValueError(f"missing {len(missing)} planned pairs2 clips: {missing[:5]}")
    plan_path = a.root / "clips.json"
    if not a.sample and plan_path.exists() and json.loads(plan_path.read_text()) != clips:
        raise ValueError(f"{plan_path}: existing run has a different plan")
    probe.atomic_json(plan_path, clips)
    max_clips = int(PREP_TARGET_S / (PREP_SECONDS_PER_CLIP * PREP_HEADROOM))
    shards = 1 if a.sample else (len(clips) + max_clips - 1) // max_clips
    print(f"PLAN {len(clips)} clips, {shards} prep shards", file=sys.stderr, flush=True)
    print(shards)


def files(a):
    clips = json.loads((a.root / "clips.json").read_text())
    return [a.pairs / f"{clip}.npz" for clip in clips[a.shard::a.shards]]


def prep(a):
    import torch
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    import ffgs_chase as f

    paths = iter(files(a))
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    scenes = {s["name"]: s for s in nusc.scene}
    held = json.loads(a.held_out.read_text())
    train = set(create_splits_scenes()["train"]) - set().union(*(held[k] for k in
                                                                ("dev", "decision", "final", "dev_features")))
    carft.ZONE_STATE.update(nusc=nusc, by_name=scenes, a=a, settings=carft.zone_settings(a))
    sh_path = a.repo / "models/gaussian/gaussian-splatting/utils/sh_utils.py"
    spec = spec_from_file_location("drivingforward_sh_utils", sh_path)
    sh_utils = module_from_spec(spec)
    spec.loader.exec_module(sh_utils)
    def build_model():
        model = f.SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=carft.WH)
        model.chase_culls = False
        return model

    model = None
    # Bind to the actual deployment and weights even when the pairs2 bytes stay the same.
    recipe = dict(rev=subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip(),
                  weights={name: probe.sha256_file(a.repo / "weights_SF" / name)
                           for name in ("depth_net.pth", "gs_net.pth")},
                  sh_utils=probe.sha256_file(sh_path), code=mov.warp_code(),
                  settings=mov.warp_settings())
    if a.sample and a.shard == 0:
        model = build_model()
        ring_check(a, nusc, scenes, model)

    def prepare_zones(path):
        with np.load(path) as pair:
            meta = json.loads(str(pair["meta"]))
        if not mov.native_pair(meta) or meta["scene"] not in train or meta["clip"] != path.stem:
            raise ValueError(f"{path}: expected a pairs2 clip in the unsealed training split")
        stat = carft.clip_zones(path)
        if "error" in stat:
            raise ValueError(f"{path}: {stat['error']}")
        zone_path = a.root / "zones" / path.name
        with np.load(zone_path) as archive:
            zone_meta = json.loads(str(archive["meta"]))
        return path, meta["scene"], zone_meta["pair_sha256"], stat["high_cells"]

    # Overlap CPU zone prep for one clip with the current clip's moving warp.
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_path = next(paths, None)
        pending = pool.submit(prepare_zones, next_path) if next_path is not None else None
        while pending is not None:
            path, scene, pair_sha, static_cells = pending.result()
            next_path = next(paths, None)
            pending = pool.submit(prepare_zones, next_path) if next_path is not None else None
            out = a.moving_examples / path.name
            if out.is_file():
                with np.load(out) as existing:
                    old = json.loads(str(existing["meta"]))
                if (old.get("clip") == path.stem and old.get("input_sha256") == pair_sha
                        and old.get("recipe") == recipe):
                    print(f"PREP kept {path.stem}", flush=True)
                    continue
            if model is None:
                model = build_model()
            with torch.inference_mode():
                result = mov.prepare_clip(a, nusc, model, scenes[scene], path, sh_utils)
            record = json.loads(str(result["meta"]))
            if record["input_sha256"] != pair_sha:
                raise ValueError(f"{path}: changed between zone prep and moving prep")
            motion = {k: result[k] for k in ("weight", "redraw", "hint", "valid", "blocked")}
            probe.atomic_npz(out, **motion, meta=np.array(json.dumps(dict(record, recipe=recipe))))
            print(f"PREP {path.stem} static={static_cells} warp={record['high_cells']}", flush=True)


def ring_check(a, nusc, scenes, model):
    import ffgs_chase as f
    from mrv.nusc import CAMS, ego_to_world, sensor_to_world
    from realook_pairs2 import LENS_M, intrinsic, scaled_intrinsic
    import torch

    pair, meta = read_pair(a.pairs / f"{RING_CLIP}.npz")
    cam, targets, rigs = mov.pair_frames(nusc, scenes[meta["scene"]], meta, RING_CLIP)
    frame = 8
    rig = rigs[frame]
    source = rig[CAMS.index(cam)]
    origin = np.linalg.inv(ego_to_world(nusc, rig[CAMS.index("CAM_FRONT")]))
    model_wh = carft.WH
    with torch.inference_mode():
        data = model.batch(a.dataroot, [sd["filename"] for sd in rig],
                           np.stack([intrinsic(nusc, sd) for sd in rig]),
                           np.stack([origin @ sensor_to_world(nusc, sd) for sd in rig]))
        fields, _ = model.predict(data)
        tiles = []
        for name, sd in (("Same pose", source), ("Shifted pose", targets[frame])):
            pose = origin @ sensor_to_world(nusc, sd)
            eye = pose[:3, 3]
            xyz = fields[0]
            keep = (xyz - torch.as_tensor(eye, dtype=xyz.dtype, device=xyz.device)).norm(dim=-1) >= LENS_M
            cloud = tuple(field[keep] for field in fields)
            k = scaled_intrinsic(intrinsic(nusc, sd), sd["width"], sd["height"])
            view = model.target(k, np.linalg.inv(pose), eye, model_wh)
            alpha = model.coverage(cloud, view, model_wh)
            rgb = f.u8(f.unpremultiply(model.render(cloud, view, model_wh), alpha)).permute(1, 2, 0).numpy()
            tiles.append((name, rgb, f.u8(alpha).numpy()))
    saved = pair["alpha"][frame]
    tiles.append(("Saved pairs2", pair["rgb"][frame], saved))
    roi = np.s_[300:424, 70:300]
    report = dict(clip=RING_CLIP, frame=frame, keep_alpha=carft.KEEP,
                  shifted_alpha_mean_abs_error=float(np.abs(tiles[1][2].astype(np.int16) - saved).mean()),
                  shifted_rgb_mean_abs_error=float(np.abs(tiles[1][1].astype(np.int16) - pair["rgb"][frame]).mean()),
                  roi=[70, 300, 300, 424], poses={})
    w, h = model_wh
    canvas = Image.new("RGB", (2 * w, (h + 22) * len(tiles)))
    draw = ImageDraw.Draw(canvas)
    for i, (name, rgb, alpha) in enumerate(tiles):
        # Display the same opacity-composited RGB used in the pairs2 sheet.
        control = (rgb.astype(np.float32) * alpha[..., None] / 255).astype(np.uint8)
        y = i * (h + 22)
        canvas.paste(Image.fromarray(control), (0, y + 22))
        canvas.paste(Image.fromarray(alpha), (w, y + 22))
        draw.text((5, y + 4), f"{name} RGB x opacity", fill="white")
        draw.text((w + 5, y + 4), f"{name} alpha", fill="white")
        crop = alpha[roi]
        report["poses"][name] = dict(under_keep=float((crop < carft.KEEP).mean()),
                                     under_half=float((crop < TRUST_ALPHA).mean()),
                                     alpha_quantiles=np.quantile(crop, [.05, .5, .95]).tolist(),
                                     alpha_x160=alpha[280:451, 160].tolist(),
                                     composite_x160=control[280:451, 160].mean(1).round(1).tolist())
    canvas.save(a.root / "ring.png")
    probe.atomic_json(a.root / "ring.json", report)
    print(f"RING shifted-vs-saved alpha MAE={report['shifted_alpha_mean_abs_error']:.4f}", flush=True)


def weight_mass(weight, name):
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError(f"{name}: nonfinite or negative weight")
    return float(weight.sum(dtype=np.float64))


def encoded_record(path, clip, identity, expected_sha256=None):
    import torch

    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{path}: SHA-256 mismatch")
    item = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    meta = item["meta"]
    if (meta["clip"] != clip or meta["identity"] != identity or identity["clip"] != clip
            or identity["wh"] != list(carft.WH) or meta["hint"] != "moving_splat"):
        raise ValueError(f"{path}: encoded clip identity mismatch")
    for key, channels, dtype in (("x0", 16, torch.bfloat16), ("context", 96, torch.bfloat16),
                                  ("weight", 1, torch.float32)):
        tensor = item[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != (1, channels, *CELLS)
                or tensor.dtype != dtype or not tensor.isfinite().all()):
            raise ValueError(f"{path}: invalid {key} tensor")
    weight = item["weight"].numpy()
    mass = weight_mass(weight, path)
    counts = meta["loss_cells"]
    zero = int((weight == 0).sum())
    if (mass <= MIN_WEIGHT_MASS or set(counts) != {*SUPPORT_COUNTS, "zero_cells"} or counts["zero_cells"] != zero
            or any(type(counts[k]) is not int or not 0 <= counts[k] <= weight.size - zero for k in SUPPORT_COUNTS)
            or counts["static_car_cells"] > counts["static_cells"]
            or counts["moving_cells"] + counts["static_cells"] > weight.size - zero):
        raise ValueError(f"{path}: invalid loss counts or negligible positive weight mass")
    if not isinstance(meta["tags"], dict) or not np.isfinite(meta["worst_gap_s"]):
        raise ValueError(f"{path}: invalid weather tags or sync gap")
    return dict({k: meta[k] for k in ("clip", "cam", "tags", "worst_gap_s", "loss_cells", "identity")},
                file=path.name, sha256=digest, weight_mass=mass)


def encode(a):
    import diffusers
    import torch
    from mrv.wan_cond import wan_encode
    from train_vace_sim import BASE, BASE_REVISION, as_video, atomic_save, load_codec

    probe.check_env()
    device, dtype = carft.codec_device_dtype()
    identity_code = probe.digest(carft.encode_code_digest(), probe.sha256_file(Path(__file__)), mov.warp_code(),
                                 BASE, BASE_REVISION, diffusers.__version__, torch.__version__, str(dtype),
                                 carft.zone_settings(a), a.min_high_cells, a.min_high_slots)
    a.cache.mkdir(parents=True, exist_ok=True)
    vae = None
    receipts, rejected = [], []
    for path in files(a):
        clip = path.stem
        kind = "moving_splat"
        identity = carft.example_identity(a, clip, kind, identity_code)
        out = a.cache / f"round2_{clip}.pt"
        tile = a.root / "tiles" / f"{clip}.jpg"
        if out.is_file() and (not a.sample or tile.is_file()):
            try:
                receipts.append(encoded_record(out, clip, identity))
            except (ValueError, RuntimeError, OSError, KeyError, EOFError, UnpicklingError) as error:
                print(f"ENCODE rebuild {clip}: {error}", flush=True)
            else:
                print(f"ENCODE kept {clip}", flush=True)
                continue
        pair, meta = read_pair(path)
        if not isinstance(meta["tags"], dict) or not np.isfinite(meta["worst_gap_s"]):
            raise ValueError(f"{path}: invalid weather tags or sync gap")
        with np.load(a.root / "zones" / path.name) as archive:
            zones = {k: archive[k] for k in ("ids", "poses", "car", "weight", "high_veh")}
        motion, motion_meta = carft.load_moving(a.moving_examples / path.name, identity["pair_sha256"])
        inputs, weight, masks, counts = example(a, clip, pair, zones, motion, motion_meta)
        mass = weight_mass(weight, clip)
        if mass <= MIN_WEIGHT_MASS:
            reason = "negligible_positive_weight_mass"
            out.unlink(missing_ok=True)
            rejected.append(dict(clip=clip, reason=reason, weight_mass=mass, identity=identity))
            print(f"REJECT {clip} {reason} ({mass:g})", flush=True)
            continue
        if vae is None:
            vae = load_codec(device, dtype)
        with torch.inference_mode():
            context = probe.encode_3zone_context(vae, *inputs).cpu().to(torch.bfloat16)
            x0 = wan_encode(vae, as_video(pair["target"], device)).cpu().to(torch.bfloat16)
        meta = dict(meta, hint=kind, carft=True, identity=identity, static_weight=a.static_weight,
                    hole_augmented=identity["hole_augmented"], loss_cells=counts)
        atomic_save(dict(x0=x0, context=context, weight=torch.from_numpy(weight[None, None]), meta=meta), out)
        receipts.append(encoded_record(out, clip, identity))
        if a.sample:
            write_tile(tile, meta, pair["target"], inputs, weight, masks)
        print(f"ENCODE wrote {clip} {counts}", flush=True)
    probe.atomic_json(a.root / f"encoded-{a.shard}.json", dict(accepted=receipts, rejected=rejected))


def write_tile(path, meta, target, inputs, weight, masks):
    rgb, coverage, redraw, hint, valid = inputs
    # Take a frame in the latent slot with the strongest moving support, if present.
    moving = masks["moving_cells"].sum((1, 2))
    slot = int(moving.argmax()) if moving.any() else carft.slot_of(8)
    frame = min(slot * 4, carft.FRAMES - 1)
    composed = np.where((coverage[frame] & ~redraw[frame])[..., None], rgb[frame], 0)
    composed[redraw[frame] & valid[frame]] = hint[frame][redraw[frame] & valid[frame]]
    color = np.zeros((*weight[slot].shape, 3), np.float32)
    color[:] = (125, 125, 125)
    for key, ink in zip(COUNTS, [(44, 208, 91), (57, 204, 242), (242, 172, 49), (195, 45, 51)]):
        color[masks[key][slot]] = ink
    color *= np.where(weight[slot] > 0, .35 + .65 * np.minimum(weight[slot], 1), 1)[..., None]
    w, h = 320, 184
    row = Image.new("RGB", (3 * w, h + 23), (22, 22, 25))
    for j, arr in enumerate((target[frame], composed, color.astype(np.uint8))):
        resample = Image.Resampling.NEAREST if j == 2 else Image.Resampling.LANCZOS
        row.paste(Image.fromarray(arr).resize((w, h), resample), (j * w, 23))
    draw = ImageDraw.Draw(row)
    draw.text((5, 4), f"{meta['clip']}  f{frame}", fill="white")
    counts = meta["loss_cells"]
    draw.text((2 * w + 5, 4), f"static {counts['static_cells']}   warp {counts['moving_cells']}   "
              f"trust {counts['trust_weighted_cells']}   zero {counts['zero_cells']}", fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    row.save(path, quality=94)


def check_corrupt_sample(a, file):
    with TemporaryDirectory(dir=a.root) as temp:
        root = Path(temp)
        cache = root / "cache"
        cache.mkdir()
        for path in [a.root / "clips.json", *a.root.glob("encoded-*.json")]:
            shutil.copyfile(path, root / path.name)
        for path in a.cache.glob("*.pt"):
            if path.name == file:
                data = bytearray(path.read_bytes())
                data[len(data) // 2] ^= 1
                (cache / path.name).write_bytes(data)
            else:
                (cache / path.name).symlink_to(path.resolve())
        try:
            finish(argparse.Namespace(root=root, cache=cache, shards=a.shards, sample=False))
        except ValueError as error:
            if "SHA-256 mismatch" not in str(error):
                raise
        else:
            raise AssertionError("finish accepted a corrupted sample tensor file")
        if (root / "cache_manifest.json").exists():
            raise AssertionError("finish published a corrupted sample")
        print(f"PASS finish rejected corrupted {file} without publishing", flush=True)


def finish(a):
    clips = json.loads((a.root / "clips.json").read_text())
    receipts, rejected = [], []
    for shard in range(a.shards):
        report = json.loads((a.root / f"encoded-{shard}.json").read_text())
        rows = [*report["accepted"], *report["rejected"]]
        planned = clips[shard::a.shards]
        if sorted(item["clip"] for item in rows) != sorted(planned):
            raise ValueError(f"shard {shard}: encode receipts must cover the planned clips exactly once")
        receipts.extend(report["accepted"])
        rejected.extend(report["rejected"])
    if not receipts:
        raise ValueError("all planned clips were rejected")
    expected = sorted(f"round2_{item['clip']}.pt" for item in receipts)
    if sorted(p.name for p in a.cache.glob("*.pt")) != expected:
        raise ValueError("encoded PT files differ from the accepted clips")
    for item in rejected:
        if (item["identity"]["clip"] != item["clip"] or item["reason"] != "negligible_positive_weight_mass"
                or not 0 <= item["weight_mass"] <= MIN_WEIGHT_MASS):
            raise ValueError(f"{item['clip']}: invalid rejection")
    counts = Counter()
    for item in receipts:
        clip = item["clip"]
        path = a.cache / f"round2_{clip}.pt"
        if encoded_record(path, clip, item["identity"], item["sha256"]) != item:
            raise ValueError(f"{path}: serialized content disagrees with its encode receipt")
        counts.update(item["loss_cells"])
    summary = dict(planned=len(clips), clips=len(receipts), rejected=len(rejected),
                   cells=len(receipts) * int(np.prod(CELLS)), loss_cells=dict(counts),
                   cameras=dict(Counter(x["cam"] for x in receipts)),
                   tags=dict(Counter(tag for x in receipts for tag, flag in x["tags"].items() if flag)))
    if a.sample:
        check_corrupt_sample(a, receipts[0]["file"])
        tiles = [a.root / "tiles" / f"{item['clip']}.jpg" for item in receipts]
        for page, start in enumerate(range(0, len(tiles), 10), 1):
            with Image.open(tiles[start]) as first:
                w, h = first.size
            canvas = Image.new("RGB", (w, 33 + h * len(tiles[start:start + 10])), (22, 22, 25))
            ImageDraw.Draw(canvas).text((5, 8), "Target                                             "
                "Context RGB                                              "
                "Final weight  |  static green  warp cyan  trust amber  zero red", fill="white")
            for i, tile in enumerate(tiles[start:start + 10]):
                with Image.open(tile) as row:
                    canvas.paste(row, (0, 33 + h * i))
            canvas.save(a.root / f"sheet-{page:02d}.jpg", quality=94)
    indexes = {group: [item["file"] for item in receipts if item["loss_cells"][key] > 0]
               for group, key in (("moving", "moving_cells"), ("static_car", "static_car_cells"))}
    probe.atomic_json(a.root / "summary.json", summary)
    probe.atomic_json(a.root / "cache_manifest.json", dict(version=MANIFEST_VERSION, summary=summary, clips=receipts,
                                                            rejected=rejected, indexes=indexes))
    print(f"FINISH {summary}", flush=True)


def self_test(a):
    shape = (carft.FRAMES, carft.H, carft.W)
    pair = dict(alpha=np.full(shape, 255, np.uint8), trust=np.zeros(shape, np.uint8),
                trust_seen=np.zeros(shape, bool))
    kept = np.ones(shape, bool)
    pair["trust_seen"][:2, :8, :8] = True
    pair["trust_seen"][:, :8, 8:32] = True
    pair["alpha"][:, :8, 8:16] = TRUST_ALPHA - 1
    kept[:, :8, 16:24] = False
    pair["trust"][:, :8, 24:32] = 255
    mult = trust_multiplier(pair, kept)
    assert mult[0, 0, 0] == .25 and mult[1, 0, 0] == .8125
    assert (mult[2:] == 1).all() and (mult[:, :, 1:] == 1).all()
    pair.update(rgb=np.zeros((*shape, 3), np.uint8), chase_alpha=pair["alpha"], moving=~kept)
    zones = dict(car=np.zeros(shape, bool), high_veh=np.zeros(shape, bool), ids=np.zeros(shape, np.int8),
                 poses=json.dumps([[]] * shape[0]),
                 weight=np.ones(CELLS, np.float32))
    zones["high_veh"][0, 8:48, :40] = True
    zones["weight"][0, 0, 2] = 0
    zones["weight"][:, 1:6, :10] = a.static_weight
    motion = dict(redraw=~kept, valid=~kept, blocked=np.zeros(shape, bool), hint=np.ones_like(pair["rgb"]),
                  weight=np.ones((1, 1, *CELLS), np.float32))
    motion["weight"][0, 0, 1, 0, 2] = mov.WEIGHT
    motion["blocked"][0, 0, 8] = True
    _, weight, _, counts = example(a, "test", pair, zones, motion, {"accepted_instances": [[]] * shape[0]})
    assert weight[0, 0, 0] == .25 and weight[1, 0, 0] == .8125 and weight[0, 0, 1] == 0
    assert weight[0, 0, 2] == 0 and weight[1, 0, 2] == mov.WEIGHT
    assert counts == dict(static_cells=250, static_car_cells=25, moving_cells=1, trust_weighted_cells=2, zero_cells=2)
    motion["weight"].fill(1)
    zones["weight"].fill(0)
    _, weight, _, counts = example(a, "test", pair, zones, motion, {"accepted_instances": [[]] * shape[0]})
    assert weight_mass(weight, "test") == 0 and counts["zero_cells"] == int(np.prod(CELLS))
    print("PASS native trust pooling, hole/redraw exclusions and moving/blocked precedence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "prep", "encode", "finish", "self-test"))
    p.add_argument("--root", type=Path, default=Path("runs/realook/round2"))
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs2/clips"))
    p.add_argument("--plan", type=Path, default=Path("runs/realook/pairs2/plan.jsonl"))
    p.add_argument("--sample-list", type=Path, default=Path("runs/realook/pairs2/sample.txt"))
    p.add_argument("--sample", action="store_true")
    p.add_argument("--repo", type=Path, default=Path("ext/DrivingForward"))
    p.add_argument("--held-out", type=Path, default=Path("data/temporal_lists.json"))
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if carft.WH != (832, 480) or not 0 <= a.shard < a.shards:
        p.error("round 2 requires native 832x480 and a valid shard")
    a.cache = a.root / "cache"
    a.moving_examples = a.root / "moving"
    a.force = False
    a.static_weight = 2.5
    a.box_dilate_px = round(5.0 * carft.LINEAR, 2)
    a.max_photo_error = 2.0
    a.min_frame_share = .004
    a.min_colour_px = round(30 * carft.AREA)
    a.min_high_cells = round(48 * carft.AREA)
    a.min_high_slots = 3
    globals()[a.stage.replace("-", "_")](a)


if __name__ == "__main__":
    main()
