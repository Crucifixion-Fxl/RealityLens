"""Train and evaluate the gated, frame-anchored empty-road VACE model."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

import path3_mesh_s2 as mesh
import path3_s2_fit as base
from path3_metrics import write_json
from path3_s2_integrity import bind, eval_identity, json_sha, read, seal, sha256, verify_series

ROOT = Path("runs/path3_empty_s2")
FIT = ROOT / "fit"
PROOF = ROOT / "conditioning-proof.json"
TRAIN = ROOT / "train"
VAL = ROOT / "val-sealed"
OLD_HYBRID = Path("runs/path3_mesh_s2/eval/step-02000/parts")
METHOD = "Frame-anchored empty-road VACE"
FORMAT = base.FORMAT | {"conditioning": "path3-empty-road-frame-anchor-v2",
                        "anchor_fraction": .5, "epochs": "seed-0 shuffled", "source_ego_editable": True}
LABELS = ("6 Real Cameras", "Aligned 2x Raw Mesh", "MetaDrive Game Key", "Empty-road VACE Composite")


def tick_name(tick):
    return f"t{tick:04d}.png"


def frames_from(root, scene, ticks):
    images = []
    for tick in ticks:
        with Image.open(root / scene / tick_name(tick)) as image:
            assert image.mode == "RGB" and image.size == base.SIZE
            images.append(np.asarray(image))
    return np.stack(images)


@torch.inference_mode()
def source_condition(vae, video, anchor=None):
    editable = np.full(video.shape[:-1], 255, dtype=np.uint8)
    if anchor is not None:
        video = video.copy()
        video[0] = anchor
        editable[0] = 0
    condition = mesh.encode_control(vae, video, editable)
    if anchor is not None:
        # The native nearest-exact resize samples frame 1 for latent 0. The Wan VAE encodes frame 0 on its own.
        condition[:, 32:, 0] = 0
    return condition


def sources():
    return FORMAT | {"encoder_sha256": sha256(Path(__file__)),
                     "mask_encoder_sha256": sha256(Path(mesh.__file__)),
                     "trainer_sha256": sha256(Path(base.__file__)),
                     "vae_normalization_sha256": sha256(Path(base.wan_cond.__file__))}


@torch.inference_mode()
def prove(scene, first):
    road = VAL / "road"
    empty = ROOT / "gate0/val/keys"
    video = frames_from(road, scene, range(first, first + base.FRAMES))
    anchor, = frames_from(empty, scene, [first])
    raw, = frames_from(VAL / "controls", scene, [first])
    r, g, b = anchor.transpose(2, 0, 1)
    region = np.zeros(r.shape, dtype=bool)
    region[182:, 190:322] = True
    ego = region & (r >= 45) & (r >= 1.5 * g) & (r >= 1.4 * b)
    assert np.count_nonzero(ego) > 1000
    assert not np.array_equal(video[0][ego], anchor[ego])
    changed = 255 - video
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    unanchored = source_condition(vae, video)
    a, b = (source_condition(vae, clip, anchor) for clip in (video, changed))
    assert all(torch.isfinite(x).all() for x in (unanchored, a, b))
    assert torch.all(unanchored[:, 32:] == 1)
    assert torch.count_nonzero(a[:, 32:, 0]) == 0 and torch.all(a[:, 32:, 1:] == 1)
    assert torch.equal(a[:, :16], b[:, :16]) and torch.equal(a[:, 32:], b[:, 32:])
    reactive_delta = (a[:, 16:32].float() - b[:, 16:32].float()).abs().max().item()
    assert reactive_delta > 0
    expected = base.vace.wan_encode(vae, base.vace.as_video(anchor[None].copy(), base.DEVICE)).to(base.DTYPE)
    actual = a[:, :16, :1]
    anchor_delta = (actual.float() - expected.float()).abs().max().item()
    intact_delta = (actual.float() - unanchored[:, :16, :1].float()).abs().max().item()
    assert anchor_delta <= .03125 and intact_delta > .25
    proof = {"format": sources(), "scene": scene, "tick": first, "shape": list(a.shape),
             "road_sha256": verify_series(road / scene), "anchor_sha256": sha256(empty / scene / tick_name(first)),
             "ego_pixels_checked": int(ego.sum()), "gpu": torch.cuda.get_device_name(0),
             "road_ego_rgb_exact_share": float(np.all(video[0][ego] == anchor[ego], axis=-1).mean()),
             "mesh_ego_rgb_exact_share": float(np.all(raw[ego] == anchor[ego], axis=-1).mean()),
             "first_frame_mask_all_zero": True, "reactive_max_abs_delta": reactive_delta,
             "first_intact_max_abs_error_vs_single_frame_encode": anchor_delta,
             "first_intact_max_abs_change_vs_unanchored": intact_delta}
    write_json(PROOF, proof)
    print("ANCHOR_PROOF", proof, flush=True)


def check_proof():
    proof = read(PROOF)
    assert proof["format"] == sources() and proof["first_frame_mask_all_zero"] and proof["reactive_max_abs_delta"] > 0
    return sha256(PROOF)


def windows():
    return base.windows()


def cache_files(scene, ordered):
    return [ROOT / "cache" / scene / f"t{first:04d}.pt" for name, first in ordered if name == scene]


@torch.inference_mode()
def cache(batch):
    proof = check_proof()
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    plan = read(ROOT / "train.json")
    ordered = windows()
    for scene in batch.read_text().split():
        ticks = plan[scene]
        assert ticks == list(range(ticks[0], ticks[-1] + 1))
        keys = TRAIN / "keys" / scene
        assert (keys / "DONE").is_file()
        capture = read(keys / "empty_capture.json")
        assert sorted(map(int, capture)) == ticks and all(row["traffic_roots_visible_during_empty"] == 0 for row in capture.values())
        names = [tick_name(tick) for tick in ticks]
        assert sorted(file.name for file in keys.glob("t*.png")) == names
        dest = cache_files(scene, ordered)
        directory = dest[0].parent
        if (directory / "ready.json").is_file():
            verify_series(directory, [file.name for file in dest])
            continue
        bind(directory, sources() | {"proof_sha256": proof, "capture_sha256": sha256(keys / "empty_capture.json"),
                                    "road_sha256": verify_series(TRAIN / "road" / scene, names),
                                    "empty_keys_sha256": json_sha([sha256(keys / name) for name in names])})
        source = frames_from(TRAIN / "road", scene, ticks)
        target = frames_from(TRAIN / "keys", scene, ticks)
        for file in dest:
            if file.is_file():
                triple = torch.load(file, map_location="cpu", weights_only=True)
            else:
                start = int(file.stem[1:]) - ticks[0]
                assert 0 <= start <= len(ticks) - base.FRAMES
                road = source[start:start + base.FRAMES]
                gold = target[start:start + base.FRAMES]
                latent = base.vace.wan_encode(vae, base.vace.as_video(gold, base.DEVICE)).to(base.DTYPE)
                triple = (latent, source_condition(vae, road), source_condition(vae, road, gold[0]))
            latent, unanchored, anchored = triple
            base.validate_pair((latent, unanchored))
            base.validate_pair((latent, anchored))
            if not file.is_file():
                base.vace.atomic_save(tuple(tensor.cpu() for tensor in triple), file)
        seal(directory, dest)
        print("CACHE", scene, len(dest), flush=True)


def fit(start, end):
    assert (start, end) in {(0, 4000), (4000, 6000)} and read(ROOT / "gate0-aligned/summary.json")["passed"]
    proof = check_proof()
    ordered = windows()
    scenes = {scene for scene, _ in ordered}
    assert len(scenes) == 144 and len(ordered) == 3208
    assert scenes == read(ROOT / "train.json").keys()
    hashes = {}
    for scene in sorted(scenes):
        dest = cache_files(scene, ordered)
        directory = dest[0].parent
        assert read(directory / "input.json")["proof_sha256"] == proof
        hashes[scene] = verify_series(directory, [file.name for file in dest], check_contents=False)
    clips = [ROOT / "cache" / scene / f"t{first:04d}.pt" for scene, first in ordered]
    base.fit_cached(FIT, start, end, clips, sources() | {"proof_sha256": proof, "cache_sha256": json_sha(hashes)},
                    shuffled_epochs=True)


@torch.inference_mode()
def rollout(step, scene, part):
    identity = eval_identity(ROOT, step, scene, check_contents=True)
    road_digest = verify_series(VAL / "road" / scene)
    reference = torch.load(base.M1 / "a-latents" / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
    length = len(reference["ticks"])
    assert reference["ticks"].tolist() == list(range(length))
    path = part / "rgb" / f"{scene}_s0.pt"
    if path.is_file():
        recorded = torch.load(path, map_location="cpu", weights_only=True)
        assert all(recorded[key] == value for key, value in identity.items())
        assert recorded["road_sha256"] == road_digest and recorded["full_sha256"] == sha256(part / "full.pt")
        assert recorded["empty_sha256"] == sha256(part / "empty.pt")
        return recorded["joins"]
    state = torch.load(FIT / f"checkpoint-{step:05d}.pt", map_location="cpu", weights_only=True)
    assert state["step"] == step and all(state["identity"][key] == value for key, value in sources().items())
    model, parameters, text, _ = base.model_and_adapter()
    assert parameters.keys() == state["lora"].keys()
    for name, parameter in parameters.items():
        parameter.copy_(state["lora"][name])
    del state
    model.eval()
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    settings = argparse.Namespace(revision=base.REVISION, seed=0, sample_steps=24, sixview=False)
    empty = []
    joins = []
    road = frames_from(VAL / "road", scene, range(length))
    for first in range(0, length - 1, base.FRAMES - 1):
        ticks = np.minimum(np.arange(first, first + base.FRAMES), length - 1)
        anchor = empty[first] if first else None
        condition = source_condition(vae, road[ticks], anchor)
        generated = base.vace.sample_rgb(model, vae, condition, text, settings)
        if first:
            assert len(empty) == first + 1
            joins.append(first + 1)
        empty.extend(generated[len(empty) - first:min(base.FRAMES, length - first)])
        print("ROLLOUT", step, scene, first, len(empty), length, flush=True)
    assert len(empty) == length
    empty = np.stack(empty)
    control = VAL / "controls" / scene
    raw = frames_from(VAL / "controls", scene, range(length))
    matte = []
    for tick in range(length):
        with Image.open(control / f"t{tick:04d}.matte.png") as image:
            assert image.mode == "RGBA" and image.size == base.SIZE
            matte.append(np.asarray(image))
    final = torch.from_numpy(mesh.composite(raw, np.stack(matte), empty))
    base.vace.atomic_save(torch.from_numpy(empty), part / "empty.pt")
    base.vace.atomic_save(final, part / "full.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {key: reference[key] for key in ("ticks", "ok", "hard", "restart")}
    base.vace.atomic_save(metadata | identity | {"road_sha256": road_digest, "method": METHOD, "joins": joins,
                         "full_sha256": sha256(part / "full.pt"), "empty_sha256": sha256(part / "empty.pt"),
                         "rgb": final[:, base.CROP:].permute(0, 3, 1, 2).contiguous()}, path)
    return joins


def join_motion(part, scene, joins):
    def measure(path):
        frames = torch.load(path, map_location="cpu", weights_only=True).numpy()
        current, previous = (frames[np.asarray(joins) + offset].astype(np.int16) for offset in (0, -1))
        return np.abs(current[:, base.CROP:] - previous[:, base.CROP:]).mean(axis=(1, 2, 3)).tolist()

    return {"ticks": joins, "anchored_rgb_mae": measure(part / "full.pt"),
            "old_hybrid_2k_rgb_mae": measure(OLD_HYBRID / scene / "full.pt")}


def evaluate(step, scene):
    from path3_mesh_ablation import STILLS

    target = ROOT / "eval" / f"step-{step:05d}"
    part = target / "parts" / scene
    part.mkdir(parents=True, exist_ok=True)
    joins = rollout(step, scene, part)
    if not (part / "score.json").is_file():
        base.score(step, scene, run=ROOT)
    empty = torch.load(part / "empty.pt", map_location="cpu", weights_only=True).numpy()
    out = target / "empty-stills"
    out.mkdir(exist_ok=True)
    tick = STILLS[scene]
    Image.fromarray(empty[tick]).save(out / f"{scene}_{tick_name(tick)}")
    write_json(part / "join-motion.json", join_motion(part, scene, joins))
    base.panels_and_receipt(step, scene, run=ROOT, labels=LABELS)


def merge(step):
    target = ROOT / "eval" / f"step-{step:05d}"
    baseline = read(base.M1 / "model_a_signed.json")["drives"]
    drives, motion = {}, {}
    for scene in base.val_scenes():
        part = target / "parts" / scene
        receipt = read(part / "receipt.json")
        assert receipt["input_binding"] == eval_identity(ROOT, step, scene) and receipt["scorer_sha"] == base.SCORER_SHA
        ref = baseline[f"{scene}_s0"]
        assert all(receipt[key] == ref[key] for key in ("accepted", "placement_ticks"))
        drives[scene] = {key: receipt[key] for key in (*base.METRICS, "placement_ticks")}
        drives[scene]["model_a"] = {key: ref[key] for key in base.METRICS}
        row = read(part / "join-motion.json")
        assert row["ticks"] and len(row["ticks"]) == len(row["anchored_rgb_mae"]) == len(row["old_hybrid_2k_rgb_mae"])
        motion[scene] = row
    placements = sum(len(d["placement_ticks"]) for d in drives.values())
    assert len(drives) == 5 and placements == 199 and base.CROP == 32
    macro = {key: mean(row[key] for row in drives.values()) for key in base.METRICS}
    wins = sum(row["car_f1"] > row["model_a"]["car_f1"] for row in drives.values())
    anchor_mae, prior_mae = (mean(mean(row[key]) for row in motion.values())
                             for key in ("anchored_rgb_mae", "old_hybrid_2k_rgb_mae"))
    gates = {"car_f1": macro["car_f1"] >= .53, "road_iou": macro["road_iou"] >= .82, "ghosts": macro["ghosts"] <= 1.2192,
             "flips": macro["flips"] <= .10, "drive_wins": wins >= 3, "join_motion": anchor_mae < prior_mae}
    write_json(target / "join-motion.json", {"metric": "RGB mean absolute change at matched window joins after 32-row crop",
                                           "anchored_rgb_mae": anchor_mae, "old_hybrid_2k_rgb_mae": prior_mae, "drives": motion})
    write_json(target / "summary.json", {"step": step, "seed": 0, "top_crop_rows": base.CROP, "method": METHOD,
                                       "signed_placement_ticks": placements, "score_rgb_sha256": base.SCORE_RGB_SHA,
                                       "scorer_sha1_prefix": base.SCORER_SHA, "macro": macro, "drive_wins": wins,
                                       "numeric_gates": gates, "ship_gate": all(gates.values()), "drives": drives})
    print("EMPTY_ROAD_EVAL", step, macro, gates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prove", "cache", "fit", "merge", "eval"))
    parser.add_argument("args", nargs="+")
    args = parser.parse_args()
    if args.mode == "prove":
        prove(args.args[0], int(args.args[1]))
    elif args.mode == "cache":
        cache(Path(args.args[0]))
    elif args.mode == "fit":
        fit(*map(int, args.args))
    elif args.mode == "eval":
        evaluate(int(args.args[0]), args.args[1])
    else:
        merge(int(args.args[0]))
