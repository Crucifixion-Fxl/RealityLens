"""Fit and score the 17-frame windowed video polish on camera-only meshes."""
import argparse
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from diffusers import WanVACEPipeline
import numpy as np
from PIL import Image
import torch

import path3_s2_fit as base
from path3_metrics import write_json
from path3_s2_integrity import bind, eval_identity, json_sha, seal, sha256, verify_series

RUN = Path("runs/path3_mesh_s2")
TRAIN = Path("runs/path3_s2/train")
FIT = RUN / "fit"
PROOF = RUN / "conditioning-proof.json"
METHOD = "17-frame windowed video polish"
LABELS = ("6 Real Cameras", "Raw 3D Mesh", "MetaDrive GT Key", "Hybrid VACE Mesh Polish")
FORMAT = base.FORMAT | {"conditioning": "path3-hybrid-visible-mesh-native-v1"}
NATIVE = SimpleNamespace(
    vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
    transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
)


def windows():
    return base.read(TRAIN / "windows.json")["windows"]


def controls(scene, *, training):
    return RUN / ("train" if training else "val-sealed") / "controls" / scene


def inputs(scene, first, *, training):
    root = controls(scene, training=training)
    rgb, mattes = [], []
    for tick in range(first, first + base.FRAMES):
        stem = f"t{tick:04d}"
        with Image.open(root / f"{stem}.png") as raw, Image.open(root / f"{stem}.matte.png") as matte:
            assert (raw.mode, matte.mode) == ("RGB", "RGBA")
            assert raw.size == matte.size == base.SIZE
            rgb.append(np.asarray(raw))
            mattes.append(np.asarray(matte))
    return np.stack(rgb), np.stack(mattes)


@torch.inference_mode()
def encode_control(vae, rgb, editable):
    """Pack native VACE channels from both masked branches of the same full RGB video."""
    assert rgb.shape == (base.FRAMES, base.H, base.W, 3) and rgb.dtype == np.uint8
    assert editable.shape == rgb.shape[:-1] and editable.dtype == np.uint8
    x = base.vace.as_video(rgb, base.DEVICE)
    mask = torch.from_numpy(np.ascontiguousarray(editable)).to(base.DEVICE)[None, None].float().div_(255)
    intact = base.vace.wan_encode(vae, x * (1 - mask))
    reactive = base.vace.wan_encode(vae, x * mask)
    packed = WanVACEPipeline.prepare_masks(NATIVE, mask, reference_images=[[]])
    condition = torch.cat((intact, reactive, packed), dim=1).to(base.DTYPE)
    assert condition.shape == (1, 96, 5, 36, 64)
    return condition


def encoder_identity():
    return {
        "format": FORMAT,
        "encoder_sha256": sha256(Path(__file__)),
        "normalization_sha256": sha256(Path(base.wan_cond.__file__)),
    }


@torch.inference_mode()
def prove(scene, first):
    root = controls(scene, training=False)
    control_hash = verify_series(root)
    rgb, matte = inputs(scene, first, training=False)
    editable = matte[..., 3]
    background = editable == 255
    assert background.any() and (editable == 0).any() and ((editable > 0) & (editable < 255)).any()
    changed = rgb.copy()
    changed[background] = 255 - changed[background]
    assert not np.array_equal(changed[background], rgb[background])
    assert np.array_equal(changed[~background], rgb[~background])
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    a, b = (encode_control(vae, video, editable) for video in (rgb, changed))
    for chunk in (a, b):
        assert torch.isfinite(chunk).all()
    for channels in (slice(0, 16), slice(32, 96)):
        first_bytes = a[:, channels].contiguous().view(torch.uint8)
        second_bytes = b[:, channels].contiguous().view(torch.uint8)
        assert torch.equal(first_bytes, second_bytes), channels
    delta = (a[:, 16:32].float() - b[:, 16:32].float()).abs().max().item()
    assert delta > 0
    proof = encoder_identity() | {"scene": scene, "start_tick": first, "control_sha256": control_hash,
                                  "shape": list(a.shape), "reactive_max_abs_delta": delta,
                                  "byte_identical_channels": ["0:16", "32:96"],
                                  "background_pixels_changed": int(background.sum()),
                                  "gpu": torch.cuda.get_device_name(0)}
    write_json(PROOF, proof)
    print("HYBRID_PROOF", proof, flush=True)


def check_proof():
    proof = base.read(PROOF)
    assert all(proof[key] == value for key, value in encoder_identity().items())
    assert proof["reactive_max_abs_delta"] > 0
    assert proof["control_sha256"] == verify_series(
        controls(proof["scene"], training=False), check_contents=False,
    )
    return sha256(PROOF)


def cache_identity(scene, proof_digest, *, check_contents):
    root = controls(scene, training=True)
    keys = sorted((TRAIN / "keys" / scene).glob("t[0-9]*.jpg"))
    assert keys
    return encoder_identity() | {
        "proof_sha256": proof_digest,
        "controls_sha256": verify_series(root, check_contents=check_contents),
        "target_keys_sha256": json_sha([(p.name, sha256(p)) for p in keys]),
        "windows_sha256": sha256(TRAIN / "windows.json"),
    }


def cache_paths(scene, ordered):
    return [RUN / "cache" / scene / f"t{first:04d}.pt" for drive, first in ordered if drive == scene]


@torch.inference_mode()
def cache(scenes):
    proof_digest = check_proof()
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    ordered = windows()
    for scene in scenes:
        paths = cache_paths(scene, ordered)
        assert paths
        root = paths[0].parent
        bind(root, cache_identity(scene, proof_digest, check_contents=True))
        for path in paths:
            if not path.is_file():
                first = int(path.stem[1:])
                rgb, matte = inputs(scene, first, training=True)
                keys = base.vace.load_keys(TRAIN, scene, first, base.SIZE)
                target = base.vace.wan_encode(vae, base.vace.as_video(keys, base.DEVICE)).to(base.DTYPE)
                condition = encode_control(vae, rgb, matte[..., 3])
                base.validate_pair((target, condition))
                base.vace.atomic_save((target.cpu(), condition.cpu()), path)
            else:
                base.validate_pair(torch.load(path, map_location="cpu", weights_only=True))
        seal(root, paths)
        print(f"CACHE {scene} {len(paths)} windows", flush=True)


def fit(step):
    assert step in (2000, 3000)
    first = 0 if step == 2000 else 2000
    if first:
        assert (RUN / "eval/step-02000/summary.json").is_file()
    proof = check_proof()
    ordered = windows()
    scenes = {s for s, _ in ordered}
    assert len(ordered) == 3208 and len(scenes) == 144
    receipts = {}
    for scene in sorted(scenes):
        paths = cache_paths(scene, ordered)
        root = paths[0].parent
        assert base.read(root / "input.json") == cache_identity(scene, proof, check_contents=True)
        receipts[scene] = verify_series(root, [path.name for path in paths])
    clips = [RUN / "cache" / scene / f"t{tick:04d}.pt" for scene, tick in ordered]
    identity = FORMAT | {"proof_sha256": proof, "cache_sha256": json_sha(receipts)}
    base.fit_cached(FIT, first, step, clips, identity)


def composite(raw, matte, generated):
    assert raw.dtype == matte.dtype == generated.dtype == np.uint8
    assert raw.shape == generated.shape == matte[..., :3].shape
    editable = matte[..., 3:4].astype(np.uint16)
    edge = matte[..., :3].astype(np.uint16)
    mixed = ((edge * (255 - editable) + generated.astype(np.uint16) * editable + 127) // 255).astype(np.uint8)
    result = np.where(editable == 0, raw, mixed)
    fixed, background = (editable[..., 0] == value for value in (0, 255))
    assert np.array_equal(result[fixed], raw[fixed]) and np.array_equal(result[background], generated[background])
    return result


@torch.inference_mode()
def rollout(step, scene):
    assert scene in base.val_scenes()
    target = RUN / "eval" / f"step-{step:05d}" / "parts" / scene
    rgb_dir = target / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    path = rgb_dir / f"{scene}_s0.pt"
    identity = eval_identity(RUN, step, scene, check_contents=True) | {
        "seed": 0, "sample_steps": 24, "method": METHOD, **encoder_identity(),
    }
    if path.is_file():
        result = torch.load(path, map_location="cpu", weights_only=True)
        assert all(result[key] == value for key, value in identity.items())
        assert result["full_sha256"] == sha256(target / "full.pt")
        return
    state = torch.load(FIT / f"checkpoint-{step:05d}.pt", map_location="cpu", weights_only=True)
    assert state["step"] == step and all(state["identity"][key] == value for key, value in FORMAT.items())
    model, parameters, text, _ = base.model_and_adapter()
    assert state["lora"].keys() == parameters.keys()
    for name, parameter in parameters.items():
        parameter.copy_(state["lora"][name])
    del state
    model.eval()
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    reference = torch.load(base.M1 / "a-latents" / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
    length = len(reference["ticks"])
    assert reference["ticks"].tolist() == list(range(length))
    assert len(base.read(base.M1 / "stage1_manifest.json")[scene]) == length
    settings = argparse.Namespace(revision=base.REVISION, seed=0, sample_steps=24, sixview=False)
    frames = []
    for first in base.render_starts(length):
        rgb, matte = inputs(scene, first, training=False)
        condition = encode_control(vae, rgb, matte[..., 3])
        generated = base.vace.sample_rgb(model, vae, condition, text, settings)
        final = composite(rgb, matte, generated)
        frames.extend(final[len(frames) - first:])
        print(f"RENDER {step} {scene} {first}: {len(frames)}/{length}", flush=True)
    assert len(frames) == length
    full = torch.from_numpy(np.stack(frames))
    base.vace.atomic_save(full, target / "full.pt")
    metadata = {key: reference[key] for key in ("ticks", "ok", "hard", "restart")}
    crop = full[:, base.CROP:].permute(0, 3, 1, 2).contiguous()
    base.vace.atomic_save(metadata | identity | {"rgb": crop, "full_sha256": sha256(target / "full.pt")}, path)


def merge(step):
    root = RUN / "eval" / f"step-{step:05d}"
    baseline = base.read(base.M1 / "model_a_signed.json")
    drives, inputs = {}, {}
    for scene in base.val_scenes():
        receipt = base.read(root / "parts" / scene / "receipt.json")
        inputs[scene] = eval_identity(RUN, step, scene)
        assert receipt["input_binding"] == inputs[scene] and receipt["scorer_sha"] == base.SCORER_SHA
        reference = baseline["drives"][f"{scene}_s0"]
        assert all(receipt[key] == reference[key] for key in ("accepted", "placement_ticks"))
        drives[scene] = {key: receipt[key] for key in (*base.METRICS, "placement_ticks", "accepted")}
        drives[scene]["model_a"] = {key: reference[key] for key in base.METRICS}
    count = sum(len(d["placement_ticks"]) for d in drives.values())
    assert len(drives) == 5 and count == 199
    macro = {key: mean(d[key] for d in drives.values()) for key in base.METRICS}
    model_a = {key: mean(d["model_a"][key] for d in drives.values()) for key in base.METRICS}
    wins = sum(d["car_f1"] > d["model_a"]["car_f1"] for d in drives.values())
    gates = {"car_f1": macro["car_f1"] >= .50, "road_iou": macro["road_iou"] >= .82,
             "flips": macro["flips"] <= .10, "drive_wins": wins >= 3,
             "edge_recall": macro["recall"] >= .2974, "ghosts": macro["ghosts"] <= 1.2179}
    write_json(root / "summary.json", {
        "step": step, "seed": 0, "method": METHOD, "signed_placement_ticks": count,
        "score_rgb_sha256": base.SCORE_RGB_SHA, "scorer_sha1_prefix": base.SCORER_SHA,
        "top_crop_rows": base.CROP, "input_bindings": inputs, "drives": drives,
        "macro": macro, "model_a_macro": model_a, "drive_wins": wins,
        "numeric_gates": gates, "numeric_win": all(gates.values()),
    })
    print("MESH_S2_EVAL", step, macro, wins, gates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prove", "cache", "fit", "rollout", "score", "panels", "merge"))
    parser.add_argument("args", nargs="+")
    args = parser.parse_args()
    if args.mode == "prove":
        prove(args.args[0], int(args.args[1]))
    elif args.mode == "cache":
        cache(Path(args.args[0]).read_text().split())
    else:
        step = int(args.args[0])
        if args.mode == "fit":
            fit(step)
        elif args.mode == "merge":
            merge(step)
        else:
            scene = args.args[1]
            if args.mode == "rollout":
                rollout(step, scene)
            elif args.mode == "score":
                base.score(step, scene, run=RUN)
            else:
                base.panels_and_receipt(step, scene, run=RUN, labels=LABELS)
