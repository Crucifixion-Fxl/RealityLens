"""Compare the same 4k checkpoint with independent windows and a five-frame road crossfade."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

import path3_empty_fit as anchored
import path3_s2_fit as base
from path3_metrics import write_json
from path3_s2_integrity import eval_identity, read, sha256, verify_series

ROOT = anchored.ROOT
RUN = ROOT / "unanchored"
STEP = 4000
STRIDE = 12
OVERLAP = base.FRAMES - STRIDE
TARGET = RUN / "eval/step-04000"
ANCHORED = ROOT / "eval/step-04000"
METHOD = "Unanchored empty-road VACE with a five-frame RGB crossfade"
LABELS = (*anchored.LABELS[:3], "Unanchored VACE Composite")


def init():
    assert read(ANCHORED / "summary.json")["signed_placement_ticks"] == 199
    RUN.mkdir(exist_ok=True)
    for name in ("fit", "val-sealed"):
        link, source = RUN / name, (ROOT / name).resolve(strict=True)
        try:
            link.symlink_to(source, target_is_directory=True)
        except FileExistsError:
            assert link.resolve() == source


def crossfade(output, generated, start, length):
    end = min(start + base.FRAMES, length)
    assert len(generated) == base.FRAMES
    if start:
        assert end > start + OVERLAP
        weights = np.linspace(0, 1, OVERLAP, dtype=np.float32)[:, None, None, None]
        previous = output[start:start + OVERLAP]
        previous[:] = np.rint(previous * (1 - weights) + generated[:OVERLAP] * weights).astype(np.uint8)
    first_new = OVERLAP if start else 0
    output[start + first_new:end] = generated[first_new:end - start]
    return end


@torch.inference_mode()
def rollout(scene, part, *, reference_root=None):
    identity = eval_identity(RUN, STEP, scene, check_contents=True)
    road_digest = verify_series(anchored.VAL / "road" / scene)
    identity |= {"road_sha256": road_digest, "method": METHOD, "stride": STRIDE, "overlap": OVERLAP,
                 "crossfade_sha256": sha256(Path(__file__))}
    path = part / "rgb" / f"{scene}_s0.pt"
    if path.is_file():
        rgb = torch.load(path, map_location="cpu", weights_only=True)
        assert all(rgb[key] == value for key, value in identity.items())
        assert rgb["full_sha256"] == sha256(part / "full.pt") and rgb["empty_sha256"] == sha256(part / "empty.pt")
        return rgb["joins"]
    reference = torch.load((reference_root or base.M1 / "a-latents") / f"{scene}_s0.pt",
                           map_location="cpu", weights_only=True)
    causal_ticks = reference["ticks"].tolist()
    length = len(causal_ticks)
    assert causal_ticks[0] in (0, 1) and causal_ticks == list(range(causal_ticks[0], causal_ticks[0] + length))
    assert OVERLAP == 5
    road = anchored.frames_from(anchored.VAL / "road", scene, causal_ticks)
    state = torch.load(anchored.FIT / f"checkpoint-{STEP:05d}.pt", map_location="cpu", weights_only=True)
    assert state["step"] == STEP and all(state["identity"][key] == value for key, value in anchored.sources().items())
    model, params, text, _ = base.model_and_adapter()
    assert params.keys() == state["lora"].keys()
    for name, parameter in params.items():
        parameter.copy_(state["lora"][name])
    del state
    model.eval()
    vae = base.vace.load_codec(base.DEVICE, base.DTYPE, disable_mmap=True)
    settings = argparse.Namespace(revision=base.REVISION, seed=0, sample_steps=24, sixview=False)
    filled, joins = 0, []
    empty = np.empty_like(road)
    for start in range(0, length - OVERLAP, STRIDE):
        ticks = np.minimum(np.arange(start, start + base.FRAMES), length - 1)
        condition = anchored.source_condition(vae, road[ticks])
        generated = base.vace.sample_rgb(model, vae, condition, text, settings)
        if start:
            assert filled == start + OVERLAP
            joins.extend([causal_ticks[start], causal_ticks[start + OVERLAP]])
        filled = crossfade(empty, generated, start, length)
        print("CROSSFADE", scene, start, filled, length, flush=True)
        if filled == length:
            break
    assert filled == length
    raw = anchored.frames_from(anchored.VAL / "controls", scene, causal_ticks)
    matte = []
    for tick in causal_ticks:
        with Image.open(anchored.VAL / "controls" / scene / f"t{tick:04d}.matte.png") as image:
            assert image.mode == "RGBA" and image.size == base.SIZE
            matte.append(np.asarray(image))
    final = torch.from_numpy(anchored.mesh.composite(raw, np.stack(matte), empty))
    base.vace.atomic_save(torch.from_numpy(empty), part / "empty.pt")
    base.vace.atomic_save(final, part / "full.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {key: reference[key] for key in ("ticks", "ok", "hard", "restart")}
    base.vace.atomic_save(metadata | identity | {"joins": joins, "full_sha256": sha256(part / "full.pt"),
                         "empty_sha256": sha256(part / "empty.pt"),
                         "rgb": final[:, base.CROP:].permute(0, 3, 1, 2).contiguous()}, path)
    return joins


def evaluate(scene):
    from path3_mesh_ablation import STILLS

    part = TARGET / "parts" / scene
    part.mkdir(parents=True, exist_ok=True)
    joins = rollout(scene, part)
    if not (part / "score.json").is_file():
        base.score(STEP, scene, run=RUN)
    motion = anchored.join_motion(part, scene, joins)
    previous = torch.load(ANCHORED / "parts" / scene / "full.pt", map_location="cpu", weights_only=True).numpy()
    a, b = (previous[np.asarray(joins) + offset, base.CROP:].astype(np.int16) for offset in (0, -1))
    write_json(part / "join-motion.json", {"ticks": joins, "crossfade_4k_rgb_mae": motion["anchored_rgb_mae"],
              "anchored_4k_rgb_mae": np.abs(a - b).mean(axis=(1, 2, 3)).tolist(),
              "old_hybrid_2k_rgb_mae": motion["old_hybrid_2k_rgb_mae"]})
    empty = torch.load(part / "empty.pt", map_location="cpu", weights_only=True).numpy()
    out = TARGET / "empty-stills"
    out.mkdir(exist_ok=True)
    tick = STILLS[scene]
    Image.fromarray(empty[tick]).save(out / f"{scene}_t{tick:04d}.png")
    if scene == "scene-0098":
        previous_empty = torch.load(ANCHORED / "parts" / scene / "empty.pt", map_location="cpu", weights_only=True).numpy()
        def sky_saturation(rgb):
            return float(np.asarray(Image.fromarray(rgb[24:68]).convert("HSV"))[..., 1].mean())
        write_json(TARGET / "0098-sky-saturation.json", {
            "mean_HSV_saturation_rows_24_to_67": {str(t): {"anchored_4k": sky_saturation(previous_empty[t]),
                "unanchored_4k": sky_saturation(empty[t])} for t in (35, 95, 155)},
        })
    base.panels_and_receipt(STEP, scene, run=RUN, labels=LABELS)


def merge():
    reference = read(base.M1 / "model_a_signed.json")["drives"]
    original = read(ANCHORED / "summary.json")
    drives, motion = {}, {}
    for scene in base.val_scenes():
        part = TARGET / "parts" / scene
        receipt = read(part / "receipt.json")
        assert receipt["input_binding"] == eval_identity(RUN, STEP, scene) == eval_identity(ROOT, STEP, scene)
        assert receipt["scorer_sha"] == base.SCORER_SHA
        ref = reference[f"{scene}_s0"]
        assert all(receipt[key] == ref[key] for key in ("accepted", "placement_ticks"))
        assert original["drives"][scene]["placement_ticks"] == receipt["placement_ticks"]
        drives[scene] = {key: receipt[key] for key in (*base.METRICS, "placement_ticks")}
        drives[scene]["model_a"] = {key: ref[key] for key in base.METRICS}
        motion[scene] = read(part / "join-motion.json")
    count = sum(len(d["placement_ticks"]) for d in drives.values())
    assert count == 199 and len(drives) == 5 and base.CROP == 32
    keys = ("crossfade_4k_rgb_mae", "anchored_4k_rgb_mae", "old_hybrid_2k_rgb_mae")
    paired = {key: mean(mean(row[key]) for row in motion.values()) for key in keys}
    write_json(TARGET / "join-motion.json", {"metric": "RGB mean absolute change at common crossfade entry and exit ticks",
                                           "macro": paired, "drives": motion})
    macro = {metric: mean(d[metric] for d in drives.values()) for metric in base.METRICS}
    wins = sum(d["car_f1"] > d["model_a"]["car_f1"] for d in drives.values())
    gates = {"car_f1": macro["car_f1"] >= .53, "road_iou": macro["road_iou"] >= .82, "ghosts": macro["ghosts"] <= 1.2192,
             "flips": macro["flips"] <= .10, "drive_wins": wins >= 3,
             "join_motion": paired["crossfade_4k_rgb_mae"] < paired["old_hybrid_2k_rgb_mae"]}
    write_json(TARGET / "summary.json", {"step": STEP, "method": METHOD, "stride": STRIDE, "overlap": OVERLAP, "seed": 0,
                                       "top_crop_rows": base.CROP, "signed_placement_ticks": count,
                                       "score_rgb_sha256": base.SCORE_RGB_SHA, "scorer_sha1_prefix": base.SCORER_SHA,
                                       "macro": macro, "anchored_4k_macro": original["macro"], "drive_wins": wins,
                                       "numeric_gates": gates, "ship_gate": all(gates.values()), "drives": drives,
                                       "0098_sky": read(TARGET / "0098-sky-saturation.json")})
    print("UNANCHORED_EMPTY_ROAD_EVAL", macro, gates, paired, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?")
    args = parser.parse_args()
    init()
    if args.scene:
        evaluate(args.scene)
    else:
        merge()
