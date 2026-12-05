"""Paste our red car back onto real-look chase videos.

The chase camera is fixed relative to our car, so the car looks the same in every frame. We cut it out once from a
MetaDrive mesh render (beauty + foreground matte, path3_mesh_control.py ego-sprite), keep the largest connected
foreground piece after checking it against the ego car's box projected through the chase camera (EGO.json from the same
render; mrv/chase_wh.py ego_component: no fixed pixel location, the car need not reach the bottom edge), and paste it
with a soft contact shadow onto each output frame.

The sprite's size is the render size: a 512x288 render gives a 512x288 sprite, and an 832x480 render
(path3_mesh_control.py ego-sprite --wh 832x480, the mrv/chase_wh.py camera) gives a native 832x480 sprite. Videos are
composited with a sprite of their own size only; a 512 sprite is never enlarged onto an 832 render.

  python scripts/realook_composite.py sprite BEAUTY.png MATTE.png OUT.npz --ego EGO.json
  python scripts/realook_composite.py video SPRITE.npz PANELS_DIR OUT_DIR   (bottom-right panel of each 2x2 sheet MP4)
  python scripts/realook_composite.py check SPRITE_832.npz SPRITE_512.npz [--stamp OUT.json --lens EGO.json ...]
      (same car, same place, after letterbox; --stamp records the pass, with the Panda lens checks, only on success)
  python scripts/realook_composite.py verify-stamp OUT.json   (the stamp still matches the sprites on disk)
  python scripts/realook_composite.py self-test
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrv.chase_wh import BASE_WH, ego_component, letterbox  # noqa: E402

HEADER = 22  # ffgs_chase.sheet() label rows
MIN_IOU, MAX_SHIFT_PX, MAX_LENS_PX = .9, 1.0, .05  # sprite regression and Panda-lens-vs-splat limits


def make_sprite(beauty, matte, out, ego_json):
    rgb = np.asarray(Image.open(beauty).convert("RGB")).astype(np.float32) / 255
    matte_rgba = np.asarray(Image.open(matte)).astype(np.float32) / 255
    if matte_rgba.shape[:2] != rgb.shape[:2]:
        raise ValueError("Beauty and matte sizes differ")
    H, W = rgb.shape[:2]
    scale = W / BASE_WH[0]  # shadow offsets were tuned at 512 px wide; keep their size on the road
    alpha = 1 - matte_rgba[..., 3]  # matte alpha 0 = foreground
    # At partly covered edge pixels the beauty pass is already mixed with the game background; the matte holds the
    # car-only edge colour there (Astra review).
    edge = (alpha > 0) & (alpha < 1)
    rgb[edge] = matte_rgba[..., :3][edge]  # unmixed mesh colour (resolve_foreground), not premultiplied
    ego = json.loads(Path(ego_json).read_text())
    if tuple(ego["wh"]) != (W, H):
        raise ValueError(f"{ego_json} describes a {ego['wh'][0]}x{ego['wh'][1]} render, the matte is {W}x{H}")
    piece, report = ego_component(alpha > .5, ego["ego_box_px"])
    print(f"SPRITE_EGO {W}x{H} " + " ".join(f"{k}={v}" for k, v in report.items()))
    keep = ndimage.binary_dilation(piece, iterations=2)
    car = alpha * keep
    # Soft contact shadow: the car's footprint pushed down a little and blurred.
    footprint = ndimage.shift(car, (6 * scale, 0), order=1)
    shadow = ndimage.gaussian_filter(footprint, 7 * scale) * .55
    np.savez_compressed(out, rgb=rgb, alpha=car, shadow=shadow)
    print(f"SPRITE {out} {W}x{H} car_px={int((car > .5).sum())}")


def paste(frame, sprite):
    if frame.shape[:2] != sprite["alpha"].shape:
        raise ValueError(f"Frame {frame.shape[1]}x{frame.shape[0]} does not match the sprite "
                         f"{sprite['alpha'].shape[1]}x{sprite['alpha'].shape[0]}")
    f = frame.astype(np.float32) / 255
    f *= 1 - sprite["shadow"][..., None]
    a = sprite["alpha"][..., None]
    return (np.clip(f * (1 - a) + sprite["rgb"] * a, 0, 1) * 255).round().astype(np.uint8)


def video(sprite_path, panels, out):
    sprite = dict(np.load(sprite_path))
    H, W = sprite["alpha"].shape
    if out.resolve() == panels.resolve():
        raise ValueError("Output folder must differ from the panels folder")
    out.mkdir(parents=True, exist_ok=True)
    for mp4 in sorted(panels.glob("scene-*.mp4")):
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True,
                               check=True).stdout.strip().split(",")
        width, height = map(int, probe)
        if (width, height) != (2 * W, HEADER + 2 * (H + HEADER)):
            # A 2x2 sheet of W x H cells; anything else means the sprite and the render sizes differ.
            raise ValueError(f"{mp4}: {width}x{height} is not a 2x2 sheet of {W}x{H} panels")
        reader = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf",
                                   f"crop={W}:{H}:{width - W}:{height - H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                  stdout=subprocess.PIPE)
        writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                                   str(out / f".{mp4.stem}.partial.mp4")], stdin=subprocess.PIPE)
        frames = 0
        while True:
            raw = reader.stdout.read(W * H * 3)
            if len(raw) < W * H * 3:
                break
            writer.stdin.write(paste(np.frombuffer(raw, np.uint8).reshape(H, W, 3), sprite).tobytes())
            frames += 1
        writer.stdin.close()
        read_status, write_status = reader.wait(), writer.wait()
        if read_status or write_status or not frames:
            raise RuntimeError(f"ffmpeg failed on {mp4}")
        (out / f".{mp4.stem}.partial.mp4").replace(out / mp4.name)
        print(f"COMPOSITED {mp4.name} {W}x{H} frames={frames}")


def check(big_path, base_path, min_iou=MIN_IOU, max_shift_px=MAX_SHIFT_PX):
    """The native sprite, mapped back through the letterbox, must cover the 512 sprite's car in the same place."""
    big, base = np.load(big_path)["alpha"], np.load(base_path)["alpha"]
    (bh, bw), (h, w) = big.shape, base.shape
    scale, pad = letterbox((w, h), (bw, bh))
    inner = big[pad:pad + round(h * scale)]
    down = np.asarray(Image.fromarray(inner.astype(np.float32), mode="F").resize((w, h), Image.BOX))
    a, b = down > .5, base > .5
    iou = (a & b).sum() / max((a | b).sum(), 1)
    shift = np.abs(np.array(ndimage.center_of_mass(a)) - ndimage.center_of_mass(b)).max()
    print(f"SPRITE_CHECK {bw}x{bh} vs {w}x{h} iou={iou:.4f} centroid_shift_px={shift:.3f}")
    if iou < min_iou or shift > max_shift_px:
        raise ValueError(f"Native sprite disagrees with the {w}x{h} sprite: iou {iou:.3f}, shift {shift:.2f} px")
    return iou, shift


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(big_path, base_path, out, lens_files):
    """Pass stamp, written only after check() and every Panda-lens-vs-splat probe passed."""
    iou, shift = check(big_path, base_path)
    lens = {}
    for path in lens_files:
        record = json.loads(Path(path).read_text())
        error = record["probe_max_error_px"]["panda_vs_splat"]
        if error > MAX_LENS_PX:
            raise ValueError(f"{path}: Panda lens and splat camera disagree by {error:.3f} px")
        lens["x".join(map(str, record["wh"]))] = {"file": str(path), "sha256": sha256(path), "panda_vs_splat_px": error,
                                                  "lens_height_above_road": record["lens_height_above_road"]}
    if len(lens) < 2:
        raise ValueError("Need the Panda lens records of both sizes")
    record = {"passed": True, "big": {"file": str(big_path), "sha256": sha256(big_path)},
              "base": {"file": str(base_path), "sha256": sha256(base_path)}, "iou": float(iou),
              "centroid_shift_px": float(shift), "limits": {"min_iou": MIN_IOU, "max_shift_px": MAX_SHIFT_PX,
                                                            "max_lens_px": MAX_LENS_PX}, "lens": lens}
    staged = Path(out).with_suffix(".partial")
    staged.write_text(json.dumps(record, indent=2) + "\n")
    staged.replace(out)
    print(f"SPRITE_STAMP {out}")


def verify_stamp(path):
    record = json.loads(Path(path).read_text())
    ok = (record.get("passed") is True and record["iou"] >= MIN_IOU and record["centroid_shift_px"] <= MAX_SHIFT_PX
          and all(sha256(record[k]["file"]) == record[k]["sha256"] for k in ("big", "base"))
          and len(record["lens"]) >= 2
          and all(v["panda_vs_splat_px"] <= MAX_LENS_PX and sha256(v["file"]) == v["sha256"]
                  for v in record["lens"].values()))
    if not ok:
        raise ValueError(f"{path}: sprite stamp invalid or the sprites changed since the check")
    print(f"SPRITE_STAMP_OK {path} iou={record['iou']:.4f} shift={record['centroid_shift_px']:.3f}")


def self_test():
    """Synthetic car drawn by the same 3D camera at 512x288 and 832x480: sprites, paste and check agree."""
    from mrv.chase_wh import ego_box_px

    lo, hi = (-2.258, -.934, 0.), (2.316, .934, 1.192)  # DefaultVehicle tight bounds, ego frame

    def car_images(wh):
        w, h = wh
        u0, v0, u1, v1 = ego_box_px(lo, hi, wh)
        v, u = np.mgrid[0:h, 0:w] + .5
        # A car-like block inside the projected ego box (the same 3D shape at every size). Like the real car 2.4 m
        # above the road, it ends above the bottom edge; a smaller stray piece must not be taken for it.
        inside = (np.abs(u - (u0 + u1) / 2) < .42 * (u1 - u0)) & (v > v0 + .2 * (v1 - v0)) & (v < v1 - .15 * (v1 - v0))
        assert not inside[-1].any()
        stray = (u < .05 * w) & (v < .05 * h)
        beauty = np.zeros((h, w, 3), np.uint8)
        beauty[inside | stray] = (200, 20, 20)
        matte = np.zeros((h, w, 4), np.uint8)
        matte[..., 3] = np.where(inside | stray, 0, 255)
        return beauty, matte, inside

    def ego_record(path, wh, box=None):
        path.write_text(json.dumps({"wh": list(wh), "ego_box_px": list(box or ego_box_px(lo, hi, wh))}))
        return path

    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        paths = {}
        for wh in (BASE_WH, (832, 480)):
            beauty, matte, inside = car_images(wh)
            tag = f"{wh[0]}x{wh[1]}"
            Image.fromarray(beauty).save(root / f"{tag}.png")
            Image.fromarray(matte).save(root / f"{tag}.matte.png")
            ego = ego_record(root / f"{tag}.json", wh)
            make_sprite(root / f"{tag}.png", root / f"{tag}.matte.png", root / f"{tag}.npz", ego)
            sprite = dict(np.load(root / f"{tag}.npz"))
            assert sprite["alpha"].shape == (wh[1], wh[0])
            assert ((sprite["alpha"] > .5) == inside).all(), "the sprite is not exactly the car piece"
            frame = paste(np.full((wh[1], wh[0], 3), 128, np.uint8), sprite)
            rows, cols = np.nonzero(inside)
            assert (frame[int(rows.mean()), int(cols.mean())] == (200, 20, 20)).all()
            assert (frame[wh[1] - 3, wh[0] // 2] <= 128).all()  # below the car: road (at most darkened by the shadow)
            paths[wh] = root / f"{tag}.npz"
            # Loud failures: an empty matte, a car far from where the camera puts it, a record of another size.
            empty = matte.copy()
            empty[..., 3] = 255
            Image.fromarray(empty).save(root / "empty.matte.png")
            u0, v0, u1, v1 = ego_box_px(lo, hi, wh)
            far = ego_record(root / "far.json", wh, (u0 - wh[0] / 3, v0, u1 - wh[0] / 3, v1))
            other = ego_record(root / "other.json", (64, 48))
            for matte_path, record, why in ((root / "empty.matte.png", ego, "empty"),
                                            (root / f"{tag}.matte.png", far, "far"),
                                            (root / f"{tag}.matte.png", other, "describes a 64x48")):
                try:
                    make_sprite(root / f"{tag}.png", matte_path, root / "bad.npz", record)
                except ValueError as error:
                    assert why in str(error), error
                else:
                    raise AssertionError(f"{why} sprite accepted")
            assert not (root / "bad.npz").exists()
        iou, shift = check(paths[(832, 480)], paths[BASE_WH])
        assert iou > .95 and shift < .75  # box resampling by 1.625 moves edges by under a pixel
        lens = []
        for wh in (BASE_WH, (832, 480)):
            lens.append(root / f"ego_{wh[0]}.json")
            lens[-1].write_text(json.dumps({"wh": list(wh), "lens_height_above_road": 2.4,
                                            "probe_max_error_px": {"panda_vs_splat": 3.0 if wh != BASE_WH else .001}}))
        try:  # no stamp when the Panda lens disagrees with the splat camera, even if the silhouettes agree
            stamp(paths[(832, 480)], paths[BASE_WH], root / "stamp.json", lens)
        except ValueError as error:
            assert "Panda lens" in str(error) and not (root / "stamp.json").exists()
        else:
            raise AssertionError("lens disagreement stamped")
        lens[1].write_text(json.dumps({"wh": [832, 480], "lens_height_above_road": 2.4,
                                       "probe_max_error_px": {"panda_vs_splat": .002}}))
        stamp(paths[(832, 480)], paths[BASE_WH], root / "stamp.json", lens)
        verify_stamp(root / "stamp.json")
        np.savez_compressed(paths[BASE_WH], **dict(np.load(paths[BASE_WH])) | {"alpha": np.zeros((288, 512))})
        try:  # a sprite changed after the check invalidates the stamp
            verify_stamp(root / "stamp.json")
        except ValueError:
            pass
        else:
            raise AssertionError("stale stamp accepted")
        try:  # a 512 sprite never goes onto an 832 frame
            paste(np.zeros((480, 832, 3), np.uint8), dict(np.load(paths[BASE_WH])))
        except ValueError:
            pass
        else:
            raise AssertionError("size mismatch accepted")
    print("realook_composite self-test passed (512x288 and 832x480 sprites agree)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sprite")
    s.add_argument("beauty", type=Path)
    s.add_argument("matte", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--ego", type=Path, required=True,
                   help="ego_WxH.json from path3_mesh_control.py ego-sprite (projected ego box at this size)")
    v = sub.add_parser("video")
    v.add_argument("sprite", type=Path)
    v.add_argument("panels", type=Path)
    v.add_argument("out", type=Path)
    c = sub.add_parser("check")
    c.add_argument("big", type=Path)
    c.add_argument("base", type=Path)
    c.add_argument("--stamp", type=Path, help="Write a pass stamp (needs --lens for both sizes)")
    c.add_argument("--lens", type=Path, nargs="+", default=[], help="ego_WxH.json files from path3_mesh_control.py")
    vs = sub.add_parser("verify-stamp")
    vs.add_argument("stamp", type=Path)
    sub.add_parser("self-test")
    a = p.parse_args()
    if a.mode == "sprite":
        make_sprite(a.beauty, a.matte, a.out, a.ego)
    elif a.mode == "video":
        video(a.sprite, a.panels, a.out)
    elif a.mode == "check":
        stamp(a.big, a.base, a.stamp, a.lens) if a.stamp else check(a.big, a.base)
    elif a.mode == "verify-stamp":
        verify_stamp(a.stamp)
    else:
        self_test()
