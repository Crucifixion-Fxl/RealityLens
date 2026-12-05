"""Stock VACE controls and matched sim/real output for the aligned-camera fit.

Real renders run at 512x288 by default. --render-wh 832x480 (train_vace_sim.py) renders larger, from either a native
832x480 DrivingForward control (control mode "native") or the 512x288 control letterboxed into the same camera
("upscaled512"; mrv/chase_wh.py). Outputs record render_wh and control_mode so sizes never mix.

  python scripts/vace_aligned.py --self-test
  python scripts/vace_aligned.py --make-noise 832x480 --seed 0 --out runs/realook/noise_seed0_832x480.pt
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from diffusers import WanVACEPipeline
import numpy as np
from PIL import Image
import torch

from ffgs_chase import DRIVES, KEYS, manifest_rows, sheet
from mrv.chase_wh import BASE_WH, GEOMETRY_MODE, control_mode_id, letterbox, noise_shape, parse_wh, wh_tag
from mrv.guide import CROP, KH, KW
from stage1_preview import font, montage

FORMAT = "tpv-aligned-v1"
SCENES = ("scene-0468", "scene-0043")
FRAMES = 17
ALPHA_THRESHOLD = 0.10
RAW = Path("runs/ffgs/render-3762951")
LEGACY_GEOMETRY = "gt_pose_legacy"  # DrivingForward exports before fixed_rig_camera_only (ego_pose-compensated cameras)


def sim_inputs(root, scene, ticks):
    controls = []
    for tick in ticks:
        path = root / "control" / scene / f"t{tick:04d}.png"
        with Image.open(path) as image:
            if image.mode != "RGBA" or image.size != (KW, KH):
                raise ValueError(f"Invalid sim control: {path}")
            controls.append(np.asarray(image))
    rgba = np.stack(controls)
    return rgba[..., :3].copy(), rgba[..., 3] == 255


def train_real_inputs(root, scene, ticks):
    rgb, coverage = [], []
    for tick in ticks:
        path = root / "control" / scene / f"t{tick:04d}.npz"
        with np.load(path, allow_pickle=False) as frame:
            image, alpha = frame["rgb"], frame["alpha"]
        if (image.shape != (KH, KW, 3) or image.dtype != np.uint8 or
                alpha.shape != (KH, KW) or alpha.dtype != np.float32 or
                not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1.00001):
            raise ValueError(f"Invalid uncropped DrivingForward control: {path}")
        rgb.append(image)
        coverage.append(alpha >= ALPHA_THRESHOLD)
    return np.stack(rgb), np.stack(coverage)


@torch.no_grad()
def encode_context(vae, rgb, coverage):
    if (rgb.ndim != 4 or rgb.shape[0] != FRAMES or rgb.shape[3] != 3 or rgb.shape[1] % 16 or rgb.shape[2] % 16
            or coverage.shape != rgb.shape[:-1]):
        raise ValueError("Aligned conditioning requires seventeen full TPV frames with sides divisible by 16")
    height, width = rgb.shape[1:3]
    video = torch.from_numpy(rgb).to(vae.device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
    mask = torch.from_numpy(~coverage).to(vae.device)[None, None].float()
    video.masked_fill_(mask.bool(), 0)
    if os.environ.get("MRV_REPAINT") == "1":
        # Repaint conditioning (Neon): the whole splat render (holes black) is guidance the model may redraw
        # everywhere, instead of pixels to keep. Same switch at encode, train and eval time.
        mask = torch.ones_like(mask)
    # Use the native packer without instantiating the unused text encoder and tokenizer.
    codec = SimpleNamespace(
        vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
    )
    latents = WanVACEPipeline.prepare_video_latents(codec, video, mask, reference_images=[[]], device=vae.device)
    packed = WanVACEPipeline.prepare_masks(codec, mask, reference_images=[[]]).to(latents)
    context = torch.cat((latents, packed), dim=1)
    if context.shape != (1, 96, 5, height // 8, width // 8) or not torch.isfinite(context).all():
        raise ValueError("Invalid VACE context")
    return context


def render_identity(args):
    """(render_wh, control mode id) of a real render; defaults are the original 512x288 native control."""
    render_wh = tuple(getattr(args, "render_wh", None) or BASE_WH)
    return render_wh, control_mode_id(getattr(args, "control_mode", None) or "native", render_wh)


def preview_context(args, vae, rgb, coverage, name):
    cache = getattr(args, "preview_cache", None)
    if cache is None:
        return encode_context(vae, rgb, coverage)
    from train_vace_sim import BASE_REVISION, atomic_save

    # Keep exact GPU arithmetic and invalidate when pixels, masks or the encoder change.
    encoder = getattr(args, "preview_encoder", None)
    if encoder is None:
        encoder = args.preview_encoder = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    device = torch.cuda.get_device_name(vae.device)
    identity = (BASE_REVISION, encoder, device, vae.dtype, torch.__version__, torch.backends.cudnn.version())
    render_wh, mode = render_identity(args)
    if (render_wh, mode) != (BASE_WH, "native512"):  # 512x288 keys stay as they were
        identity += (rgb.shape, mode)
        name = f"{wh_tag(render_wh)}-{mode}/{name}"
    digest = hashlib.sha256(repr(identity).encode())
    digest.update(np.ascontiguousarray(rgb))
    digest.update(np.ascontiguousarray(coverage))
    path = cache / name / f"{digest.hexdigest()}.pt"
    if path.is_file():
        return torch.load(path, map_location=vae.device, weights_only=True)
    context = encode_context(vae, rgb, coverage)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(context.cpu(), path)
    return context


def camera_grid(paths):
    views = []
    for path in paths:
        with Image.open(path) as image:
            image.draft("RGB", (448, 252))
            views.append(image.convert("RGB"))
    return montage(views, font(13))


def panel(cameras, control, coverage, key, output, labels, title):
    display = np.where(coverage[..., None], control, 0)
    return sheet((cameras, Image.fromarray(display), key, Image.fromarray(output)), labels, title)


def sim_panels(root, camera_scene, scene, ticks, keys, rgb, coverage, output, out):
    from mrv.nusc import CAMS

    out.mkdir(parents=True, exist_ok=True)
    for index, tick in enumerate(ticks):
        if tick not in (25, 30, 35):
            continue
        paths = [root / "cams" / camera_scene / f"t{tick:04d}_{cam}.jpg" for cam in CAMS]
        image = panel(camera_grid(paths), rgb[index], coverage[index], Image.fromarray(keys[index]),
                      output[index], (f"Sim cameras {camera_scene}", "TPV control", "Game key", "VACE aligned"),
                      f"{scene} | tick {tick:04d}")
        image.save(out / f"t{tick:04d}.png")


def control_wh(directory):
    """Render size of a DrivingForward control export (timing.json without chase_wh = the 512x288 original)."""
    return tuple(json.loads((directory / "timing.json").read_text()).get("chase_wh", BASE_WH))


def letterbox_upscale(rgb, alpha, render_wh):
    """512x288 control into the render_wh chase camera: bilinear x1.625 to 832x468 plus 6 empty rows top and bottom.

    rgb (N, h, w, 3) uint8 and alpha (N, h, w) float32 -> the same at render_wh. The padding has zero opacity, so it is
    a hole VACE fills. Pixel geometry then equals a native render_wh control (mrv/chase_wh.py).
    """
    scale, pad = letterbox((rgb.shape[2], rgb.shape[1]), render_wh)
    width, height = render_wh
    inner = round(rgb.shape[1] * scale)
    out_rgb = np.zeros((len(rgb), height, width, 3), np.uint8)
    out_alpha = np.zeros((len(rgb), height, width), np.float32)
    for start in range(0, len(rgb), 16):  # bounded float memory on long drives
        chunk = slice(start, start + 16)
        frames = torch.from_numpy(rgb[chunk]).permute(0, 3, 1, 2).float()
        opacity = torch.from_numpy(alpha[chunk])[:, None].float()
        resize = dict(size=(inner, width), mode="bilinear", align_corners=False)
        out_rgb[chunk, pad:pad + inner] = (torch.nn.functional.interpolate(frames, **resize).round().clamp(0, 255)
                                           .byte().permute(0, 2, 3, 1).numpy())
        out_alpha[chunk, pad:pad + inner] = torch.nn.functional.interpolate(opacity, **resize)[:, 0].clamp(0, 1).numpy()
    return out_rgb, out_alpha


def control_source(directory, scene):
    """What a real render is made from: control file bytes, their SHA-256 and the control's geometry mode."""
    payload = (directory / "rgb" / f"{scene}_s0.pt").read_bytes()
    geometry = json.loads((directory / "timing.json").read_text()).get("geometry_mode", LEGACY_GEOMETRY)
    return payload, {"control_sha256": hashlib.sha256(payload).hexdigest(), "geometry_mode": geometry}


def real_inputs(directory, scene, render_wh=BASE_WH, control_mode="native", camera_only=False):
    """-> raw timeline, control RGB and coverage at render_wh, rerender MAE (512 only) and the control source record."""
    filename = f"{scene}_s0.pt"
    raw = torch.load(RAW / "rgb" / filename, map_location="cpu", weights_only=True)
    payload, source = control_source(directory, scene)
    full = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    del payload
    if full.get("geometry_mode", LEGACY_GEOMETRY) != source["geometry_mode"]:
        raise ValueError(f"{scene}: control file geometry differs from {directory}/timing.json")
    if camera_only and source["geometry_mode"] != GEOMETRY_MODE:
        raise ValueError(f"{scene}: {directory} was not rendered camera-only ({source['geometry_mode']}); "
                         f"re-export it with the fixed-rig ffgs_chase.py")
    for key in ("ticks", "ok", "hard"):
        if not torch.equal(raw[key], full[key]):
            raise ValueError(f"{scene}: FF-GS rerender differs in {key}")
    selected = raw["ok"] & ~raw["hard"]
    source_wh = control_wh(directory)
    if tuple(full.get("chase_wh", BASE_WH)) != source_wh:
        raise ValueError(f"{scene}: control file size differs from {directory}/timing.json")
    expected = {"native": tuple(render_wh), "upscaled512": BASE_WH}[control_mode]
    if source_wh != expected or (control_mode == "upscaled512" and tuple(render_wh) == BASE_WH):
        raise ValueError(f"{scene}: {control_mode} control at {wh_tag(render_wh)} needs a {wh_tag(expected)} "
                         f"DrivingForward export; {directory} is {wh_tag(source_wh)}")
    width, height = source_wh
    alpha = full["alpha"]
    if alpha.shape != (len(selected), height, width) or full["rgb"].shape != (len(selected), 3, height, width):
        raise ValueError(f"{scene}: Expected uncropped FF-GS RGB and opacity")
    clean = json.loads((directory / "timing.json").read_text()).get("clean")
    delta = None  # the cropped 512 reference is only comparable at 512x288
    if source_wh == BASE_WH:
        delta = (raw["rgb"][selected].float() - full["rgb"][selected, :, CROP:].float()).abs().mean().item()
        if delta >= 0.5 and not clean:  # the clean pass changes pixels on purpose
            raise ValueError(f"{scene}: FF-GS rerender RGB MAE {delta:g}/255")
    elif not clean:
        raise ValueError(f"{scene}: native non-512 controls must come from the --clean pass")
    rgb, alpha = full["rgb"].permute(0, 2, 3, 1).contiguous().numpy(), alpha.float().numpy()
    if control_mode == "upscaled512":
        rgb, alpha = letterbox_upscale(rgb, alpha, render_wh)
    return raw, rgb, real_coverage(alpha), delta, source


def coverage_settings():
    # Real-look quality pass: a stricter opacity and an eroded edge turn soft splat borders into holes to repaint.
    return float(os.environ.get("MRV_ALPHA_THRESHOLD", ALPHA_THRESHOLD)), int(os.environ.get("MRV_COVER_ERODE", 0))


def real_coverage(alpha):
    threshold, erode = coverage_settings()
    coverage = alpha >= threshold
    if erode:
        from scipy.ndimage import binary_erosion

        coverage = binary_erosion(coverage, structure=np.ones((1, 2 * erode + 1, 2 * erode + 1), bool))
    return coverage


def window_assignment(length):
    last = max(0, length - FRAMES)
    starts = sorted(set(range(0, last + 1, 8)) | {last})
    groups = {start: [] for start in starts}
    for i in range(length):
        eligible = (start for start in starts if start <= i < start + FRAMES)
        start = min(eligible, key=lambda start: abs(i - (start + FRAMES // 2)))
        groups[start].append(i)
    return groups


def fixed_noise(render_wh, seed):
    """One window's starting noise from the CPU generator: identical bytes on every machine and GPU type."""
    return torch.randn(noise_shape(render_wh, FRAMES), generator=torch.Generator().manual_seed(seed))


def check_noise(noise, render_wh, source="noise"):
    """Refuse a saved noise made for another render size (e.g. the 512x288 A6000 draw at 832x480)."""
    expected = noise_shape(render_wh, FRAMES)
    if tuple(noise.shape) != expected:
        raise ValueError(f"{source}: noise shape {tuple(noise.shape)} does not fit {wh_tag(render_wh)} renders "
                         f"(needs {expected}); make one with vace_aligned.py --make-noise {wh_tag(render_wh)}")
    if not torch.isfinite(noise).all():
        raise ValueError(f"{source}: non-finite noise")


def make_noise(render_wh, seed, out):
    noise = fixed_noise(render_wh, seed)
    check_noise(noise, render_wh)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():  # never silently replace the noise a render was made with
        previous = torch.load(out, map_location="cpu", weights_only=True)
        if not torch.equal(previous, noise):
            raise ValueError(f"{out} exists with different noise")
    else:
        staged = out.with_suffix(".partial")
        torch.save(noise, staged)
        staged.replace(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {"render_wh": list(render_wh), "shape": list(noise.shape), "seed": seed,
            "generator": f"torch.Generator().manual_seed({seed}) CPU randn, torch {torch.__version__}",
            "sha256": digest}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"NOISE {out} {meta}", flush=True)


def self_test():
    class ProbeVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(z_dim=16, latents_mean=[0] * 16, latents_std=[1] * 16)

        def __init__(self):
            self.inputs = []

        def encode(self, video):
            self.inputs.append(video)
            offset = float(len(self.inputs))
            latent = video.new_full((1, 16, 5, video.shape[-2] // 8, video.shape[-1] // 8), offset)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    for height, width in ((KH, KW), (480, 832)):
        vae = ProbeVAE()
        rgb = np.full((FRAMES, height, width, 3), 255, dtype=np.uint8)
        coverage = np.zeros(rgb.shape[:-1], dtype=bool)
        coverage[:, 0::8, 0::8] = True
        context = encode_context(vae, rgb, coverage)
        assert context.shape == (1, 96, 5, height // 8, width // 8)
        assert torch.equal(vae.inputs[0][0, 0], torch.from_numpy(coverage).float())
        assert vae.inputs[1].count_nonzero() == 0
        assert (context[:, :16] == 1).all() and (context[:, 16:32] == 2).all()
        assert (context[:, 32] == 0).all() and (context[:, 33:] == 1).all()
    try:
        encode_context(ProbeVAE(), np.zeros((FRAMES, 488, 832, 3), np.uint8), np.zeros((FRAMES, 488, 832), bool))
    except ValueError:
        pass
    else:
        raise AssertionError("488 rows are not divisible by 16")
    with TemporaryDirectory() as scratch:
        folder = Path(scratch) / "control" / "scene-0000"
        folder.mkdir(parents=True)
        alpha = np.zeros((KH, KW), dtype=np.float32)
        alpha[0, :2] = [0.09999, 0.10]
        np.savez(folder / "t0000.npz", rgb=rgb[0, :KH, :KW], alpha=alpha)
        frame, mask = train_real_inputs(Path(scratch), "scene-0000", [0])
        assert np.array_equal(frame[0], rgb[0, :KH, :KW])
        assert mask.sum() == 1 and mask[0, 0, 1]
    for length in (1, 17, 22, 96, 181):
        assignment = window_assignment(length)
        indices = [index for group in assignment.values() for index in group]
        assert indices == list(range(length))
        assert all(start <= index < start + FRAMES for start, group in assignment.items() for index in group)
    self_test_controls()
    # Fixed noise: deterministic, the right latent shape per size, and a 512 draw is refused at 832.
    big = fixed_noise((832, 480), 0)
    assert big.shape == (1, 16, 5, 60, 104) and torch.equal(big, fixed_noise((832, 480), 0))
    check_noise(big, (832, 480))
    for noise, size in ((fixed_noise(BASE_WH, 0), (832, 480)), (big, BASE_WH)):
        try:
            check_noise(noise, size)
        except ValueError:
            continue
        raise AssertionError("mismatched noise accepted")
    with TemporaryDirectory() as scratch:
        out = Path(scratch) / "noise.pt"
        make_noise((832, 480), 0, out)
        make_noise((832, 480), 0, out)  # idempotent
        assert torch.equal(torch.load(out, weights_only=True), big)
        assert json.loads(out.with_suffix(".json").read_text())["shape"] == [1, 16, 5, 60, 104]
    print("vace_aligned self-test passed (512x288 and 832x480)", flush=True)


def self_test_controls():
    """Letterboxed 512 controls land where a native 832 render puts the same 3D point; size guards hold."""
    global RAW
    from mrv.chase_wh import k_full

    big = (832, 480)
    # A bright 8x8 block centred on the projection of one 3D point in the 512 camera.
    point = np.array([1.5, 0.8, 20.0])
    u, v = (k_full(BASE_WH) @ point)[:2] / point[2]
    rgb = np.zeros((2, KH, KW, 3), np.uint8)
    alpha = np.zeros((2, KH, KW), np.float32)
    rows, cols = slice(int(v) - 4, int(v) + 4), slice(int(u) - 4, int(u) + 4)
    rgb[:, rows, cols] = 200
    alpha[:, rows, cols] = 1
    up_rgb, up_alpha = letterbox_upscale(rgb, alpha, big)
    assert up_rgb.shape == (2, 480, 832, 3) and up_alpha.shape == (2, 480, 832)
    assert not up_alpha[:, :6].any() and not up_alpha[:, -6:].any()  # padding is a hole
    ys, xs = np.nonzero(up_alpha[0] > .5)
    centre = np.array([xs.mean() + .5, ys.mean() + .5])  # pixel centres
    native = (k_full(big) @ point)[:2] / point[2]
    block = np.array([int(u), int(v)])  # the 512 block's centre (edge between pixels)
    assert np.abs(centre - (block * 1.625 + [0, 6])).max() < .75, (centre, block)
    assert np.abs((block * 1.625 + [0, 6]) - (np.array([u, v]) * 1.625 + [0, 6])).max() < 1.7
    assert np.abs(native - (np.array([u, v]) * 1.625 + [0, 6])).max() < 1e-6
    # real_inputs: sizes and modes never mix.
    saved = RAW
    try:
        with TemporaryDirectory() as scratch:
            RAW = Path(scratch) / "raw"
            check_real_inputs(Path(scratch), big)
    finally:
        RAW = saved
    assert render_identity(SimpleNamespace()) == (BASE_WH, "native512")
    assert render_identity(SimpleNamespace(render_wh=big, control_mode="upscaled512")) == (big, "upscaled512")
    assert render_identity(SimpleNamespace(render_wh=big, control_mode="native")) == (big, "native832")


def expected_identity(control, checkpoint, noise, revision, render_wh, control_mode, scene, seed=0, sample_steps=24,
                      blend_windows=True):
    """The render_identity a render made now from these inputs would carry (no text guidance)."""
    args = SimpleNamespace(
        render_wh=render_wh, control_mode=control_mode, seed=seed, sample_steps=sample_steps, revision=revision,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        noise_sha256=hashlib.sha256(noise.read_bytes()).hexdigest() if noise else None,
        blend_windows=blend_windows, text_id=None, stills_only=False)
    return output_identity(args, control_source(control, scene)[1])


def verify_output(out, scene, render_wh, control_mode, camera_only=True, expected=None):
    """A finished real render: identity (and, given expected, every input matches today's), size, camera-only control,
    non-empty frames and a panel video with exactly one frame per tick from the first to the last accepted tick."""
    path = out / "rgb" / f"{scene}_s0.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved.get("render_identity") or {}
    if expected is not None:
        changed = sorted(key for key in set(identity) | set(expected) if identity.get(key) != expected.get(key))
        if changed:
            raise ValueError(f"{path}: made from other inputs than today's: {changed}")
    mode = control_mode_id(control_mode, render_wh)
    if (identity.get("render_wh"), identity.get("control_mode")) != (list(render_wh), mode):
        raise ValueError(f"{path}: render identity {identity.get('render_wh')} {identity.get('control_mode')} "
                         f"!= {list(render_wh)} {mode}")
    if camera_only and identity.get("geometry_mode") != GEOMETRY_MODE:
        raise ValueError(f"{path}: control geometry {identity.get('geometry_mode')} is not {GEOMETRY_MODE}")
    crop = saved["crop_top"]
    selected = saved["ok"] & ~saved["hard"]
    if tuple(saved["rgb"].shape) != (len(selected), 3, render_wh[1] - crop, render_wh[0]):
        raise ValueError(f"{path}: rgb shape {tuple(saved['rgb'].shape)}")
    if not int(selected.sum()) or not all(bool(frame.any()) for frame in saved["rgb"][selected]):
        raise ValueError(f"{path}: an accepted frame is empty")
    if scene not in json.loads((out / "timing.json").read_text()):
        raise ValueError(f"{out}/timing.json lacks {scene}")
    video = out / "panels" / f"{scene}.mp4"
    frames = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                             "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                            capture_output=True, text=True, check=True).stdout.strip()
    accepted = torch.nonzero(selected).flatten()
    span = int(accepted[-1] - accepted[0]) + 1  # real_panels writes every tick from the first to the last accepted
    if not frames.isdigit() or int(frames) != span:
        raise ValueError(f"{video}: {frames} decoded frames, expected {span}")
    print(f"VERIFIED {path} {wh_tag(render_wh)} {mode} accepted={int(selected.sum())} video_frames={frames}", flush=True)


def check_real_inputs(root, big):
    n = 3
    meta = {"ticks": torch.arange(n), "ok": torch.ones(n, dtype=torch.bool), "hard": torch.zeros(n, dtype=torch.bool)}
    (RAW / "rgb").mkdir(parents=True)
    torch.save(meta | {"rgb": torch.zeros(n, 3, KH - CROP, KW, dtype=torch.uint8)}, RAW / "rgb" / "scene-0000_s0.pt")
    exports = {}
    for wh in (BASE_WH, big):
        folder = root / wh_tag(wh)
        (folder / "rgb").mkdir(parents=True)
        timing = {"chase": "tpv", "crop_top": 0, "clean": {"background": [0, 0, 0]}}
        if wh != BASE_WH:  # the 512 export is the legacy one without chase_wh or a geometry mode
            timing.update(chase_wh=list(wh), geometry_mode=GEOMETRY_MODE)
        (folder / "timing.json").write_text(json.dumps(timing))
        torch.save(meta | {"rgb": torch.zeros(n, 3, wh[1], wh[0], dtype=torch.uint8),
                           "alpha": torch.ones(n, wh[1], wh[0])} |
                   ({"chase_wh": list(wh), "geometry_mode": GEOMETRY_MODE} if wh != BASE_WH else {}),
                   folder / "rgb" / "scene-0000_s0.pt")
        exports[wh] = folder
    for folder, size, mode, shape in ((exports[BASE_WH], BASE_WH, "native", (KH, KW)),
                                      (exports[big], big, "native", (480, 832))):
        _, frames, cover, delta, source = real_inputs(folder, "scene-0000", size, mode)
        assert source["geometry_mode"] == (GEOMETRY_MODE if folder == exports[big] else LEGACY_GEOMETRY)
        assert source["control_sha256"] == hashlib.sha256((folder / "rgb" / "scene-0000_s0.pt").read_bytes()).hexdigest()
        assert frames.shape[1:3] == shape and cover.shape[1:] == shape
        assert (delta is None) == (folder == exports[big])
    for folder, size, mode in ((exports[BASE_WH], big, "native"), (exports[big], BASE_WH, "native"),
                               (exports[big], big, "upscaled512"), (exports[BASE_WH], BASE_WH, "upscaled512")):
        try:
            real_inputs(folder, "scene-0000", size, mode)
        except ValueError:
            continue
        raise AssertionError(f"mixed control accepted: {folder.name} {wh_tag(size)} {mode}")
    try:  # a legacy (ego_pose-compensated) control is refused when camera-only is required
        real_inputs(exports[BASE_WH], "scene-0000", BASE_WH, "native", camera_only=True)
    except ValueError:
        pass
    else:
        raise AssertionError("legacy GT-pose control accepted as camera-only")
    real_inputs(exports[big], "scene-0000", big, "native", camera_only=True)
    # A camera-only 512 export letterboxes into 832; the padding stays a hole.
    timing = json.loads((exports[BASE_WH] / "timing.json").read_text()) | {"geometry_mode": GEOMETRY_MODE}
    (exports[BASE_WH] / "timing.json").write_text(json.dumps(timing))
    path = exports[BASE_WH] / "rgb" / "scene-0000_s0.pt"
    torch.save(torch.load(path, weights_only=True) | {"geometry_mode": GEOMETRY_MODE}, path)
    _, frames, cover, _, source = real_inputs(exports[BASE_WH], "scene-0000", big, "upscaled512", camera_only=True)
    assert frames.shape[1:3] == (480, 832) and source["geometry_mode"] == GEOMETRY_MODE
    assert not cover[:, :6].any() and not cover[:, -6:].any() and cover[:, 6:-6].all()


def real_panels(scene, ticks, selected, manifest, rgb, coverage, output, out, *, stills_only=False, control_tag=""):
    out.mkdir(parents=True, exist_ok=True)
    first, last = np.flatnonzero(selected)[[0, -1]]
    placements = [i for i in np.flatnonzero(selected) if ticks[i] % 5 == 0]
    stills = {min(placements, key=lambda i: abs(i - point))
              for point in (first + 15, (first + last) / 2, last - 15)}

    def at(i):
        tick = ticks[i]
        paths = [Path("data/nuscenes_full") / name for name in manifest[tick]["files"]]
        with Image.open(KEYS / scene / f"t{tick:04d}.jpg") as key:
            frame = panel(camera_grid(paths), rgb[i], coverage[i], key.convert("RGB"), output[i],
                          ("Real cameras", "FF-GS control{} · opacity ≥ {:.2f}{}".format(
                               control_tag, coverage_settings()[0],
                               f" − {coverage_settings()[1]} px" if coverage_settings()[1] else ""),
                           "Game key",
                           "VACE mixed" if stills_only else "VACE aligned"),
                          f"{scene} | tick {tick:04d}")
        if i in stills:
            frame.save(out / f"{scene}_t{tick:04d}.png")
        return frame

    if stills_only:
        for i in sorted(stills):
            at(i)
        return
    staged = out / f"{scene}.partial.mp4"
    with subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "ppm", "-framerate", "10",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(staged)],
        stdin=subprocess.PIPE,
    ) as video:
        for i in range(first, last + 1):
            if selected[i]:
                frame = at(i)
            frame.save(video.stdin, format="PPM")
        video.stdin.close()
        if video.wait():
            raise RuntimeError(f"Failed to encode {scene}")
    staged.replace(out / f"{scene}.mp4")


def output_identity(args, source):
    """Everything a saved real render depends on; a finished drive is reused only if all of it matches."""
    threshold, erode = coverage_settings()
    render_wh, mode = render_identity(args)
    return {
        **source, "render_wh": list(render_wh), "control_mode": mode, "seed": int(getattr(args, "seed", 0)),
        "sample_steps": int(args.sample_steps), "checkpoint_sha256": args.checkpoint_sha256,
        "revision": getattr(args, "revision", None), "noise_sha256": getattr(args, "noise_sha256", None),
        "blend_windows": bool(getattr(args, "blend_windows", False)), "text_id": getattr(args, "text_id", None),
        "alpha_threshold": threshold, "cover_erode": erode, "repaint": os.environ.get("MRV_REPAINT") == "1",
        "stills_only": bool(getattr(args, "stills_only", False)),
    }


def legacy_text_id(text_id):
    """Records written before --text-region had no "region"; they were global ("all") guidance."""
    if isinstance(text_id, dict) and "region" not in text_id:
        return {**text_id, "region": "all"}
    return text_id


def render_real(args, vae, sample, atomic_save, stopped):
    """Returns the number of accepted frames sampled and saved by this call (0 when every drive was reused)."""
    manifest = manifest_rows()
    rendered = 0
    rgb_dir = args.out / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    timing_path = args.out / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    ff_geometry = json.loads((args.ffgs_control / "timing.json").read_text())
    if (ff_geometry["chase"], ff_geometry["crop_top"]) != ("tpv", 0):
        raise ValueError("Expected full TPV DrivingForward control")
    stills_only = getattr(args, "stills_only", False)
    render_wh, mode = render_identity(args)
    default_size = (render_wh, mode) == (BASE_WH, "native512")
    control_tag = "" if default_size else f" {wh_tag(render_wh)} {mode}"
    crop = CROP if render_wh == BASE_WH else 0  # the scorer crop exists only at 512x288; larger renders stay full
    drive = getattr(args, "real_drive", None)
    only = os.environ.get("MRV_DRIVES")  # e.g. "scene-0234,scene-0468": render a subset (one per eval job)
    for scene in (drive,) if drive else (only.split(",") if only else DRIVES):
        path = rgb_dir / f"{scene}_s0.pt"
        video = args.out / "panels" / f"{scene}.mp4"
        if path.exists():
            # Reuse a finished drive only when every input matches; otherwise refuse (move it aside to re-render),
            # so corrected controls can never pick up an old render.
            previous = torch.load(path, map_location="cpu", weights_only=True).get("render_identity")
            if previous is None:
                raise ValueError(f"{path}: existing output predates render identity; move it aside to re-render")
            current = output_identity(args, control_source(args.ffgs_control, scene)[1])
            changed = sorted(key for key in set(previous) | set(current) if previous.get(key) != current.get(key))
            if changed:
                raise ValueError(f"{path}: existing output differs in {changed}; move it aside to re-render")
            if scene in timing and (stills_only or video.exists()):
                continue
        raw, rgb, coverage, delta, source = real_inputs(
            args.ffgs_control, scene, render_wh, getattr(args, "control_mode", None) or "native",
            camera_only=bool(getattr(args, "camera_only", False)) or not default_size)
        if rgb.shape[1:3] != (render_wh[1], render_wh[0]):
            raise ValueError(f"{scene}: control is {rgb.shape[2]}x{rgb.shape[1]}, render is {wh_tag(render_wh)}")
        ticks = raw["ticks"].tolist()
        selected = (raw["ok"] & ~raw["hard"]).numpy()
        if ticks != list(range(ticks[0], ticks[0] + len(ticks))):
            raise ValueError(f"{scene}: expected a contiguous timeline")
        output = np.zeros_like(rgb)
        seconds = 0.0
        windows = 0
        blend = getattr(args, "blend_windows", False)
        if blend:
            # Overlapping windows every 8 frames, denoised together and cross-faded (no seams).
            n = len(ticks)
            count = 1 if n <= FRAMES else -(-(n - FRAMES) // 8) + 1
            pad = 8 * (count - 1) + FRAMES - n
            padded_rgb = np.concatenate([rgb, np.repeat(rgb[-1:], pad, 0)]) if pad > 0 else rgb
            padded_cov = np.concatenate([coverage, np.repeat(coverage[-1:], pad, 0)]) if pad > 0 else coverage
            started = perf_counter()
            contexts = []
            for j in range(count):
                if stopped():
                    return rendered
                contexts.append(preview_context(args, vae, padded_rgb[8 * j:8 * j + FRAMES],
                                                padded_cov[8 * j:8 * j + FRAMES], f"{scene}-{8 * j:04d}"))
            result = args.sample_windows(contexts)
            if result is None or stopped():
                return rendered
            output = result[:n].copy()
            output[~selected] = 0  # keep the zero-fill convention for rejected ticks
            seconds, windows = perf_counter() - started, count
        for start, assigned in ({} if blend else window_assignment(len(ticks))).items():
            if stopped():
                return rendered
            indices = [i for i in assigned if selected[i]]
            if not indices:
                continue
            clip = slice(start, start + FRAMES)
            clip_rgb, clip_coverage = rgb[clip], coverage[clip]
            if len(clip_rgb) < FRAMES:
                pad = FRAMES - len(clip_rgb)
                clip_rgb = np.pad(clip_rgb, ((0, pad), (0, 0), (0, 0), (0, 0)))
                clip_coverage = np.pad(clip_coverage, ((0, pad), (0, 0), (0, 0)))
            started = perf_counter()
            result = sample(preview_context(args, vae, clip_rgb, clip_coverage, f"{scene}-{start:04d}"))
            seconds += perf_counter() - started
            windows += 1
            output[indices] = result[np.array(indices) - start]
        real_panels(scene, ticks, selected, manifest[scene], rgb, coverage, output, args.out / "panels",
                    stills_only=stills_only, control_tag=control_tag)
        atomic_save(raw | {
            "rgb": torch.from_numpy(output[:, crop:].copy()).permute(0, 3, 1, 2).contiguous(),
            "render_wh": list(render_wh), "control_mode": mode, "crop_top": crop,
            "geometry_mode": source["geometry_mode"], "render_identity": output_identity(args, source),
            "method": "vace-mixed-ffgs" if stills_only else "vace-aligned-ffgs",
            "checkpoint_sha256": args.checkpoint_sha256, "revision": args.revision,
            "noise_sha256": getattr(args, "noise_sha256", None), "blend_windows": bool(getattr(args, "blend_windows", False)), "text_id": getattr(args, "text_id", None),
            "sample_steps": args.sample_steps,
        }, path)
        timing[scene] = {
            "windows": windows, "accepted": int(selected.sum()), "render_seconds": seconds,
            "seconds_per_accepted_frame": seconds / int(selected.sum()), "ffgs_rerender_rgb_mae": delta,
        }
        if not default_size:
            timing[scene].update(render_wh=list(render_wh), control_mode=mode)
        staged = timing_path.with_suffix(".tmp")
        staged.write_text(json.dumps(timing, indent=2) + "\n")
        staged.replace(timing_path)
        rendered += int(selected.sum())
        print(f"REAL_RENDER {scene} {timing[scene]}", flush=True)
    return rendered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--make-noise", metavar="WxH", help="Save one deterministic CPU starting-noise window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", nargs=4, metavar=("OUT", "SCENE", "WxH", "MODE"),
                        help="Check a finished camera-only real render (MODE: native or upscaled512)")
    expect = parser.add_argument_group("--verify: also require these inputs (all four, or none)")
    expect.add_argument("--expect-control", type=Path, help="DrivingForward control export folder")
    expect.add_argument("--expect-checkpoint", type=Path)
    expect.add_argument("--expect-noise", type=Path)
    expect.add_argument("--expect-revision")
    expect.add_argument("--expect-steps", type=int, default=24)
    a = parser.parse_args()
    if a.self_test + bool(a.make_noise) + bool(a.verify) != 1 or (a.make_noise and not a.out):
        parser.error("choose --self-test, --verify, or --make-noise WxH with --out")
    given = [a.expect_control, a.expect_checkpoint, a.expect_noise, a.expect_revision]
    if any(given) and (not all(given) or not a.verify):
        parser.error("--expect-* go together, with --verify")
    if a.verify:
        out, scene, size, mode = Path(a.verify[0]), a.verify[1], parse_wh(a.verify[2]), a.verify[3]
        expected = None
        if all(given):
            expected = expected_identity(a.expect_control, a.expect_checkpoint, a.expect_noise, a.expect_revision, size,
                                         mode, scene, seed=a.seed, sample_steps=a.expect_steps)
        verify_output(out, scene, size, mode, expected=expected)
    elif a.self_test:
        torch.set_num_threads(1)
        self_test()
    else:
        make_noise(parse_wh(a.make_noise), a.seed, a.out)
