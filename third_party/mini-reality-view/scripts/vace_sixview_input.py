"""Prepare six independent Wan camera streams and check a single matched dev clip."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from mrv.nusc import CAMS, tf
from mrv.wan_cond import TEXT_DIM, WAN_ID, wan_decode, wan_encode


VAE_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
SCENE = "scene-0468"
TICKS = tuple(range(22, 39))
STILL_TICKS = (25, 30, 35)
SIM_WH = (448, 252)
CHASE_WH = (512, 288)


class SixViewContext(nn.Module):
    """Map one window's camera tokens to VACE encoder_hidden_states alongside its prompt."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(80, TEXT_DIM)

    def forward(self, prompt, views):
        if prompt.ndim != 3 or prompt.shape[0] != 1 or prompt.shape[2] != TEXT_DIM:
            raise ValueError("Expected one prompt with shape [1, sequence, 4096]")
        camera_context = self.projection(views.to(self.projection.weight))
        return torch.cat((prompt, camera_context[None].to(prompt)), dim=1)


def sim_metadata(root, nusc, scene=SCENE, ticks=TICKS):
    key_dir = root / "keys" / scene
    manifest = json.loads((key_dir / "ticks.json").read_text())["ticks"]
    first_sample = nusc.get("sample", manifest["0"])
    if nusc.get("scene", first_sample["scene_token"])["name"] != scene:
        raise ValueError("The export's initial sample belongs to a different scene")
    frames = []
    for tick in ticks:
        sample_token = manifest[str(tick)]
        if not (key_dir / f"t{tick:04d}.jpg").is_file() or bool(sample_token) != (tick % 5 == 0):
            raise ValueError(f"Invalid matched export at tick {tick}")
        frames.append({"tick": tick, "timestamp_us": tick * 100_000, "sample_token": sample_token})

    views = {}
    for camera in CAMS:
        sample_data = nusc.get("sample_data", first_sample["data"][camera])
        token = sample_data["calibrated_sensor_token"]
        calibration = nusc.get("calibrated_sensor", token)
        width, height = SIM_WH
        # Match the scale used by sim_render.py for the first-sample rig.
        intrinsic = np.diag([width / 1600, height / 900, 1]) @ calibration["camera_intrinsic"]
        camera_to_ego = tf(calibration["rotation"], calibration["translation"])
        views[camera] = {
            "camera_id": camera,
            "source_wh": list(SIM_WH),
            "calibrated_sensor_token": token,
            "intrinsic_px": intrinsic.tolist(),
            "camera_to_ego": camera_to_ego.tolist(),
            "frames": [dict(frame, source=f"cams/{scene}/t{frame['tick']:04d}_{camera}.jpg") for frame in frames],
        }
    return views


def patch_tokens(latent, metadata):
    channels, time, height, width = latent.shape
    rows, cols = height // 2, width // 2
    patches = latent.reshape(channels, time, rows, 2, cols, 2).permute(1, 2, 4, 0, 3, 5)
    patches = patches.reshape(time, rows * cols, 64)

    source_w, source_h = metadata["source_wh"]
    y = (torch.arange(rows) * 16 + 8).clamp_max(source_h - 1)
    x = (torch.arange(cols) * 16 + 8).clamp_max(source_w - 1)
    v, u = torch.meshgrid(y, x, indexing="ij")
    pixels = torch.stack((u, v, torch.ones_like(u))).float().flatten(1)
    intrinsic = torch.tensor(metadata["intrinsic_px"], dtype=torch.float32)
    camera_to_ego = torch.tensor(metadata["camera_to_ego"], dtype=torch.float32)
    directions = torch.linalg.solve(intrinsic, pixels).T @ camera_to_ego[:3, :3].T
    directions = F.normalize(directions, dim=-1)
    origin = camera_to_ego[:3, 3].expand_as(directions)
    rays = torch.cat((directions, torch.linalg.cross(origin, directions) / 10), dim=-1)

    timestamps = [frame["timestamp_us"] for frame in metadata["frames"]]
    seconds = torch.tensor([(stamp - timestamps[0]) / 1_000_000 for stamp in timestamps])
    spans = torch.cat((seconds[:1].expand(1, 4), seconds[1:].reshape(-1, 4)))
    camera_id = F.one_hot(torch.tensor(CAMS.index(metadata["camera_id"])), num_classes=len(CAMS))
    features = torch.cat((
        patches,
        rays.expand(time, -1, -1),
        spans[:, None].expand(-1, rows * cols, -1),
        camera_id.expand(time, rows * cols, -1),
    ), dim=-1)
    return features.flatten(0, 1)


def encode_view(vae, root, view):
    parameter = next(vae.parameters())
    width, height = view["source_wh"]
    padded_w, padded_h = (width + 15) // 16 * 16, (height + 15) // 16 * 16
    pictures = []
    for frame in view["frames"]:
        path = root / frame["source"]
        with Image.open(path) as source:
            if source.size != (width, height):
                raise ValueError(f"{path} is {source.size}, expected {(width, height)}")
            pictures.append(np.asarray(source.convert("RGB")))
    original = torch.from_numpy(np.stack(pictures))
    # Keep native pixel coordinates and intrinsics fixed.
    video = original.permute(3, 0, 1, 2)[None].to(device=parameter.device, dtype=torch.float32)
    video = F.pad(video.div_(127.5).sub_(1), (0, padded_w - width, 0, padded_h - height, 0, 0),
                  mode="replicate").to(parameter.dtype)
    latent = wan_encode(vae, video)
    expected = (1, 16, (len(pictures) + 3) // 4, padded_h // 8, padded_w // 8)
    if latent.shape != expected:
        raise ValueError(f"{view['camera_id']} latent shape {tuple(latent.shape)}, expected {expected}")
    return original, video.shape, latent


def encode_sim_tokens(vae, root, nusc, scene, ticks):
    metadata = sim_metadata(root, nusc, scene, ticks)
    return torch.cat([
        patch_tokens(encode_view(vae, root, view)[2][0].cpu(), view) for view in metadata.values()
    ])


@torch.no_grad()
def check_clip(vae, root, out, metadata):
    out.mkdir(parents=True)
    parameter = next(vae.parameters())
    width, height = SIM_WH
    sheets = {tick: Image.new("RGB", (2 * width, 30 + len(CAMS) * (height + 27)), "#151c23")
              for tick in STILL_TICKS}
    for tick, sheet in sheets.items():
        ImageDraw.Draw(sheet).text((8, 8), f"{SCENE}  |  tick {tick}  |  {width} x {height} per camera", fill="white")

    views = {}
    for row, (camera, view) in enumerate(metadata.items()):
        original, video_shape, latent = encode_view(vae, root, view)
        view["vae_input_bcfhw"] = list(video_shape)
        print(f"{camera} {width}x{height} -> {tuple(video_shape)}", flush=True)
        decoded = wan_decode(vae, latent)
        if decoded.shape != video_shape or not torch.isfinite(decoded).all():
            raise ValueError(f"{camera} invalid decoded shape or pixels")
        reconstructed = decoded[0, :, :, :height, :width].permute(1, 2, 3, 0)
        reconstructed = reconstructed.add(1).mul(127.5).round().byte().cpu()
        squared_error = (original.float() - reconstructed.float()).square()
        mse = squared_error.mean().item()
        view["psnr_db"] = 10 * math.log10(255**2 / mse) if mse else None
        view["latent_bclhw"] = list(latent.shape)
        tokens = patch_tokens(latent[0].cpu(), view)
        view["token_count"] = tokens.shape[0]
        views[camera] = {**view, "tokens": tokens}

        for tick, sheet in sheets.items():
            index = TICKS.index(tick)
            y = 30 + row * (height + 27)
            draw = ImageDraw.Draw(sheet)
            draw.text((8, y + 7), f"{camera}  |  Original", fill="white")
            draw.text((width + 8, y + 7), f"{camera}  |  Wan VAE round trip", fill="white")
            sheet.paste(Image.fromarray(original[index].numpy()), (0, y + 27))
            sheet.paste(Image.fromarray(reconstructed[index].numpy()), (width, y + 27))

    for tick, sheet in sheets.items():
        sheet.save(out / f"t{tick:04d}_sixview.png")
    report = {
        "scene": SCENE, "ticks": TICKS, "chase_output_wh": CHASE_WH,
        "timestamp_clock": "Simulator replay, microseconds from tick 0",
        "psnr_definition": "RGB over native pixels and all clip frames; null means exact match",
        "vae_input_dtype": str(parameter.dtype), "views": metadata,
    }
    if parameter.is_cuda:
        report["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(parameter.device)
    torch.save({**report, "views": views}, out / "camera_tokens.pt")
    (out / "input_check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def self_test():
    torch.set_num_threads(1)

    class FakeVae(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(z_dim=16, latents_mean=[0] * 16, latents_std=[1] * 16)

        def encode(self, x):
            assert x.shape == (1, 3, 17, 256, 448)
            assert torch.equal(x[..., 252:, :], x[..., 251:252, :].expand_as(x[..., 252:, :]))
            latent = F.avg_pool3d(x[:, :1, ::4], (1, 8, 8)).expand(-1, 16, -1, -1, -1)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        def decode(self, z):
            frames = z[:, :3].repeat_interleave(4, dim=2)[:, :, 3:]
            return SimpleNamespace(sample=F.interpolate(frames, scale_factor=(1, 8, 8), mode="nearest"))

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        keys = root / "keys" / SCENE
        keys.mkdir(parents=True)
        (keys / "ticks.json").write_text(json.dumps({"ticks": {
            tick: f"sample-{tick}" if tick % 5 == 0 else None for tick in (0, *TICKS)
        }}))
        for tick in TICKS:
            (keys / f"t{tick:04d}.jpg").touch()
        calibration = {"camera_intrinsic": [[1000, 0, 800], [0, 1000, 450], [0, 0, 1]],
                       "rotation": [1, 0, 0, 0], "translation": [1, 2, 3]}
        tables = {
            "scene": {"scene": {"name": SCENE}},
            "sample": {"sample-0": {"scene_token": "scene", "data": {camera: camera for camera in CAMS}}},
            "sample_data": {camera: {"calibrated_sensor_token": camera} for camera in CAMS},
            "calibrated_sensor": {camera: calibration for camera in CAMS},
        }
        metadata = sim_metadata(root, SimpleNamespace(get=lambda table, token: tables[table][token]))
        for row, view in enumerate(metadata.values()):
            for frame in view["frames"]:
                path = root / frame["source"]
                path.parent.mkdir(parents=True, exist_ok=True)
                shade = 10 * row + frame["tick"]
                Image.new("RGB", SIM_WH, (shade, shade, shade)).save(path)
        out = root / "out"
        check_clip(FakeVae(), root, out, metadata)
        bundle = torch.load(out / "camera_tokens.pt", map_location="cpu", weights_only=True)
        report = json.loads((out / "input_check.json").read_text())
        assert report["ticks"] == list(TICKS) and set(report["views"]) == set(CAMS)
        for row, camera in enumerate(CAMS):
            view = report["views"][camera]
            tokens = bundle["views"][camera]["tokens"]
            assert view["token_count"] == 2240 and tokens.shape == (2240, 80)
            assert math.isclose(view["psnr_db"], 10 * math.log10(255**2 / (56 / 17)), abs_tol=1e-5)
            np.testing.assert_allclose(view["intrinsic_px"][0], [280, 0, 224])
            assert tokens[:, 74:].argmax(dim=-1).eq(row).all()
            torch.testing.assert_close(tokens[-1, 70:74], torch.tensor([1.3, 1.4, 1.5, 1.6]))
        for tick in STILL_TICKS:
            with Image.open(out / f"t{tick:04d}_sixview.png") as sheet:
                assert sheet.width == 896 and sheet.height == 1704
        prompt = torch.ones(1, 1, TEXT_DIM)
        tokens = encode_sim_tokens(FakeVae(), root, SimpleNamespace(get=lambda table, token: tables[table][token]),
                                   SCENE, TICKS)
        assert torch.equal(tokens, torch.cat([bundle["views"][camera]["tokens"] for camera in CAMS]))
        with torch.no_grad():
            result = SixViewContext()(prompt, tokens)
        assert result.shape == (1, 13_441, TEXT_DIM) and torch.equal(result[:, :1], prompt)
    print("Six-view input self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "self-test"))
    parser.add_argument("--data", type=Path, default=Path("data/sim_vace_nov30"))
    parser.add_argument("--nuscenes", type=Path, default=Path("data/nuscenes_full"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
        return
    if args.out is None or args.out.exists():
        parser.error("check requires a fresh --out directory")

    from diffusers import AutoencoderKLWan, __version__ as diffusers_version
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes("v1.0-trainval", str(args.nuscenes), verbose=False)
    metadata = sim_metadata(args.data, nusc)
    del nusc
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"Loading cached Wan VAE at {VAE_REVISION} with Diffusers {diffusers_version} on {torch.cuda.get_device_name()}")
    vae = AutoencoderKLWan.from_pretrained(WAN_ID, subfolder="vae", revision=VAE_REVISION,
                                           local_files_only=True, torch_dtype=dtype).to("cuda").eval()
    check_clip(vae, args.data, args.out, metadata)
    print(f"Wrote {args.out / 'input_check.json'}")


if __name__ == "__main__":
    main()
