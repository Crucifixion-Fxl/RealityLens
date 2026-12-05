"""Real-look car-clarity probe (Step 1): let VACE redraw camera-detected cars instead of keeping their splat smear.

Problem: the keep-everywhere real-look conditioning (vace_aligned.encode_context) puts every covered FF-GS pixel into
VACE's "inactive" (keep) stream, so smeared splat cars are kept smeared. This probe splits the chase view into three
zones and moves the cars into the "reactive" (redraw) stream, with a hint of what to draw there:

  Zone 1  static seen background  coverage & ~car   mask 0, video = splat RGB   -> inactive only (locked, no street drift)
  Zone 2  unseen holes            ~coverage & ~car  mask 1, video = 0           -> inactive 0, reactive 0 (inpaint)
  Zone 3  camera-detected cars    car               mask 1, video = car hint    -> inactive 0, reactive = hint (redraw)

Verified against the installed diffusers 0.43.0 on mlp (.venv/lib/python3.11/site-packages/diffusers/pipelines/wan/
pipeline_wan_vace.py, WanVACEPipeline.prepare_video_latents / prepare_masks, read 3 Dec):
    mask     = where(mask > 0.5, 1, 0)                      (binarised)
    inactive = video * (1 - mask)    -> VAE encode (argmax), (z - mean) / std  -> context channels  0:16
    reactive = video * mask          -> VAE encode (argmax), (z - mean) / std  -> context channels 16:32
    prepare_masks: the pixel mask, 8x8 space-to-depth (64 ch) + nearest-exact resize to 5 latent frames -> channels 32:96
  video is in [-1, 1]; "0" is mid-grey. vace_aligned.encode_context zeroes the video on holes (masked_fill) before the
  pack, so in the baseline reactive is the encoding of an all-zero video everywhere. Here zone 3 keeps the hint pixels
  in the video, so they land in the reactive stream only.

Car masks are 100% camera-only at inference: BEVFormer boxes from the six causal camera exposures of each tick
(scripts/bev_extract.py --fixed_calib --zero_canbus --no_prev: fixed rig calibration, no CAN bus, no LiDAR, no GT, no
HD map), smoothed causally by path3_mesh_control.track_frames, compensated for exposure latency with the tracker's own
relative velocity, projected with the FF-GS chase camera (mrv.carmap.project == ffgs_chase.chase_geometry("tpv"),
uncropped 512x288; camera 2.4 m above the nuScenes ego origin on the ground). The Panda3D mesh pass puts the chase
chassis at z = 0, NOT at path3's +0.537 m (that offset matches the MetaDrive answer keys, not the FF-GS render), and
asserts its lens projection against the same camera.
The redraw zone holds vehicles AND pedestrians by default (--no-pedestrians: vehicles only); the labels are
recorded in tracks, hints and every arm identity, so outputs built with another label set are refused, not reused.
Caveat: scene-0234 and scene-0043 are nuScenes *train* drives, so the BEVFormer checkpoint saw them (with labels) in
training; inference is still camera-only, but its boxes are likely better here than on held-out drives.

Stages (slurm/realook_car_probe.sh chains them; outputs under --root, default runs/realook/car_probe):
  manifest  causal 10 Hz rig manifest on the exact realook tick / t_us timeline (.venv, nuScenes devkit)
  (bev)     BEVFormer boxes, done by the launcher with envs/bev + scripts/bev_extract.py (args: stage bev-args);
            boxes-bind binds them to manifest / extractor / checkpoint / config / flags, boxes-check reports
  tracks    causal smoothing + latency compensation -> tracks/<scene>.json             (.venv)
  mesh      Panda3D meshes in the FF-GS chase frame -> mesh/<scene>.npz                 (envs/sim, 2080 Ti)
  hints     car masks, splat + tinted-mesh hints, box_check_<scene>.png, box_and_mesh_alignment.jpg  (.venv)
  render    five arms on the same ticks / fixed noise / joined windows -> arms/<arm>/<scene>_s0.pt  (.venv, A6000)
  report    ego-car composite, side-by-side MP4s, car-crop contact sheets                 (.venv)
  self-test CPU checks of the 3-zone encoder, camera geometry, tracker, tint and crop selection
Pull: rsync -a mlp:mini-reality-view/runs/realook/car_probe/report/ pulled/realook/car_probe/
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))  # appended: scripts_realook/ (set by the launcher) keeps priority

SCENES = ("scene-0234", "scene-0043")
W, H = 512, 288                       # uncropped chase render (mrv.guide KW, KH)
FRAMES = 17
CH_BACK, CH_UP, CH_PITCH_DEG, CH_HFOV_DEG = 7.5, 2.4, 8.0, 60.0
FX = W / 2 / math.tan(math.radians(CH_HFOV_DEG / 2))
CHASE_POSITION = (0.0, -CH_BACK, CH_UP)   # Panda3D (x right, y forward, z up), relative to a chassis at the ego origin
CHASE_HPR = (0.0, -CH_PITCH_DEG, 0.0)
MESH_CHASSIS_Z = 0.0                      # FF-GS frame; path3_mesh_control.CHASSIS_HEIGHT (.537) is the MetaDrive key rig
VEHICLE_LABELS = ("car", "truck", "bus", "trailer", "construction_vehicle")
PEDESTRIAN_LABELS = ("pedestrian",)
# nominal nuScenes rig azimuths (deg, ego x forward, y left), CAMS order = manifest "files" / "off_ms" order
CAM_AZIMUTH = (55.0, 0.0, -55.0, 110.0, 180.0, -110.0)
MAX_RANGE_M = 60.0
# Never redrawn: the splat render (ffgs_chase --clean) culls the corridor between the chase lens and our rear bumper,
# because a real car there would sit where the chase camera is (it fills the bottom of the frame), and our own car,
# which the composite replaces with the fixed ego sprite. A tracked box whose footprint overlaps the corridor, or whose
# centre is inside our car, is dropped from the tracks, so from the mesh hint and the redraw mask too; its pixels stay
# keep or hole, as in the baseline. Copies of the ffgs_chase / mrv.guide constants, checked against their source.
TAIL_CORRIDOR = dict(x=(-7.5, -2.6), y=2.0, z=0.25)   # == scripts_realook/ffgs_chase.py TAIL_CORRIDOR
EGO_BOX = dict(x=(-2.6, 3.9), y=1.2, z=2.0)           # == mrv/guide.py EGO_BOX
CULL_RULE = {"tail_corridor": TAIL_CORRIDOR, "tail_test": "footprint overlaps (open sets), box top above z",
             "ego_box": EGO_BOX, "ego_test": "footprint centre inside", "source": "ffgs_chase.TAIL_CORRIDOR, mrv.guide.EGO_BOX"}
CULL_RULE = json.loads(json.dumps(CULL_RULE))  # JSON form (lists), so records written to and read from disk compare equal
REV = "ec4d2cb062b548996b179d493fdd05340de702a1"   # VACE snapshot used by every realook eval (slurm/realook.sh)
U3000 = Path("runs/realook/fit-warm3e5/checkpoint-03000.pt")
NOISE = Path("runs/realook/noise_seed0_a6000.pt")
FFGS = Path("runs/realook/ffgs-clean")
SPRITE = Path("runs/realook/composite/sprite.npz")
# Honest label stamped on every sheet, video and metadata file of this diagnostic (Astra review, 3 Dec).
LABEL = "causal camera detections, legacy pose-compensated FF-GS, nuScenes detector-training scenes"
BEV_EXTRACTOR = Path("scripts/bev_extract.py")
REQUIRED_REFERENCE_SCENES = ("scene-0234",)  # a matched joined-window u3000 baseline exists on mlp for these
BEV_CHECKPOINT = Path("bev/ckpts/bevformer_r101_dcn_24ep.pth")
BEV_CONFIG = Path("bev/BEVFormer/projects/configs/bevformer/bevformer_base.py")
ARMS = {  # name: (LoRA, car hint)    hint None = the current keep-everywhere conditioning (vace_aligned.encode_context)
    "baseline": ("u3000", None),
    "b1_u3000_splat": ("u3000", "splat"),
    "b2_base_splat": ("base", "splat"),
    "c1_base_mesh3d": ("base", "mesh3d"),
    "c2_u3000_mesh3d": ("u3000", "mesh3d"),
}
ARM_LABELS = {
    "baseline": "baseline · u3000 keep-everywhere",
    "b1_u3000_splat": "B1 · u3000 · car zone redraw, splat hint",
    "b2_base_splat": "B2 · base VACE · car zone, splat hint",
    "c1_base_mesh3d": "C1 · base VACE · car zone, tinted 3D mesh",
    "c2_u3000_mesh3d": "C2 · u3000 · car zone, tinted 3D mesh",
}


# ---------------------------------------------------------------------------------------------------- 3-zone encoder
def three_zone_video_mask(bg_rgb, coverage, car_mask, car_hint_rgb, hint_valid=None):
    """Pixels -> (video [1,3,F,H,W] in [-1,1], mask [1,1,F,H,W] in {0,1}) for WanVACEPipeline.prepare_video_latents.

    hint_valid (default: all of car_mask) marks car pixels that carry a hint; car pixels without one get video 0, like a
    hole, so they are inpainted inside the redraw zone instead of copying a placeholder colour."""
    import torch

    frames = bg_rgb.shape[0]
    if (bg_rgb.shape != (frames, H, W, 3) or car_hint_rgb.shape != bg_rgb.shape or bg_rgb.dtype != np.uint8 or
            car_hint_rgb.dtype != np.uint8 or coverage.shape != bg_rgb.shape[:-1] or car_mask.shape != coverage.shape or
            coverage.dtype != bool or car_mask.dtype != bool):
        raise ValueError("3-zone encoder needs uint8 RGB [F,288,512,3] and bool coverage / car masks [F,288,512]")
    if hint_valid is None:
        hint_valid = car_mask
    if hint_valid.shape != car_mask.shape or hint_valid.dtype != bool:
        raise ValueError("hint_valid must be a bool [F,288,512] mask")
    to_video = lambda rgb: torch.from_numpy(np.ascontiguousarray(rgb)).permute(3, 0, 1, 2).float().div_(127.5).sub_(1)
    car = torch.from_numpy(car_mask)
    zone1 = torch.from_numpy(coverage) & ~car                     # static seen background: keep
    zone3 = car & torch.from_numpy(hint_valid)                    # detected car with a hint: redraw from the hint
    video = torch.where(zone1, to_video(bg_rgb), torch.where(zone3, to_video(car_hint_rgb), torch.zeros(())))
    mask = (~zone1).float()                                       # zones 2 and 3 are editable
    return video[None], mask[None, None]


def pack_context(vae, video, mask):
    """The native VACE packer, exactly as vace_aligned.encode_context calls it (no text encoder instantiated)."""
    import torch
    from diffusers import WanVACEPipeline

    codec = SimpleNamespace(
        vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
    )
    video, mask = video.to(vae.device), mask.to(vae.device)
    latents = WanVACEPipeline.prepare_video_latents(codec, video, mask, reference_images=[[]], device=vae.device)
    packed = WanVACEPipeline.prepare_masks(codec, mask, reference_images=[[]]).to(latents)
    context = torch.cat((latents, packed), dim=1)
    if context.shape != (1, 96, 5, H // 8, W // 8) or not torch.isfinite(context).all():
        raise ValueError(f"Invalid 3-zone VACE context {tuple(context.shape)}")
    return context


def encode_3zone_context(vae, bg_rgb, coverage, car_mask, car_hint_rgb, hint_valid=None):
    """Zone 1 -> inactive (locked), zone 2 -> zero in both (inpaint), zone 3 -> reactive = hint (redraw)."""
    import torch

    if os.environ.get("MRV_REPAINT") == "1":
        raise ValueError("MRV_REPAINT would make every pixel editable; the 3-zone probe needs it unset")
    if bg_rgb.shape[0] != FRAMES:
        raise ValueError("3-zone conditioning needs seventeen full chase frames")
    with torch.no_grad():
        video, mask = three_zone_video_mask(bg_rgb, coverage, car_mask, car_hint_rgb, hint_valid)
        return pack_context(vae, video, mask)


# ---------------------------------------------------------------------------------------------------- camera geometry
def chase_project_np(points, chassis_z=0.0):
    """Ego points [N,3] (x fwd, y left, z up) -> uncropped 512x288 pixels [N,2] and depth along the axis.
    The arithmetic of mrv.carmap.project(P, crop=0); torch-free so the Panda3D (envs/sim) stage can use it."""
    cp, sp = math.cos(math.radians(CH_PITCH_DEG)), math.sin(math.radians(CH_PITCH_DEG))
    yf, right, zu = points[:, 0] + CH_BACK, -points[:, 1], points[:, 2] - (CH_UP + chassis_z)
    depth = yf * cp - zu * sp
    up = yf * sp + zu * cp
    scale = FX / np.maximum(depth, 1e-3)
    return np.stack([W / 2 + right * scale, H / 2 - up * scale], 1), depth


def panda_project_np(points, chassis_z):
    """Emulates the Panda3D chase camera (parented to a chassis at chassis_z, pos CHASE_POSITION, hpr CHASE_HPR, 60 deg
    HFOV, square pixels) on ego points; used to show which chassis height lines the mesh pass up with FF-GS."""
    pitch = math.radians(CHASE_HPR[1])
    panda = np.stack([-points[:, 1], points[:, 0], points[:, 2]], 1)
    rel = panda - np.array([CHASE_POSITION[0], CHASE_POSITION[1], CHASE_POSITION[2] + chassis_z])
    forward = np.array([0.0, math.cos(pitch), math.sin(pitch)])
    up = np.array([0.0, -math.sin(pitch), math.cos(pitch)])
    depth = rel @ forward
    return np.stack([W / 2 + FX * rel[:, 0] / depth, H / 2 - FX * (rel @ up) / depth], 1), depth


def box_corners(x, y, yaw, w, l, h, z0=0.0):
    """Ego-frame cuboid in mrv.carmap order (bottom loop 0-3, top loop 4-7), length along the heading."""
    c, s = math.cos(yaw), math.sin(yaw)
    forward, left = np.array([c, s]) * (l / 2), np.array([-s, c]) * (w / 2)
    foot = [forward + left, forward - left, -forward - left, -forward + left]
    bottom = [(x + dx, y + dy, z0) for dx, dy in foot]
    return np.array(bottom + [(px, py, z0 + h) for px, py, _ in bottom])


EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def pose_corners(pose, ground="zero"):
    z0 = pose.get("zb", 0.0) if ground == "detected" else 0.0
    return box_corners(pose["x"], pose["y"], pose["yaw"], pose["w"], pose["l"], pose["h"], z0)


def instance_map(poses, ground="zero"):
    """Depth-tested box faces (mrv.carmap.paint_box, crop 0) -> per-pixel pose index [-1 = none] and depth."""
    from mrv import carmap

    zbuf = np.full((H, W), np.inf, np.float32)
    ids = np.full((H, W), -1, np.int32)
    for k, pose in enumerate(poses):
        if math.hypot(pose["x"], pose["y"]) > MAX_RANGE_M:
            continue
        carmap.paint_box(zbuf, ids, pose_corners(pose, ground), k, crop=0)
    return ids, zbuf


def disk(radius):
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= radius ** 2 + 1e-9


def dilate(mask, radius):
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, structure=disk(radius)) if radius > 0 else mask.copy()


# ---------------------------------------------------------------------------------------------------- causal tracking
def detections(frame, threshold):
    """path3_control.detections: one box per geometry (BEVFormer can emit several classes per query)."""
    by_geometry = {}
    for box, score, label in zip(frame["boxes"], frame["scores"], frame["labels"], strict=True):
        if score < threshold:
            continue
        geometry = tuple(box[:7])
        if geometry not in by_geometry or score > by_geometry[geometry][1]:
            by_geometry[geometry] = box, score, label
    return list(by_geometry.values())


def frame_observations(frame, labels, threshold):
    from pyquaternion import Quaternion
    from mrv.carmap import box_corners_ego
    from path3_mesh_control import ASSET, Observation

    rotation = Quaternion(frame["lidar2ego_r"]).rotation_matrix
    items = []
    for box, score, label in detections(frame, threshold):
        if label not in labels:
            continue
        corners, yaw, _ = box_corners_ego(box, frame["lidar2ego_r"], frame["lidar2ego_t"],
                                          conv=frame.get("yaw_conv", "mmdet3d"))
        velocity = (rotation @ np.r_[box[7:9], 0])[:2]
        velocity *= min(1., 40 / max(float(np.linalg.norm(velocity)), 1e-6))
        observation = Observation(ASSET[label], corners[:4, :2].mean(0), yaw, tuple(box[3:6]), velocity)
        observation.label, observation.score, observation.zb = label, float(score), float(corners[:4, 2].mean())
        items.append(observation)
    return items


def source_constant(module, name):
    """A literal module-level constant (or dict(k=literal, ...)) read from the module's source, without importing it
    (ffgs_chase needs torch; the mesh stage's envs/sim has none)."""
    import ast

    for node in ast.parse(module_file(module).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict" \
                    and not value.args and all(k.arg for k in value.keywords):
                return {k.arg: ast.literal_eval(k.value) for k in value.keywords}
            return ast.literal_eval(value)
    raise SystemExit(f"{name} not found in {module_file(module)}")


def check_cull_constants():
    """The corridor and ego box must equal the ones the splat render culls with (scripts_realook first on PYTHONPATH)."""
    for module, name, mine in (("ffgs_chase", "TAIL_CORRIDOR", TAIL_CORRIDOR), ("mrv.guide", "EGO_BOX", EGO_BOX)):
        theirs = source_constant(module, name)
        if json.dumps(theirs, sort_keys=True) != json.dumps(mine, sort_keys=True):
            raise SystemExit(f"{module}.{name} = {theirs} ({module_file(module)}) but the probe culls with {mine}")


def footprint_overlaps(corners_xy, x_range, y_half):
    """Separating-axis test: does a rotated footprint [4,2] share area with x_range[0] < x < x_range[1], |y| < y_half?"""
    rect = np.array([(x_range[0], -y_half), (x_range[1], -y_half), (x_range[1], y_half), (x_range[0], y_half)])
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0])] + [corners_xy[1] - corners_xy[0], corners_xy[2] - corners_xy[1]]
    for axis in axes:
        p, q = corners_xy @ axis, rect @ axis
        if p.max() <= q.min() + 1e-9 or q.max() <= p.min() + 1e-9:
            return False
    return True


def cull_reason(pose):
    """'tail' / 'ego' when a box must not be redrawn (CULL_RULE), else None. Both ground modes are covered in z."""
    foot = box_corners(pose["x"], pose["y"], pose["yaw"], pose["w"], pose["l"], pose["h"])[:4, :2]
    zb = pose.get("zb", 0.0)
    top = max(0.0, zb) + pose["h"]
    if top > TAIL_CORRIDOR["z"] and footprint_overlaps(foot, TAIL_CORRIDOR["x"], TAIL_CORRIDOR["y"]):
        return "tail"
    centre = foot.mean(0)
    if (EGO_BOX["x"][0] < centre[0] < EGO_BOX["x"][1] and abs(centre[1]) < EGO_BOX["y"]
            and min(0.0, zb) < EGO_BOX["z"]):
        return "ego"
    return None


def split_culled(poses):
    """poses -> (kept, dropped); dropped poses carry their reason."""
    kept, dropped = [], []
    for pose in poses:
        reason = cull_reason(pose)
        if reason is None:
            kept.append(pose)
        else:
            dropped.append(dict(pose, culled=reason))
    return kept, dropped


def exposure_lag_s(off_ms, x, y):
    """Age of the exposure that saw a box at (x, y): the camera with the nearest nominal azimuth (causal off_ms <= 0)."""
    azimuth = math.degrees(math.atan2(y, x))
    cam = min(range(len(CAM_AZIMUTH)), key=lambda i: abs((azimuth - CAM_AZIMUTH[i] + 180) % 360 - 180))
    return max(0.0, -off_ms[cam] / 1000)


def track_stream(stream, *, latency=True, min_hits=3):
    """stream: [(tick, observations, off_ms)] in time order -> {tick: [pose dict]}. Causal: tick t uses only <= t.

    Tracks come from path3_mesh_control.track_frames (association, adaptive smoothing, size class, yaw flips). Held
    tracks (missed for <= RENDER_AGE ticks after >= 2 hits) are predicted forward, as in path3 smooth(). Latency: a box
    is where the car was when its camera fired (up to ~80 ms before the tick); FF-GS draws the scene at the tick, so
    each box moves by the tracker's relative velocity times that age once the velocity has >= min_hits updates."""
    from path3_mesh_control import RENDER_AGE, track_frames

    offsets = {tick: off for tick, _, off in stream}
    out = {}
    for tick, current, missing in track_frames([(tick, obs) for tick, obs, _ in stream]):
        poses = []
        held = [p for p in missing if p.hits >= 2 and tick - p.tick <= RENDER_AGE]
        for track, is_held in [(p, False) for p in current] + [(p, True) for p in held]:
            xy = track.predict(tick) if is_held else track.xy.copy()
            lag = exposure_lag_s(offsets[tick], *xy) if latency and track.hits >= min_hits else 0.0
            xy = xy + track.velocity * lag
            d = track.detection
            poses.append(dict(id=int(track.id), asset=d.asset, label=getattr(d, "label", d.asset), model=track.model,
                              x=float(xy[0]), y=float(xy[1]), yaw=float(track.yaw), w=float(d.size[0]),
                              l=float(d.size[1]), h=float(d.size[2]), zb=float(getattr(d, "zb", 0.0)),
                              held=is_held, hits=int(track.hits), lag_s=round(lag, 4),
                              vx=float(track.velocity[0]), vy=float(track.velocity[1])))
        out[tick] = poses
    return out


# ---------------------------------------------------------------------------------------------------- hint helpers
def luma(rgb):
    return rgb[..., :3].astype(np.float32) @ np.array([.299, .587, .114], np.float32)


def sample_colour(rgb, coverage, region, min_px, min_fraction=.3):
    """Median colour of covered, non-hole (not exactly black) splat pixels in a car's eroded visible interior, or None
    when support is weak (under min_px pixels, or under min_fraction of the interior seen by the splat): the caller
    then keeps the track's last reliable colour instead of mixing in road or shadow."""
    from scipy.ndimage import binary_erosion

    core = binary_erosion(region, structure=disk(1)) if region.sum() > 4 * min_px else region
    usable = core & coverage & rgb.any(-1)
    support = int(usable.sum())
    if support < min_px or support < min_fraction * int(core.sum()):
        return None
    return np.median(rgb[usable], 0)


class ColourState:
    """Causal per-track colour: EMA of per-tick medians; falls back to the last estimate, then to neutral grey."""

    def __init__(self, keep=0.6, fallback=(110, 110, 110)):
        self.keep, self.fallback, self.state = keep, np.array(fallback, np.float32), {}

    def update(self, track_id, sample):
        previous = self.state.get(track_id)
        if sample is not None:
            self.state[track_id] = sample if previous is None else self.keep * previous + (1 - self.keep) * sample
        current = self.state.get(track_id)
        return (self.fallback, True) if current is None else (current, False)


def tint_mesh(mesh_rgb, mesh_cov, ids_near, colours, valid_region):
    """Recolour a mesh render per car: target colour x (mesh luma / the car's median mesh luma), gain clipped.
    A black SUV stays black and a white van stays white; the mesh keeps its own shading (windows, wheels, roof)."""
    out = np.zeros_like(mesh_rgb)
    valid = (mesh_cov >= 128) & valid_region & (ids_near >= 0)
    shade = luma(mesh_rgb)
    for k, colour in colours.items():
        pixels = valid & (ids_near == k)
        if not pixels.any():
            continue
        reference = max(float(np.median(shade[pixels])), 1.0)
        gain = np.clip(shade[pixels] / reference, .35, 1.8)
        out[pixels] = np.clip(np.asarray(colour, np.float32)[None] * gain[:, None], 0, 255).round().astype(np.uint8)
    return out, valid


def nearest_ids(ids):
    """Pose index of the nearest box pixel for every pixel (antialiased mesh edges just outside a box face)."""
    from scipy.ndimage import distance_transform_edt

    if not (ids >= 0).any():
        return np.full_like(ids, -1)
    _, (iy, ix) = distance_transform_edt(ids < 0, return_indices=True)
    return ids[iy, ix]


def gentle_fill(rgb, valid, region, sigma=3.0, min_weight=.15):
    """Normalized-convolution fill of uncovered car pixels from covered ones (splat hint, --splat-fill blur)."""
    from scipy.ndimage import gaussian_filter

    weight = gaussian_filter(valid.astype(np.float32), sigma)
    filled = np.stack([gaussian_filter(rgb[..., c].astype(np.float32) * valid, sigma) for c in range(3)], -1)
    filled /= np.maximum(weight, 1e-6)[..., None]
    add = region & ~valid & (weight >= min_weight)
    out = rgb.copy()
    out[add] = np.clip(filled[add], 0, 255).round().astype(np.uint8)
    return out, valid | add


# ---------------------------------------------------------------------------------------------------- io + provenance
def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.partial")
    staged.write_text(json.dumps(data, indent=1, default=str) + "\n")
    staged.replace(path)


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.stem}.partial.npz")
    np.savez_compressed(staged, **arrays)
    staged.replace(path)


def sha256_file(path):
    digest_ = hashlib.sha256()
    with open(path, "rb") as payload:
        for block in iter(lambda: payload.read(1 << 20), b""):
            digest_.update(block)
    return digest_.hexdigest()


def digest(*parts):
    """SHA-256 over arrays (dtype, shape and bytes), bytes, or JSON-able values, in order."""
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(repr((part.dtype.str, part.shape)).encode())
            h.update(np.ascontiguousarray(part).tobytes())
        elif isinstance(part, bytes):
            h.update(part)
        else:
            h.update(json.dumps(part, sort_keys=True, default=str).encode())
        h.update(b"\0")
    return h.hexdigest()


def module_file(name):
    import importlib.util

    spec = importlib.util.find_spec(name)  # locates without importing
    if spec is None or not spec.origin:
        raise ImportError(f"cannot locate module {name}")
    return Path(spec.origin)


def code_digest(functions, modules=(), extra=None):
    import inspect

    return digest([inspect.getsource(f) for f in functions],
                  [(name, sha256_file(module_file(name))) for name in modules], extra)


def renderer_digest():
    """Everything that decides a mesh pixel: our Panda placement / lens / matte code, path3 assets and the camera."""
    return code_digest([stage_mesh, place_mesh, resolve_coverage, panda_pixels, mesh_lens_error], ["path3_mesh_control"],
                       dict(wh=(W, H), position=CHASE_POSITION, hpr=CHASE_HPR, chassis_z=MESH_CHASSIS_Z,
                            hfov=CH_HFOV_DEG, max_range=MAX_RANGE_M))


def render_digest():
    """Everything that decides an arm's pixels besides its inputs: the encoders, sampler and window plan."""
    return code_digest([three_zone_video_mask, pack_context, encode_3zone_context, stage_render, render_arm,
                        arm_inputs, window_plan, pad_frames], ["vace_aligned", "train_vace_sim"],
                       dict(frames=FRAMES, wh=(W, H)))


def check_env():
    for name in ("MRV_REPAINT", "MRV_ALPHA_THRESHOLD", "MRV_COVER_ERODE"):
        if os.environ.get(name) not in (None, "", "0" if name == "MRV_REPAINT" else None):
            raise SystemExit(f"{name} is set; the probe must match the baseline keep rule (opacity >= 0.10, no erosion)")


def ffgs_inputs(ffgs, scene):
    """The exact baseline control: vace_aligned.real_inputs (cleaned FF-GS, opacity >= 0.10)."""
    from vace_aligned import real_inputs

    raw, rgb, coverage, _ = real_inputs(ffgs, scene)
    ticks = raw["ticks"].tolist()
    if ticks != list(range(ticks[0], ticks[0] + len(ticks))):
        raise ValueError(f"{scene}: expected a contiguous timeline")
    return raw, ticks, (raw["ok"] & ~raw["hard"]).numpy(), rgb, coverage


def control_digest(ffgs, scene, ticks, selected, rgb, coverage):
    """The effective FF-GS control of one drive: ticks, accepted ticks, RGB, keep mask and both source files
    (the uncropped render with its opacity, and the reference render whose ok/hard flags select ticks)."""
    from vace_aligned import RAW

    return digest(np.asarray(ticks), selected, rgb, coverage, sha256_file(ffgs / "rgb" / f"{scene}_s0.pt"),
                  sha256_file(RAW / "rgb" / f"{scene}_s0.pt"))


def font(size):
    from stage1_preview import font as load

    return load(size)


def with_header(image, text, size=14):
    out = Image.new("RGB", (image.width, image.height + 22), (8, 10, 14))
    out.paste(image, (0, 22))
    ImageDraw.Draw(out).text((8, 3), text, fill=(255, 255, 255), font=font(size))
    return out


# ---------------------------------------------------------------------------------------------------- stage: manifest
def stage_manifest(a):
    """Causal six-exposure rig per realook tick (latest exposure at or before the tick), same tick / t_us as the FF-GS
    control's timeline (data/temporal_manifest.json), plus the BEVFormer keyframe anchor for its calibration."""
    import torch
    from nuscenes.nuscenes import NuScenes
    from temporal_manifest import scene_rows

    control = json.loads(Path("data/temporal_manifest.json").read_text())
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    scenes = {scene["name"]: scene for scene in nusc.scene}
    manifest, report = {}, {}
    for name in a.scenes:
        ffgs_ticks = torch.load(a.ffgs / "rgb" / f"{name}_s0.pt", map_location="cpu", weights_only=True)["ticks"].tolist()
        anchors, token = [], scenes[name]["first_sample_token"]
        while token:
            anchors.append(token)
            token = nusc.get("sample", token)["next"]
        ticks = {str(t): anchors[t // 5] if t % 5 == 0 else None for t in range(5 * (len(anchors) - 1) + 1)}
        rows = scene_rows(nusc, scenes[name], ticks, causal=True)
        reference = {row["tick"]: row for row in control[name]}
        kept = []
        for row in rows:
            if row["tick"] not in ffgs_ticks:
                continue
            if row["t_us"] != reference[row["tick"]]["t_us"] or max(row["off_ms"]) > 0:
                raise ValueError(f"{name} t{row['tick']}: causal row off the realook timeline")
            row["anchor_token"] = anchors[row["tick"] // 5]
            kept.append(row)
        missing = sorted(set(ffgs_ticks) - {row["tick"] for row in kept})
        manifest[name] = kept
        report[name] = {"ticks": len(kept), "missing_causal_ticks": missing,
                        "off_ms_range": [min(min(r["off_ms"]) for r in kept), max(max(r["off_ms"]) for r in kept)]}
        print(f"MANIFEST {name} {report[name]}", flush=True)
    atomic_json(a.root / "stage1_manifest.json", manifest)
    atomic_json(a.root / "manifest_report.json", report)


# ---------------------------------------------------------------------------------------------------- stage: boxes
BEV_FLAGS = ("--split", "train", "--fixed_calib", "--zero_canbus", "--no_prev", "--no_feats", "--boxes_per_scene")


def bev_args(a):
    """scripts/bev_extract.py arguments besides --scenes_file / --out / --boxes_out / --workers. The launcher runs
    exactly these (stage bev-args), and every box file's provenance binds them."""
    return [*BEV_FLAGS, "--config", str(a.bev_config.resolve()), "--ckpt", str(a.bev_checkpoint.resolve()),
            "--sweep_manifest", str((a.root / "stage1_manifest.json").resolve())]


def boxes_paths(a, scene):
    return a.boxes / f"{scene}-boxes.json", a.boxes / f"{scene}-boxes.provenance.json"


def boxes_provenance(a, scene):
    rows = json.loads((a.root / "stage1_manifest.json").read_text())[scene]
    return {"scene": scene, "manifest_rows_sha256": digest(rows), "extractor": str(a.bev_extractor.resolve()),
            "extractor_sha256": sha256_file(a.bev_extractor),
            "checkpoint_sha256": sha256_file(a.bev_checkpoint), "config_sha256": sha256_file(a.bev_config),
            "args": bev_args(a), "label": LABEL}


def check_boxes(a, scene):
    """None when the cached boxes are bound to the current manifest, extractor, checkpoint, config and flags."""
    path, bound = boxes_paths(a, scene)
    if not path.is_file():
        return "missing"
    if not bound.is_file():
        return "no provenance"
    expected = dict(boxes_provenance(a, scene), boxes_sha256=sha256_file(path))
    found = json.loads(bound.read_text())
    differ = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    return f"provenance differs in {differ}" if differ else None


def stage_bev_args(a):
    print(" ".join(bev_args(a)))


def stage_boxes_check(a):
    """Status lines only (exit 0): the launcher moves unverified files aside and re-extracts; tracks enforce."""
    for scene in a.scenes:
        reason = check_boxes(a, scene)
        print(f"BOXES_VERIFIED {scene}" if reason is None else f"BOXES_UNVERIFIED {scene} {reason}", flush=True)


def stage_boxes_bind(a):
    """Bind freshly extracted boxes to their inputs, after checking they cover every causal manifest tick."""
    manifest = json.loads((a.root / "stage1_manifest.json").read_text())
    for scene in a.scenes:
        path, bound = boxes_paths(a, scene)
        if bound.exists():
            raise SystemExit(f"{bound} exists: provenance is written once, right after extraction")
        boxes = json.loads(path.read_text())
        off = [r["tick"] for r in manifest[scene]
               if boxes.get(f"{scene}/t{r['tick']:04d}", {}).get("t_us") != r["t_us"]]
        if off:
            raise SystemExit(f"{scene}: boxes miss or mistime {len(off)} manifest ticks, e.g. {off[:5]}")
        atomic_json(bound, dict(boxes_provenance(a, scene), boxes_sha256=sha256_file(path)))
        print(f"BOXES_BOUND {scene} ticks={len(manifest[scene])}", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: tracks
def redraw_labels(a):
    """Detector labels in the redraw mask: cars and people by default (--no-pedestrians for vehicles only)."""
    return sorted(set(VEHICLE_LABELS) | (set(PEDESTRIAN_LABELS) if a.with_pedestrians else set()))


def load_tracks(a, scene):
    """A tracks file, refused unless it was built under the current cull rule (older files still hold the boxes in
    the tail corridor and on our own car)."""
    path = a.root / "tracks" / f"{scene}.json"
    record = json.loads(path.read_text())
    if record.get("cull_rule") != CULL_RULE:
        raise SystemExit(f"{path} was not built under the current tail-corridor / ego cull rule: rerun tracks (prep)")
    return record


def stage_tracks(a):
    check_cull_constants()
    labels = redraw_labels(a)
    manifest = json.loads((a.root / "stage1_manifest.json").read_text())
    for scene in a.scenes:
        reason = check_boxes(a, scene)
        if reason is not None:
            raise SystemExit(f"{scene}: BEVFormer boxes not verified ({reason}); rerun the prep stage")
        path, bound = boxes_paths(a, scene)
        boxes = json.loads(path.read_text())
        stream = []
        for row in manifest[scene]:
            frame = boxes[f"{scene}/t{row['tick']:04d}"]
            if frame["t_us"] != row["t_us"] or frame.get("tick", row["tick"]) != row["tick"]:
                raise ValueError(f"{scene} t{row['tick']}: boxes are off the manifest timeline")
            stream.append((row["tick"], frame_observations(frame, labels, a.score), row["off_ms"]))
        # Tracking sees every box (stable ids); the cull applies to the output, after latency compensation.
        poses, culled = {}, {}
        for tick, tick_poses in track_stream(stream, latency=not a.no_latency_comp).items():
            poses[tick], dropped = split_culled(tick_poses)
            if dropped:
                culled[str(tick)] = dropped
        counts = [len(p) for p in poses.values()]
        atomic_json(a.root / "tracks" / f"{scene}.json", {
            "scene": scene, "labels": labels, "score": a.score, "latency_comp": not a.no_latency_comp,
            "source": "BEVFormer fixed_calib zero_canbus no_prev on causal six-camera rigs (camera-only)",
            "cull_rule": CULL_RULE, "culled": culled,
            "boxes_provenance_sha256": sha256_file(bound), "ticks": {str(t): p for t, p in poses.items()}})
        reasons = [d["culled"] for dropped in culled.values() for d in dropped]
        print(f"TRACKS {scene} ticks={len(poses)} boxes/tick median={np.median(counts):.0f} max={max(counts)} "
              f"culled tail={reasons.count('tail')} ego={reasons.count('ego')} on {len(culled)} ticks", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: mesh (envs/sim)
def resolve_coverage(rgb, coverage, scale):
    """path3_mesh_control.resolve_foreground without its own-car assertion (no ego here): box-filtered RGB with unmixed
    mesh colour at partially covered pixels, and coverage 0-255."""
    pixels = rgb.reshape(H, scale, W, scale, 3).astype(np.uint16)
    visible = coverage.reshape(H, scale, W, scale)
    samples = scale ** 2
    counts = visible.sum(axis=(1, 3), dtype=np.uint16)
    foreground = (pixels * visible[..., None]).sum(axis=(1, 3), dtype=np.uint16)
    divisor = counts[..., None].clip(1)
    unmixed = ((foreground + divisor // 2) // divisor).astype(np.uint8)
    return unmixed, ((255 * counts + samples // 2) // samples).astype(np.uint8)


def panda_pixels(camera, frame, points):
    """Pixels of ego points placed under `frame` (the node the meshes hang from), through the live Panda lens."""
    from panda3d.core import Point2, Point3

    uv = []
    for x, y, z in points:
        film = Point2()
        local = camera.cam.getRelativePoint(frame, Point3(-y, x, z))
        if not camera.lens.project(local, film):
            uv.append((np.nan, np.nan))
            continue
        uv.append(((film.x + 1) / 2 * W, (1 - film.y) / 2 * H))
    return np.array(uv)


def mesh_lens_error(expected, depth, got):
    """Max |Panda - FF-GS| pixel error over the probe points the FF-GS camera sees in frame. Every such point must
    project in Panda too: a NaN there is a failure, never skipped."""
    inside = (depth > .5) & (expected[:, 0] >= 1) & (expected[:, 0] < W - 1) & (expected[:, 1] >= 1) & (expected[:, 1] < H - 1)
    if inside.sum() < 4:
        raise SystemExit("lens check needs at least four in-frame probe points")
    lost = inside & ~np.isfinite(got).all(1)
    if lost.any():
        raise SystemExit(f"Panda lens rejected {int(lost.sum())} probe points the FF-GS camera sees in frame")
    return float(np.abs(got[inside] - expected[inside]).max())


def mesh_identity(a, scene, renderer=None):
    return {"tracks_sha256": sha256_file(a.root / "tracks" / f"{scene}.json"), "ground": a.ground,
            "renderer_sha256": renderer or renderer_digest(), "chassis_z": MESH_CHASSIS_Z, "supersample": 2,
            "cull_rule": CULL_RULE}


def read_identity(npz):
    return json.loads(str(npz["identity"])) if "identity" in npz else None


def place_mesh(node, pose, bounds, ground):
    """Scale a mesh to its box (w, l, h) and put its bounds centre on the box footprint centre, bottom on the ground."""
    low, high = bounds
    size = np.maximum(high - low, 1e-3)
    s = np.clip(np.array([pose["w"], pose["l"], pose["h"]]) / size, .5, 2.5)
    centre = np.array([(low[0] + high[0]) / 2 * s[0], (low[1] + high[1]) / 2 * s[1], low[2] * s[2]])
    c, sn = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    rotated = np.array([c * centre[0] - sn * centre[1], sn * centre[0] + c * centre[1], centre[2]])
    z0 = pose["zb"] if ground == "detected" else 0.0
    node.setScale(*s)
    node.setH(math.degrees(pose["yaw"]))
    node.setPos(-pose["y"] - rotated[0], pose["x"] - rotated[1], z0 - rotated[2])


def stage_mesh(a):
    """MetaDrive meshes (path3_mesh_control.load_models) at the tracked boxes, rendered by a chase camera whose chassis
    sits at z = 0 (FF-GS frame), 2x supersampled, with path3's foreground matte. A cached mesh file is reused only when
    its identity (tracks digest, ground mode, renderer digest) matches; otherwise it is rebuilt."""
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, loadPrcFileData
    import path3_mesh_control as p3

    for name in ("load_models", "matte_pass", "track_frames", "FOREGROUND", "VEHICLES"):
        if not hasattr(p3, name):
            raise SystemExit(f"path3_mesh_control.{name} missing: put the repo's current path3_mesh_control.py first "
                             "on PYTHONPATH (slurm/realook_car_probe.sh uses scripts_carprobe/)")
    renderer = renderer_digest()
    todo = []
    for scene in a.scenes:
        load_tracks(a, scene)  # refuses tracks built before the tail-corridor / ego cull
        identity = mesh_identity(a, scene, renderer)
        out_path = a.root / "mesh" / f"{scene}.npz"
        if out_path.exists() and not a.force:
            with np.load(out_path) as old:
                if read_identity(old) == identity:
                    print(f"MESH_SKIP {scene} verified", flush=True)
                    continue
            print(f"MESH_REBUILD {scene}: cached mesh is not bound to the current tracks / ground / renderer", flush=True)
        todo.append((scene, identity, out_path))
    if not todo:
        return
    loadPrcFileData("", "load-display p3headlessgl")
    scale = 2
    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, W * scale, H * scale)}, vehicle_config=dict(image_source="rgb"),
                           use_mesh_terrain=False, log_level=50))
    initialize_engine(env.config)
    engine = get_engine()
    try:
        camera = engine.get_sensor("rgb")
        camera.lens.setFov(CH_HFOV_DEG, 2 * math.degrees(math.atan(math.tan(math.radians(CH_HFOV_DEG / 2)) * H / W)))
        camera.lens.setNear(.2)
        chassis = engine.render.attachNewNode("ffgs chase chassis")
        chassis.setZ(MESH_CHASSIS_Z)
        camera.track(chassis, CHASE_POSITION, CHASE_HPR)
        terrain = engine.terrain  # flat road in detector range, as path3_mesh_control.render
        axis = np.arange(terrain._heightmap_size) - terrain._heightmap_size // 2
        flat = np.hypot(axis[:, None], axis[None, :]) <= 100
        terrain.get_drivable_region = lambda _: flat[..., None]
        terrain.get_terrain_semantics = lambda _: bytes(terrain.semantic_tex.getExpectedRamImageSize())
        terrain.reset((0, 0))
        terrain.origin.setZ(terrain.origin.getZ() - .025)
        models, ego = p3.load_models(engine, chassis)
        ego.removeNode()  # our own car is composited later from the fixed sprite
        no_ego = chassis.attachNewNode("no ego")
        ego_mask = BitMask32.bit(20)
        for node in engine.render.getChildren():
            if node != chassis:
                node.hide(ego_mask)
        matte, tag = p3.matte_pass(engine, camera, no_ego, ego_mask, scale)
        bounds = {}
        for asset, model in models.items():
            low, high = model.getTightBounds()
            bounds[asset] = (np.array(low), np.array(high))
            model.detachNode()
        # Alignment proof: the Panda lens must put ego points where the FF-GS chase camera does.
        camera.cam.reparentTo(chassis)
        camera.cam.setPos(*CHASE_POSITION)
        camera.cam.setHpr(*CHASE_HPR)
        probe = np.array([(x, y, z) for x in (4., 10., 25.) for y in (-4., 0., 4.) for z in (0., 1.5)])
        expected, depth = chase_project_np(probe)
        lens_error = mesh_lens_error(expected, depth, panda_pixels(camera, engine.origin, probe))  # meshes hang there
        print(f"MESH_LENS_CHECK max_error_px={lens_error:.4f} chassis_z={MESH_CHASSIS_Z}", flush=True)
        if not lens_error < a.max_lens_error:
            raise SystemExit(f"Panda chase camera is {lens_error:.2f} px off the FF-GS chase projection")
        instances = {asset: [] for asset in models}  # shared by both drives: every tick hides all of them first
        for scene, identity, out_path in todo:
            tracks = load_tracks(a, scene)["ticks"]
            ticks = sorted(map(int, tracks))
            fg = np.zeros((len(ticks), H, W, 3), np.uint8)
            cov = np.zeros((len(ticks), H, W), np.uint8)
            for i, tick in enumerate(ticks):
                for pool in instances.values():
                    for node in pool:
                        node.hide()
                counts = dict.fromkeys(models, 0)
                for pose in tracks[str(tick)]:
                    asset = pose["model"] if pose["asset"] in p3.VEHICLES else pose["asset"]
                    if asset not in models or math.hypot(pose["x"], pose["y"]) > MAX_RANGE_M:
                        continue
                    index = counts[asset]
                    counts[asset] += 1
                    pool = instances[asset]
                    if index == len(pool):
                        pool.append(models[asset].copyTo(engine.origin))
                        pool[-1].setTag(tag, p3.FOREGROUND)
                    place_mesh(pool[index], pose, bounds[asset], a.ground)
                    pool[index].show()
                if i == 0:
                    engine.graphicsEngine.renderFrame()  # as path3_mesh_control.render: settle buffers first
                image = camera.perceive(to_float=False, new_parent_node=chassis, position=CHASE_POSITION,
                                        hpr=CHASE_HPR)
                rgb = np.ascontiguousarray(image[..., ::-1])
                samples = np.frombuffer(matte.getRamImageAs("R"), dtype=np.uint8).reshape(H * scale, W * scale)[::-1]
                fg[i], cov[i] = resolve_coverage(rgb, samples > 127, scale)
                if tick % 25 == 0:
                    print(f"MESH {scene} t{tick:04d} meshes={sum(counts.values())}", flush=True)
            atomic_npz(out_path, ticks=np.array(ticks), fg=fg, cov=cov, lens_error_px=np.float32(lens_error),
                       identity=np.array(json.dumps(identity, sort_keys=True)))
            print(f"MESH_OK {scene} {out_path}", flush=True)
    finally:
        close_engine()


# ---------------------------------------------------------------------------------------------------- stage: hints
def scene_hints(a, ticks, rgb, coverage, tracks, mesh):
    """Per tick: box instances, dilated car mask, splat-hint validity and the tinted mesh hint (all [T,288,512])."""
    count = len(ticks)
    ids = np.full((count, H, W), -1, np.int16)
    car = np.zeros((count, H, W), bool)
    mesh_hint = np.zeros((count, H, W, 3), np.uint8)
    mesh_valid = np.zeros((count, H, W), bool)
    colours, fallbacks, missing_mesh = {}, 0, 0
    state = ColourState()
    mesh_index = {int(t): i for i, t in enumerate(mesh["ticks"])} if mesh is not None else {}
    for i, tick in enumerate(ticks):
        poses = tracks.get(str(tick), [])
        frame_ids, _ = instance_map(poses, a.ground)
        ids[i] = frame_ids
        car[i] = dilate(frame_ids >= 0, a.box_dilate_px)
        near = nearest_ids(frame_ids)
        j = mesh_index.get(tick)
        visible = (mesh["cov"][j] >= 128) & car[i] if j is not None else None
        tick_colours = {}
        for k, pose in enumerate(poses):
            # Colour support = FF-GS pixels inside the car's rendered, visible mesh (not the whole cuboid), so road and
            # shadow around the body do not bleed into the tint; without a mesh render, the visible box faces.
            region = visible & (near == k) if visible is not None else frame_ids == k
            if not region.any():
                continue
            colour, fallback = state.update(pose["id"], sample_colour(rgb[i], coverage[i], region, a.min_colour_px))
            fallbacks += fallback
            tick_colours[k] = colour
        colours[str(tick)] = {str(poses[k]["id"]): [round(float(c), 1) for c in v] for k, v in tick_colours.items()}
        if j is None:
            missing_mesh += bool(poses)
            continue
        mesh_hint[i], mesh_valid[i] = tint_mesh(mesh["fg"][j], mesh["cov"][j], near, tick_colours, car[i])
    splat_valid = car & coverage
    splat_hint = rgb
    if a.splat_fill == "blur":
        splat_hint = rgb.copy()
        for i in range(count):
            if car[i].any():
                splat_hint[i], splat_valid[i] = gentle_fill(rgb[i], splat_valid[i], car[i])
    stats = {"car_px_mean": float(car.mean(axis=(1, 2)).mean()), "ticks_with_cars": int(car.any(axis=(1, 2)).sum()),
             "colour_fallbacks": int(fallbacks), "ticks_without_mesh": int(missing_mesh),
             "mesh_px_in_car": float(mesh_valid.sum() / max(car.sum(), 1)),
             "splat_px_in_car": float(splat_valid.sum() / max(car.sum(), 1))}
    return dict(ids=ids, car=car, splat_hint=splat_hint, splat_valid=splat_valid, mesh_hint=mesh_hint,
                mesh_valid=mesh_valid, colours=colours, stats=stats)


PALETTE = [(255, 70, 70), (70, 220, 255), (255, 210, 60), (120, 255, 120), (255, 120, 255), (255, 160, 60)]


def outline(mask):
    from scipy.ndimage import binary_erosion

    return mask & ~binary_erosion(mask)


def draw_boxes(image, poses, ground="zero", culled=()):
    """Tracked boxes in their id colour; culled ones (tail corridor / our car, never redrawn) in dark grey."""
    draw = ImageDraw.Draw(image)
    for pose in [*culled, *poses]:
        uv, depth = chase_project_np(pose_corners(pose, ground))
        colour = (110, 110, 110) if "culled" in pose else PALETTE[pose["id"] % len(PALETTE)]
        for i, j in EDGES:
            if depth[i] > .5 and depth[j] > .5:
                draw.line([tuple(uv[i]), tuple(uv[j])], fill=colour, width=1)
    return image


def overlay_tiles(rgb, coverage, hints, i, poses, ground, culled=()):
    splat = np.where(coverage[i][..., None], rgb[i], 0).astype(np.uint8)
    boxes = draw_boxes(Image.fromarray(splat), poses, ground, culled)
    mesh = splat.copy()
    valid = hints["mesh_valid"][i]
    mesh[valid] = (.75 * hints["mesh_hint"][i][valid] + .25 * splat[valid]).astype(np.uint8)
    mesh[outline(hints["car"][i])] = (255, 230, 0)
    zones = splat.copy()
    zones[~coverage[i] & ~hints["car"][i]] = (40, 40, 110)          # zone 2: holes
    zones[hints["car"][i]] = (.5 * zones[hints["car"][i]] + [110, 0, 0]).astype(np.uint8)  # zone 3: car redraw
    return boxes, Image.fromarray(mesh), Image.fromarray(zones)


def label_tile(image, text, size=13):
    tile = Image.new("RGB", (image.width, image.height + 20), (18, 22, 28))
    tile.paste(image, (0, 20))
    ImageDraw.Draw(tile).text((6, 3), text, fill=(255, 220, 120), font=font(size))
    return tile


def grid(tiles, columns):
    w, h = tiles[0].size
    rows = -(-len(tiles) // columns)
    sheet = Image.new("RGB", (w * columns, h * rows), (10, 10, 10))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % columns) * w, (k // columns) * h))
    return sheet


def busiest(car, selected, count):
    """count well-spread selected ticks with the most car pixels."""
    order = [i for i in np.argsort(-car.sum(axis=(1, 2))) if selected[i]]
    picks = []
    for i in order:
        if all(abs(i - j) >= max(8, len(car) // (3 * count)) for j in picks):
            picks.append(int(i))
        if len(picks) == count:
            break
    return sorted(picks)


def stage_hints(a):
    check_cull_constants()
    rows = []
    report = a.root / "report"
    report.mkdir(parents=True, exist_ok=True)
    for scene in a.scenes:
        raw, ticks, selected, rgb, coverage = ffgs_inputs(a.ffgs, scene)
        control = control_digest(a.ffgs, scene, ticks, selected, rgb, coverage)
        tracks_path = a.root / "tracks" / f"{scene}.json"
        track_file = load_tracks(a, scene)
        if track_file.get("labels") != redraw_labels(a):
            raise SystemExit(f"{tracks_path} tracks labels {track_file.get('labels')}, this run redraws "
                             f"{redraw_labels(a)}: rerun tracks (prep) with the same MRV_PROBE_ARGS")
        tracks, culled = track_file["ticks"], track_file["culled"]
        leaked = [(t, p["id"]) for t, poses in tracks.items() for p in poses if cull_reason(p)]
        if leaked:
            raise SystemExit(f"{tracks_path} holds tail-corridor / ego boxes {leaked[:5]}: rerun tracks")
        mesh_path = a.root / "mesh" / f"{scene}.npz"
        mesh, identity = None, None
        if mesh_path.exists():
            mesh = dict(np.load(mesh_path))
            identity = mesh_identity(a, scene)
            if read_identity(mesh) != identity:
                raise SystemExit(f"{mesh_path} is not bound to the current tracks / ground / renderer: rerun mesh")
            if mesh["ticks"].tolist() != sorted(map(int, tracks)):
                raise SystemExit(f"{mesh_path} does not cover every tracked tick")
        elif not a.allow_missing_mesh:
            raise SystemExit(f"{mesh_path} missing (run the mesh stage, or --allow-missing-mesh for splat-only arms)")
        hints = scene_hints(a, ticks, rgb, coverage, tracks, mesh)
        # Compared ticks: accepted FF-GS ticks that also have a causal camera rig (and so boxes). The rest are zeroed
        # in every arm, baseline included, so all arms are compared on exactly the same ticks.
        tracked = np.array([str(t) in tracks for t in ticks])
        compare = selected & tracked
        excluded = [t for t, s, k in zip(ticks, selected, tracked) if s and not k]
        if not compare.any():
            raise SystemExit(f"{scene}: no accepted tick has camera detections")
        atomic_npz(a.root / "hints" / f"{scene}.npz", ticks=np.array(ticks), compare=compare, ids=hints["ids"],
                   car=hints["car"], splat_valid=hints["splat_valid"], mesh_hint=hints["mesh_hint"],
                   mesh_valid=hints["mesh_valid"],
                   splat_hint=hints["splat_hint"] if a.splat_fill == "blur" else np.zeros(0, np.uint8))
        atomic_json(a.root / "hints" / f"{scene}.json", {
            "label": LABEL, "redraw_labels": redraw_labels(a), "stats": hints["stats"], "colours": hints["colours"],
            "box_dilate_px": a.box_dilate_px, "cull_rule": CULL_RULE,
            "culled_boxes": {"ticks": len(culled), "tail": sum(d["culled"] == "tail" for v in culled.values() for d in v),
                             "ego": sum(d["culled"] == "ego" for v in culled.values() for d in v)},
            "ground": a.ground, "splat_fill": a.splat_fill, "control_sha256": control,
            "tracks_sha256": sha256_file(tracks_path), "mesh_identity": identity, "mesh_available": mesh is not None,
            "mesh_lens_error_px": float(mesh["lens_error_px"]) if mesh is not None else None,
            "compared_ticks": int(compare.sum()), "excluded_ticks": excluded})
        print(f"HINTS {scene} {hints['stats']} compared={int(compare.sum())} excluded={excluded}", flush=True)
        tiles = []
        for i in busiest(hints["car"], compare, 4):
            boxes, mesh_tile, _ = overlay_tiles(rgb, coverage, hints, i, tracks.get(str(ticks[i]), []), a.ground,
                                                culled.get(str(ticks[i]), []))
            tiles += [label_tile(boxes, f"{scene} t{ticks[i]:04d} · FF-GS + camera-only BEVFormer boxes"),
                      label_tile(mesh_tile, "tinted 3D meshes (75%) + car_mask outline")]
        with_header(grid(tiles, 2), f"{scene} · box check · {LABEL}").save(report / f"box_check_{scene}.png")
        for i in busiest(hints["car"], compare, 3):
            boxes, mesh_tile, zones = overlay_tiles(rgb, coverage, hints, i, tracks.get(str(ticks[i]), []), a.ground,
                                                    culled.get(str(ticks[i]), []))
            rows += [label_tile(boxes, f"{scene} t{ticks[i]:04d} · projected 3D boxes"),
                     label_tile(mesh_tile, "tinted mesh hint over splat"),
                     label_tile(zones, "zones: keep / hole (blue) / car redraw (red)")]
    with_header(grid(rows, 3), f"box & mesh alignment · {LABEL}").save(report / "box_and_mesh_alignment.jpg", quality=92)
    print(f"ALIGNMENT_SHEET {report / 'box_and_mesh_alignment.jpg'}", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: render
def window_plan(n):
    """vace_aligned.render_real --blend-windows: windows every 8 frames, last frame repeated to fill the final one."""
    count = 1 if n <= FRAMES else -(-(n - FRAMES) // 8) + 1
    return count, 8 * (count - 1) + FRAMES - n


def pad_frames(array, pad):
    return np.concatenate([array, np.repeat(array[-1:], pad, 0)]) if pad > 0 else array


def arm_inputs(hint, rgb, hints):
    """(car mask, hint RGB, hint validity) for one arm; None for the keep-everywhere baseline."""
    if hint is None:
        return None
    if hint == "splat":
        source = hints["splat_hint"] if hints["splat_hint"].size else rgb
        return hints["car"], source, hints["splat_valid"]
    if not hints["mesh_valid"].any():
        raise ValueError("mesh3d arm without any mesh pixels: run the mesh stage before hints")
    return hints["car"], hints["mesh_hint"], hints["mesh_valid"]


def run_shas(a):
    return {"checkpoint": sha256_file(a.checkpoint), "noise": sha256_file(a.noise_file), "render": render_digest(),
            "base_text": sha256_file(a.base_text_embeds) if a.base_text_embeds else None}


def scene_shas(a, scene, control):
    """Per-drive inputs of every arm; refuses hints built from another FF-GS control."""
    record = json.loads((a.root / "hints" / f"{scene}.json").read_text())
    if record.get("control_sha256") != control:
        raise SystemExit(f"{scene}: hints were built from another FF-GS control; rerun hints")
    if record.get("redraw_labels") != redraw_labels(a):
        raise SystemExit(f"{scene}: hints redraw {record.get('redraw_labels')}, this run redraws {redraw_labels(a)}; "
                         "rerun prep, mesh and hints with the same MRV_PROBE_ARGS")
    if record.get("cull_rule") != CULL_RULE:
        raise SystemExit(f"{scene}: hints were built without the current tail-corridor / ego cull; rerun tracks (prep), "
                         "mesh and hints")
    return {"hints": sha256_file(a.root / "hints" / f"{scene}.npz"), "control": control,
            "labels": redraw_labels(a), "cull_rule": CULL_RULE}


def arm_identity(a, arm, shas):
    lora, hint = ARMS[arm]
    return {"arm": arm, "lora": lora, "hint": hint, "label": LABEL,
            "checkpoint_sha256": shas["checkpoint"] if lora == "u3000" else None, "noise_sha256": shas["noise"],
            "text_sha256": shas["base_text"] if lora == "base" else None, "blend_windows": True, "seed": a.seed,
            "sample_steps": a.sample_steps, "revision": a.revision, "control_sha256": shas["control"],
            "redraw_labels": shas["labels"], "cull_rule": shas["cull_rule"], "hints_sha256": shas["hints"],
            "render_sha256": shas["render"]}


def arm_path(a, arm, scene):
    return a.root / "arms" / arm / f"{scene}_s{a.seed}.pt"


def verify_arm(path, identity, ticks, compare):
    """A rendered arm is usable only with the expected identity, timeline, shape and dtype, and a non-blank frame on
    every compared tick. Returns frames [T, 288, 512, 3] uint8."""
    import torch

    if not path.is_file():
        raise SystemExit(f"missing arm output {path}")
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item.get("identity") != identity:
        found = item.get("identity") or {}
        differ = sorted(k for k in identity.keys() | found.keys() if identity.get(k) != found.get(k))
        raise SystemExit(f"{path} belongs to another configuration (differs in {differ}); move it away to re-render")
    rgb = item["rgb"]
    if item["ticks"].tolist() != list(ticks) or rgb.dtype != torch.uint8 or tuple(rgb.shape) != (len(ticks), 3, H, W):
        raise SystemExit(f"{path}: timeline, dtype or shape is wrong ({rgb.dtype}, {tuple(rgb.shape)})")
    frames = rgb.permute(0, 2, 3, 1).numpy()
    blank = [t for t, used, frame in zip(ticks, compare, frames) if used and not frame.any()]
    if blank:
        raise SystemExit(f"{path}: blank frames on compared ticks {blank[:5]}")
    return frames


def reference_config(old, shas, a):
    """Fields that make an earlier realook eval render a like-for-like joined-window baseline; returns mismatches."""
    from vace_aligned import legacy_text_id

    expect = {"checkpoint_sha256": shas["checkpoint"], "noise_sha256": shas["noise"], "blend_windows": True,
              "text_id": None, "sample_steps": a.sample_steps, "revision": a.revision}
    found = dict(old, text_id=legacy_text_id(old.get("text_id")))
    return {key: [found.get(key), value] for key, value in expect.items() if found.get(key) != value}


def preflight_references(a, shas):
    """Fail before any GPU work when a supplied reference is not like-for-like (unless explicitly allowed)."""
    import torch

    if "baseline" in a.arms:
        for scene in set(a.scenes) & set(REQUIRED_REFERENCE_SCENES):
            if not [ref for ref in a.reference if scene in ref.name and ref.is_file() and ref.stat().st_size]:
                if not a.allow_unmatched_reference:
                    raise SystemExit(f"{scene}: the matched joined-window baseline reference is required and missing "
                                     f"(got {[str(r) for r in a.reference]}); --allow-unmatched-reference to proceed")
                print(f"REFERENCE_MISSING {scene}: allowed by --allow-unmatched-reference", flush=True)
    for ref in a.reference:
        if not ref.is_file():
            continue  # reported above for required drives; parity records it per drive
        old = torch.load(ref, map_location="cpu", weights_only=True)
        bad = reference_config({k: v for k, v in old.items() if k != "rgb"}, shas, a)
        if bad and not a.allow_unmatched_reference:
            raise SystemExit(f"{ref} is not a like-for-like baseline reference: {bad} "
                             "(--allow-unmatched-reference records it instead of enforcing parity)")


def baseline_parity(a, scene, frames, ticks, compare, shas):
    """Mean |baseline - reference| over shared compared ticks (reference crop rows only), enforced <= --baseline-tol."""
    import torch

    refs = [ref for ref in a.reference if scene in ref.name and ref.is_file() and ref.stat().st_size]
    if not refs:
        if scene in REQUIRED_REFERENCE_SCENES:
            if not a.allow_unmatched_reference:
                raise SystemExit(f"{scene}: matched baseline reference required but missing")
            return {"status": "required reference missing, parity not enforced (--allow-unmatched-reference)"}
        return {"status": "no reference"}
    old = torch.load(refs[0], map_location="cpu", weights_only=True)
    bad = reference_config({k: v for k, v in old.items() if k != "rgb"}, shas, a)
    if old["ticks"].tolist() != list(ticks):
        bad["ticks"] = "differ"
    if bad:
        if not a.allow_unmatched_reference:
            raise SystemExit(f"{refs[0]} is not a like-for-like baseline reference: {bad}")
        return {"reference": str(refs[0]), "status": "unmatched, parity not enforced", "mismatched": bad}
    use = compare & (old["ok"] & ~old["hard"]).numpy()
    crop = H - old["rgb"].shape[2]
    total, count = 0.0, 0
    for i in np.flatnonzero(use):
        ours = frames[i, crop:].astype(np.int16)
        theirs = old["rgb"][i].permute(1, 2, 0).numpy().astype(np.int16)
        total += float(np.abs(ours - theirs).sum())
        count += ours.size
    mae = total / max(count, 1)
    result = {"reference": str(refs[0]), "status": "matched", "mae_per_channel": mae, "tolerance": a.baseline_tol,
              "frames": int(use.sum())}
    print(f"BASELINE_PARITY {scene} {result}", flush=True)
    if not use.any() or not mae <= a.baseline_tol:
        raise SystemExit(f"{scene}: baseline parity failed ({mae:.3f}/255 > {a.baseline_tol} or no shared ticks)")
    return result


def render_arm(bundle, sampler, contexts, lora, text):
    """One arm: the realook joined-window sampler on precomputed contexts, with the arm's LoRA."""
    bundle["use_lora"](lora)
    result = bundle["tvs"].sample_rgb_windows(bundle["model"], bundle["vae"], contexts, text, sampler)
    if result is None:
        raise SystemExit("stopped by signal; nothing written for this arm")
    return result


def stage_render(a):
    import torch

    check_env()
    shas = run_shas(a)
    preflight_references(a, shas)
    bundle = {}

    def load():
        """Model, VAE and LoRA swapper, loaded only when an arm actually needs rendering."""
        if bundle:
            return bundle
        from peft import LoraConfig
        import train_vace_sim as tvs
        from vace_aligned import FORMAT

        signal.signal(signal.SIGUSR1, tvs.request_stop)  # slurm --signal: stop sampling, write nothing half-done
        signal.signal(signal.SIGTERM, tvs.request_stop)
        device = torch.device(os.environ.get("MRV_PROBE_DEVICE", "cuda"))  # cpu only for the orchestration dry run
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) \
            if device.type == "cuda" else torch.float32
        checkpoint = torch.load(io.BytesIO(a.checkpoint.read_bytes()), map_location="cpu", weights_only=True)
        identity = {"revision": a.revision, "base": tvs.BASE_REVISION, "size": [W, H], "frames": FRAMES,
                    "conditioning": FORMAT}
        found = {key: list(v) if isinstance(v, tuple) else v for key, v in checkpoint["identity"].items()}
        if any(found.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Checkpoint identity {found} differs from {identity}")
        vae = tvs.load_codec(device, dtype, disable_mmap=True)
        torch.manual_seed(a.seed)  # as train_vace_sim.run_on_device (LoRA A init; overwritten or B = 0 either way)
        model = tvs.load_transformer(a.revision, dtype, None, disable_mmap=True).to(device)
        model.requires_grad_(False)
        model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=tvs.TARGET_MODULES))
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if set(checkpoint["lora"]) != set(parameters):
            raise ValueError("u3000 LoRA parameters differ from the adapter")
        model.eval()
        zero = torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device)
        base_text = zero if not a.base_text_embeds else \
            torch.load(a.base_text_embeds, map_location="cpu", weights_only=True).to(device, dtype)
        loaded = []

        def use_lora(which):
            if loaded and loaded[-1] == which:
                return
            with torch.no_grad():
                for name, p in parameters.items():
                    p.copy_(checkpoint["lora"][name] if which == "u3000" else torch.zeros_like(p))
            loaded.append(which)
            print(f"LORA {which}", flush=True)

        noise = torch.load(io.BytesIO(a.noise_file.read_bytes()), map_location="cpu", weights_only=True).float()
        bundle.update(tvs=tvs, vae=vae, model=model, use_lora=use_lora, text={"u3000": zero, "base": base_text},
                      sampler=SimpleNamespace(noise=noise, noise_file=a.noise_file, seed=a.seed, revision=a.revision,
                                              sample_steps=a.sample_steps, sixview=False, text_neg=None,
                                              text_region=False, text_zero=None, cfg=1.0))
        return bundle

    arms = sorted(a.arms, key=lambda arm: ARMS[arm][0] != "u3000")  # baseline first (parity), one LoRA swap
    parity = {}
    for scene in a.scenes:
        raw, ticks, selected, rgb, coverage = ffgs_inputs(a.ffgs, scene)
        scene_sha = dict(shas, **scene_shas(a, scene, control_digest(a.ffgs, scene, ticks, selected, rgb, coverage)))
        with np.load(a.root / "hints" / f"{scene}.npz") as hint_file:
            hints = {key: hint_file[key] for key in hint_file.files}
        if hints["ticks"].tolist() != ticks:
            raise ValueError(f"{scene}: hints are off the FF-GS timeline")
        compare = hints["compare"]
        n = len(ticks)
        count, pad = window_plan(n)
        contexts = {}
        for arm in arms:
            lora, hint = ARMS[arm]
            identity = arm_identity(a, arm, scene_sha)
            path = arm_path(a, arm, scene)
            if path.exists():
                frames = verify_arm(path, identity, ticks, compare)
                print(f"ARM_SKIP {scene} {arm} verified", flush=True)
            else:
                bundle = load()
                if hint not in contexts:
                    from vace_aligned import encode_context

                    spec = arm_inputs(hint, rgb, hints)
                    spec = None if spec is None else tuple(pad_frames(x, pad) for x in spec)
                    padded_rgb, padded_cov = pad_frames(rgb, pad), pad_frames(coverage, pad)
                    windows = []
                    for j in range(count):
                        part = slice(8 * j, 8 * j + FRAMES)
                        if spec is None:
                            windows.append(encode_context(bundle["vae"], padded_rgb[part], padded_cov[part]))
                        else:
                            car, hint_rgb, valid = (x[part] for x in spec)
                            windows.append(encode_3zone_context(bundle["vae"], padded_rgb[part], padded_cov[part],
                                                                car, hint_rgb, valid))
                    contexts[hint] = windows
                result = render_arm(bundle, bundle["sampler"], contexts[hint], lora, bundle["text"][lora])
                output = result[:n].copy()
                output[~compare] = 0  # same ticks dropped in every arm
                path.parent.mkdir(parents=True, exist_ok=True)
                bundle["tvs"].atomic_save({"rgb": torch.from_numpy(output).permute(0, 3, 1, 2).contiguous(),
                                           "ticks": raw["ticks"], "ok": raw["ok"], "hard": raw["hard"],
                                           "identity": identity, "uncropped": True}, path)
                frames = verify_arm(path, identity, ticks, compare)
                print(f"ARM_OK {scene} {arm} windows={count}", flush=True)
            if arm == "baseline":
                parity[scene] = baseline_parity(a, scene, frames, ticks, compare, scene_sha)
    atomic_json(a.root / "arms" / "parity.json", parity)
    print(f"RENDER_COMPLETE {len(a.scenes)} scenes x {len(arms)} arms verified", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: report
def crop_candidates(ids, tracks, ticks, selected, rgb, coverage):
    from path3_mesh_control import angle_delta

    items = []
    for i, tick in enumerate(ticks):
        if not selected[i]:
            continue
        poses = tracks.get(str(tick), [])
        for k, pose in enumerate(poses):
            if pose["asset"] not in ("car", "truck", "bus"):
                continue
            region = ids[i] == k
            area = int(region.sum())
            if area < 250:
                continue
            ys, xs = np.nonzero(region)
            pixels = rgb[i][region & coverage[i] & rgb[i].any(-1)]
            items.append(dict(i=i, tick=tick, id=pose["id"], area=area, box=(xs.min(), ys.min(), xs.max(), ys.max()),
                              u=float(xs.mean()), luma=float(luma(pixels).mean()) if len(pixels) else 255.0,
                              ahead=pose["x"] > 0 and abs(pose["y"]) < 2.5,
                              same=abs(angle_delta(pose["yaw"], 0.0)) < math.radians(30),
                              oncoming=abs(angle_delta(pose["yaw"], math.pi)) < math.radians(40)))
    return items


def pick_crops(items, limit=6):
    """Largest car, darkest large car (black SUV), lead car in our lane, largest oncoming car; then the next largest."""
    rules = [("largest", lambda c: True), ("darkest", lambda c: c["luma"] < 70 and c["area"] >= 400),
             ("lead", lambda c: c["ahead"] and c["same"]), ("oncoming", lambda c: c["oncoming"])]
    picks, used = [], set()
    for name, rule in rules:
        pool = [c for c in items if rule(c) and c["id"] not in used]
        if pool:
            best = max(pool, key=lambda c: c["area"]) if name != "darkest" else min(pool, key=lambda c: c["luma"] - c["area"] / 1e4)
            picks.append(dict(best, why=name))
            used.add(best["id"])
    for c in sorted(items, key=lambda c: -c["area"]):
        if len(picks) >= limit:
            break
        if c["id"] not in used:
            picks.append(dict(c, why="large"))
            used.add(c["id"])
    return picks


def crop_tile(image, box, height=150):
    x0, y0, x1, y1 = box
    px, py = max(12, (x1 - x0) * .3), max(10, (y1 - y0) * .3)
    x0, y0, x1, y1 = (int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(W, x1 + px + 1)), int(min(H, y1 + py + 1)))
    piece = Image.fromarray(image[y0:y1, x0:x1])
    width = max(1, min(int(round(piece.width * height / piece.height)), 3 * height))
    return piece.resize((width, height), Image.LANCZOS)


def write_video(frames_iter, size, path):
    staged = path.with_name(f".{path.stem}.partial.mp4")
    with subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{size[0]}x{size[1]}", "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-crf", "18", str(staged)], stdin=subprocess.PIPE) as video:
        for frame in frames_iter:
            video.stdin.write(frame.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError(f"ffmpeg failed for {path}")
    staged.replace(path)


def stage_report(a):
    """Side-by-side videos and car crops, only from verified arms (every requested scene x arm, matching identity and
    timeline), with baseline parity re-checked; exits nonzero unless every expected output exists."""
    from realook_composite import paste

    shas = run_shas(a)
    preflight_references(a, shas)
    sprite = dict(np.load(a.sprite))
    report = a.root / "report"
    report.mkdir(parents=True, exist_ok=True)
    metadata = {"label": LABEL, "arms": list(a.arms), "run": shas, "scenes": {}}
    expected = [report / "box_and_mesh_alignment.jpg"]
    for scene in a.scenes:
        raw, ticks, selected, rgb, coverage = ffgs_inputs(a.ffgs, scene)
        scene_sha = dict(shas, **scene_shas(a, scene, control_digest(a.ffgs, scene, ticks, selected, rgb, coverage)))
        hints_doc = json.loads((a.root / "hints" / f"{scene}.json").read_text())
        with np.load(a.root / "hints" / f"{scene}.npz") as hint_file:
            compare, car, ids, mesh_hint, mesh_valid, splat_valid = (
                hint_file[k] for k in ("compare", "car", "ids", "mesh_hint", "mesh_valid", "splat_valid"))
        tracks = load_tracks(a, scene)["ticks"]
        identities = {arm: arm_identity(a, arm, scene_sha) for arm in a.arms}
        arms = {arm: verify_arm(arm_path(a, arm, scene), identities[arm], ticks, compare) for arm in a.arms}
        parity = (baseline_parity(a, scene, arms["baseline"], ticks, compare, scene_sha) if "baseline" in arms
                  else {"status": "baseline not requested"})
        first, last = np.flatnonzero(compare)[[0, -1]]

        def control(i):
            tile = np.where(coverage[i][..., None], rgb[i], 0).astype(np.uint8)
            tile[outline(car[i])] = (255, 230, 0)
            return tile

        def frame(i):
            tiles = [label_tile(Image.fromarray(control(i)), "FF-GS control + car_mask")]
            tiles += [label_tile(Image.fromarray(paste(arms[arm][i], sprite)), ARM_LABELS[arm]) for arm in arms]
            return np.asarray(with_header(grid(tiles, 3), f"{scene} · t{ticks[i]:04d} · {LABEL}"))

        held = frame(first)
        shape = held.shape

        def frames():
            nonlocal held
            for i in range(first, last + 1):
                if compare[i]:
                    held = frame(i)
                yield held

        video = report / f"{scene}_side_by_side.mp4"
        write_video(frames(), (shape[1], shape[0]), video)
        print(f"VIDEO {video}", flush=True)
        picks = pick_crops(crop_candidates(ids, tracks, ticks, compare, rgb, coverage))
        for spec in a.crop:
            name, tick, x0, y0, x1, y1 = spec.split(":")
            if name == scene and int(tick) in ticks:
                picks.append(dict(i=ticks.index(int(tick)), tick=int(tick), id=-1, box=tuple(map(int, (x0, y0, x1, y1))),
                                  why="manual"))
        rows = []
        for pick in picks:
            i = pick["i"]
            splat = np.where(splat_valid[i][..., None], rgb[i], 0).astype(np.uint8)
            columns = [("FF-GS", control(i)), ("splat hint", splat),
                       ("mesh hint", np.where(mesh_valid[i][..., None], mesh_hint[i], 0).astype(np.uint8))]
            columns += [(arm.split("_")[0], paste(frames_[i], sprite)) for arm, frames_ in arms.items()]
            tiles = [label_tile(crop_tile(image, pick["box"]), label, 11) for label, image in columns]
            row = Image.new("RGB", (sum(t.width for t in tiles) + 150, tiles[0].height), (18, 22, 28))
            ImageDraw.Draw(row).text((6, 24), f"t{pick['tick']:04d}\ntrack {pick['id']}\n{pick['why']}",
                                     fill="white", font=font(13))
            x = 150
            for tile in tiles:
                row.paste(tile, (x, 0))
                x += tile.width
            rows.append(row)
        if not rows:
            raise SystemExit(f"{scene}: no car large enough for a crop on any compared tick")
        sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (10, 10, 10))
        y = 0
        for row in rows:
            sheet.paste(row, (0, y))
            y += row.height
        crops = report / f"{scene}_car_crops.jpg"
        with_header(sheet, f"{scene} · car crops · {LABEL}").save(crops, quality=93)
        print(f"CROPS {crops} {[(p['tick'], p['why']) for p in picks]}", flush=True)
        metadata["scenes"][scene] = {"identities": identities, "parity": parity, "compared_ticks": int(compare.sum()),
                                     "excluded_ticks": hints_doc["excluded_ticks"], "hint_stats": hints_doc["stats"],
                                     "crops": [{k: (int(v) if isinstance(v, np.integer) else v) for k, v in p.items()
                                                if k in ("tick", "id", "why")} for p in picks]}
        expected += [video, crops, report / f"box_check_{scene}.png"]
    atomic_json(report / "metadata.json", metadata)
    expected.append(report / "metadata.json")
    missing = [str(p) for p in expected if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise SystemExit(f"report incomplete, missing {missing}")
    print(f"REPORT_COMPLETE {len(expected)} files · {LABEL}", flush=True)
    print("PULL rsync -a mlp:mini-reality-view/runs/realook/car_probe/report/ pulled/realook/car_probe/", flush=True)


# ---------------------------------------------------------------------------------------------------- self-test
def self_test():
    import torch
    import torch.nn.functional as F
    from mrv import carmap

    class PoolVAE:
        """Linear stand-in for the Wan VAE: 1 + 4k temporal grouping and 8x8 average pooling, so every latent cell is
        exactly the mean of its own pixels (zones that are 8x8-aligned stay separable in latent space)."""
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(z_dim=16, latents_mean=[0.0] * 16, latents_std=[1.0] * 16)

        def __init__(self):
            self.inputs = []

        def encode(self, video):
            self.inputs.append(video.detach().clone())
            frames = torch.cat([video[:, :, :1], video[:, :, 1:].reshape(1, 3, 4, 4, H, W).mean(3)], 2)
            latent = F.avg_pool3d(frames, (1, 8, 8)).repeat(1, 6, 1, 1, 1)[:, :16]
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    rng = np.random.default_rng(0)
    bg = rng.integers(170, 256, (FRAMES, H, W, 3), dtype=np.uint8)       # > mid-grey: positive in [-1, 1]
    hint = rng.integers(0, 80, (FRAMES, H, W, 3), dtype=np.uint8)        # < mid-grey: negative
    coverage = np.zeros((FRAMES, H, W), bool)
    coverage[:, :, :256] = True                                          # left half seen
    car = np.zeros_like(coverage)
    car[:, 64:128, 128:192] = True                                       # a car over seen splat
    car[:, 64:128, 320:384] = True                                       # a car over a hole
    zone1, zone2, zone3 = coverage & ~car, ~coverage & ~car, car
    norm = lambda x: torch.from_numpy(x).permute(3, 0, 1, 2).float() / 127.5 - 1
    vae = PoolVAE()
    context = encode_3zone_context(vae, bg, coverage, car, hint)
    inactive_px, reactive_px = vae.inputs[0][0], vae.inputs[1][0]
    z1, z2, z3 = (torch.from_numpy(z) for z in (zone1, zone2, zone3))
    assert context.shape == (1, 96, 5, 36, 64) and torch.isfinite(context).all()
    assert torch.equal(inactive_px[:, z1], norm(bg)[:, z1]), "zone 1 must reach inactive unchanged"
    assert (inactive_px[:, z2 | z3] == 0).all(), "zones 2/3 must be zero in inactive"
    assert torch.equal(reactive_px[:, z3], norm(hint)[:, z3]), "zone 3 must reach reactive unchanged"
    assert (reactive_px[:, z1 | z2] == 0).all(), "zones 1/2 must be zero in reactive"
    cell = lambda z: torch.from_numpy(z[0].reshape(36, 8, 64, 8).all(axis=(1, 3)))
    c1, c2, c3 = cell(zone1), cell(zone2), cell(zone3)
    inactive, reactive, packed = context[0, :16], context[0, 16:32], context[0, 32:]
    assert (inactive[:, :, c1] > 0).all() and (inactive[:, :, c2 | c3] == 0).all()
    assert (reactive[:, :, c3] < 0).all() and (reactive[:, :, c1 | c2] == 0).all()
    assert packed.shape == (64, 5, 36, 64)
    assert (packed[:, :, c1] == 0).all() and (packed[:, :, c2 | c3] == 1).all(), "mask channels: 1 on zones 2 and 3"
    # A car pixel without a hint behaves like a hole inside the redraw zone.
    valid = car.copy()
    valid[:, 64:96, 128:192] = False
    vae = PoolVAE()
    encode_3zone_context(vae, bg, coverage, car, hint, valid)
    assert (vae.inputs[1][0][:, torch.from_numpy(car & ~valid)] == 0).all()
    # No car: identical to the realook baseline encoder.
    try:
        from vace_aligned import encode_context
    except ImportError as error:  # pragma: no cover - only without the repo's training deps
        print(f"SELF_TEST note: baseline-equivalence check skipped ({error})")
    else:
        a_vae, b_vae = PoolVAE(), PoolVAE()
        base = encode_context(a_vae, bg, coverage)
        mine = encode_3zone_context(b_vae, bg, coverage, np.zeros_like(car), hint)
        assert torch.equal(base, mine), "an empty car mask must reproduce vace_aligned.encode_context exactly"
    os.environ["MRV_REPAINT"] = "1"
    try:
        encode_3zone_context(PoolVAE(), bg, coverage, car, hint)
        raise AssertionError("MRV_REPAINT must be refused")
    except ValueError:
        pass
    finally:
        del os.environ["MRV_REPAINT"]

    # Camera: our projection == mrv.carmap.project(crop 0) == the FF-GS chase render geometry.
    points = np.stack([rng.uniform(-5, 60, 500), rng.uniform(-20, 20, 500), rng.uniform(-1, 4, 500)], 1)
    uv, depth = chase_project_np(points)
    ref_uv, ref_depth = carmap.project(points, crop=0)
    front = depth > .5
    assert np.abs(uv - ref_uv)[front].max() < 1e-6 and np.abs(depth - ref_depth).max() < 1e-9
    try:
        from ffgs_chase import chase_geometry
    except ImportError as error:  # pragma: no cover
        print(f"SELF_TEST note: ffgs_chase geometry check skipped ({error})")
    else:
        k, extr, _ = chase_geometry("tpv")
        cam = points @ extr[:3, :3].T + extr[:3, 3]
        ffgs_uv = (cam @ k.T)[:, :2] / cam[:, 2:]
        assert np.abs(ffgs_uv - uv)[front].max() < 1e-6, "FF-GS chase camera differs from the box projection"
    panda_uv, _ = panda_project_np(points, MESH_CHASSIS_Z)
    assert np.abs(panda_uv - uv)[front].max() < 1e-6, "Panda chase at chassis z=0 must match FF-GS"
    lead = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 1.5]])
    shift = np.abs(panda_project_np(lead, .537)[0] - chase_project_np(lead)[0]).max()
    assert shift > 10, "path3's +0.537 m chassis would visibly misplace meshes"
    # Boxes: our corners == mrv.carmap.box_corners_ego footprint for a BEVFormer box.
    box = [8.0, 3.0, -1.6, 1.9, 4.6, 1.5, .4, 0, 0]
    l2e_r, l2e_t = [0.7071, 0, 0, 0.7071], [0.94, 0, 1.84]
    ref, yaw, _ = carmap.box_corners_ego(box, l2e_r, l2e_t)
    mine = box_corners(*ref[:4, :2].mean(0), yaw, box[3], box[4], box[5], ref[:4, 2].mean())
    assert all(np.abs(ref - p).sum(1).min() < 1e-3 for p in mine), "box footprint differs from carmap.box_corners_ego"
    near = dict(id=0, x=12.0, y=0.0, yaw=0.0, w=1.9, l=4.5, h=1.5)
    far = dict(id=1, x=20.0, y=0.0, yaw=0.0, w=2.5, l=10.0, h=3.4)
    ids, _ = instance_map([far, near])
    centre = tuple(np.round(chase_project_np(np.array([[12.0 - 2.25, 0.0, .75]]))[0][0]).astype(int))
    assert ids[centre[1], centre[0]] == 1 and (ids == 0).any(), "nearer box must occlude the farther one"
    behind, _ = instance_map([dict(id=2, x=-12.0, y=0.0, yaw=0.0, w=2, l=4, h=1.5)])
    assert not (behind >= 0).any(), "a box behind the chase camera must not be drawn"
    grown = dilate(ids >= 0, 5)
    assert grown.sum() > (ids >= 0).sum() and (grown >= (ids >= 0)).all()

    # Tracker: causal, latency-compensated with the tracker's relative velocity.
    from path3_mesh_control import Observation

    def obs(x):
        o = Observation("car", np.array([x, 0.0]), 0.0, (1.9, 4.5, 1.5), np.array([0.0, 0.0]))
        o.label, o.zb = "car", 0.0
        return o

    off = [-50.0, -40.0, -30.0, -60.0, -70.0, -80.0]
    stream = [(t, [obs(30.0 - t)], off) for t in range(8)]       # closing at 10 m/s (relative)
    poses = track_stream(stream)
    plain = track_stream(stream, latency=False)
    for t in range(1, 9):
        assert track_stream(stream[:t]) == {k: v for k, v in poses.items() if k < t}, "tracker must be causal"
    assert poses[7][0]["x"] < plain[7][0]["x"] - .2, "latency compensation must move a closing car closer"
    assert poses[0][0]["lag_s"] == 0.0 and abs(poses[7][0]["lag_s"] - .04) < 1e-9  # CAM_FRONT, 40 ms
    assert exposure_lag_s(off, -10.0, 0.5) == .07 and exposure_lag_s(off, 5.0, 5.0) == .05

    # Tint: a black SUV stays black, a white van stays white, the mesh keeps its shading.
    mesh = np.full((H, W, 3), 150, np.uint8)
    mesh[:, :20] = 75                                                     # a darker mesh part (window)
    mesh_cov = np.full((H, W), 255, np.uint8)
    ids = np.full((H, W), -1, np.int32)
    ids[:, :100], ids[:, 100:200] = 0, 1
    out, valid = tint_mesh(mesh, mesh_cov, ids, {0: (20, 20, 22), 1: (235, 235, 230)}, np.ones((H, W), bool))
    assert valid[:, :200].all() and not valid[:, 200:].any()
    assert luma(out[:, 30:100]).max() < 30 and luma(out[:, 120:200]).min() > 200
    assert luma(out[:, :20]).mean() < luma(out[:, 30:100]).mean(), "mesh shading must survive tinting"
    state = ColourState()
    assert state.update(5, None)[1] and not state.update(5, np.array([10., 10, 10]))[1]
    assert np.allclose(state.update(5, None)[0], 10)
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[10:40, 10:60] = (30, 30, 35)
    region = np.zeros((H, W), bool)
    region[5:45, 5:65] = True
    colour = sample_colour(rgb, np.ones((H, W), bool), region, 30)
    assert np.allclose(colour, (30, 30, 35)), "holes (exact black) are not car colour"
    filled, grown_valid = gentle_fill(rgb, rgb.any(-1), region)
    assert grown_valid.sum() > rgb.any(-1).sum() and (grown_valid <= (region | rgb.any(-1))).all()

    # Windows and crops.
    for n, expected in ((17, (1, 0)), (18, (2, 7)), (109, (13, 4)), (185, (22, 0))):
        assert window_plan(n) == expected, (n, window_plan(n))
    items = [dict(id=1, area=900, luma=40.0, ahead=False, same=False, oncoming=False),
             dict(id=2, area=3000, luma=150.0, ahead=True, same=True, oncoming=False),
             dict(id=3, area=1200, luma=120.0, ahead=False, same=False, oncoming=True)]
    picks = {p["why"]: p["id"] for p in pick_crops(items)}
    assert picks == {"largest": 2, "darkest": 1, "oncoming": 3}, picks
    # Weak colour support keeps the last reliable estimate (road / shadow must not bleed into the tint).
    sparse = np.zeros((H, W, 3), np.uint8)
    sparse[10:16, 10:16] = (200, 200, 200)                                # 36 px seen out of a 2,400 px interior
    assert sample_colour(sparse, np.ones((H, W), bool), region, 30) is None

    # Provenance digests: stable, and sensitive to every part.
    base_parts = (np.arange(4), np.zeros((2, 2), bool), {"a": 1})
    assert digest(*base_parts) == digest(*base_parts)
    assert digest(np.arange(4), np.zeros((2, 2), bool), {"a": 2}) != digest(*base_parts)
    assert digest(np.arange(4).astype(np.int32)) != digest(np.arange(4).astype(np.int64)), "dtype is part of the digest"
    assert renderer_digest() == renderer_digest() and len(render_digest()) == 64

    # Lens check: an in-frame probe point the Panda lens drops is a failure, an out-of-frame one is not.
    probe_pts = np.array([(x, y, z) for x in (4., 10., 25.) for y in (-4., 0., 4.) for z in (0., 1.5)] + [(10., 60., 0.)])
    want, want_depth = chase_project_np(probe_pts)
    got = want.copy()
    got[-1] = np.nan                                                      # 60 m to the left: outside the frame
    assert mesh_lens_error(want, want_depth, got) == 0.0
    got[0] = np.nan
    try:
        mesh_lens_error(want, want_depth, got)
        raise AssertionError("a dropped in-frame lens point must fail")
    except SystemExit:
        pass

    # Arm verification and baseline parity.
    from tempfile import TemporaryDirectory

    ticks = list(range(5))
    compare = np.array([True, True, False, True, True])
    frames = rng.integers(1, 255, (5, H, W, 3), dtype=np.uint8)
    frames[2] = 0
    identity = {"arm": "baseline", "control_sha256": "c", "hints_sha256": "h"}
    shas = {"checkpoint": "k", "noise": "n"}
    settings = SimpleNamespace(sample_steps=24, revision=REV, baseline_tol=1.0, allow_unmatched_reference=False,
                               arms=["baseline"], scenes=["scene-0234", "scene-0043"], reference=[])
    for check in (lambda: preflight_references(settings, shas),
                  lambda: baseline_parity(settings, "scene-0234", None, [], None, shas)):
        try:
            check()
            raise AssertionError("a missing scene-0234 reference must be refused")
        except SystemExit:
            pass
    settings.reference = [Path("/nonexistent/scene-0234_s0.pt")]
    try:
        preflight_references(settings, shas)
        raise AssertionError("a nonexistent scene-0234 reference must be refused")
    except SystemExit:
        pass
    settings.allow_unmatched_reference = True
    preflight_references(settings, shas)
    assert baseline_parity(settings, "scene-0234", None, [], None, shas)["status"].startswith("required reference missing")
    settings.allow_unmatched_reference = False
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "scene-0234_s0.pt"
        save = lambda rgb, ident: torch.save({"rgb": torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous(),
                                              "ticks": torch.tensor(ticks), "identity": ident}, path)
        save(frames, identity)
        assert np.array_equal(verify_arm(path, identity, ticks, compare), frames)
        for bad_rgb, bad_identity, bad_ticks in ((frames, dict(identity, hints_sha256="x"), ticks),
                                                 (frames, identity, ticks[1:] + [9]),
                                                 (np.where(np.arange(5)[:, None, None, None] == 1, 0, frames).astype(np.uint8), identity, ticks)):
            save(bad_rgb, bad_identity)
            try:
                verify_arm(path, identity, bad_ticks, compare)
                raise AssertionError("verify_arm accepted a wrong identity, timeline or a blank compared frame")
            except SystemExit:
                pass
        try:
            verify_arm(Path(scratch) / "missing.pt", identity, ticks, compare)
            raise AssertionError("a missing arm must fail")
        except SystemExit:
            pass
        reference = Path(scratch) / "scene-0234_ref.pt"
        crop = frames[:, 32:].copy()
        crop[0] = np.clip(crop[0].astype(int) + 1, 0, 255).astype(np.uint8)  # small, legal drift
        record = {"rgb": torch.from_numpy(crop).permute(0, 3, 1, 2).contiguous(), "ticks": torch.tensor(ticks),
                  "ok": torch.ones(5, dtype=torch.bool), "hard": torch.zeros(5, dtype=torch.bool),
                  "checkpoint_sha256": "k", "noise_sha256": "n", "blend_windows": True, "text_id": None,
                  "sample_steps": 24, "revision": REV}
        torch.save(record, reference)
        settings.reference = [reference]
        result = baseline_parity(settings, "scene-0234", frames, ticks, compare, shas)
        assert result["status"] == "matched" and 0 < result["mae_per_channel"] <= 1.0 and result["frames"] == 4
        preflight_references(settings, shas)
        torch.save(dict(record, rgb=torch.from_numpy(255 - crop).permute(0, 3, 1, 2).contiguous()), reference)
        try:
            baseline_parity(settings, "scene-0234", frames, ticks, compare, shas)
            raise AssertionError("parity beyond tolerance must fail")
        except SystemExit:
            pass
        torch.save(dict(record, noise_sha256="other"), reference)
        for check in (lambda: preflight_references(settings, shas),
                      lambda: baseline_parity(settings, "scene-0234", frames, ticks, compare, shas)):
            try:
                check()
                raise AssertionError("an unmatched reference must be refused by default")
            except SystemExit:
                pass
        settings.allow_unmatched_reference = True
        assert baseline_parity(settings, "scene-0234", frames, ticks, compare, shas)["status"].startswith("unmatched")
        assert baseline_parity(settings, "scene-0043", frames, ticks, compare, shas) == {"status": "no reference"}
    # Redraw labels: people by default, recorded in hints and arm identity; hints with another label set are refused.
    with TemporaryDirectory() as scratch:
        people = SimpleNamespace(root=Path(scratch), with_pedestrians=True, seed=0, sample_steps=24, revision=REV)
        cars = SimpleNamespace(**dict(vars(people), with_pedestrians=False))
        assert "pedestrian" in redraw_labels(people) and "pedestrian" not in redraw_labels(cars)
        (people.root / "hints").mkdir()
        atomic_npz(people.root / "hints" / "scene-0234.npz", ticks=np.arange(3))
        atomic_json(people.root / "hints" / "scene-0234.json",
                    {"control_sha256": "c", "redraw_labels": redraw_labels(cars)})
        try:
            scene_shas(people, "scene-0234", "c")
            raise AssertionError("hints built for vehicles only must be refused by a cars+people run")
        except SystemExit:
            pass
        try:
            scene_shas(cars, "scene-0234", "c")
            raise AssertionError("hints built before the tail-corridor / ego cull must be refused")
        except SystemExit:
            pass
        atomic_json(people.root / "hints" / "scene-0234.json",
                    {"control_sha256": "c", "redraw_labels": redraw_labels(cars), "cull_rule": CULL_RULE})
        found = scene_shas(cars, "scene-0234", "c")
        ident = arm_identity(cars, "b1_u3000_splat", dict(found, checkpoint="k", noise="n", render="r", base_text=None))
        assert ident["redraw_labels"] == redraw_labels(cars) and ident["cull_rule"] == CULL_RULE
        # Tracks built before the cull are refused by mesh / hints / report.
        (people.root / "tracks").mkdir()
        atomic_json(people.root / "tracks" / "scene-0234.json", {"labels": redraw_labels(cars), "ticks": {}})
        try:
            load_tracks(cars, "scene-0234")
            raise AssertionError("tracks without the cull rule must be refused")
        except SystemExit:
            pass
        atomic_json(people.root / "tracks" / "scene-0234.json", {"cull_rule": CULL_RULE, "culled": {}, "ticks": {}})
        assert load_tracks(cars, "scene-0234")["cull_rule"] == CULL_RULE

    # Tail corridor and our own car: never redrawn, with the splat render's own constants.
    check_cull_constants()
    car_at = lambda x, y, yaw=0.0, w=1.9, l=4.5: dict(id=7, x=x, y=y, yaw=yaw, w=w, l=l, h=1.5, zb=0.0)
    for pose, want in ((car_at(-5.0, 0.0), "tail"),                 # right behind us, between us and the lens
                       (car_at(-9.0, 0.0), "tail"),                 # its front reaches past the lens into the corridor
                       (car_at(-5.0, 2.8, w=2.0), "tail"),          # half a lane over: inner side at |y| = 1.8
                       (car_at(-5.0, 3.5), None),                   # next lane, behind: inner side at |y| = 2.55
                       (car_at(-13.0, 0.0), None),                  # behind the lens: front at -10.75
                       (car_at(-5.0, 3.2, yaw=math.radians(40)), "tail"),  # turning in: a corner reaches |y| < 2
                       (car_at(0.5, 0.0), "ego"),                   # a detection of our own car
                       (car_at(6.0, 0.0), None),                    # lead car, rear 3.75 m: kept (centre is ahead)
                       (car_at(-1.0, 3.0), None),                   # parked alongside us: kept
                       (dict(car_at(-5.0, 0.0), h=.2), None)):      # a 20 cm object stays below the corridor
        assert cull_reason(pose) == want, (pose, cull_reason(pose), want)
    tail_ids, _ = instance_map([car_at(-5.0, 0.0)])
    assert (tail_ids >= 0)[H // 2:, W // 3:2 * W // 3].mean() > .5, "a car in the tail corridor fills the bottom centre"
    kept, dropped = split_culled([car_at(-5.0, 0.0), car_at(15.0, 0.0), car_at(0.5, 0.0)])
    assert [p["x"] for p in kept] == [15.0] and [d["culled"] for d in dropped] == ["tail", "ego"]
    kept_ids, _ = instance_map(kept)
    assert not (kept_ids >= 0)[-60:, W // 3:2 * W // 3].any(), "the bottom centre must stay keep / hole"
    print("SELF_TEST_OK 3-zone encoder (inactive/reactive/mask channels, baseline equivalence), FF-GS/carmap/Panda "
          f"camera agreement (0.537 m chassis would shift a lead car {shift:.1f} px), box occlusion, causal tracker with "
          "latency compensation, tint + weak-support fallback, provenance digests, strict lens check, arm verification, "
          "baseline parity, redraw labels (people by default), tail-corridor / ego cull (constants = ffgs_chase / mrv.guide), "
          "windows, crop picks", flush=True)


# ---------------------------------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("self-test", "manifest", "bev-args", "boxes-check", "boxes-bind", "tracks", "mesh",
                                     "hints", "render", "report"))
    p.add_argument("--root", type=Path, default=Path("runs/realook/car_probe"))
    p.add_argument("--scenes", nargs="+", default=list(SCENES))
    p.add_argument("--ffgs", type=Path, default=FFGS, help="Cleaned uncropped FF-GS control (realook baseline)")
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--boxes", type=Path, help="Directory of <scene>-boxes.json (default <root>/boxes)")
    p.add_argument("--score", type=float, default=.3, help="BEVFormer score threshold (path3_control default)")
    p.add_argument("--with-pedestrians", dest="with_pedestrians", action="store_true", default=True,
                   help="Put pedestrians in the redraw zone with the vehicles (default)")
    p.add_argument("--no-pedestrians", dest="with_pedestrians", action="store_false",
                   help="Vehicles only in the redraw zone")
    p.add_argument("--no-latency-comp", action="store_true", help="Leave boxes at their exposure time")
    p.add_argument("--ground", choices=("zero", "detected"), default="zero",
                   help="Box bottoms on the ego ground plane (path3 style) or at the detected height")
    p.add_argument("--box-dilate-px", type=float, default=5.0, help="Grow projected car hulls to catch smear fringes")
    p.add_argument("--min-colour-px", type=int, default=30)
    p.add_argument("--splat-fill", choices=("zero", "blur"), default="zero",
                   help="Uncovered pixels inside a car: inpaint (zero) or a gentle fill from its covered pixels")
    p.add_argument("--allow-missing-mesh", action="store_true")
    p.add_argument("--max-lens-error", type=float, default=1.0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    p.add_argument("--checkpoint", type=Path, default=U3000)
    p.add_argument("--noise-file", type=Path, default=NOISE)
    p.add_argument("--revision", default=REV)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample-steps", type=int, default=24)
    p.add_argument("--base-text-embeds", type=Path,
                   help="Optional cached umT5 prompt for the base-VACE arms (e.g. runs/realook/text/pos.pt); default "
                        "zero text, as every realook render")
    p.add_argument("--reference", type=Path, nargs="*", default=[],
                   help="Earlier realook eval .pt renders to compare the baseline arm against")
    p.add_argument("--sprite", type=Path, default=SPRITE)
    p.add_argument("--baseline-tol", type=float, default=1.0,
                   help="Max mean |baseline - matched reference| per channel (0-255) on shared compared ticks")
    p.add_argument("--allow-unmatched-reference", action="store_true",
                   help="Record, instead of refusing, a --reference whose config is not like-for-like")
    p.add_argument("--bev-extractor", type=Path, default=BEV_EXTRACTOR)
    p.add_argument("--bev-checkpoint", type=Path, default=BEV_CHECKPOINT)
    p.add_argument("--bev-config", type=Path, default=BEV_CONFIG)
    p.add_argument("--crop", action="append", default=[], help="Manual crop scene:tick:x0:y0:x1:y1 (uncropped px)")
    a = p.parse_args()
    a.boxes = a.boxes or a.root / "boxes"
    if a.stage == "self-test":
        self_test()
        return
    a.root.mkdir(parents=True, exist_ok=True)
    {"manifest": stage_manifest, "bev-args": stage_bev_args, "boxes-check": stage_boxes_check,
     "boxes-bind": stage_boxes_bind, "tracks": stage_tracks, "mesh": stage_mesh, "hints": stage_hints,
     "render": stage_render, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
