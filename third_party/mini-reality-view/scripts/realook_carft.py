"""Real-look car-redraw fine-tune ("carft"): teach the real-look VACE LoRA to redraw parked cars and people.

Why: the training-free car probe (realook_car_probe.py) showed that our LoRA (runs/realook/fit-warm3e5/checkpoint-03000)
treats a redraw zone as a hole: with the splat smudge as hint it erases cars, with the tinted mesh as hint it copies the
generic mesh look. It never saw a redraw zone with a real car as the answer (realook_pairs.py gives moving road users
loss weight 0 and has no redraw zones at all). This builds exactly those examples from the existing real-photo pairs.

Per pair clip (realook_pairs.py: splats from the rig at s_i = t_i + delta, rendered at CAM_FRONT(t_i), real photo as
target), with nuScenes devkit boxes at the TARGET time t_i projected into the target camera:
  redraw zone  = projected cars / trucks / buses / trailers / construction vehicles / pedestrians (the probe's labels),
                 depth-tested box faces dilated by 5 px (the probe's box_dilate_px)   -> VACE mask 1, hint in reactive
  high weight  = redraw zones of boxes passing EVERY gate (gate_failures): static (speed <= 0.2 m/s; unknown = moving),
                 annotated on both bracketing keyframes (off keyframes the devkit interpolates but returns the later
                 annotation), visibility >= 40 % and >= 5 lidar points on both, AND evidence in CAM_FRONT at this frame:
                 >= 60 % of the projected box inside the image, >= 5 points of the nearest LIDAR_TOP sweep inside the
                 box and seen by the camera, <= 30 % of the points on its pixels 1 m+ in front of it  -> weight 2.5
  weight 0     = redraw zones of every other box (still redrawn), and the pair's own moving mask; on latent cells
                 touched by both, weight 0 wins. Clips are selected on the FINAL weight: >= --min-high-cells
                 weight-2.5 latent cells in >= --min-high-slots latent slots, before the 1:1 old-pair mix is drawn
  elsewhere    = the unchanged keep / hole rule (opacity >= 0.10, plus the same chase-hole augmentation the old cache
                 drew for that clip), loss weight 1
The hint is the probe's arm-B splat (splat RGB on covered car pixels, others black/hole) or the probe's arm-C tinted
3D mesh (MetaDrive meshes at the GT boxes, rendered by the TARGET camera, tinted from the splat colour), chosen 50/50
per clip, so both eval arms (b1 splat, c2 mesh) are trained. About half the training cache is the old pairs unchanged
(symlinked), so the model keeps the street.
The context is packed by realook_car_probe.encode_3zone_context (the probe's inference packer), which with an empty car
mask gives vace_aligned.encode_context's VAE inputs (the realook inference/training packer) bit-exactly on the CPU; on a
GPU encode_context's pixels can sit 1 float32 ULP away (CUDA divides by a scalar as a * (1 / b)), so encode_check proves
identical packing ops bit-exactly and bounds the context gap (self-test asserts both).

Stages (slurm/realook_carft.sh chains them; outputs under --root, default runs/realook/carft2):
  zones     (.venv, CPU, devkit)  zones/<clip>.npz + zones/summary.json; checks each clip's target photos
  select    (.venv, CPU)          selection.json: car clips (+ hint kind) and the old-pair mix; links old cache files
  sheet     (.venv, CPU)          report/weights_contact_sheet.jpg: photo + gated boxes | hint | final loss weight
  mesh      (envs/sim, 2080 Ti)   mesh/<clip>.npz: meshes at the GT boxes seen by the target camera (lens-checked)
  encode    (.venv, GPU)          <cache>/car_<clip>.pt (x0 reused from the old cache, new context, float weight),
                                  bound to pair / old entry / zones / mesh / settings / code (example_identity)
  cache-check (.venv, CPU)        every entry bound to its current inputs; cache_manifest.json
  eval-preflight (probe_env)      eval imports the probe's vace_aligned + train_vace_sim; render digest == probe's
  report    (.venv, CPU)          eval side-by-side MP4s (6 panels) + metrics for one fine-tune step
  self-test (CPU)                 packing equivalence, projections, weights, selection, hints
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))  # appended: scripts_carft/ (set by the launcher) keeps priority

import realook_car_probe as probe  # noqa: E402  (numpy/PIL only at import time)

BASE_WH = (512, 288)            # the pair grid (realook_pairs.py: 1600x900 CAM_FRONT photos x 0.32)
PHOTO_WH = (1600, 900)          # nuScenes CAM_FRONT
# Training / eval size, one per process (MRV_CARFT_WH). 832x480 = the eval chase camera's grid (latent 5x60x104, so the
# transformer sees exactly the eval token layout). The photos are 16:9 and 832x480 is 1.733:1, so the 1600x900 photo is
# cropped to its central 1560x900 (20 px off each side, square pixels kept) and scaled by 8/15: no stretch, the
# horizontal field of view drops from 64.6 to 63.3 deg (the eval chase camera has 60 deg).
WH = tuple(int(v) for v in os.environ.get("MRV_CARFT_WH", "512x288").lower().split("x"))
if WH not in (BASE_WH, (832, 480)):
    raise SystemExit(f"MRV_CARFT_WH {WH} is not 512x288 or 832x480")
W, H = WH
if (probe.W, probe.H) != WH:
    # The probe's packer / tint / colour helpers check shapes against their module's W, H at call time: one size per
    # process. Its chase projection (FX, W / 2, H / 2) then equals mrv.chase_wh.k_full(WH) (self-test-832 checks it).
    probe.W, probe.H = W, H
    probe.FX = W / 2 / math.tan(math.radians(probe.CH_HFOV_DEG / 2))
FRAMES = probe.FRAMES
KEEP = 26                      # == realook_encode.KEEP (opacity >= 0.10 in uint8); self-test checks the source
STATIC_SPEED = 0.2             # == realook_pairs.moving_mask threshold; NaN (unknown) counts as moving
MIN_VISIBILITY = 2             # nuScenes visibility token: 1 = 0-40 %, 2 = 40-60 %, 3 = 60-80 %, 4 = 80-100 %
MIN_LIDAR_PTS = 5              # and >= 5 lidar points in the box (drops people behind hedges, empty night boxes)
# The two above are ALL-camera annotation fields (Astra 3 Dec). A weight-2.5 box must also show evidence in the target
# CAM_FRONT view at this exact frame; anything uncertain stays a redraw zone with loss weight 0:
MIN_IN_IMAGE = .6              # share of the projected box rectangle inside the 512x288 frame (box fully ahead of NEAR)
MIN_FRONT_PTS = 5              # nearest LIDAR_TOP sweep points inside the box (0.25 m above its bottom) seen by CAM_FRONT
MAX_OCCLUDED = .3              # lidar points on the box's own pixels >= 1 m nearer than its face, over (those + inside)
OCCLUDER_MARGIN_M = 1.0
BOX_MARGIN_M = .2              # box grown by this for the inside-point count (box / sweep timing, annotation slack)
GROUND_CUT_M = .25             # inside points must sit this far above the box bottom (no road points in empty boxes)
LIDAR_MAX_DT_S = .06           # nearest sweep must be within 60 ms of the camera frame (LIDAR_TOP runs at 20 Hz)
EGO_HITS = dict(x=[-3.1, 4.4], y=1.7, z=2.5)  # probe.EGO_BOX grown 0.5 m: our own car's lidar returns are dropped
# (a list, not a tuple: zone_settings is compared with its own JSON reload; zone_settings also normalises via JSON)
NEAR = 0.2                     # box faces clipped at 0.2 m, as mrv.carmap.paint_box
MAX_RANGE_M = probe.MAX_RANGE_M
PAD = 32 if WH == BASE_WH else 52  # mesh render margin (32 px at 512x288, scaled) for the off-centre principal point
SCALE = 2                      # mesh supersampling, as the probe
U3000 = probe.U3000
PROBE_ROOT = Path("runs/realook/car_probe")
TAG = "carft2" if WH == BASE_WH else "carft832"  # fresh roots per size; nothing from the 512 prep is reused
CATEGORY = {  # nuScenes category -> detection label (nuscenes.eval.detection.utils, plus emergency vehicles)
    "vehicle.car": "car", "vehicle.emergency.police": "car", "vehicle.truck": "truck",
    "vehicle.emergency.ambulance": "truck", "vehicle.bus.bendy": "bus", "vehicle.bus.rigid": "bus",
    "vehicle.construction": "construction_vehicle", "vehicle.trailer": "trailer", "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "motorcycle", "human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian", "human.pedestrian.police_officer": "pedestrian",
}
LABELS = tuple(sorted(set(probe.VEHICLE_LABELS) | set(probe.PEDESTRIAN_LABELS)))  # the probe's default redraw set


# ---------------------------------------------------------------------------------------------------- nuScenes helpers
def series(nusc, scene_record, channel):
    """== realook_pairs.series (the full 12 Hz CAM_FRONT stream the pair clips index into); self-test checks source."""
    sample = nusc.get("sample", scene_record["first_sample_token"])
    sd = nusc.get("sample_data", sample["data"][channel])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    out = []
    while True:
        out.append(sd)
        if not sd["next"]:
            return out
        sd = nusc.get("sample_data", sd["next"])


def transform(rotation, translation):
    from pyquaternion import Quaternion

    out = np.eye(4)
    out[:3, :3] = Quaternion(rotation).rotation_matrix
    out[:3, 3] = translation
    return out


def ego_pose_of(center, rotation_matrix, wlh, world_to_ego):
    """A global devkit box -> the probe's pose dict in the target ego frame (x fwd, y left, z up; zb = box bottom)."""
    centre = world_to_ego[:3, :3] @ np.asarray(center, float) + world_to_ego[:3, 3]
    heading = world_to_ego[:3, :3] @ np.asarray(rotation_matrix, float)[:, 0]
    w, l, h = (float(v) for v in wlh)
    return dict(x=float(centre[0]), y=float(centre[1]), yaw=float(math.atan2(heading[1], heading[0])),
                w=w, l=l, h=h, zb=float(centre[2] - h / 2))


def photo_box(width, height):
    """(crop box in photo pixels, scale) taking a width x height photo to W x H with square pixels: the central crop of
    aspect W / H, then a uniform resize. 512x288 from 1600x900: no crop, x0.32 (realook_pairs); 832x480: (20, 0, 1580,
    900), x8/15."""
    if width * H >= height * W:
        cw = height * W / H
        return (float((width - cw) / 2), 0.0, float((width + cw) / 2), float(height)), W / cw
    ch = width * H / W
    return (0.0, float((height - ch) / 2), float(width), float((height + ch) / 2)), W / width


def scaled_intrinsic(k, width, height):
    """Camera matrix for the W x H training frames of a width x height photo (crop, then scale; continuous pixel
    coordinates, as realook_pairs' k[:2] *= W / photo.width, which it equals at 512x288)."""
    (x0, y0, _, _), scale = photo_box(width, height)
    k = np.asarray(k, float).copy()
    k[0, 2] -= x0
    k[1, 2] -= y0
    k[:2] *= scale
    return k


def pair_box():
    """The training crop in pair-grid (512x288) pixel coordinates: (6.4, 0, 505.6, 288) for 832x480."""
    (x0, y0, x1, y1), _ = photo_box(*PHOTO_WH)
    s = BASE_WH[0] / PHOTO_WH[0]
    return (x0 * s, y0 * s, x1 * s, y1 * s)


LINEAR = W / (pair_box()[2] - pair_box()[0])  # pair-grid px -> training px (1 at 512x288, 5/3 at 832x480)
AREA = LINEAR ** 2                            # pixel / latent-cell counts scale with this (1 or 2.78)
SLOT_MIN_CELLS = round(4 * AREA)  # a latent slot counts as supported with >= this many surviving weight-2.5 cells
#                                   (4 at 512x288, 11 at 832x480: the same strictness in picture area)


def to_train_grid(frames, kind):
    """Pair-grid frames [F,288,512(,3)] -> [F,H,W(,3)] through the training crop. kind: 'rgb' / 'alpha' (uint8,
    bilinear: the pilot's upscaled-control rule) or 'mask' (bool, nearest). Identity at 512x288."""
    if WH == BASE_WH:
        return frames
    if frames.shape[1:3] != (BASE_WH[1], BASE_WH[0]):
        raise ValueError(f"pair frames {frames.shape} are not 512x288")
    box = pair_box()
    out = []
    for frame in frames:
        if kind == "mask":
            image = Image.fromarray(frame.astype(np.uint8) * 255).resize((W, H), Image.Resampling.NEAREST, box=box)
            out.append(np.asarray(image) > 127)
        elif kind in ("rgb", "alpha"):
            if frame.dtype != np.uint8:
                raise ValueError(f"{kind} frames must be uint8")
            out.append(np.asarray(Image.fromarray(frame).resize((W, H), Image.Resampling.BILINEAR, box=box)))
        else:
            raise ValueError(kind)
    return np.stack(out)


def photo_frames(dataroot, files):
    """Real CAM_FRONT photos at full resolution -> [F,H,W,3] training targets (LANCZOS over the crop box; at 512x288
    exactly realook_pairs' target resize)."""
    out = []
    for name in files:
        with Image.open(dataroot / name) as photo:
            box, _ = photo_box(photo.width, photo.height)
            out.append(np.asarray(photo.convert("RGB").resize((W, H), Image.Resampling.LANCZOS, box=box)))
    return np.stack(out)


def train_pair(a, clip, zones_meta=None):
    """One pair clip on the training grid: control rgb / alpha / chase_alpha / moving through the crop (at 832x480 an
    upscale of the 512 splat render, as the pilot's upscaled control) and the target: at 512x288 the pair's own photo,
    otherwise the full-resolution photos re-read from the devkit files recorded by the zones stage (never an upscale)."""
    with np.load(a.pairs / f"{clip}.npz") as pair_file:
        pair = {key: pair_file[key] for key in ("rgb", "alpha", "target", "chase_alpha", "moving")}
        meta = json.loads(str(pair_file["meta"]))
    if meta.get("version") == "pairs2-v1":
        from realook_mov import pair_arrays
        return pair_arrays(pair, meta), meta
    if WH == BASE_WH:
        return pair, meta
    if zones_meta is None:
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones_meta = json.loads(str(zone_file["meta"]))
    out = {key: to_train_grid(pair[key], kind) for key, kind in (("rgb", "rgb"), ("alpha", "alpha"),
                                                                 ("chase_alpha", "alpha"), ("moving", "mask"))}
    out["target"] = photo_frames(a.dataroot, zones_meta["files"])
    out["target512"] = pair["target"]
    return out, meta


def to_camera(points, ego_to_cam):
    return points @ ego_to_cam[:3, :3].T + ego_to_cam[:3, 3]


def pinhole_uv(cam, k):
    return np.stack([k[0, 0] * cam[:, 0] / cam[:, 2] + k[0, 2], k[1, 1] * cam[:, 1] / cam[:, 2] + k[1, 2]], 1)


def pinhole_instance_map(corner_sets, ego_to_cam, k, wh=(W, H)):
    """Depth-tested box faces (mrv.carmap.paint_box, with the pinhole camera k instead of the chase camera): faces are
    clipped at NEAR, split into triangles and z-buffered, so the nearest surface owns each pixel. -> ids [-1 = none]."""
    from mrv import carmap

    zbuf = np.full((wh[1], wh[0]), np.inf, np.float32)
    ids = np.full((wh[1], wh[0]), -1, np.int32)
    for index, corners in enumerate(corner_sets):
        cam = to_camera(np.asarray(corners, float), ego_to_cam)
        if (cam[:, 2] < NEAR).all():
            continue
        whole = (cam[:, 2] >= NEAR).all()
        for indices in carmap.FACES:
            face = cam[list(indices)]
            if not whole:
                face = carmap._clip_face(face, NEAR)
            if len(face) < 3:
                continue
            uv = pinhole_uv(face, k)
            if ((uv.max(0) < 0) | (uv.min(0) >= wh)).any():
                continue
            for j in range(1, len(face) - 1):
                carmap._raster_tri(zbuf, ids, uv, face[:, 2], (0, j, j + 1), index)
    return ids, zbuf


def latent_cells(mask):
    """[17,H,W] bool -> [5,H/8,W/8] bool: latent cells touched by the mask (Wan VAE: frame 0, then 4 frames per latent;
    the realook_encode.latent_weight grouping)."""
    groups = [mask[:1]] + [mask[1 + 4 * j:5 + 4 * j] for j in range(4)]
    out = np.stack([g.any(0) for g in groups])
    return out.reshape(5, mask.shape[1] // 8, 8, mask.shape[2] // 8, 8).any(axis=(2, 4))


def example_weight(moving, high, zero, static_weight):
    """Loss weight [1,1,5,36,64] float32: 0 on cells touched by moving road users (the old rule) or by weight-0 redraw
    zones, static_weight on cells touched by static redraw zones, 1 elsewhere. Without zones = latent_weight(moving)."""
    weight = np.where(latent_cells(high), np.float32(static_weight), np.float32(1.0))
    weight[latent_cells(moving) | latent_cells(zero)] = 0.0
    return weight[None, None].astype(np.float32)


# ---------------------------------------------------------------------------------------------------- stage: zones
def gate_failures(pose):
    """Why a box is not a weight-2.5 target ([] = target). Annotation gates (static, both bracketing keyframes
    annotated, all-camera visibility, lidar points) plus target-view evidence from add_evidence (in frame, lidar points
    inside the box seen by CAM_FRONT, not hidden behind something the boxes do not know about)."""
    fails = []
    if not pose["static"]:
        fails.append("moving")
    if not pose.get("bracketed", False):
        fails.append("bracket")
    if pose["visibility"] < MIN_VISIBILITY:
        fails.append("vis")
    if pose["lidar_pts"] < MIN_LIDAR_PTS:
        fails.append("pts")
    if pose.get("in_image", 0.0) < MIN_IN_IMAGE:
        fails.append("frame")
    if pose.get("front_pts", 0) < MIN_FRONT_PTS:
        fails.append("front_pts")
    if pose.get("occluded", 1.0) > MAX_OCCLUDED:
        fails.append("occluded")
    return fails


def is_target(pose):
    """A box whose real photo pixels are a trustworthy answer: every gate passes."""
    return not gate_failures(pose)


def legacy_target(pose):
    """The cancelled carft rule (later annotation only, no target-view evidence): for the before/after report."""
    return pose["static"] and pose["visibility_next"] >= MIN_VISIBILITY and pose["lidar_pts_next"] >= MIN_LIDAR_PTS


def in_image_share(cam, k):
    """Share of the projected box rectangle inside the frame; 0 when any corner is at or behind the near plane."""
    if (cam[:, 2] <= NEAR).any():
        return 0.0
    uv = pinhole_uv(cam, k)
    lo, hi = uv.min(0), uv.max(0)
    inter = np.clip(np.minimum(hi, (W, H)) - np.maximum(lo, 0), 0, None)
    return float(np.prod(inter) / np.prod(np.maximum(hi - lo, 1e-6)))


def view_points(points, ego_to_cam, k):
    """Ego points -> (camera depth, pixel column, pixel row, inside the target view)."""
    cam = to_camera(points, ego_to_cam)
    front = cam[:, 2] > NEAR
    uv = np.full((len(cam), 2), -1.0)
    uv[front] = pinhole_uv(cam[front], k)
    u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    return cam[:, 2], u, v, front & (u >= 0) & (u < W) & (v >= 0) & (v < H)


def add_evidence(poses, ids, zbuf, ego_to_cam, k, lidar):
    """Target-view evidence per box, in place: in_image, front_pts (sweep points inside the grown box, above its bottom,
    seen by the target camera), occluders (points on the box's own z-buffered pixels >= OCCLUDER_MARGIN_M nearer than
    its face and not inside it) and occluded = occluders / (occluders + front_pts). No sweep -> no evidence."""
    if lidar is not None:
        depth, u, v, view = view_points(lidar, ego_to_cam, k)
        uu, vv = np.where(view, u, 0), np.where(view, v, 0)
        owner = np.where(view, ids[vv, uu], -1)
        face = np.where(view, zbuf[vv, uu], np.inf)
    for index, pose in enumerate(poses):
        pose["in_image"] = round(in_image_share(to_camera(probe.pose_corners(pose, "detected"), ego_to_cam), k), 3)
        if lidar is None or pose["in_image"] <= 0:
            pose.update(front_pts=0, occluders=0, occluded=1.0)
            continue
        c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
        dx, dy = lidar[:, 0] - pose["x"], lidar[:, 1] - pose["y"]
        along, across, up = c * dx + s * dy, -s * dx + c * dy, lidar[:, 2] - pose["zb"]
        inside = ((np.abs(along) <= pose["l"] / 2 + BOX_MARGIN_M) & (np.abs(across) <= pose["w"] / 2 + BOX_MARGIN_M)
                  & (up >= GROUND_CUT_M) & (up <= pose["h"] + BOX_MARGIN_M))
        support = int((inside & view).sum())
        blockers = int((view & ~inside & (owner == index) & (depth < face - OCCLUDER_MARGIN_M)).sum())
        pose.update(front_pts=support, occluders=blockers,
                    occluded=round(blockers / (blockers + support), 3) if blockers + support else 1.0)


def clip_frame_zones(poses, ego_to_cam, k, dilate_px, lidar=None):
    """One frame: ids, redraw zone, weight-2.5 zones (vehicles, pedestrians) and the weight-0 zone. Every box is a
    redraw zone; boxes passing every gate are weight 2.5, all others weight 0 (they still get redrawn)."""
    ids, zbuf = pinhole_instance_map([probe.pose_corners(p, "detected") for p in poses], ego_to_cam, k)
    add_evidence(poses, ids, zbuf, ego_to_cam, k, lidar)
    good = [i for i, p in enumerate(poses) if is_target(p)]
    peds = [i for i in good if poses[i]["label"] in probe.PEDESTRIAN_LABELS]
    vehicles = [i for i in good if i not in peds]
    rest = [i for i in range(len(poses)) if i not in good]
    car = probe.dilate(ids >= 0, dilate_px)
    zone = lambda chosen: probe.dilate(np.isin(ids, chosen), dilate_px) & car if chosen else np.zeros_like(car)
    return ids, car, zone(vehicles), zone(peds), zone(rest)


def photo_error(path, frame):
    with Image.open(path) as photo:
        resized = np.asarray(photo.convert("RGB").resize((frame.shape[1], frame.shape[0]), Image.Resampling.LANCZOS))
    return float(np.abs(resized.astype(np.int16) - frame.astype(np.int16)).mean())


ZONE_STATE = {}


def zone_settings(a):
    """JSON round-tripped, so it compares equal to the copy stored in zones/*.npz, summary.json and selection.json
    (a tuple would come back as a list and every comparison would fail)."""
    return json.loads(json.dumps(_zone_settings(a)))


def _zone_settings(a):
    return {"labels": list(LABELS), "static_speed": STATIC_SPEED, "min_visibility": MIN_VISIBILITY,
            "min_lidar_pts": MIN_LIDAR_PTS, "min_in_image": MIN_IN_IMAGE, "min_front_pts": MIN_FRONT_PTS,
            "max_occluded": MAX_OCCLUDED, "occluder_margin_m": OCCLUDER_MARGIN_M, "box_margin_m": BOX_MARGIN_M,
            "ground_cut_m": GROUND_CUT_M, "lidar_max_dt_s": LIDAR_MAX_DT_S, "ego_hits": EGO_HITS,
            "bracketing": "keyframe, or annotated on both bracketing keyframes; visibility / lidar_pts = min",
            "static_weight": a.static_weight, "precedence": "moving and weight-0 cells win (example_weight)",
            "box_dilate_px": a.box_dilate_px, "near": NEAR, "max_range_m": MAX_RANGE_M, "ground": "gt box bottom",
            "wh": list(WH), "slot_min_cells": SLOT_MIN_CELLS, "photo_box": photo_box(*PHOTO_WH),
            "code": probe.code_digest([annotated_boxes, clip_zones, clip_frame_zones, gate_failures, is_target, add_evidence,
                                       in_image_share, view_points, frame_lidar, world_to_ego_of, pinhole_instance_map,
                                       ego_pose_of, pinhole_uv, scaled_intrinsic, series, frame_boxes, example_weight,
                                       latent_cells, photo_box, to_train_grid], ["mrv.carmap"])}


def world_to_ego_of(nusc, sd):
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return np.linalg.inv(transform(pose["rotation"], pose["translation"]))


def annotated_boxes(nusc, sd):
    """Devkit boxes with the annotations bracketing the exposure (one annotation on keyframes)."""
    sample = nusc.get("sample", sd["sample_token"])
    if sd["is_key_frame"]:
        before = None
    else:
        prev = nusc.get("sample", sample["prev"]) if sample["prev"] else None
        before = {} if prev is None or not prev["timestamp"] <= sd["timestamp"] <= sample["timestamp"] else \
            {ann["instance_token"]: ann for ann in (nusc.get("sample_annotation", t) for t in prev["anns"])}
    for box in nusc.get_boxes(sd["token"]):
        ann = nusc.get("sample_annotation", box.token)
        if ann["sample_token"] != sample["token"]:
            raise ValueError(f"{sd['token']}: devkit box from sample {ann['sample_token']}, not {sample['token']}")
        anns = [ann] if before is None else [ann] + ([before[ann["instance_token"]]]
                                                      if ann["instance_token"] in before else [])
        yield box, anns, before is None


def frame_boxes(nusc, sd, cam_to_ego):
    """Redraw-label boxes with keyframe evidence and poses in the exposure's ego frame."""
    from path3_mesh_control import ASSET, VEHICLES, vehicle_size

    world_to_ego = world_to_ego_of(nusc, sd)
    poses = []
    for box, anns, key in annotated_boxes(nusc, sd):
        label = CATEGORY.get(box.name)
        if label not in LABELS:
            continue
        ann = anns[0]
        speed = float(np.linalg.norm(nusc.box_velocity(box.token)[:2]))
        pose = ego_pose_of(box.center, box.orientation.rotation_matrix, box.wlh, world_to_ego)
        if math.hypot(pose["x"] - cam_to_ego[0, 3], pose["y"] - cam_to_ego[1, 3]) > MAX_RANGE_M:
            continue
        asset = ASSET[label]
        pose.update(instance=ann["instance_token"], label=label, asset=asset,
                    model=vehicle_size(pose["l"]) if asset in VEHICLES else asset,
                    speed=None if not math.isfinite(speed) else round(speed, 3),
                    static=bool(math.isfinite(speed) and speed <= STATIC_SPEED),
                    key=key, bracketed=key or len(anns) == 2,
                    visibility=min(int(x["visibility_token"] or 0) for x in anns),
                    lidar_pts=min(int(x["num_lidar_pts"]) for x in anns),
                    visibility_next=int(ann["visibility_token"] or 0), lidar_pts_next=int(ann["num_lidar_pts"]))
        poses.append(pose)
    return poses


def frame_lidar(nusc, dataroot, stream, times, sd):
    """The LIDAR_TOP sweep nearest the camera frame (<= LIDAR_MAX_DT_S), in the camera frame's ego frame, without our
    own car's returns. -> (points [N,3], sweep token) or (None, None)."""
    from nuscenes.utils.data_classes import LidarPointCloud

    j = int(np.argmin(np.abs(times - sd["timestamp"])))
    if abs(int(times[j]) - sd["timestamp"]) > LIDAR_MAX_DT_S * 1e6:
        return None, None
    lsd = stream[j]
    points = LidarPointCloud.from_file(str(dataroot / lsd["filename"])).points[:3].T.astype(np.float64)
    cs = nusc.get("calibrated_sensor", lsd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", lsd["ego_pose_token"])
    to_ego = world_to_ego_of(nusc, sd) @ transform(ep["rotation"], ep["translation"]) @ \
        transform(cs["rotation"], cs["translation"])
    points = points @ to_ego[:3, :3].T + to_ego[:3, 3]
    own = ((points[:, 0] > EGO_HITS["x"][0]) & (points[:, 0] < EGO_HITS["x"][1])
           & (np.abs(points[:, 1]) < EGO_HITS["y"]) & (points[:, 2] < EGO_HITS["z"]))
    return points[~own], lsd["token"]


def clip_zones(path):
    nusc, by_name, a, settings = ZONE_STATE["nusc"], ZONE_STATE["by_name"], ZONE_STATE["a"], ZONE_STATE["settings"]
    out = a.root / "zones" / f"{path.stem}.npz"
    pair_sha = probe.sha256_file(path)
    if out.exists() and not a.force:
        with np.load(out) as old:
            meta = json.loads(str(old["meta"]))
        if meta.get("settings") == settings and meta.get("pair_sha256") == pair_sha:
            return meta["stats"]
    with np.load(path) as clip:
        meta = json.loads(str(clip["meta"]))
        native = meta.get("version") == "pairs2-v1"
        if native:
            from realook_mov import pair_arrays, pair_frames
            data = pair_arrays(clip, meta)
            target, moving = data["target"], data["moving"]
        else:
            target, moving = clip["target"], to_train_grid(clip["moving"], "mask")
    if not native and f"{meta['scene']}_{meta['start']:03d}" != path.stem:
        return {"clip": path.stem, "error": "clip name and meta disagree"}
    scene = by_name[meta["scene"]]
    if native:
        _, sds, _ = pair_frames(nusc, scene, meta, path.stem)
    else:
        sds = series(nusc, scene, "CAM_FRONT")[meta["start"]:meta["start"] + FRAMES]
    if len(sds) != FRAMES:
        return {"clip": path.stem, "error": "short CAM_FRONT stream"}
    check_frames = (0, FRAMES // 2, FRAMES - 1)
    if native:
        photos = photo_frames(a.dataroot, [sds[i]["filename"] for i in check_frames])
        errors = np.abs(photos.astype(np.int16) - target[list(check_frames)]).mean(axis=(1, 2, 3)).tolist()
    else:
        errors = [photo_error(a.dataroot / sds[i]["filename"], target[i]) for i in check_frames]
    if max(errors) > a.max_photo_error:
        return {"clip": path.stem, "error": f"target photos do not match the devkit stream ({errors})"}
    stream = series(nusc, scene, "LIDAR_TOP")
    times = np.array([sd["timestamp"] for sd in stream], np.int64)
    ids = np.full((FRAMES, H, W), -1, np.int16)
    car, high_veh, high_ped, zero, legacy_veh, legacy_ped, legacy_zero = (np.zeros((FRAMES, H, W), bool) for _ in range(7))
    cam_to_ego = np.zeros((FRAMES, 4, 4))
    ks = np.zeros((FRAMES, 3, 3))
    frames, sweeps = [], []
    is_ped = lambda p: p["label"] in probe.PEDESTRIAN_LABELS
    for i, sd in enumerate(sds):
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        cam_to_ego[i] = transform(cs["rotation"], cs["translation"])
        ks[i] = scaled_intrinsic(cs["camera_intrinsic"], sd["width"], sd["height"])
        poses = frame_boxes(nusc, sd, cam_to_ego[i])
        lidar, sweep = frame_lidar(nusc, a.dataroot, stream, times, sd)
        sweeps.append(sweep)
        frame_ids, car[i], high_veh[i], high_ped[i], zero[i] = clip_frame_zones(
            poses, np.linalg.inv(cam_to_ego[i]), ks[i], a.box_dilate_px, lidar)
        if frame_ids.max() >= np.iinfo(np.int16).max:
            raise ValueError(f"{path.stem}: too many boxes")
        ids[i] = frame_ids
        seen = set(np.unique(frame_ids[frame_ids >= 0]).tolist())
        for k_, pose in enumerate(poses):
            pose["seen_px"] = int((frame_ids == k_).sum()) if k_ in seen else 0
        for chosen, into in (([k_ for k_, p in enumerate(poses) if legacy_target(p) and not is_ped(p)], legacy_veh),
                             ([k_ for k_, p in enumerate(poses) if legacy_target(p) and is_ped(p)], legacy_ped),
                             ([k_ for k_, p in enumerate(poses) if not legacy_target(p)], legacy_zero)):
            if chosen:
                into[i] = probe.dilate(np.isin(frame_ids, chosen), a.box_dilate_px) & car[i]
        frames.append(poses)
    high = high_veh | high_ped
    weight = example_weight(moving, high, zero, a.static_weight)[0, 0]
    strong = weight == np.float32(a.static_weight)
    legacy_high = legacy_veh | legacy_ped
    legacy_strong = example_weight(moving, legacy_high, legacy_zero, a.static_weight)[0, 0] == np.float32(a.static_weight)
    seen_boxes = [p for poses in frames for p in poses if p["seen_px"] > 0]
    failures = {}
    for pose in seen_boxes:
        for reason in gate_failures(pose):
            failures[reason] = failures.get(reason, 0) + 1
    per_frame = lambda test: float(np.mean([sum(test(p) and p["seen_px"] > 0 for p in poses) for poses in frames]))
    stats = {"clip": path.stem, "scene": meta["scene"], "native": native, "photo_error": max(errors),
             "lidar_frames": int(sum(s is not None for s in sweeps)),
             "car_share": float(car.mean()), "high_share": float(high.mean()), "zero_share": float(zero.mean()),
             "high_cells_raw": int(latent_cells(high).sum()), "high_cells": int(strong.sum()),
             "high_cells_vehicle": int((strong & latent_cells(high_veh)).sum()),
             "high_cells_pedestrian": int((strong & latent_cells(high_ped)).sum()),
             "high_slots": int((strong.sum(axis=(1, 2)) >= SLOT_MIN_CELLS).sum()),
             "targets_per_frame_vehicle": per_frame(lambda p: is_target(p) and not is_ped(p)),
             "targets_per_frame_pedestrian": per_frame(lambda p: is_target(p) and is_ped(p)),
             "seen_boxes_per_frame": per_frame(lambda p: True), "gate_failures": failures,
             "legacy_frames_high": int((legacy_high.mean(axis=(1, 2)) >= a.min_frame_share).sum()),
             "legacy_high_cells_raw": int(latent_cells(legacy_high).sum()), "legacy_high_cells": int(legacy_strong.sum()),
             "legacy_high_cells_vehicle": int((legacy_strong & latent_cells(legacy_veh)).sum()),
             "legacy_high_cells_pedestrian": int((legacy_strong & latent_cells(legacy_ped)).sum()),
             "legacy_targets_per_frame": per_frame(legacy_target)}
    record = dict(clip=path.stem, scene=meta["scene"], start=meta["start"], native=native, tokens=[sd["token"] for sd in sds],
                  files=[sd["filename"] for sd in sds], photo_wh=[[sd["width"], sd["height"]] for sd in sds],
                  wh=list(WH), lidar_tokens=sweeps, pair_sha256=pair_sha, settings=settings, stats=stats)
    probe.atomic_npz(out, ids=ids, car=car, high=high, high_veh=high_veh, high_ped=high_ped, zero=zero, weight=weight,
                     cam_to_ego=cam_to_ego, k=ks, poses=np.array(json.dumps(frames)), meta=np.array(json.dumps(record)))
    return stats


def stage_zones(a):
    import multiprocessing
    from nuscenes.nuscenes import NuScenes

    files = pair_files(a)
    if a.sample:
        files = sorted(random.Random(f"{a.seed}:sample").sample(files, min(a.sample, len(files))))
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    ZONE_STATE.update(nusc=nusc, by_name={s["name"]: s for s in nusc.scene}, a=a, settings=zone_settings(a))
    (a.root / "zones").mkdir(parents=True, exist_ok=True)
    stats = []
    if a.workers > 1:
        with multiprocessing.get_context("fork").Pool(a.workers) as pool:
            for n, item in enumerate(pool.imap(clip_zones, files, chunksize=2), 1):
                stats.append(item)
                if n % 25 == 0:
                    print(f"ZONES {n}/{len(files)} last={item['clip']}", flush=True)
    else:
        for n, path in enumerate(files, 1):
            stats.append(clip_zones(path))
            if n % 25 == 0:
                print(f"ZONES {n}/{len(files)} last={path.stem}", flush=True)
    bad = [s for s in stats if "error" in s]
    probe.atomic_json(a.root / "zones" / "summary.json", {"settings": ZONE_STATE["settings"], "clips": stats})
    good = [s for s in stats if "error" not in s]
    print(f"ZONES_DONE {len(good)} clips, {len(bad)} refused {[(s['clip'], s['error']) for s in bad[:5]]}", flush=True)
    no_lidar = [s["clip"] for s in good if s["lidar_frames"] < FRAMES]
    if no_lidar:
        print(f"ZONES_LIDAR_GAPS {len(no_lidar)} clips have frames without a sweep within {LIDAR_MAX_DT_S}s "
              f"(their boxes are weight 0 there): {no_lidar[:5]}", flush=True)
    if good:
        print(describe(good, a), flush=True)
    if len(bad) > a.max_refused:
        raise SystemExit(f"{len(bad)} clips refused (> {a.max_refused})")
    if good and not any(s["lidar_frames"] for s in good):
        raise SystemExit("no clip found a LIDAR_TOP sweep: check data/nuscenes_full/sweeps")


def eligible(s, a):
    """A car clip: enough weight-2.5 latent cells survive the moving / weight-0 precedence, spread over time."""
    return "error" not in s and s["high_cells"] >= a.min_high_cells and s["high_slots"] >= a.min_high_slots


def describe(stats, a):
    stats = [s for s in stats if "error" not in s]
    chosen = [s for s in stats if eligible(s, a)]
    legacy = [s for s in stats if s["legacy_frames_high"] >= 9]
    pick = lambda key, items: np.round(np.percentile([s[key] for s in items], [10, 50, 90]), 1).tolist() if items else []
    total = lambda key, items: int(sum(s[key] for s in items))
    share = lambda num, den, items: round(total(num, items) / max(total(den, items), 1), 3)
    failures = {}
    for s in stats:
        for reason, n in s["gate_failures"].items():
            failures[reason] = failures.get(reason, 0) + n
    return "\n".join([
        f"BEFORE (cancelled rule, frames_high>=9): {len(legacy)}/{len(stats)} clips qualified; "
        f"{sum(s['legacy_high_cells'] == 0 for s in legacy)} of them have 0 surviving weight-2.5 cells; "
        f"{sum(s['legacy_high_cells'] < a.min_high_cells for s in legacy)} have < {a.min_high_cells}; surviving share of "
        f"their high-weight cells {share('legacy_high_cells', 'legacy_high_cells_raw', legacy)}; cells vehicle/pedestrian "
        f"{total('legacy_high_cells_vehicle', legacy)}/{total('legacy_high_cells_pedestrian', legacy)} "
        f"(total {total('legacy_high_cells', legacy)}); "
        f"targets/frame p10/50/90 {pick('legacy_targets_per_frame', legacy)}",
        f"AFTER (all gates, eligibility on final weights: >= {a.min_high_cells} cells, >= {a.min_high_slots} slots): "
        f"{len(chosen)}/{len(stats)} clips; surviving weight-2.5 cells per clip p10/50/90 {pick('high_cells', chosen)}; "
        f"surviving share {share('high_cells', 'high_cells_raw', chosen)} (all clips "
        f"{share('high_cells', 'high_cells_raw', stats)}); cells vehicle {total('high_cells_vehicle', chosen)} / "
        f"pedestrian {total('high_cells_pedestrian', chosen)} (a cell can hold both); targets/frame vehicle "
        f"{pick('targets_per_frame_vehicle', chosen)} pedestrian {pick('targets_per_frame_pedestrian', chosen)}",
        f"GATE_FAILURES over seen box-frames (a box can fail several): {dict(sorted(failures.items()))}; seen boxes "
        f"{round(sum(s['seen_boxes_per_frame'] for s in stats) * FRAMES)}; lidar frames "
        f"{total('lidar_frames', stats)}/{len(stats) * FRAMES}"])


def pair_files(a):
    return sorted(p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))


# ---------------------------------------------------------------------------------------------------- stage: select
def choose(stats, old_names, a):
    """-> (car clips [(clip, hint)], old clips [clip]); deterministic in a.seed. Ineligible clips (too few surviving
    weight-2.5 cells) are dropped BEFORE the old-pair mix is drawn, so the mix stays 1:1 with what trains."""
    car = sorted(s["clip"] for s in stats if eligible(s, a))
    moving = {s["clip"] for s in stats if s.get("moving_splat")}
    hints = [(clip, "moving_splat" if clip in moving else
              "mesh" if random.Random(f"{a.seed}:{clip}:hint").random() < a.mesh_share else "splat") for clip in car]
    count = min(len(old_names), round(len(car) * a.old_share / max(1e-9, 1 - a.old_share)))
    old = sorted(random.Random(f"{a.seed}:old").sample(sorted(old_names), count))
    return hints, old


def support_by_hint(stats, hints):
    by_clip = {s["clip"]: s for s in stats}
    out = {}
    for kind in ("splat", "mesh", "moving_splat"):
        chosen = [by_clip[clip] for clip, hint in hints if hint == kind]
        out[kind] = {"clips": len(chosen), "cells": sum(s["high_cells"] for s in chosen),
                     "vehicle_cells": sum(s["high_cells_vehicle"] for s in chosen),
                     "pedestrian_cells": sum(s["high_cells_pedestrian"] for s in chosen),
                     "pedestrian_clips": sum(s["high_cells_pedestrian"] > 0 for s in chosen)}
    return out


def load_moving(path, pair_sha):
    from realook_mov import warp_code, warp_settings

    with np.load(path) as archive:
        example = {key: archive[key] for key in ("weight", "redraw", "hint", "valid", "blocked")}
        meta = json.loads(str(archive["meta"]))
    if (meta.get("clip") != path.stem or meta.get("input_sha256") != pair_sha
            or meta.get("warp_settings") != warp_settings() or meta.get("warp_code") != warp_code()):
        raise SystemExit(f"{path}: stale moving example (pair, warp settings or code changed); rerun moving sample")
    return example, meta


def combined_moving(a, zones, motion, meta):
    from realook_mov import WEIGHT

    poses = json.loads(str(zones["poses"]))
    unresolved = np.zeros_like(motion["blocked"])
    for i, accepted in enumerate(meta["accepted_instances"]):
        # Rebuild carft's zero mask with only the resolved identities removed.
        reject = [j for j, pose in enumerate(poses[i]) if not is_target(pose) and pose["instance"] not in accepted]
        if reject:
            unresolved[i] = probe.dilate(np.isin(zones["ids"][i], reject), a.box_dilate_px) & zones["car"][i]
    weight = zones["weight"].copy()
    blocked = latent_cells(unresolved | motion["blocked"])
    strong = (motion["weight"][0, 0] == WEIGHT) & ~blocked
    weight[strong] = a.static_weight
    weight[blocked] = 0
    return weight, strong


def weight_support(weight, a):
    strong = weight == np.float32(a.static_weight)
    return dict(high_cells=int(strong.sum()), high_slots=int((strong.sum(axis=(1, 2)) >= SLOT_MIN_CELLS).sum()))


def augment_selection_stats(a, stats):
    path = a.moving_examples / f"{stats['clip']}.npz"
    if "error" in stats or not path.is_file():
        return stats
    zone_path = a.root / "zones" / path.name
    with np.load(zone_path) as archive:
        zones = {key: archive[key] for key in ("weight", "poses", "ids", "car")}
        record = json.loads(str(archive["meta"]))
    pair_sha = probe.sha256_file(a.pairs / path.name)
    if pair_sha != record["pair_sha256"] or record["settings"] != zone_settings(a):
        raise SystemExit(f"{zone_path}: pair or zone settings changed; rerun zones")
    motion, meta = load_moving(path, pair_sha)
    weight, strong = combined_moving(a, zones, motion, meta)
    support = weight_support(weight, a)
    new = int((strong & (zones["weight"] <= 1)).sum())
    if not new or not eligible(support, a):
        return stats
    retained = (weight == a.static_weight) & (zones["weight"] == a.static_weight)
    with np.load(zone_path) as archive:
        veh = latent_cells(archive["high_veh"])
        ped = latent_cells(archive["high_ped"])
    return dict(stats, **support, moving_splat=True,
                high_cells_vehicle=int((strong | (retained & veh)).sum()),
                high_cells_pedestrian=int((retained & ped).sum()),
                high_cells_raw=max(stats["high_cells_raw"], support["high_cells"]))


def stage_select(a):
    summary = json.loads((a.root / "zones" / "summary.json").read_text())
    if summary["settings"] != zone_settings(a):
        raise SystemExit("zones/summary.json was built with other zone settings or code: rerun zones")
    old_names = [p.stem for p in sorted(a.old_cache.glob("*.pt"))]
    if WH != BASE_WH:  # old clips are re-encoded from their full-resolution photos: they need a good zones record
        good = {s_["clip"] for s_ in summary["clips"] if "error" not in s_}
        old_names = [name for name in old_names if name in good]
    native_names = [s["clip"] for s in summary["clips"] if s.get("native") and "error" not in s]
    old_names = sorted(set(old_names) | set(native_names))
    stats = [augment_selection_stats(a, s) for s in summary["clips"]] if a.moving_examples else summary["clips"]
    if len(old_names) < 50:
        raise SystemExit(f"only {len(old_names)} old cache files in {a.old_cache}")
    hints, old = choose(stats, old_names, a)
    if len(hints) < 50:
        raise SystemExit(f"only {len(hints)} clips with enough surviving weight-2.5 cells; loosen --min-high-cells")
    missing = [clip for clip, _ in hints if clip not in old_names]
    if missing:
        raise SystemExit(f"{len(missing)} car clips have no old cache entry (x0 + hole choice), e.g. {missing[:3]}")
    a.cache.mkdir(parents=True, exist_ok=True)
    wanted = {f"car_{clip}.pt" for clip, _ in hints} | {f"old_{clip}.pt" for clip in old}
    stray = sorted(p.name for p in a.cache.iterdir() if p.name not in wanted and not p.name.startswith("."))
    if stray:
        raise SystemExit(f"{a.cache} holds files outside this selection ({stray[:3]}...): use a fresh --cache")
    for clip in old if WH == BASE_WH else ():  # 832: old entries are re-encoded by the encode stage
        link = a.cache / f"old_{clip}.pt"
        source = Path(os.path.relpath((a.old_cache / f"{clip}.pt").resolve(), a.cache.resolve()))
        if link.is_symlink() and Path(os.readlink(link)) == source:
            continue
        link.unlink(missing_ok=True)
        link.symlink_to(source)
    support = support_by_hint(stats, hints)
    record = {"settings": summary["settings"], "wh": list(WH), "seed": a.seed, "min_high_cells": a.min_high_cells,
              "min_high_slots": a.min_high_slots, "mesh_share": a.mesh_share, "old_share": a.old_share,
              "static_weight": a.static_weight, "old_cache": str(a.old_cache), "cache": str(a.cache),
              "support": support, "car": [{"clip": clip, "hint": hint} for clip, hint in hints], "old": old}
    probe.atomic_json(a.root / "selection.json", record)
    print(f"SELECTED car={len(hints)} old={len(old)} -> {a.cache} (car share {len(hints) / (len(hints) + len(old)):.2f})"
          f" | weight-2.5 support by hint {support}", flush=True)
    print(describe(stats, a), flush=True)


def load_selection(a):
    record = json.loads((a.root / "selection.json").read_text())
    if record["settings"] != zone_settings(a):
        raise SystemExit("selection.json was made from other zone settings or code: rerun zones + select")
    return record


# ---------------------------------------------------------------------------------------------------- stage: sheet
GREEN, RED, YELLOW, HOLE = (40, 230, 90), (255, 60, 60), (255, 220, 0), (40, 40, 110)
SHORT = {"moving": "mov", "bracket": "brk", "vis": "vis", "pts": "pts", "frame": "edge", "front_pts": "lidar",
         "occluded": "occ"}


def draw_box_wires(image, poses, cam_to_ego, k):
    """Box wires: green = weight-2.5 target, red = weight 0 (with the failed gates written at the box)."""
    draw = ImageDraw.Draw(image)
    ego_to_cam = np.linalg.inv(cam_to_ego)
    for pose in poses:
        if not pose.get("seen_px"):
            continue
        cam = to_camera(probe.pose_corners(pose, "detected"), ego_to_cam)
        fails = gate_failures(pose)
        colour = RED if fails else GREEN
        for i, j in probe.EDGES:
            if cam[i, 2] > NEAR and cam[j, 2] > NEAR:
                (u0, v0), (u1, v1) = pinhole_uv(cam[[i, j]], k)
                if max(abs(u0), abs(u1), abs(v0), abs(v1)) < 4 * W:
                    draw.line([(u0, v0), (u1, v1)], fill=colour, width=1)
        front = cam[:, 2] > NEAR
        if fails and front.any():
            u, v = pinhole_uv(cam[front], k).min(0)
            draw.text((min(max(u, 0), W - 40), min(max(v - 10, 0), H - 10)),
                      ",".join(SHORT[f] for f in fails if f != "moving") or "mov", fill=RED, font=probe.font(9))
    return image


def slot_of(i):
    return 0 if i == 0 else 1 + (i - 1) // 4


def weight_tile(photo, weight, car, static_weight):
    """The final loss weight of frame i's latent slot over the photo: green = weight 2.5, red = weight 0, yellow
    outline = the pixel redraw zone (every box, whatever its weight)."""
    big = np.kron(weight, np.ones((8, 8), np.float32))
    out = photo.astype(np.float32)
    strong, none = big == np.float32(static_weight), big == 0
    out[strong] = .45 * out[strong] + (0, 140, 40)
    out[none] = .45 * out[none] + (140, 0, 0)
    out = out.clip(0, 255).astype(np.uint8)
    out[probe.outline(car)] = YELLOW
    return out


def zone_tiles(pair, zones, i, coverage, hint, valid, static_weight):
    """(target photo + gated boxes, hint over dimmed control, final weight over the photo) tiles for frame i."""
    poses = json.loads(str(zones["poses"]))[i]
    boxed = draw_box_wires(Image.fromarray(pair["target"][i].copy()), poses, zones["cam_to_ego"][i], zones["k"][i])
    control = np.where(coverage[i][..., None], pair["rgb"][i], 0).astype(np.uint8)
    hinted = (control * .35).astype(np.uint8)
    hinted[valid[i]] = hint[i][valid[i]]
    hinted[probe.outline(zones["car"][i])] = YELLOW
    weighted = weight_tile(pair["target"][i], zones["weight"][slot_of(i)], zones["car"][i], static_weight)
    return Image.fromarray(np.asarray(boxed)), Image.fromarray(hinted), Image.fromarray(weighted)


def pair_coverage(pair, augmented):
    coverage = pair["alpha"] >= KEEP
    if augmented:
        coverage &= pair["chase_alpha"] >= KEEP
    return coverage


def stage_sheet(a):
    clips = [s for s in json.loads((a.root / "zones" / "summary.json").read_text())["clips"] if "error" not in s]
    summary = {s["clip"]: s for s in clips}
    selection = json.loads((a.root / "selection.json").read_text()) if (a.root / "selection.json").exists() else None
    hints = {c["clip"]: c["hint"] for c in selection["car"]} if selection else {}
    pool = sorted(hints) if hints else sorted(c for c, s in summary.items() if eligible(s, a))
    if not pool:
        raise SystemExit("no eligible clip to show")
    order = sorted(pool, key=lambda c: (summary[c]["scene"], c))
    picks = [order[int(j)] for j in np.linspace(0, len(order) - 1, min(a.sheet_rows, len(order)))]
    rows = []
    for clip in picks:
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones = {key: zone_file[key] for key in zone_file.files}
        pair, _ = train_pair(a, clip, json.loads(str(zones["meta"])))
        coverage = pair_coverage(pair, False)
        slot = int(np.argmax((zones["weight"] == np.float32(a.static_weight)).sum(axis=(1, 2))))
        i = 0 if slot == 0 else 4 * slot - 1  # a middle frame of the strongest latent slot
        kind = hints.get(clip, "splat")
        mesh_path = a.root / "mesh" / f"{clip}.npz"
        if kind == "moving_splat":
            pair_sha = probe.sha256_file(a.pairs / f"{clip}.npz")
            motion, meta = load_moving(a.moving_examples / f"{clip}.npz", pair_sha)
            augmented = coverage_choice(a, clip, json.loads(str(zones["meta"])).get("native"))
            _, coverage, redraw, hint, valid = moving_inputs(pair, zones, motion, augmented, a.min_colour_px)
            zones["weight"], _ = combined_moving(a, zones, motion, meta)
            zones["car"] = redraw
            slot = int(np.argmax((zones["weight"] == np.float32(a.static_weight)).sum(axis=(1, 2))))
            i = 0 if slot == 0 else 4 * slot - 1
        elif kind == "mesh" and mesh_path.exists():
            with np.load(mesh_path) as mesh_file:
                mesh = {key: mesh_file[key] for key in ("fg", "cov")}
            hint, valid = mesh_hint(pair["rgb"], coverage, zones, mesh, a.min_colour_px)
        else:
            kind = "splat" if kind == "splat" else "mesh (not rendered yet) -> splat shown"
            hint, valid = pair["rgb"], zones["car"] & coverage
        s = summary[clip]
        tiles = zone_tiles(pair, zones, i, coverage, hint, valid, a.static_weight)
        rows += [probe.label_tile(tiles[0], f"{clip} f{i} · photo · green = w{a.static_weight} box, red = w0 (failed gates)"),
                 probe.label_tile(tiles[1], f"hint: {kind} (yellow = redraw zone)"),
                 probe.label_tile(tiles[2], f"final loss weight, slot {slot}: green {a.static_weight} / red 0 · clip "
                                            f"cells {s['high_cells']} (veh {s['high_cells_vehicle']}, ped "
                                            f"{s['high_cells_pedestrian']})")]
    out = a.root / "report" / "weights_contact_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    probe.with_header(probe.grid(rows, 3), f"carft2 · {len(picks)} of {len(pool)} eligible clips · weight-{a.static_weight}"
                                           f" vs weight-0 after every gate and the moving / weight-0 precedence").save(
        out, quality=90)
    print(f"SHEET {out}", flush=True)


# ---------------------------------------------------------------------------------------------------- hints
def mesh_hint(rgb, coverage, zones, mesh, min_colour_px):
    """The probe's arm-C hint (realook_car_probe.scene_hints) on one clip: per box, the colour sampled from covered
    splat pixels inside its visible mesh (causal EMA per instance), and the mesh recoloured by its own shading."""
    frames = json.loads(str(zones["poses"]))
    state = probe.ColourState()
    out = np.zeros((FRAMES, H, W, 3), np.uint8)
    valid = np.zeros((FRAMES, H, W), bool)
    for i in range(FRAMES):
        ids = zones["ids"][i].astype(np.int32)
        car = zones["car"][i]
        near = probe.nearest_ids(ids)
        visible = (mesh["cov"][i] >= 128) & car
        colours = {}
        for k_, pose in enumerate(frames[i]):
            region = visible & (near == k_)
            if not region.any():
                continue
            colours[k_], _ = state.update(pose["instance"],
                                          probe.sample_colour(rgb[i], coverage[i], region, min_colour_px))
        out[i], valid[i] = probe.tint_mesh(mesh["fg"][i], mesh["cov"][i], near, colours, car)
    return out, valid


def example_inputs(pair, zones, mesh, hint_kind, augmented, min_colour_px):
    """-> (splat rgb, coverage, redraw zone, hint rgb, hint validity) for encode_3zone_context."""
    coverage = pair_coverage(pair, augmented)
    car = zones["car"]
    if hint_kind == "mesh":
        hint, valid = mesh_hint(pair["rgb"], coverage, zones, mesh, min_colour_px)
    elif hint_kind == "splat":  # the probe's arm B with --splat-fill zero: splat RGB on covered car pixels
        hint, valid = pair["rgb"], car & coverage
    else:
        raise ValueError(hint_kind)
    return pair["rgb"], coverage, car, hint, valid


def moving_inputs(pair, zones, motion, augmented, min_colour_px):
    rgb, coverage, static_redraw, hint, valid = example_inputs(pair, zones, None, "splat", augmented, min_colour_px)
    redraw = static_redraw | motion["redraw"]
    valid = (valid & ~motion["redraw"]) | motion["valid"]
    hint = np.where(motion["valid"][..., None], motion["hint"], hint)
    return rgb, coverage, redraw, hint, valid


# ---------------------------------------------------------------------------------------------------- stage: mesh (envs/sim)
def render_window(k):
    """Symmetric mesh-render frustum (W + 2 PAD) x (H + 2 PAD) around the principal ray and the supersampled crop
    offset that puts the principal point at k's (cx, cy). Rounding error <= 1 / (2 SCALE) px."""
    wr, hr = W + 2 * PAD, H + 2 * PAD
    ox, oy = (int(round(SCALE * (wr / 2 - k[0, 2]))), int(round(SCALE * (hr / 2 - k[1, 2]))))
    if not (0 <= ox <= SCALE * 2 * PAD and 0 <= oy <= SCALE * 2 * PAD):
        raise ValueError(f"principal point {k[0, 2]:.1f},{k[1, 2]:.1f} is more than {PAD} px off centre")
    hfov = 2 * math.degrees(math.atan(wr / 2 / k[0, 0]))
    vfov = 2 * math.degrees(math.atan(hr / 2 / k[1, 1]))
    return (wr, hr), (ox, oy), (hfov, vfov)


def panda_camera_rows(cam_to_ego):
    """Target camera (OpenCV: x right, y down, z forward) -> Panda row basis (local x right, y forward, z up, as rows in
    the Panda world under the mesh frame: x = -y_ego, y = x_ego, z = z_ego) and position."""
    to_panda = lambda v: np.array([-v[1], v[0], v[2]])
    r, t = cam_to_ego[:3, :3], cam_to_ego[:3, 3]
    return np.stack([to_panda(r[:, 0]), to_panda(r[:, 2]), to_panda(-r[:, 1])]), to_panda(t)


def emulate_mesh_camera(points, cam_to_ego, k):
    """Pixels the mesh pass gives ego points: Panda camera basis, symmetric lens, crop. For the self-test."""
    rows, position = panda_camera_rows(cam_to_ego)
    (wr, hr), (ox, oy), _ = render_window(k)
    local = (np.stack([-points[:, 1], points[:, 0], points[:, 2]], 1) - position) @ rows.T
    u = wr / 2 + k[0, 0] * local[:, 0] / local[:, 1] - ox / SCALE
    v = hr / 2 - k[1, 1] * local[:, 2] / local[:, 1] - oy / SCALE
    return np.stack([u, v], 1), local[:, 1]


LENS_PROBE = np.array([(x, y, z) for x in (8., 14., 30.) for y in (-4., 0., 4.) for z in (0., 1.5)])


def mesh_renderer_digest():
    return probe.code_digest([render_meshes, render_window, panda_camera_rows, probe.place_mesh, probe.resolve_coverage],
                             ["path3_mesh_control"], dict(pad=PAD, scale=SCALE, wh=(W, H)))


def stage_mesh(a):
    """MetaDrive meshes (path3_mesh_control.load_models, as the probe) at the GT boxes of every frame, seen by the
    clip's TARGET camera (calibrated CAM_FRONT, pinhole k), 2x supersampled with path3's foreground matte. The lens
    is checked per clip against the pinhole projection the zones use (max error <= --max-lens-error px)."""
    selection = load_selection(a)
    clips = [c["clip"] for c in selection["car"] if c["hint"] == "mesh"][a.shard::a.shards]
    renderer = mesh_renderer_digest()
    todo = []
    for clip in clips:
        out = a.root / "mesh" / f"{clip}.npz"
        identity = {"zones_sha256": probe.sha256_file(a.root / "zones" / f"{clip}.npz"), "renderer": renderer}
        if out.exists() and not a.force:
            with np.load(out) as old:
                if probe.read_identity(old) == identity:
                    continue

        def source(clip=clip):
            with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
                return zone_file["cam_to_ego"], zone_file["k"], json.loads(str(zone_file["poses"])), {}
        todo.append((clip, identity, out, source))
    print(f"MESH {len(todo)} of {len(clips)} clips to render", flush=True)
    render_meshes(a, todo)


def render_meshes(a, todo):
    """todo: [(name, identity, out path, source() -> (cam_to_ego [F,4,4], k [F,3,3], poses per frame, extra arrays))].
    Each frame: the MetaDrive mesh of every pose (bottom at its zb) through that frame's pinhole camera (OpenCV axes,
    ego frame), lens-checked against pinhole_uv; -> out npz with fg [F,H,W,3], cov [F,H,W] (+ extra arrays)."""
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, LMatrix4f, NodePath, Point2, Point3, loadPrcFileData
    import path3_mesh_control as p3

    if not todo:
        return
    loadPrcFileData("", "load-display p3headlessgl")
    (wr, hr), _, _ = render_window(np.array([[1000.0, 0, W / 2], [0, 1000.0, H / 2], [0, 0, 1]]))
    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, wr * SCALE, hr * SCALE)}, vehicle_config=dict(image_source="rgb"),
                           use_mesh_terrain=False, log_level=50))
    initialize_engine(env.config)
    engine = get_engine()
    worst = 0.0
    try:
        camera = engine.get_sensor("rgb")
        camera.lens.setNear(.2)
        chassis = engine.render.attachNewNode("carft chassis")
        terrain = engine.terrain  # as the probe, then lowered 10 m: GT boxes sit on the real (non-flat) road
        axis = np.arange(terrain._heightmap_size) - terrain._heightmap_size // 2
        flat = np.hypot(axis[:, None], axis[None, :]) <= 100
        terrain.get_drivable_region = lambda _: flat[..., None]
        terrain.get_terrain_semantics = lambda _: bytes(terrain.semantic_tex.getExpectedRamImageSize())
        terrain.reset((0, 0))
        terrain.origin.setZ(terrain.origin.getZ() - 10.0)
        models, ego = p3.load_models(engine, chassis)
        ego.removeNode()
        no_ego = chassis.attachNewNode("no ego")
        ego_mask = BitMask32.bit(20)
        for node in engine.render.getChildren():
            if node != chassis:
                node.hide(ego_mask)
        matte, tag = p3.matte_pass(engine, camera, no_ego, ego_mask, SCALE, wh=(wr, hr))
        bounds = {}
        for asset, model in models.items():
            low, high = model.getTightBounds()
            bounds[asset] = (np.array(low), np.array(high))
            model.detachNode()
        frame = engine.origin  # meshes hang here; ego points map to Panda (-y, x, z) under it
        pose_node = NodePath("carft camera pose")
        instances = {asset: [] for asset in models}
        first = True

        def pixels(points, offset):
            uv = []
            for x, y, z in points:
                film = Point2()
                local = camera.cam.getRelativePoint(frame, Point3(-y, x, z))
                ok = camera.lens.project(local, film)
                uv.append(((film.x + 1) / 2 * wr - offset[0] / SCALE, (1 - film.y) / 2 * hr - offset[1] / SCALE)
                          if ok else (np.nan, np.nan))
            return np.array(uv)

        for clip, identity, out, source in todo:
            cam_to_ego, ks, frames, extra = source()
            count = len(frames)
            fg = np.zeros((count, H, W, 3), np.uint8)
            cov = np.zeros((count, H, W), np.uint8)
            clip_error = 0.0
            for i in range(count):
                (_, _), offset, (hfov, vfov) = render_window(ks[i])
                camera.lens.setFov(hfov, vfov)
                rows, position = panda_camera_rows(cam_to_ego[i])
                pose_node.setMat(LMatrix4f(*rows[0], 0, *rows[1], 0, *rows[2], 0, *position, 1))
                pos, hpr = tuple(pose_node.getPos()), tuple(pose_node.getHpr())
                camera.cam.reparentTo(frame)
                camera.cam.setPos(*pos)
                camera.cam.setHpr(*hpr)
                cam = to_camera(LENS_PROBE, np.linalg.inv(cam_to_ego[i]))
                expected = pinhole_uv(cam, ks[i])
                inside = (cam[:, 2] > .5) & (expected >= 1).all(1) & (expected < [W - 1, H - 1]).all(1)
                got = pixels(LENS_PROBE, offset)
                if inside.sum() < 4 or not np.isfinite(got[inside]).all():
                    raise SystemExit(f"{clip} f{i}: lens check needs >= 4 projected in-frame probe points")
                error = float(np.abs(got[inside] - expected[inside]).max())
                clip_error = max(clip_error, error)
                if not error < a.max_lens_error:
                    raise SystemExit(f"{clip} f{i}: mesh camera is {error:.2f} px off the pinhole projection")
                for pool in instances.values():
                    for node in pool:
                        node.hide()
                counts = dict.fromkeys(models, 0)
                for pose in frames[i]:
                    asset = pose["model"] if pose["asset"] in p3.VEHICLES else pose["asset"]
                    if asset not in models:
                        continue
                    index = counts[asset]
                    counts[asset] += 1
                    pool = instances[asset]
                    if index == len(pool):
                        pool.append(models[asset].copyTo(frame))
                        pool[-1].setTag(tag, p3.FOREGROUND)
                    probe.place_mesh(pool[index], pose, bounds[asset], "detected")
                    pool[index].show()
                if first:
                    engine.graphicsEngine.renderFrame()  # as the probe: settle buffers first
                    first = False
                image = camera.perceive(to_float=False, new_parent_node=frame, position=pos, hpr=hpr)
                rgb = np.ascontiguousarray(image[..., ::-1])
                samples = np.frombuffer(matte.getRamImageAs("R"), dtype=np.uint8).reshape(hr * SCALE, wr * SCALE)[::-1]
                crop = (slice(offset[1], offset[1] + H * SCALE), slice(offset[0], offset[0] + W * SCALE))
                fg[i], cov[i] = probe.resolve_coverage(rgb[crop], samples[crop] > 127, SCALE)
            worst = max(worst, clip_error)
            probe.atomic_npz(out, fg=fg, cov=cov, lens_error_px=np.float32(clip_error),
                             identity=np.array(json.dumps(identity, sort_keys=True)), **extra)
            print(f"MESH_OK {clip} lens_error_px={clip_error:.3f}", flush=True)
    finally:
        close_engine()
    print(f"MESH_DONE {len(todo)} clips, worst lens error {worst:.3f} px", flush=True)


def stage_mesh_sheet(a):
    """Mesh renders over the target photos (alignment check) for a spread of mesh-hint clips."""
    selection = load_selection(a)
    clips = [c["clip"] for c in selection["car"] if c["hint"] == "mesh" and (a.root / "mesh" / f"{c['clip']}.npz").exists()]
    if not clips:
        raise SystemExit("no mesh renders yet")
    picks = [clips[int(j)] for j in np.linspace(0, len(clips) - 1, min(a.sheet_rows, len(clips)))]
    tiles = []
    for clip in picks:
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones = {key: zone_file[key] for key in zone_file.files}
        pair, _ = train_pair(a, clip, json.loads(str(zones["meta"])))
        with np.load(a.root / "mesh" / f"{clip}.npz") as mesh_file:
            mesh = {key: mesh_file[key] for key in ("fg", "cov")}
        i = int(np.argmax(zones["high"].mean(axis=(1, 2))))
        photo = pair["target"][i].copy()
        on = mesh["cov"][i] >= 128
        photo[on] = (.6 * mesh["fg"][i][on] + .4 * photo[on]).astype(np.uint8)
        photo[probe.outline(zones["car"][i])] = YELLOW
        hint, valid = mesh_hint(pair["rgb"], pair_coverage(pair, False), zones, mesh, a.min_colour_px)
        tinted = (pair["target"][i] * .35).astype(np.uint8)
        tinted[valid[i]] = hint[i][valid[i]]
        tiles += [probe.label_tile(Image.fromarray(photo), f"{clip} f{i} · mesh (60%) over the target photo"),
                  probe.label_tile(Image.fromarray(tinted), "tinted mesh hint (colour from the splat)")]
    out = a.root / "report" / "mesh_alignment_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    probe.with_header(probe.grid(tiles, 2), "carft mesh hints at GT boxes, target camera").save(out, quality=90)
    print(f"MESH_SHEET {out}", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: encode
def encode_check(vae, encode_context, rgb, coverage, cached_context):
    """First clip of a shard: the 3-zone packer with no car == vace_aligned.encode_context, and our recomputed old-style
    context matches the cached one up to bf16 / GPU noise.

    The two differ in ONE place only: where the pixels are scaled. The probe packer (the eval / inference packer, which
    the probe's render digest pins, so it stays as it is) builds video = rgb / 127.5 - 1 on the CPU (true float32
    division); encode_context builds it on vae.device, and CUDA divides a tensor by a scalar as a * (1 / b), which can
    land one float32 ULP away. After the bf16 cast in prepare_video_latents that is still visible for uint8 127
    (-0.0039368 vs -0.0039063), so a splat with 127s gives a context one bf16 step off in a few cells. Hence:
      1. CPU pixel rule: packer video / mask == encode_context's rule, bit-exact (true division on both).
      2. Same VAE inputs -> same context: the (video, mask) encode_context hands prepare_video_latents, re-packed with
         probe.pack_context, gives encode_context's context bit-exactly (identical packing ops, device and dtype).
      3. Device inputs: packer mask == encode_context's mask; packer video within 2 float32 ULPs (2**-22) of it.
      4. The packer's own context (what training stores and eval computes) vs encode_context: bit-exact when the VAE
         inputs are identical; otherwise mean |diff| <= 1e-3 and max |diff| <= 4 VAE-dtype ULPs at the context scale."""
    import torch
    from diffusers import WanVACEPipeline

    video_a, mask_a = probe.three_zone_video_mask(rgb, coverage, np.zeros_like(coverage), np.zeros_like(rgb))
    video_b = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
    mask_b = torch.from_numpy(~coverage)[None, None].float()
    video_b.masked_fill_(mask_b.bool(), 0)
    if not (torch.equal(video_a, video_b) and torch.equal(mask_a, mask_b)):
        raise SystemExit("3-zone packer inputs differ from vace_aligned.encode_context with no car zone")
    seen = []
    native = WanVACEPipeline.prepare_video_latents

    def capture(codec, video, mask, *args, **kwargs):
        seen.append((video.detach().clone(), mask.detach().clone()))
        return native(codec, video, mask, *args, **kwargs)

    with torch.no_grad():
        WanVACEPipeline.prepare_video_latents = capture
        try:
            fresh = encode_context(vae, rgb, coverage)
        finally:
            WanVACEPipeline.prepare_video_latents = native
        if len(seen) != 1:
            raise SystemExit(f"encode_context called prepare_video_latents {len(seen)} times, expected once")
        video_dev, mask_dev = seen[0]
        if not torch.equal(probe.pack_context(vae, video_dev, mask_dev), fresh):
            raise SystemExit("probe.pack_context differs from encode_context on identical VAE inputs")
        ours_video, ours_mask = video_a.to(video_dev.device), mask_a.to(mask_dev.device)
        if not torch.equal(ours_mask, mask_dev):
            raise SystemExit("3-zone packer mask differs from encode_context's mask on the device")
        pixel = float((ours_video - video_dev).abs().max())
        if pixel > 2 ** -22:
            raise SystemExit(f"3-zone packer pixels differ from encode_context's by {pixel:.3g} (> 2 float32 ULPs)")
        flipped = int((ours_video.to(vae.dtype) != video_dev.to(vae.dtype)).sum())
        no_car = probe.encode_3zone_context(vae, rgb, coverage, np.zeros_like(coverage), np.zeros_like(rgb))
    if flipped == 0 and not torch.equal(no_car, fresh):
        raise SystemExit("no-car 3-zone context differs from encode_context although the VAE inputs are identical")
    gap = (fresh.float() - no_car.float()).abs()
    scale = float(fresh.float().abs().max())
    ulp = torch.finfo(fresh.dtype).eps * 2.0 ** math.floor(math.log2(scale)) if scale > 0 else 0.0
    if gap.max() > 4 * ulp or gap.mean() > 1e-3:
        raise SystemExit(f"no-car 3-zone context differs from encode_context by max {float(gap.max()):.3g} "
                         f"(> 4 x {ulp:.3g}, the {fresh.dtype} ULP at |context| {scale:.3g}) or mean "
                         f"{float(gap.mean()):.3g} (> 1e-3); {flipped} VAE input values differ")
    diff = (fresh.cpu().to(torch.bfloat16).float() - cached_context.float()).abs() if cached_context is not None \
        else torch.zeros(1)
    print(f"ENCODE_CHECK packer inputs identical on CPU; pack_context == encode_context on identical inputs; device "
          f"pixels within {pixel:.2g} ({flipped} {vae.dtype} input values differ: CUDA scalar division); no-car 3-zone "
          f"vs encode_context max {float(gap.max()):.3g} ({float(gap.max()) / ulp if ulp else 0:.0f} ULP at |context| "
          f"{scale:.3g}) mean {float(gap.mean()):.2e}, {int((gap > 0).sum())} of {gap.numel()} values; vs cached old "
          f"context mean {diff.mean():.5f} max {diff.max():.4f}{'' if cached_context is not None else ' (none at this size)'}",
          flush=True)
    if diff.mean() > .05:
        raise SystemExit("recomputed old-style context is far from the cached one: wrong pair / cache pairing")
    return flipped


def encode_code_digest():
    """Everything besides the inputs that decides a car_<clip>.pt: packer, hints, weights, codec loader, constants."""
    import train_vace_sim

    return probe.code_digest([stage_encode, encode_one, encode_check, example_inputs, mesh_hint, example_weight,
                              latent_cells, pair_coverage, train_pair, to_train_grid, photo_frames, photo_box,
                              train_vace_sim.load_codec, train_vace_sim.atomic_save, train_vace_sim.as_video,
                              combined_moving, moving_inputs, coverage_choice, codec_device_dtype, weight_support],
                             ["realook_car_probe", "vace_aligned", "mrv.wan_cond"],
                             dict(keep=KEEP, frames=FRAMES, wh=(W, H)))


def coverage_choice(a, clip, native):
    import torch

    if native:
        from realook_mov import coverage_choice as native_draw
        return native_draw(clip)
    return bool(torch.load(a.old_cache / f"{clip}.pt", map_location="cpu", weights_only=True)["meta"]["hole_augmented"])


def example_identity(a, clip, kind, code):
    """What one car_<clip>.pt is bound to: its source pair, old cache entry (x0 + hole choice), zones, mesh hint,
    zone / weight settings and the encode code. A cached entry is reused only when this matches exactly."""
    zones = a.root / "zones" / f"{clip}.npz"
    with np.load(zones) as zone_file:
        record = json.loads(str(zone_file["meta"]))
    identity = {"clip": clip, "hint": kind, "wh": list(WH), "pair_sha256": probe.sha256_file(a.pairs / f"{clip}.npz"),
                "old_sha256": None if record.get("native") else probe.sha256_file(a.old_cache / f"{clip}.pt"), "zones_sha256": probe.sha256_file(zones),
                "mesh_sha256": probe.sha256_file(a.root / "mesh" / f"{clip}.npz") if kind == "mesh" else None,
                "settings_sha256": probe.digest(zone_settings(a), a.min_colour_px), "code_sha256": code}
    if record.get("pair_sha256") != identity["pair_sha256"] or record.get("settings") != zone_settings(a):
        raise SystemExit(f"{zones} was built from another pair file or zone settings: rerun zones")
    if kind == "moving_splat":
        if a.moving_examples is None:
            raise SystemExit("moving_splat selection requires --moving-examples")
        path = a.moving_examples / f"{clip}.npz"
        with np.load(path) as example:
            moving = json.loads(str(example["meta"]))
        from realook_mov import warp_code, warp_settings
        if (moving.get("clip") != clip or moving.get("input_sha256") != identity["pair_sha256"]
                or moving.get("warp_settings") != warp_settings() or moving.get("warp_code") != warp_code()):
            raise SystemExit(f"{path}: stale moving example; rerun moving sample")
        identity.update(moving_sha256=probe.sha256_file(path), warp_settings=moving["warp_settings"],
                        warp_code=moving["warp_code"], hole_augmented=coverage_choice(a, clip, record.get("native")))
    return identity


def cached_identity(path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)["meta"].get("identity")
    except Exception as error:  # a torn or foreign file is rebuilt, never trusted
        print(f"ENCODE_UNREADABLE {path}: {error}", flush=True)
        return None


def codec_device_dtype():
    import torch

    device = torch.device(os.environ.get("MRV_CARFT_DEVICE", "cuda"))
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) \
        if device.type == "cuda" else torch.float32
    return device, dtype


def stage_encode(a):
    """car_<clip>.pt for every selected car clip; at 832x480 also old_<clip>.pt for the old-pair mix (same examples
    as the 512 cache: same clips, same hole-augmentation draw, re-encoded on the 832 grid from the real photos)."""
    import torch
    from train_vace_sim import load_codec
    from vace_aligned import encode_context

    probe.check_env()
    selection = load_selection(a)
    if Path(selection["cache"]).resolve() != a.cache.resolve():
        raise SystemExit(f"selection.json targets {selection['cache']}, not {a.cache}")
    items = [(c["clip"], c["hint"]) for c in selection["car"]]
    if WH != BASE_WH:
        items += [(clip, "old") for clip in selection["old"]]
    items = items[a.shard::a.shards]
    device, dtype = codec_device_dtype()
    vae = load_codec(device, dtype)
    code = encode_code_digest()
    renderer = mesh_renderer_digest()
    checked = False
    done = kept = 0
    a.cache.mkdir(parents=True, exist_ok=True)
    for clip, kind in items:
        out = a.cache / f"{'old' if kind == 'old' else 'car'}_{clip}.pt"
        identity = example_identity(a, clip, kind, code)
        current = out.exists() and not a.force and cached_identity(out) == identity
        if current and checked:
            kept += 1
            continue
        if not checked:
            encode_one(a, vae, clip, kind, identity, renderer, None, check=encode_context)
            checked = True
            if current:
                kept += 1
                continue
        encode_one(a, vae, clip, kind, identity, renderer, out)
        done += 1
        if done % 25 == 0:
            print(f"ENCODED {done} last={clip} hint={kind}", flush=True)
    print(f"ENCODE_DONE shard {a.shard}/{a.shards} encoded {done}, kept {kept} identity-matched, of {len(items)}"
          f"{' (--force: nothing kept)' if a.force else ''}", flush=True)


def encode_one(a, vae, clip, kind, identity, renderer, out, check=None):
    """One cache entry. x0: the old cache's latent at 512x288; at 832x480 the Wan latent of the real photos (cropped
    and resized from 1600x900). context: the 3-zone packer (car clips) or vace_aligned.encode_context (old clips) on
    the splat control (upscaled through the crop at 832x480) with the old entry's hole-augmentation draw.
    check: run encode_check (packer parity) on this clip instead of writing it."""
    import torch
    from mrv.wan_cond import wan_encode
    from train_vace_sim import as_video, atomic_save
    from vace_aligned import encode_context

    with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
        zones = {key: zone_file[key] for key in zone_file.files}
    record = json.loads(str(zones["meta"]))
    pair, meta = train_pair(a, clip, record)
    native = bool(record.get("native"))
    old = None if native else torch.load(a.old_cache / f"{clip}.pt", map_location="cpu", weights_only=True)
    if old is not None and (old["meta"]["scene"], old["meta"]["start"]) != (meta["scene"], meta["start"]):
        raise SystemExit(f"{clip}: old cache entry belongs to {old['meta']['scene']} {old['meta']['start']}")
    augmented = coverage_choice(a, clip, native) if native else bool(old["meta"]["hole_augmented"])
    if kind == "moving_splat" and augmented != identity["hole_augmented"]:
        raise SystemExit(f"{clip}: moving coverage choice changed")
    mesh = None
    if kind == "mesh":
        mesh_path = a.root / "mesh" / f"{clip}.npz"
        with np.load(mesh_path) as mesh_file:
            if probe.read_identity(mesh_file) != {"zones_sha256": identity["zones_sha256"], "renderer": renderer}:
                raise SystemExit(f"{mesh_path} is not bound to the current zones / mesh renderer: rerun mesh")
            mesh = {key: mesh_file[key] for key in ("fg", "cov")}
    if kind == "old":
        empty = {"car": np.zeros((FRAMES, H, W), bool)}
        rgb, coverage, car_zone, hint, valid = example_inputs(pair, empty, None, "splat", augmented, a.min_colour_px)
    elif kind == "moving_splat":
        motion, moving_meta = load_moving(a.moving_examples / f"{clip}.npz", identity["pair_sha256"])
        rgb, coverage, car_zone, hint, valid = moving_inputs(pair, zones, motion, augmented, a.min_colour_px)
    else:
        rgb, coverage, car_zone, hint, valid = example_inputs(pair, zones, mesh, kind, augmented, a.min_colour_px)
    if check is not None:
        encode_check(vae, check, rgb, coverage, old["context"] if WH == BASE_WH else None)
        return
    latent = (5, H // 8, W // 8)
    if kind == "old":
        empty = np.zeros((FRAMES, H, W), bool)
        weight = example_weight(pair["moving"], empty, empty, a.static_weight)
        context = encode_context(vae, rgb, coverage).cpu().to(torch.bfloat16)
    else:
        if kind == "moving_splat":
            combined, strong = combined_moving(a, zones, motion, moving_meta)
            if not (strong & (zones["weight"] <= 1)).any():
                raise SystemExit(f"{clip}: moving example adds no high-weight cells; rerun select")
            weight = combined[None, None]
        else:
            weight = example_weight(pair["moving"], zones["high"], zones["zero"], a.static_weight)
            if not np.array_equal(weight[0, 0], zones["weight"]):
                raise SystemExit(f"{clip}: loss weight differs from the zones stage's final weight (selection basis)")
        if not eligible(weight_support(weight[0, 0], a), a):
            raise SystemExit(f"{clip}: combined weight map does not meet the cell and slot thresholds")
        context = probe.encode_3zone_context(vae, rgb, coverage, car_zone, hint, valid).cpu().to(torch.bfloat16)
    if WH == BASE_WH:
        x0 = old["x0"]
    else:
        with torch.no_grad():
            x0 = wan_encode(vae, as_video(pair["target"], vae.device)).cpu().to(torch.bfloat16)
    if tuple(x0.shape) != (1, 16, *latent) or tuple(context.shape) != (1, 96, *latent):
        raise SystemExit(f"{clip}: unexpected latent shapes {tuple(x0.shape)} {tuple(context.shape)}")
    atomic_save({"x0": x0, "context": context, "weight": torch.from_numpy(weight),
                 "meta": dict(meta, hole_augmented=augmented, hint=kind, carft=kind != "old", identity=identity,
                              wh=list(WH), coverage=float(coverage.mean()), moving=float(pair["moving"].mean()),
                              redraw=float(car_zone.mean()), high=float(zones["high"].mean()) if kind != "old" else 0.0,
                              zero=float(zones["zero"].mean()) if kind != "old" else 0.0,
                              hint_valid=float(valid.sum() / max(car_zone.sum(), 1)),
                              static_weight=a.static_weight)}, out)


def stage_cache_check(a):
    """Before training: every selected file is present, loadable, well formed and bound to its current inputs (car
    entries: example_identity; old entries: a symlink to the old cache file); nothing else is in the cache. Writes
    cache_manifest.json (content SHA-256 per file); the trainer binds resume to the same content (--bind-cache-content)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor

    selection = load_selection(a)
    if Path(selection["cache"]).resolve() != a.cache.resolve():
        raise SystemExit(f"selection.json targets {selection['cache']}, not {a.cache}")
    wanted = {f"car_{c['clip']}.pt" for c in selection["car"]} | {f"old_{c}.pt" for c in selection["old"]}
    names = {p.name for p in a.cache.glob("*.pt")}
    if names != wanted:
        raise SystemExit(f"cache differs from selection: missing {sorted(wanted - names)[:3]}, extra "
                         f"{sorted(names - wanted)[:3]}")
    code = encode_code_digest()
    hints = {c["clip"]: c["hint"] for c in selection["car"]}

    def check(name):
        path = a.cache / name
        if name.startswith("old_") and WH == BASE_WH:
            clip = name[4:-3]
            source = Path(os.path.relpath((a.old_cache / f"{clip}.pt").resolve(), a.cache.resolve()))
            if not path.is_symlink() or Path(os.readlink(path)) != source:
                return name, "old entry is not a link to its old cache file", None, None
        payload = path.read_bytes()
        item = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        latent = (5, H // 8, W // 8)
        if tuple(item["x0"].shape) != (1, 16, *latent) or tuple(item["context"].shape) != (1, 96, *latent) or \
                tuple(item["weight"].shape) != (1, 1, *latent):
            return name, "bad shapes", None, None
        if name.startswith("old_") and WH != BASE_WH and \
                item["meta"].get("identity") != example_identity(a, name[4:-3], "old", code):
            return name, "stale: identity differs from the current pair / zones / settings / code", None, None
        strong = None
        if name.startswith("car_"):
            clip = name[4:-3]
            if item["meta"].get("identity") != example_identity(a, clip, hints[clip], code):
                return name, "stale: identity differs from the current pair / zones / mesh / settings / code", None, None
            support = weight_support(item["weight"][0, 0].numpy(), a)
            if not eligible(support, a):
                return name, "weight map fails the cell and slot thresholds", None, None
            strong = support["high_cells"]
        return name, None, hashlib.sha256(payload).hexdigest(), strong

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(check, sorted(wanted)))
    bad = [(name, why) for name, why, _, _ in results if why]
    if bad:
        raise SystemExit(f"{len(bad)} cache entries refused (rerun encode for stale car entries): {bad[:5]}")
    manifest = {name: sha for name, _, sha, _ in results}
    probe.atomic_json(a.root / "cache_manifest.json", {"cache": str(a.cache), "files": manifest,
                                                         "sha256": probe.digest(sorted(manifest.items()))})
    cells = [n for _, _, _, n in results if n is not None]
    print(f"CACHE_OK {len(wanted)} files ({len(selection['car'])} car, {len(selection['old'])} old), every car entry "
          f"bound to its inputs; weight-{a.static_weight} cells per car clip p10/50/90 "
          f"{np.percentile(cells, [10, 50, 90]).round(1).tolist()}; manifest {probe.digest(sorted(manifest.items()))[:16]}",
          flush=True)


def stage_eval_preflight(a):
    """Before an eval render: the probe's exact code. vace_aligned and train_vace_sim must resolve to probe_env/
    (python -P and the eval PYTHONPATH; real_inputs there returns 4 values), and render_digest() must equal the
    render_sha256 of every u3000 arm the report compares against."""
    import torch

    found = {name: probe.module_file(name) for name in ("vace_aligned", "train_vace_sim")}
    wrong = {name: str(path) for name, path in found.items() if path.parent.name != "probe_env"}
    if wrong:
        raise SystemExit(f"eval imports {wrong}, not probe_env/: run with python -P and the eval PYTHONPATH")
    for scene in a.scenes:
        probe.ffgs_inputs(a.ffgs, scene)  # unpacks real_inputs into 4 values
    ours = probe.render_digest()
    for _, arm, _ in PANELS:
        for scene in a.scenes:
            item = torch.load(a.probe_root / "arms" / arm / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
            theirs = item["identity"].get("render_sha256")
            if theirs != ours:
                raise SystemExit(f"render digest {ours[:16]} differs from the probe's {arm} {scene} ({str(theirs)[:16]})")
    print(f"EVAL_PREFLIGHT_OK {', '.join(f'{k}={v}' for k, v in found.items())}; render_sha256 {ours} == the probe's "
          f"u3000 renders", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: report
PANELS = (("u3000", "baseline", "u3000 · baseline (keep everywhere)"),
          ("step", "baseline", "STEP · baseline (keep everywhere)"),
          ("u3000", "c2_u3000_mesh3d", "u3000 · car zone, tinted mesh (C2, before)"),
          ("step", "b1_u3000_splat", "STEP · car zone, splat hint (B1)"),
          ("step", "c2_u3000_mesh3d", "STEP · car zone, tinted mesh (C2)"))
SAME = ("noise_sha256", "seed", "sample_steps", "revision", "control_sha256", "hints_sha256", "redraw_labels",
        "cull_rule", "blend_windows", "hint", "arm", "render_sha256")  # render_sha256: same encoders / sampler code


def load_arm(path, ticks):
    import torch

    if not path.is_file():
        raise SystemExit(f"missing arm render {path}")
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["ticks"].tolist() != list(ticks) or tuple(item["rgb"].shape[1:]) != (3, H, W):
        raise SystemExit(f"{path}: timeline or shape differs from the probe hints")
    return item["rgb"].permute(0, 2, 3, 1).numpy(), item["identity"]


def stage_report(a):
    from realook_composite import paste

    step_root = a.eval_root / f"step-{a.step:05d}"
    checkpoint = a.fit / f"checkpoint-{a.step:05d}.pt"
    checkpoint_sha = probe.sha256_file(checkpoint)
    sprite = dict(np.load(a.sprite))
    out_dir = step_root / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"step": a.step, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha, "scenes": {}}
    for scene in a.scenes:
        _, ticks, _, rgb, coverage = probe.ffgs_inputs(a.ffgs, scene)
        with np.load(a.probe_root / "hints" / f"{scene}.npz") as hint_file:
            compare, car = hint_file["compare"], hint_file["car"]
            if hint_file["ticks"].tolist() != ticks:
                raise SystemExit(f"{scene}: probe hints are off the FF-GS timeline")
        arms, identities = {}, {}
        for source, arm, _ in PANELS:
            root = a.probe_root if source == "u3000" else step_root
            arms[source, arm], identities[source, arm] = load_arm(root / "arms" / arm / f"{scene}_s0.pt", ticks)
        for (source, arm), identity in identities.items():
            want = probe.sha256_file(U3000) if source == "u3000" else checkpoint_sha
            if identity.get("checkpoint_sha256") != want:
                raise SystemExit(f"{scene} {source} {arm}: rendered with another checkpoint")
            _, reference = load_arm(a.probe_root / "arms" / arm / f"{scene}_s0.pt", ticks)  # the probe's u3000 render
            bad = [key for key in SAME if identity.get(key) != reference.get(key)]
            if bad:
                raise SystemExit(f"{scene} {source} {arm}: not like-for-like with the u3000 render ({bad})")
        used = np.flatnonzero(compare)
        first, last = used[0], used[-1]

        def mean_abs(x, y, region):
            total = count = 0
            for i in used:
                m = region[i]
                if m.any():
                    total += float(np.abs(x[i].astype(np.int16) - y[i].astype(np.int16))[m].sum())
                    count += int(m.sum()) * 3
            return round(total / max(count, 1), 3)

        outside = ~car
        new, old = arms["step", "baseline"], arms["u3000", "baseline"]
        metrics["scenes"][scene] = {
            "compared_ticks": int(len(used)),
            "baseline_drift_outside_car": mean_abs(new, old, outside),
            "baseline_drift_inside_car": mean_abs(new, old, car),
            "c2_change_inside_car": mean_abs(arms["step", "c2_u3000_mesh3d"], arms["u3000", "c2_u3000_mesh3d"], car),
            "c2_vs_baseline_outside_car": mean_abs(arms["step", "c2_u3000_mesh3d"], new, outside),
            "b1_vs_baseline_outside_car": mean_abs(arms["step", "b1_u3000_splat"], new, outside)}

        def control(i):
            tile = np.where(coverage[i][..., None], rgb[i], 0).astype(np.uint8)
            tile[probe.outline(car[i])] = (255, 230, 0)
            return tile

        def frame(i):
            tiles = [probe.label_tile(Image.fromarray(control(i)), "FF-GS control + car_mask")]
            tiles += [probe.label_tile(Image.fromarray(paste(arms[source, arm][i], sprite)),
                                       label.replace("STEP", f"step {a.step}")) for source, arm, label in PANELS]
            return np.asarray(probe.with_header(probe.grid(tiles, 3), f"{scene} · t{ticks[i]:04d} · car-redraw "
                                                                       f"fine-tune step {a.step} · {probe.LABEL}"))

        held = frame(first)

        def frames():
            nonlocal held
            for i in range(first, last + 1):
                if compare[i]:
                    held = frame(i)
                yield held

        video = out_dir / f"carft_step{a.step:05d}_{scene}.mp4"
        probe.write_video(frames(), (held.shape[1], held.shape[0]), video)
        stills = [Image.fromarray(frame(i)) for i in probe.busiest(car, compare, 3)]
        sheet = Image.new("RGB", (stills[0].width, sum(s.height for s in stills)))
        for n, still in enumerate(stills):
            sheet.paste(still, (0, n * still.height))
        sheet.save(out_dir / f"carft_step{a.step:05d}_{scene}_frames.jpg", quality=90)
        print(f"VIDEO {video} {metrics['scenes'][scene]}", flush=True)
    probe.atomic_json(out_dir / "metrics.json", metrics)
    print(f"REPORT_OK step {a.step} -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------------------------------- 832 eval (chase)
# The eval camera is the splat chase camera at W x H (mrv.chase_wh: 60 deg HFOV, square pixels, centred; 832x480:
# fx = fy = 720.533, cy = 240), with the native camera-only DrivingForward control of the 832 pilot. Redraw zones are
# the car probe's causal camera-only tracks (runs/realook/car_probe/tracks) projected into that camera; the mesh hint
# is rendered by the same lens-checked MetaDrive pass as the training meshes. Arms per checkpoint step:
#   baseline  fit-warm3e5 u3000, keep everywhere (no car lesson); the pilot's eval-native832-<scene> render is reused
#             when its whole render identity matches, otherwise rendered once and kept under eval/baseline/
#   b1        step N, car zones redrawn from the splat hint      c2  step N, car zones redrawn from the tinted mesh
FFGS832 = Path("runs/realook/native832/ffgs-832x480")
NOISE832 = Path("runs/realook/noise_seed0_832x480.pt")
PILOT832 = Path("runs/realook/native832")
SPRITE832 = Path("runs/realook/native832/sprite_832x480.npz")
EVAL_ARMS = {"baseline": ("u3000", None), "b1": ("step", "splat"), "c2": ("step", "mesh")}
EVAL_LABELS = {"baseline": "u3000 · 832 baseline, no car lesson (keep everywhere)",
               "b1": "STEP · car zone redraw, splat hint (B1)", "c2": "STEP · car zone redraw, tinted mesh (C2)"}


def chase_camera():
    from mrv.chase_wh import chase_cam_to_ego, k_full

    return chase_cam_to_ego(), k_full(WH)


def track_poses(ticks, tick):
    """The probe's tracked boxes of one tick within detector range, standing on the road (its hints used ground
    'zero'), in tracks order (pose index k = instance id in the masks)."""
    return [dict(p, zb=0.0) for p in ticks.get(str(tick), []) if math.hypot(p["x"], p["y"]) <= MAX_RANGE_M]


def load_eval_tracks(a, scene):
    path = a.probe_root / "tracks" / f"{scene}.json"
    record = json.loads(path.read_text())
    if record.get("cull_rule") != probe.CULL_RULE:
        raise SystemExit(f"{path}: not built under the probe's tail-corridor / ego cull rule")
    if sorted(record.get("labels", [])) != sorted(LABELS):
        raise SystemExit(f"{path}: labels {record.get('labels')} != {sorted(LABELS)}")
    return record, probe.sha256_file(path)


def eval_mesh_identity(tracks_sha, renderer):
    return {"tracks_sha256": tracks_sha, "renderer": renderer, "camera": "chase", "wh": list(WH)}


def stage_eval_mesh(a):
    """envs/sim: MetaDrive meshes at the tracked boxes of every tracked tick, through the W x H chase camera."""
    cam_to_ego, k = chase_camera()
    renderer = mesh_renderer_digest()
    todo = []
    for scene in a.scenes:
        record, tracks_sha = load_eval_tracks(a, scene)
        identity = eval_mesh_identity(tracks_sha, renderer)
        out = a.eval_root / "mesh" / f"{scene}.npz"
        if out.exists() and not a.force:
            with np.load(out) as old:
                if probe.read_identity(old) == identity:
                    print(f"EVAL_MESH_SKIP {scene} verified", flush=True)
                    continue
        ticks = sorted(map(int, record["ticks"]))

        def source(record=record, ticks=ticks):
            n = len(ticks)
            return (np.repeat(cam_to_ego[None], n, 0), np.repeat(k[None], n, 0),
                    [track_poses(record["ticks"], t) for t in ticks], {"ticks": np.array(ticks)})
        todo.append((scene, identity, out, source))
    render_meshes(a, todo)


def draw_track_wires(image, poses, ego_to_cam, k):
    draw = ImageDraw.Draw(image)
    for pose in poses:
        cam = to_camera(probe.pose_corners(pose, "detected"), ego_to_cam)
        colour = probe.PALETTE[pose["id"] % len(probe.PALETTE)]
        for i, j in probe.EDGES:
            if cam[i, 2] > NEAR and cam[j, 2] > NEAR:
                (u0, v0), (u1, v1) = pinhole_uv(cam[[i, j]], k)
                if max(abs(u0), abs(u1), abs(v0), abs(v1)) < 4 * W:
                    draw.line([(u0, v0), (u1, v1)], fill=colour, width=2)
    return image


def eval_control(a, scene):
    """The pilot's native camera-only W x H control: (raw timeline, ticks, accepted, rgb, coverage, source record)."""
    from vace_aligned import real_inputs

    raw, rgb, coverage, _, source = real_inputs(a.ffgs832, scene, WH, "native", camera_only=True)
    ticks = raw["ticks"].tolist()
    if ticks != list(range(ticks[0], ticks[0] + len(ticks))):
        raise SystemExit(f"{scene}: expected a contiguous timeline")
    return raw, ticks, (raw["ok"] & ~raw["hard"]).numpy(), rgb, coverage, source


def stage_eval_hints(a):
    """.venv: per eval drive, car redraw zones (tracked boxes, depth-tested, dilated), splat-hint validity and the
    tinted mesh hint (the probe's scene_hints rule on the chase camera), plus an alignment sheet."""
    cam_to_ego, k = chase_camera()
    ego_to_cam = np.linalg.inv(cam_to_ego)
    renderer = mesh_renderer_digest()
    rows = []
    for scene in a.scenes:
        record, tracks_sha = load_eval_tracks(a, scene)
        raw, ticks, selected, rgb, coverage, source = eval_control(a, scene)
        mesh_path = a.eval_root / "mesh" / f"{scene}.npz"
        with np.load(mesh_path) as mesh_file:
            if probe.read_identity(mesh_file) != eval_mesh_identity(tracks_sha, renderer):
                raise SystemExit(f"{mesh_path} is not bound to the current tracks / renderer: rerun eval-mesh")
            mesh = {key: mesh_file[key] for key in ("ticks", "fg", "cov", "lens_error_px")}
        index = {int(t): i for i, t in enumerate(mesh["ticks"])}
        n = len(ticks)
        car = np.zeros((n, H, W), bool)
        mesh_hint = np.zeros((n, H, W, 3), np.uint8)
        mesh_valid = np.zeros((n, H, W), bool)
        state = probe.ColourState()
        fallbacks = 0
        for i, tick in enumerate(ticks):
            poses = track_poses(record["ticks"], tick)
            if not poses:
                continue
            ids, _ = pinhole_instance_map([probe.pose_corners(p, "detected") for p in poses], ego_to_cam, k)
            car[i] = probe.dilate(ids >= 0, a.box_dilate_px)
            near = probe.nearest_ids(ids)
            j = index.get(tick)
            if j is None:
                raise SystemExit(f"{scene} t{tick}: tracked tick without a mesh render")
            visible = (mesh["cov"][j] >= 128) & car[i]
            colours = {}
            for kk, pose in enumerate(poses):
                region = visible & (near == kk)
                if region.any():
                    colours[kk], fallback = state.update(
                        pose["id"], probe.sample_colour(rgb[i], coverage[i], region, a.min_colour_px))
                    fallbacks += fallback
            mesh_hint[i], mesh_valid[i] = probe.tint_mesh(mesh["fg"][j], mesh["cov"][j], near, colours, car[i])
        tracked = np.array([str(t) in record["ticks"] for t in ticks])
        compare = selected & tracked
        if not compare.any():
            raise SystemExit(f"{scene}: no accepted tick has tracks")
        splat_valid = car & coverage
        stats = {"car_px_mean": float(car.mean()), "ticks_with_cars": int(car.any(axis=(1, 2)).sum()),
                 "compared_ticks": int(compare.sum()), "colour_fallbacks": int(fallbacks),
                 "mesh_px_in_car": float(mesh_valid.sum() / max(car.sum(), 1)),
                 "splat_px_in_car": float(splat_valid.sum() / max(car.sum(), 1)),
                 "mesh_lens_error_px": float(mesh["lens_error_px"])}
        probe.atomic_npz(a.eval_root / "hints" / f"{scene}.npz", ticks=np.array(ticks), compare=compare, car=car,
                         splat_valid=splat_valid, mesh_hint=mesh_hint, mesh_valid=mesh_valid)
        probe.atomic_json(a.eval_root / "hints" / f"{scene}.json", {
            "scene": scene, "wh": list(WH), "control": str(a.ffgs832), **source, "tracks_sha256": tracks_sha,
            "mesh_sha256": probe.sha256_file(mesh_path), "box_dilate_px": a.box_dilate_px,
            "min_colour_px": a.min_colour_px, "labels": sorted(LABELS), "stats": stats})
        print(f"EVAL_HINTS {scene} {stats}", flush=True)
        for i in probe.busiest(car, compare, 3):
            poses = track_poses(record["ticks"], ticks[i])
            splat = np.where(coverage[i][..., None], rgb[i], 0).astype(np.uint8)
            wired = draw_track_wires(Image.fromarray(splat.copy()), poses, ego_to_cam, k)
            meshed = splat.copy()
            meshed[mesh_valid[i]] = (.75 * mesh_hint[i][mesh_valid[i]] + .25 * splat[mesh_valid[i]]).astype(np.uint8)
            meshed[probe.outline(car[i])] = YELLOW
            rows += [probe.label_tile(wired, f"{scene} t{ticks[i]:04d} · native {W}x{H} control + tracked boxes"),
                     probe.label_tile(Image.fromarray(meshed), "tinted mesh hint (75%) + redraw zone (yellow)")]
    out = a.eval_root / "report" / "eval_hints_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    probe.with_header(probe.grid(rows, 2), f"{TAG} eval zones · chase {W}x{H} · camera-only tracks").save(out, quality=90)
    print(f"EVAL_HINTS_SHEET {out}", flush=True)


def eval_render_digest():
    return probe.code_digest([stage_eval, eval_contexts, probe.three_zone_video_mask, probe.pack_context,
                              probe.encode_3zone_context, probe.window_plan, probe.pad_frames],
                             ["vace_aligned", "train_vace_sim"], dict(frames=FRAMES, wh=WH))


def eval_contexts(vae, rgb, coverage, hints, hint, pad, count):
    """The probe's joined-window contexts (stride 8, last frame repeated), keep-everywhere or 3-zone."""
    from vace_aligned import encode_context

    rgb, coverage = probe.pad_frames(rgb, pad), probe.pad_frames(coverage, pad)
    if hint is not None:
        car = probe.pad_frames(hints["car"], pad)
        source, valid = ((rgb, probe.pad_frames(hints["splat_valid"], pad)) if hint == "splat" else
                         (probe.pad_frames(hints["mesh_hint"], pad), probe.pad_frames(hints["mesh_valid"], pad)))
    windows = []
    for j in range(count):
        part = slice(8 * j, 8 * j + FRAMES)
        if hint is None:
            windows.append(encode_context(vae, rgb[part], coverage[part]))
        else:
            windows.append(probe.encode_3zone_context(vae, rgb[part], coverage[part], car[part], source[part],
                                                      valid[part]))
    return windows


def pilot_baseline(a, scene, ticks, source, shas):
    """The 832 pilot's u3000 native render of this drive, when it is exactly the baseline we would render now."""
    import torch
    from types import SimpleNamespace
    from vace_aligned import output_identity

    path = a.pilot / f"eval-native832-{scene}" / "rgb" / f"{scene}_s0.pt"
    if not path.is_file():
        return None, "no pilot render"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    want = output_identity(SimpleNamespace(render_wh=WH, control_mode="native", seed=0, sample_steps=a.sample_steps,
                                           checkpoint_sha256=shas["u3000"], revision=probe.REV,
                                           noise_sha256=shas["noise"], blend_windows=True, text_id=None,
                                           stills_only=False), source)
    got = saved.get("render_identity") or {}
    differ = sorted(key for key in set(want) | set(got) if want.get(key) != got.get(key))
    if differ or saved.get("crop_top") != 0 or saved["ticks"].tolist() != ticks or \
            tuple(saved["rgb"].shape) != (len(ticks), 3, H, W):
        return None, f"pilot render differs in {differ or 'crop / timeline / shape'}"
    return saved["rgb"].permute(0, 2, 3, 1).numpy(), str(path)


def stage_eval(a):
    """GPU: arms baseline / b1 / c2 on the eval drives for checkpoint --step, then the side-by-side report."""
    import signal
    from types import SimpleNamespace
    import torch

    probe.check_env()
    checkpoint_path = a.fit / f"checkpoint-{a.step:05d}.pt"
    shas = {"step": probe.sha256_file(checkpoint_path), "u3000": probe.sha256_file(U3000),
            "noise": probe.sha256_file(a.noise832), "render": eval_render_digest()}
    step_root = a.eval_root / f"step-{a.step:05d}"
    bundle = {}

    def load():
        if bundle:
            return bundle
        from peft import LoraConfig
        import train_vace_sim as tvs
        from vace_aligned import FORMAT

        signal.signal(signal.SIGUSR1, tvs.request_stop)
        signal.signal(signal.SIGTERM, tvs.request_stop)
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        weights = {}
        for name, path in (("step", checkpoint_path), ("u3000", U3000)):
            item = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
            found = {key: list(v) if isinstance(v, tuple) else v for key, v in item["identity"].items()}
            want = {"revision": probe.REV, "base": tvs.BASE_REVISION, "frames": FRAMES, "conditioning": FORMAT}
            if name == "step":
                want["size"] = list(WH)
            if any(found.get(key) != value for key, value in want.items()):
                raise SystemExit(f"{path}: identity {found} differs from {want}")
            weights[name] = item["lora"]
        vae = tvs.load_codec(device, dtype, disable_mmap=True)
        torch.manual_seed(0)
        model = tvs.load_transformer(probe.REV, dtype, None, disable_mmap=True).to(device)
        model.requires_grad_(False)
        model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=tvs.TARGET_MODULES))
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if any(set(w) != set(parameters) for w in weights.values()):
            raise SystemExit("LoRA parameters differ from the adapter")
        model.eval()
        loaded = []

        def use(which):
            if not loaded or loaded[-1] != which:
                with torch.no_grad():
                    for name, p in parameters.items():
                        p.copy_(weights[which][name])
                loaded.append(which)
                print(f"LORA {which}", flush=True)

        noise = torch.load(io.BytesIO(a.noise832.read_bytes()), map_location="cpu", weights_only=True).float()
        bundle.update(tvs=tvs, vae=vae, model=model, use=use,
                      text=torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device),
                      sampler=SimpleNamespace(noise=noise, noise_file=a.noise832, seed=0, revision=probe.REV,
                                              sample_steps=a.sample_steps, sixview=False, text_neg=None,
                                              text_region=False, text_zero=None, cfg=1.0))
        return bundle

    for scene in a.scenes:
        raw, ticks, selected, rgb, coverage, source = eval_control(a, scene)
        record = json.loads((a.eval_root / "hints" / f"{scene}.json").read_text())
        if record.get("control_sha256") != source["control_sha256"]:
            raise SystemExit(f"{scene}: eval hints were built from another control; rerun eval-hints")
        with np.load(a.eval_root / "hints" / f"{scene}.npz") as hint_file:
            hints = {key: hint_file[key] for key in hint_file.files}
        if hints["ticks"].tolist() != ticks:
            raise SystemExit(f"{scene}: eval hints are off the control timeline")
        hints_sha = probe.sha256_file(a.eval_root / "hints" / f"{scene}.npz")
        compare = hints["compare"]
        count, pad = probe.window_plan(len(ticks))
        for arm, (lora, hint) in EVAL_ARMS.items():
            identity = {"arm": arm, "lora": lora, "checkpoint_sha256": shas[lora], "noise_sha256": shas["noise"],
                        "control_sha256": source["control_sha256"], "geometry_mode": source["geometry_mode"],
                        "hints_sha256": hints_sha if hint else None, "wh": list(WH), "seed": 0,
                        "sample_steps": a.sample_steps, "revision": probe.REV, "blend_windows": True,
                        "render_sha256": shas["render"]}
            path = (a.eval_root / "baseline" / f"{scene}.pt") if arm == "baseline" else \
                (step_root / "arms" / arm / f"{scene}.pt")
            if path.is_file():
                old = torch.load(path, map_location="cpu", weights_only=True)
                same = {k_: v for k_, v in old["identity"].items() if k_ not in ("render", "render_sha256")}
                if same == {k_: v for k_, v in identity.items() if k_ != "render_sha256"} and \
                        old["identity"].get("render_sha256") in (shas["render"], "pilot"):
                    print(f"EVAL_ARM_SKIP {scene} {arm} verified ({old['identity'].get('render', 'rendered')})",
                          flush=True)
                    continue
                print(f"EVAL_ARM_STALE {scene} {arm}: {path} was made with other inputs or code; re-rendering",
                      flush=True)
            frames, origin = None, "rendered"
            if arm == "baseline":
                frames, why = pilot_baseline(a, scene, ticks, source, shas)
                if frames is not None:
                    origin, identity = why, dict(identity, render_sha256="pilot")
                print(f"EVAL_BASELINE {scene}: {'reusing ' + why if frames is not None else 'rendering (' + why + ')'}",
                      flush=True)
            if frames is None:
                b = load()
                contexts = eval_contexts(b["vae"], rgb, coverage, hints, hint, pad, count)
                b["use"](lora)
                result = b["tvs"].sample_rgb_windows(b["model"], b["vae"], contexts, b["text"], b["sampler"])
                if result is None:
                    raise SystemExit("stopped by signal; nothing written for this arm")
                frames = result[:len(ticks)]
                del contexts
            output = np.ascontiguousarray(frames).copy()
            output[~compare] = 0
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"rgb": torch.from_numpy(output).permute(0, 3, 1, 2).contiguous(), "ticks": raw["ticks"],
                        "identity": dict(identity, render=origin)}, path.with_name(f".{path.name}.partial"))
            path.with_name(f".{path.name}.partial").replace(path)
            print(f"EVAL_ARM_OK {scene} {arm} windows={count} ({origin})", flush=True)
    stage_eval_report(a)


def stage_eval_report(a):
    """Side-by-side MP4 per drive: control + redraw zone | u3000 baseline | step N B1 | step N C2 (our car pasted)."""
    import torch
    from realook_composite import paste

    step_root = a.eval_root / f"step-{a.step:05d}"
    checkpoint_sha = probe.sha256_file(a.fit / f"checkpoint-{a.step:05d}.pt")
    sprite = dict(np.load(a.sprite832))
    out_dir = step_root / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"step": a.step, "checkpoint_sha256": checkpoint_sha, "wh": list(WH), "scenes": {}}
    for scene in a.scenes:
        _, ticks, _, rgb, coverage, _ = eval_control(a, scene)
        with np.load(a.eval_root / "hints" / f"{scene}.npz") as hint_file:
            compare, car = hint_file["compare"], hint_file["car"]
        arms = {}
        for arm in EVAL_ARMS:
            path = (a.eval_root / "baseline" / f"{scene}.pt") if arm == "baseline" else \
                (step_root / "arms" / arm / f"{scene}.pt")
            item = torch.load(path, map_location="cpu", weights_only=True)
            want = checkpoint_sha if EVAL_ARMS[arm][0] == "step" else probe.sha256_file(U3000)
            if item["identity"]["checkpoint_sha256"] != want or item["ticks"].tolist() != ticks:
                raise SystemExit(f"{path}: wrong checkpoint or timeline")
            arms[arm] = item["rgb"].permute(0, 2, 3, 1).numpy()
        used = np.flatnonzero(compare)

        def mean_abs(x, y, region):
            total = count = 0
            for i in used:
                m = region[i]
                if m.any():
                    total += float(np.abs(x[i].astype(np.int16) - y[i].astype(np.int16))[m].sum())
                    count += int(m.sum()) * 3
            return round(total / max(count, 1), 3)

        metrics["scenes"][scene] = {
            "compared_ticks": int(len(used)),
            **{f"{arm}_vs_baseline_{where}": mean_abs(arms[arm], arms["baseline"], region)
               for arm in ("b1", "c2") for where, region in (("inside_car", car), ("outside_car", ~car))}}

        def frame(i):
            control = np.where(coverage[i][..., None], rgb[i], 0).astype(np.uint8)
            control[probe.outline(car[i])] = (255, 230, 0)
            tiles = [probe.label_tile(Image.fromarray(control), f"native {W}x{H} splat control + car redraw zone")]
            tiles += [probe.label_tile(Image.fromarray(paste(arms[arm][i], sprite)),
                                       EVAL_LABELS[arm].replace("STEP", f"step {a.step}")) for arm in EVAL_ARMS]
            return np.asarray(probe.with_header(probe.grid(tiles, 2), f"{scene} · t{ticks[i]:04d} · {TAG} car-redraw "
                                                f"fine-tune step {a.step} · {W}x{H} · camera-only tracks"))

        held = frame(used[0])

        def frames():
            nonlocal held
            for i in range(used[0], used[-1] + 1):
                if compare[i]:
                    held = frame(i)
                yield held

        video = out_dir / f"{TAG}_step{a.step:05d}_{scene}.mp4"
        probe.write_video(frames(), (held.shape[1], held.shape[0]), video)
        stills = [Image.fromarray(frame(i)) for i in probe.busiest(car, compare, 3)]
        sheet = Image.new("RGB", (stills[0].width, sum(s_.height for s_ in stills)))
        for n, still in enumerate(stills):
            sheet.paste(still, (0, n * still.height))
        sheet.save(out_dir / f"{TAG}_step{a.step:05d}_{scene}_frames.jpg", quality=90)
        print(f"VIDEO {video} {metrics['scenes'][scene]}", flush=True)
    probe.atomic_json(out_dir / "metrics.json", metrics)
    print(f"REPORT_OK step {a.step} -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------------------------------- self-test 832
def self_test_832():
    """MRV_CARFT_WH=832x480: crop geometry, pair-grid upscale, chase camera, packer and weights on the 832 grid."""
    from mrv.chase_wh import chase_cam_to_ego, k_full, splat_project

    assert WH == (832, 480), "run with MRV_CARFT_WH=832x480"
    rng = np.random.default_rng(1)
    box, scale = photo_box(1600, 900)
    assert np.allclose(box, (20, 0, 1580, 900)) and abs(scale - 8 / 15) < 1e-12, (box, scale)
    assert np.allclose(pair_box(), (6.4, 0, 505.6, 288)) and abs(LINEAR - 5 / 3) < 1e-9
    assert SLOT_MIN_CELLS == 11 and (probe.W, probe.H) == (832, 480)
    # A 3D point lands where the crop maps it, whichever way we get to the 832 grid.
    k_full_res = np.array([[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]])
    cam = rng.uniform([-10, -3, 5], [10, 3, 60], (500, 3))
    uv_full = pinhole_uv(cam, k_full_res)
    uv832 = pinhole_uv(cam, scaled_intrinsic(k_full_res, 1600, 900))
    assert np.abs(uv832 - (uv_full - [20, 0]) * 8 / 15).max() < 1e-9
    uv512 = pinhole_uv(cam, k_full_res * np.array([[.32], [.32], [1]]))
    assert np.abs(uv832 - (uv512 - [6.4, 0]) * LINEAR).max() < 1e-9
    # to_train_grid moves a bright dot in the pair grid to the same 832 pixel (continuous coords, pixel centres).
    for (u, v) in ((100.5, 50.5), (300.5, 200.5), (480.5, 260.5)):
        frame = np.zeros((1, 288, 512), np.uint8)
        frame[0, int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3] = 255
        up = to_train_grid(frame, "alpha")[0].astype(float)
        yy, xx = np.mgrid[0:H, 0:W] + .5
        got = ((xx * up).sum() / up.sum(), (yy * up).sum() / up.sum())
        want = ((u - 6.4) * LINEAR, v * LINEAR)
        assert abs(got[0] - want[0]) < .3 and abs(got[1] - want[1]) < .3, (got, want)
        mask = to_train_grid(frame > 0, "mask")[0]
        assert mask.any() and abs(np.argwhere(mask).mean(0)[1] + .5 - want[0]) < 1.0
    rgb = rng.integers(0, 256, (FRAMES, 288, 512, 3), dtype=np.uint8)
    assert to_train_grid(rgb, "rgb").shape == (FRAMES, H, W, 3)
    # Chase camera: our pinhole raster at 832 == mrv.chase_wh == the probe's projection with the 832 constants.
    chase, k = chase_cam_to_ego(), k_full(WH)
    assert np.allclose(k, [[720.5331, 0, 416], [0, 720.5331, 240], [0, 0, 1]], atol=1e-3)
    points = np.stack([rng.uniform(3, 50, 300), rng.uniform(-8, 8, 300), rng.uniform(0, 2, 300)], 1)
    ours = pinhole_uv(to_camera(points, np.linalg.inv(chase)), k)
    assert np.abs(ours - splat_project(points, WH)).max() < 1e-6
    assert np.abs(ours - probe.chase_project_np(points)[0]).max() < 1e-6
    lead = dict(x=12.0, y=0.5, yaw=.2, w=1.9, l=4.5, h=1.5, zb=0.0)
    ids, _ = pinhole_instance_map([probe.pose_corners(lead, "detected")], np.linalg.inv(chase), k)
    import cv2
    hull = np.zeros((H, W), np.uint8)
    corner_uv = pinhole_uv(to_camera(probe.pose_corners(lead, "detected"), np.linalg.inv(chase)), k)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(corner_uv - .5).astype(np.int32)), 1)
    iou = ((ids == 0) & (hull > 0)).sum() / ((ids == 0) | (hull > 0)).sum()
    assert iou > .95, iou
    # Mesh camera at 832 (photo crop camera and chase camera): Panda basis + lens + crop == pinhole.
    cam_to_ego = np.eye(4)
    cam_to_ego[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    cam_to_ego[:3, 3] = (1.7, 0.0, 1.5)
    for c2e, kk in ((cam_to_ego, scaled_intrinsic(k_full_res, 1600, 900)), (chase, k)):
        world = np.stack([rng.uniform(5, 50, 300), rng.uniform(-10, 10, 300), rng.uniform(0, 3, 300)], 1)
        uv_mesh, _ = emulate_mesh_camera(world, c2e, kk)
        assert np.abs(uv_mesh - pinhole_uv(to_camera(world, np.linalg.inv(c2e)), kk)).max() <= .5 / SCALE + 1e-9
    # Packer at 832: no car == encode_context; weights on the 5x60x104 grid.
    import torch
    import torch.nn.functional as F
    from types import SimpleNamespace
    from vace_aligned import encode_context

    class PoolVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(z_dim=16, latents_mean=[0.0] * 16, latents_std=[1.0] * 16)

        def encode(self, video):
            frames = torch.cat([video[:, :, :1], video[:, :, 1:].reshape(1, 3, 4, 4, H, W).mean(3)], 2)
            latent = F.avg_pool3d(frames, (1, 8, 8)).repeat(1, 6, 1, 1, 1)[:, :16]
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    pair = {"rgb": to_train_grid(rgb, "rgb"),
            "alpha": to_train_grid(np.where(rng.random((FRAMES, 288, 512)) < .7, 200, 3).astype(np.uint8), "alpha"),
            "chase_alpha": to_train_grid(np.full((FRAMES, 288, 512), 255, np.uint8), "alpha")}
    zones = {"car": np.zeros((FRAMES, H, W), bool)}
    rgb8, coverage, car, hint, valid = example_inputs(pair, zones, None, "splat", True, 80)
    base = encode_context(PoolVAE(), rgb8, coverage)
    assert base.shape == (1, 96, 5, 60, 104)
    assert torch.equal(base, probe.encode_3zone_context(PoolVAE(), rgb8, coverage, car, hint, valid))
    moving = np.zeros((FRAMES, H, W), bool)
    moving[2, 100:140, 300:360] = True
    high = np.zeros_like(moving)
    high[:, 40:80, 40:120] = True
    w = example_weight(moving, high, np.zeros_like(moving), 2.5)
    assert w.shape == (1, 1, 5, 60, 104) and (w[0, 0, :, 5:10, 5:15] == 2.5).all() and (w[0, 0, 1, 13:17, 38:45] == 0).all()
    print(f"SELF_TEST_832_OK crop (20, 0, 1580, 900) x8/15 == pair-grid (6.4, 0, 505.6, 288) x5/3, upscale lands dots "
          f"within 0.3 px, chase pinhole == chase_wh == probe at 832, raster IoU {iou:.3f}, mesh camera within "
          f"{.5 / SCALE} px, packer and weights on 5x60x104", flush=True)


# ---------------------------------------------------------------------------------------------------- self-test
def self_test():
    import ast
    import inspect

    rng = np.random.default_rng(0)
    notes = []

    # Constants and copied helpers equal their sources.
    def source_of(path, name):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(path.read_text(), node)
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                return ast.literal_eval(node.value)
        raise AssertionError(f"{name} not in {path}")

    scripts = Path(probe.module_file("realook_car_probe")).parent
    pairs_src = scripts / "realook_pairs.py" if (scripts / "realook_pairs.py").exists() else ROOT / "scripts" / "realook_pairs.py"
    encode_src = scripts / "realook_encode.py" if (scripts / "realook_encode.py").exists() else ROOT / "scripts" / "realook_encode.py"
    def body(code):
        node = ast.parse(code).body[0]
        if isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant):
            node.body = node.body[1:]  # docstring
        return ast.dump(node)

    assert body(inspect.getsource(series)) == body(source_of(pairs_src, "series")), "series differs from realook_pairs"
    assert source_of(encode_src, "KEEP") == KEEP
    assert "> .2 or np.isnan(speed)" in pairs_src.read_text() and STATIC_SPEED == .2
    assert set(LABELS) == {"car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian"}
    assert all(CATEGORY[c] in LABELS for c in CATEGORY if c.startswith(("vehicle.car", "vehicle.bus", "human.")))

    # A nuScenes-like front camera: 1266 px focal at 1600 px, principal point off centre.
    k = scaled_intrinsic([[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]], 1600, 900)
    cam_to_ego = np.eye(4)
    cam_to_ego[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # cam z = ego x, cam x = -ego y
    yaw_tilt = math.radians(1.5)
    tilt = np.array([[math.cos(yaw_tilt), -math.sin(yaw_tilt), 0], [math.sin(yaw_tilt), math.cos(yaw_tilt), 0], [0, 0, 1]])
    cam_to_ego[:3, :3] = tilt @ cam_to_ego[:3, :3]
    cam_to_ego[:3, 3] = (1.70, 0.02, 1.51)
    ego_to_cam = np.linalg.inv(cam_to_ego)

    # Pose from a global box: corners equal the devkit's (no roll / pitch), any ego pose.
    world_to_ego = np.linalg.inv(transform([math.cos(.35), 0, 0, math.sin(.35)], [400.0, 1200.0, 0.0]))
    yaw_world = 1.1
    rot = np.array([[math.cos(yaw_world), -math.sin(yaw_world), 0], [math.sin(yaw_world), math.cos(yaw_world), 0], [0, 0, 1]])
    center, wlh = np.array([410.0, 1212.0, .8]), (1.9, 4.6, 1.6)
    pose = ego_pose_of(center, rot, wlh, world_to_ego)
    corners_world = center + (rot @ (np.array([[sx * wlh[1] / 2, sy * wlh[0] / 2, sz * wlh[2] / 2]
                                               for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]).T)).T
    corners_ego = corners_world @ world_to_ego[:3, :3].T + world_to_ego[:3, 3]
    ours = probe.pose_corners(pose, "detected")
    assert all(np.abs(corners_ego - p).sum(1).min() < 1e-6 for p in ours), "pose corners differ from the box"
    try:
        from nuscenes.utils.data_classes import Box
        from pyquaternion import Quaternion
    except ImportError as error:
        notes.append(f"devkit Box check skipped ({error})")
    else:
        box = Box(center, wlh, Quaternion(axis=[0, 0, 1], angle=yaw_world))
        devkit = box.corners().T @ world_to_ego[:3, :3].T + world_to_ego[:3, 3]
        assert all(np.abs(devkit - p).sum(1).min() < 1e-6 for p in ours), "pose corners differ from Box.corners()"
        assert np.abs(ego_pose_of(box.center, box.orientation.rotation_matrix, box.wlh, world_to_ego)["yaw"]
                      - pose["yaw"]) < 1e-9

    # Pinhole box raster: depth-tested, near-clipped, equal to the convex hull of a fully visible box.
    try:
        from mrv import carmap  # noqa: F401  (needs torch)
    except ImportError as error:
        notes.append(f"pinhole raster checks skipped ({error})")
    else:
        import cv2

        lead = dict(x=12.0, y=0.5, yaw=.2, w=1.9, l=4.5, h=1.5, zb=0.0)
        truck = dict(x=22.0, y=0.0, yaw=0.0, w=2.5, l=10.0, h=3.4, zb=0.0)
        ids, _ = pinhole_instance_map([probe.pose_corners(p, "detected") for p in (truck, lead)], ego_to_cam, k)
        cam = to_camera(probe.pose_corners(lead, "detected"), ego_to_cam)
        hull = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(pinhole_uv(cam, k) - .5).astype(np.int32)), 1)
        iou = ((ids == 1) & (hull > 0)).sum() / ((ids == 1) | (hull > 0)).sum()
        assert iou > .95, f"lead-car raster vs convex hull IoU {iou:.3f}"
        centre_uv = np.rint(pinhole_uv(to_camera(np.array([[lead["x"] - 2.25, lead["y"], .75]]), ego_to_cam), k)[0]).astype(int)
        assert ids[centre_uv[1], centre_uv[0]] == 1, "the nearer car must own its pixels"
        assert (ids == 0).any(), "the truck must stay visible around the car"
        behind, _ = pinhole_instance_map([probe.pose_corners(dict(lead, x=-8.0), "detected")], ego_to_cam, k)
        assert not (behind >= 0).any(), "a box behind the camera must not be drawn"
        beside, _ = pinhole_instance_map([probe.pose_corners(dict(lead, x=2.5, y=-2.2), "detected")], ego_to_cam, k)
        assert (beside >= 0).any() and (beside >= 0).mean() < .9, "a box across the near plane is clipped, not exploded"
        good = dict(static=True, bracketed=True, visibility=4, lidar_pts=60)
        ped = dict(w=.6, l=.7, h=1.75, zb=0.0, yaw=0.0)
        poses = [dict(lead, label="car", **good),                                                    # 0 target
                 dict(truck, label="truck", **dict(good, static=False)),                              # 1 moving
                 dict(lead, x=30.0, y=-3.0, label="car", **dict(good, visibility=1)),                 # 2 hidden (all cams)
                 dict(lead, x=25.0, y=-7.0, label="car", **dict(good, lidar_pts=2)),                  # 3 no lidar
                 dict(ped, x=14.0, y=5.0, label="pedestrian", **dict(good, bracketed=False)),         # 4 new track
                 dict(lead, x=20.0, y=-4.0, label="car", **good),                                     # 5 behind a wall
                 dict(ped, x=16.0, y=3.0, label="pedestrian", **good),                                # 6 target
                 dict(lead, x=12.0, y=-6.5, yaw=0.0, label="car", **good)]                            # 7 at the edge

        def fill(pose, n):  # sweep points inside a box, above the ground cut
            along = rng.uniform(-pose["l"] / 2, pose["l"] / 2, n)
            across = rng.uniform(-pose["w"] / 2, pose["w"] / 2, n)
            c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
            return np.stack([pose["x"] + c * along - s * across, pose["y"] + s * along + c * across,
                             pose["zb"] + rng.uniform(.4, pose["h"], n)], 1)

        wall = np.stack([np.full(300, 15.0), rng.uniform(-5.5, -2.6, 300), rng.uniform(.2, 1.8, 300)], 1)
        lidar = np.concatenate([fill(p, 40) for p in poses] + [wall])
        frame_ids, car, high_veh, high_ped, zero = clip_frame_zones(poses, ego_to_cam, k, 5.0, lidar)
        why = {i: gate_failures(p) for i, p in enumerate(poses)}
        assert why[0] == [] and why[6] == [], why
        assert why[1][0] == "moving" and "vis" in why[2] and "pts" in why[3] and why[4] == ["bracket"], why
        assert why[5] == ["occluded"] and poses[5]["occluders"] > 50 and poses[5]["front_pts"] >= MIN_FRONT_PTS, why
        assert "frame" in why[7] and 0 < poses[7]["in_image"] < MIN_IN_IMAGE, poses[7]
        assert high_veh.sum() > (frame_ids == 0).sum() and not (high_veh & ~probe.dilate(frame_ids == 0, 5)).any()
        assert high_ped.any() and not (high_ped & ~probe.dilate(frame_ids == 6, 5)).any()
        assert zero.any() and (car >= (high_veh | high_ped | zero)).all() and car.sum() > (frame_ids >= 0).sum()
        assert (frame_ids == 3).any() and not ((high_veh | high_ped) & (frame_ids == 3)).any()
        assert (frame_ids == 5).any() and not ((high_veh | high_ped) & (frame_ids == 5)).any(), "walled-off car"
        no_sweep = [dict(p) for p in poses]
        _, _, v_none, p_none, z_none = clip_frame_zones(no_sweep, ego_to_cam, k, 5.0, None)
        assert not v_none.any() and not p_none.any() and z_none.any(), "no sweep -> no evidence -> weight 0 only"
        empty = [dict(lead, label="car", **good)]
        clip_frame_zones(empty, ego_to_cam, k, 5.0, wall[:0])
        assert gate_failures(empty[0]) == ["front_pts", "occluded"], "an empty box (no returns) is not a target"

        # Bracketing (devkit get_boxes off keyframes): a fake devkit with keyframes S0 (t=0) and S1 (t=0.5 s).
        try:
            from nuscenes.utils.data_classes import Box
            from pyquaternion import Quaternion
            import path3_mesh_control  # noqa: F401
        except ImportError as error:
            notes.append(f"bracketing check skipped ({error})")
        else:
            class FakeNusc:
                def __init__(self):
                    ann = lambda token, sample, inst, vis, pts, x: dict(
                        token=token, sample_token=sample, instance_token=inst, visibility_token=str(vis),
                        num_lidar_pts=pts, translation=[x, 0.0, .8], size=[1.9, 4.5, 1.5], rotation=[1, 0, 0, 0],
                        category_name="vehicle.car")
                    self.t = {"sample": {"S0": dict(token="S0", timestamp=0, prev="", anns=["a0"]),
                                         "S1": dict(token="S1", timestamp=500000, prev="S0", anns=["a1", "b1"])},
                              "sample_annotation": {"a0": ann("a0", "S0", "A", 2, 9, 10.0),
                                                    "a1": ann("a1", "S1", "A", 4, 30, 10.0),
                                                    "b1": ann("b1", "S1", "B", 4, 30, 15.0)},
                              "ego_pose": {"e": dict(rotation=[1, 0, 0, 0], translation=[0, 0, 0])}}

                def get(self, table, token):
                    return self.t[table][token]

                def get_boxes(self, token):
                    sample = self.t["sample"][self.sd[token]["sample_token"]]
                    return [Box(a["translation"], a["size"], Quaternion(a["rotation"]), name=a["category_name"],
                                token=a["token"]) for a in (self.t["sample_annotation"][t] for t in sample["anns"])]

                def box_velocity(self, token):
                    return np.zeros(3)

            fake = FakeNusc()
            fake.sd = {"key": dict(token="key", sample_token="S1", is_key_frame=True, timestamp=500000, ego_pose_token="e"),
                       "mid": dict(token="mid", sample_token="S1", is_key_frame=False, timestamp=250000, ego_pose_token="e"),
                       "late": dict(token="late", sample_token="S1", is_key_frame=False, timestamp=580000,
                                    ego_pose_token="e")}
            got = {name: {p["instance"]: p for p in frame_boxes(fake, sd, cam_to_ego)} for name, sd in fake.sd.items()}
            assert got["key"]["A"]["bracketed"] and got["key"]["B"]["bracketed"] and got["key"]["A"]["visibility"] == 4
            assert got["mid"]["A"]["bracketed"] and not got["mid"]["B"]["bracketed"], "a new track is not bracketed"
            assert (got["mid"]["A"]["visibility"], got["mid"]["A"]["lidar_pts"]) == (2, 9), "min over both keyframes"
            assert (got["mid"]["A"]["visibility_next"], got["mid"]["A"]["lidar_pts_next"]) == (4, 30)
            assert not any(p["bracketed"] for p in got["late"].values()), "a frame after the last keyframe is frozen"

    # Mesh camera: Panda basis + symmetric lens + crop == the pinhole projection the zones use.
    points = np.stack([rng.uniform(5, 50, 400), rng.uniform(-10, 10, 400), rng.uniform(-.5, 3, 400)], 1)
    uv_mesh, depth = emulate_mesh_camera(points, cam_to_ego, k)
    cam = to_camera(points, ego_to_cam)
    assert np.abs(depth - cam[:, 2]).max() < 1e-9
    assert np.abs(uv_mesh - pinhole_uv(cam, k)).max() <= .5 / SCALE + 1e-9, "mesh camera crop is off the pinhole"
    rows, _ = panda_camera_rows(cam_to_ego)
    assert np.allclose(rows @ rows.T, np.eye(3)) and np.linalg.det(rows) > 0, "Panda camera basis must be a rotation"
    try:
        render_window(scaled_intrinsic([[1266.4, 0, 1000.0], [0, 1266.4, 491.5], [0, 0, 1]], 1600, 900))
        raise AssertionError("a principal point far off centre must be refused")
    except ValueError:
        pass

    # Weights: no zones == the old latent_weight; static cells up-weighted; moving and weight-0 zones win.
    moving = np.zeros((FRAMES, H, W), bool)
    moving[3, 100:140, 300:360] = True
    high = np.zeros_like(moving)
    high[:, 40:80, 40:120] = True
    high[3, 100:120, 320:340] = True                                       # overlaps the moving road user (slot 1)
    zero = np.zeros_like(moving)
    zero[16, 200:216, 400:420] = True
    empty = np.zeros_like(moving)
    w0 = example_weight(moving, empty, empty, 2.5)
    try:
        from realook_encode import latent_weight
    except ImportError as error:
        notes.append(f"latent_weight equivalence skipped ({error})")
    else:
        assert np.array_equal(w0, latent_weight(moving).float().numpy()), "no zones must equal realook_encode weights"
    w = example_weight(moving, high, zero, 2.5)
    assert w.shape == (1, 1, 5, 36, 64) and w.dtype == np.float32
    # latent slots: 0 = frame 0, 1 = frames 1-4, 2 = frames 5-8, 3 = frames 9-12, 4 = frames 13-16
    assert (w[0, 0, :, 5:10, 5:15] == 2.5).all(), "static zone cells are up-weighted in every slot"
    assert (w[0, 0, 1, 12:18, 37:45] == 0).all(), "moving road users win over a static zone in the same cell"
    assert (w[0, 0, 2, 12:18, 37:45] == 1).all() and (w[0, 0, 4, 25:27, 50:53] == 0).all()
    assert (w[0, 0, 3, 25:27, 50:53] == 1).all() and (w[0, 0, :, 30:, :30] == 1).all()
    assert (w0 == np.where(latent_cells(moving), 0, 1)[None, None]).all()

    # 3-zone packing == inference packing (probe.encode_3zone_context) and == vace_aligned.encode_context without cars.
    try:
        import torch
        import torch.nn.functional as F
        from types import SimpleNamespace
        from diffusers import WanVACEPipeline
    except ImportError as error:
        notes.append(f"packing equivalence skipped ({error})")
    else:
        class PoolVAE:
            """Linear stand-in for the Wan VAE (as the probe's self-test): latent cell = mean of its pixels."""
            device = torch.device("cpu")
            dtype = torch.float32
            config = SimpleNamespace(z_dim=16, latents_mean=[0.0] * 16, latents_std=[1.0] * 16)

            def encode(self, video):
                frames = torch.cat([video[:, :, :1], video[:, :, 1:].reshape(1, 3, 4, 4, H, W).mean(3)], 2)
                latent = F.avg_pool3d(frames, (1, 8, 8)).repeat(1, 6, 1, 1, 1)[:, :16]
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        from vace_aligned import encode_context
        pair = {"rgb": rng.integers(170, 256, (FRAMES, H, W, 3), dtype=np.uint8),
                "alpha": np.where(rng.random((FRAMES, H, W)) < .7, 200, 3).astype(np.uint8),
                "chase_alpha": np.where(rng.random((FRAMES, H, W)) < .8, 255, 0).astype(np.uint8)}
        pair["alpha"][:, :, 256:] = 0
        zones = {"car": np.zeros((FRAMES, H, W), bool)}
        for augmented in (False, True):
            rgb, coverage, car, hint, valid = example_inputs(pair, zones, None, "splat", augmented, 30)
            assert np.array_equal(coverage, (pair["alpha"] >= KEEP) & ((pair["chase_alpha"] >= KEEP) | (not augmented)))
            base = encode_context(PoolVAE(), rgb, coverage)
            ours = probe.encode_3zone_context(PoolVAE(), rgb, coverage, car, hint, valid)
            assert torch.equal(base, ours), "no redraw zone must reproduce the old training/inference context exactly"
            # encode_check (the encode stage's first-clip gate): exact on CPU; with CUDA's scalar division a * (1 / b)
            # the inputs move by <= 1 float32 ULP and pass the tolerance; a real pixel change is refused.
            assert encode_check(PoolVAE(), encode_context, rgb, coverage, base.to(torch.bfloat16)) == 0

            def cuda_like(vae, rgb, coverage, offset=0.0):  # encode_context's body with CUDA's division by a scalar
                video = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float().mul_(torch.tensor(1 / 127.5)).sub_(1)
                mask = torch.from_numpy(~coverage)[None, None].float()
                video.masked_fill_(mask.bool(), 0).add_(offset)
                codec = SimpleNamespace(vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
                                        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))))
                latents = WanVACEPipeline.prepare_video_latents(codec, video, mask, reference_images=[[]], device=vae.device)
                packed = WanVACEPipeline.prepare_masks(codec, mask, reference_images=[[]]).to(latents)
                return torch.cat((latents, packed), dim=1)

            assert encode_check(PoolVAE(), cuda_like, rgb, coverage, base.to(torch.bfloat16)) > 0
            try:
                encode_check(PoolVAE(), lambda v, r, c: cuda_like(v, r, c, 1e-3), rgb, coverage, base.to(torch.bfloat16))
            except SystemExit as refusal:
                assert "pixels differ" in str(refusal), refusal
            else:
                raise AssertionError("encode_check accepted pixels moved by 1e-3")
        zones["car"][:, 64:128, 128:192] = True                            # a car over splat
        zones["car"][:, 64:128, 320:384] = True                            # a car over a hole
        rgb, coverage, car, hint, valid = example_inputs(pair, zones, None, "splat", False, 30)
        assert np.array_equal(valid, car & coverage)
        context = probe.encode_3zone_context(PoolVAE(), rgb, coverage, car, hint, valid)
        cell = lambda z: torch.from_numpy(z[0].reshape(36, 8, 64, 8).all(axis=(1, 3)))
        keep, hole, redraw = cell(coverage & ~car), cell(~coverage & ~car), cell(car & coverage)
        assert (context[0, 32:][:, :, cell(car)] == 1).all() and (context[0, 32:][:, :, keep] == 0).all()
        assert (context[0, 16:32][:, :, redraw] > 0).all() and (context[0, 16:32][:, :, keep | hole] == 0).all()
        assert (context[0, :16][:, :, cell(car)] == 0).all() and (context[0, :16][:, :, keep] > 0).all()
        # Mesh hint: tinted from the splat colour of the car, only on mesh pixels inside the redraw zone.
        zones = {"car": np.zeros((FRAMES, H, W), bool), "ids": np.full((FRAMES, H, W), -1, np.int16),
                 "poses": np.array(json.dumps([[{"instance": "a"}]] * FRAMES))}
        zones["ids"][:, 60:120, 100:220] = 0
        zones["car"][:, 55:125, 95:225] = True
        dark = dict(pair, rgb=np.full((FRAMES, H, W, 3), 200, np.uint8), alpha=np.full((FRAMES, H, W), 255, np.uint8))
        dark["rgb"][:, 60:120, 100:220] = (25, 25, 30)
        mesh = {"fg": np.full((FRAMES, H, W, 3), 150, np.uint8), "cov": np.zeros((FRAMES, H, W), np.uint8)}
        mesh["cov"][:, 62:118, 105:215] = 255
        rgb, coverage, car, hint, valid = example_inputs(dark, zones, mesh, "mesh", False, 30)
        assert valid.any() and not (valid & ~car).any() and not valid[:, :62].any()
        assert probe.luma(hint[valid]).max() < 40, "a dark car must give a dark mesh hint"
        context = probe.encode_3zone_context(PoolVAE(), rgb, coverage, car, hint, valid)
        assert torch.isfinite(context).all()

    # Selection: deterministic, about half mesh, old share as asked.
    class Args:
        seed, min_high_cells, min_high_slots, mesh_share, old_share = 0, 48, 3, .5, .5
    stats = [{"clip": f"scene-{n:04d}_000", "high_cells": (n * 7) % 120, "high_slots": n % 6} for n in range(400)]
    stats[5]["error"] = "refused"
    car, old = choose(stats, [s["clip"] for s in stats], Args)
    assert choose(stats, [s["clip"] for s in stats], Args) == (car, old)
    assert len(old) == len(car) == sum(s["high_cells"] >= 48 and s["high_slots"] >= 3 and "error" not in s for s in stats)
    assert not {c for c, _ in car} & {s["clip"] for s in stats if s["high_cells"] < 48}, "zero-support clips dropped"
    assert .4 < sum(h == "mesh" for _, h in car) / len(car) < .6
    print("SELF_TEST_OK carft: copied helpers == realook_pairs / realook_encode, GT box pose == devkit corners, "
          "pinhole raster (hull IoU, occlusion, near clip), zones + gates (bracketing, target-view lidar, occluder wall, edge), mesh camera == pinhole within "
          f"{.5 / SCALE} px, weights (== latent_weight without zones), 3-zone packing == encode_context without cars (encode_check: exact on CPU, CUDA scalar division "
          f"within tolerance, moved pixels refused) and "
          f"== the probe packer with cars, mesh tint, selection{' | notes: ' + '; '.join(notes) if notes else ''}",
          flush=True)


# ---------------------------------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("self-test", "self-test-832", "zones", "select", "sheet", "mesh", "mesh-sheet",
                                     "encode", "cache-check", "eval-preflight", "report", "eval-mesh", "eval-hints",
                                     "eval", "eval-report"))
    p.add_argument("--root", type=Path)
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--old-cache", type=Path, default=Path("runs/realook/cache"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--moving-examples", type=Path,
                   help="832 only: moving-warp NPZ directory; uses separate prep and cache roots by default")
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, default=0, help="zones: only a deterministic sample of N clips")
    p.add_argument("--force", action="store_true")
    p.add_argument("--box-dilate-px", type=float, default=round(5.0 * LINEAR, 2),
                   help="== the probe default (5 px at 512x288), scaled with the picture")
    p.add_argument("--max-photo-error", type=float, default=2.0, help="mean |resized devkit photo - pair target| /255")
    p.add_argument("--max-refused", type=int, default=20)
    p.add_argument("--min-frame-share", type=float, default=.004, help="legacy stat only (the cancelled rule's frame test)")
    p.add_argument("--min-high-cells", type=int, default=round(48 * AREA),
                   help="car clip: weight-2.5 latent cells (48 of 5x36x64 at 512x288, scaled by picture area) "
                        "surviving the moving / weight-0 precedence")
    p.add_argument("--min-high-slots", type=int, default=3, help=f"car clip: latent slots (of 5) with >= {SLOT_MIN_CELLS} of them")
    p.add_argument("--mesh-share", type=float, default=.5, help="share of car clips with the mesh hint (else splat)")
    p.add_argument("--old-share", type=float, default=.5, help="share of old unchanged pairs in the training cache")
    p.add_argument("--static-weight", type=float, default=2.5)
    p.add_argument("--min-colour-px", type=int, default=round(30 * AREA),
                   help="== the probe default (30 px at 512x288), scaled by picture area")
    p.add_argument("--max-lens-error", type=float, default=1.0)
    p.add_argument("--sheet-rows", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--step", type=int, help="report: fine-tune step")
    p.add_argument("--fit", type=Path, default=Path(f"runs/realook/fit-{TAG}"))
    p.add_argument("--eval-root", type=Path, default=Path(f"runs/realook/{TAG}/eval"))
    p.add_argument("--probe-root", type=Path, default=PROBE_ROOT)
    p.add_argument("--ffgs", type=Path, default=probe.FFGS)
    p.add_argument("--sprite", type=Path, default=probe.SPRITE)
    p.add_argument("--scenes", nargs="+", default=list(probe.SCENES))
    p.add_argument("--ffgs832", type=Path, default=FFGS832)
    p.add_argument("--noise832", type=Path, default=NOISE832)
    p.add_argument("--pilot", type=Path, default=PILOT832)
    p.add_argument("--sprite832", type=Path, default=SPRITE832)
    p.add_argument("--sample-steps", type=int, default=24)
    a = p.parse_args()
    if a.moving_examples and WH != (832, 480):
        p.error("--moving-examples requires MRV_CARFT_WH=832x480")
    tag = "carft832-mov2" if a.moving_examples else TAG
    a.root = a.root or Path(f"runs/realook/{tag}")
    a.cache = a.cache or Path(f"runs/realook/cache-{tag}")
    if a.stage == "self-test":
        self_test()
        return
    if a.stage == "self-test-832":
        self_test_832()
        return
    {"zones": stage_zones, "select": stage_select, "sheet": stage_sheet, "mesh": stage_mesh,
     "mesh-sheet": stage_mesh_sheet, "encode": stage_encode, "cache-check": stage_cache_check,
     "eval-preflight": stage_eval_preflight, "report": stage_report, "eval-mesh": stage_eval_mesh,
     "eval-hints": stage_eval_hints, "eval": stage_eval, "eval-report": stage_eval_report}[a.stage](a)


if __name__ == "__main__":
    main()
