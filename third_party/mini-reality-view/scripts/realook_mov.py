"""Moving-vehicle redraw supervision from a fixed random sample of realook pairs.

Use slurm/realook_mov2.sh to export the native 832x480 hints and the contact sheets.
The NPZs contain the native photo, base carft-style control, hint, redraw/valid masks,
and latent weights for realook_carft.py --moving-examples.
"""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

import realook_carft as carft

probe = carft.probe
W, H = carft.WH
MIN_IOU = .25
MIN_PRECISION = .70
MIN_HINT_PIXELS = 16
WEIGHT = 2.5
MIN_SUPPORT = .5
MIN_ALPHA = .1
DOMINANCE = .7
LIDAR_RADIUS_PX = 8
DEPTH_ABS_M, DEPTH_REL = .5, .05
DEPTH_SCALE_M = 100.
GROUND_REGRESSION = "scene-0397_180"
REGRESSION_INSTANCE = "239d3fcaddbd48358c01c3242180a20e"


def warp_settings():
    return dict(min_iou=MIN_IOU, min_precision=MIN_PRECISION, min_hint_pixels=MIN_HINT_PIXELS,
                min_support=MIN_SUPPORT, min_alpha=MIN_ALPHA, dominance=DOMINANCE,
                floor_margin_m=carft.GROUND_CUT_M, lidar_radius_px=LIDAR_RADIUS_PX,
                depth_abs_m=DEPTH_ABS_M, depth_rel=DEPTH_REL, depth_scale_m=DEPTH_SCALE_M,
                make_weight=WEIGHT, keep_alpha=carft.KEEP)


def warp_code():
    return probe.code_digest([], ["realook_mov", "realook_carft", "realook_car_probe",
                                  "realook_pairs", "ffgs_chase", "mrv.carmap", "mrv.nusc"])



def read_boxes(nusc, sd, world_to_ego):
    """Keep other moving road users in the evidence and the exclusion mask."""
    boxes = {}
    for box, anns, key in carft.annotated_boxes(nusc, sd):
        if not box.name.startswith(("vehicle.", "human.", "cycle")):
            continue
        pose = carft.ego_pose_of(box.center, box.rotation_matrix, box.wlh, world_to_ego)
        speed = float(np.linalg.norm(nusc.box_velocity(box.token)[:2]))
        pose.update(static=math.isfinite(speed) and speed <= carft.STATIC_SPEED,
                    bracketed=key or len(anns) == 2,
                    visibility=min(int(ann["visibility_token"] or 0) for ann in anns),
                    lidar_pts=min(int(ann["num_lidar_pts"]) for ann in anns))
        boxes[anns[0]["instance_token"]] = (box, pose, speed)
    return boxes


def evidence(boxes, ego_to_cam, k, lidar):
    poses = [record[1] for record in boxes.values()]
    ids, depths = carft.pinhole_instance_map([probe.pose_corners(p, "detected") for p in poses], ego_to_cam, k)
    carft.add_evidence(poses, ids, depths, ego_to_cam, k, lidar)
    return {key: ids == i for i, key in enumerate(boxes)}


def candidates(source, target, delta_s):
    for key, (box, pose, speed) in target.items():
        if key not in source or carft.CATEGORY.get(box.name) not in probe.VEHICLE_LABELS:
            continue
        src_box, src_pose, src_speed = source[key]
        if not (speed > carft.STATIC_SPEED or src_speed > carft.STATIC_SPEED):
            continue
        if np.linalg.norm(box.center[:2] - src_box.center[:2]) <= carft.STATIC_SPEED * abs(delta_s):
            continue
        if all(set(carft.gate_failures(p)) <= {"moving", "frame", "front_pts", "occluded"}
               for p in (src_pose, pose)):
            yield key


def moving_zone(boxes, ego_to_cam, k, skip):
    """Project movers independently so even an overlapping, unresolved box keeps its zero loss."""
    import cv2

    zone = np.zeros((H, W), bool)
    for key, (_, pose, _) in boxes.items():
        if key not in skip and not pose["static"]:
            ids, _ = carft.pinhole_instance_map([probe.pose_corners(pose, "detected")], ego_to_cam, k)
            zone |= ids >= 0
    return cv2.dilate(zone.astype(np.uint8), probe.disk(round(16 * carft.LINEAR)).astype(np.uint8)) > 0


def warp_points(xyz, rotations, source_center, source_rotation, target_center, target_rotation, wlh, claimed):
    """Claim centres against the original cloud, then rigidly transform means and local covariance axes."""
    import torch

    def tensor(array):
        return torch.as_tensor(array, dtype=xyz.dtype, device=xyz.device)

    local = (xyz - tensor(source_center)) @ tensor(source_rotation)
    half = tensor(wlh[[1, 0, 2]] / 2)
    inside = ((local.abs() <= half).all(dim=1) & (local[:, 2] >= carft.GROUND_CUT_M - half[2])
              & ~claimed)
    moved = local[inside] @ tensor(target_rotation.T) + tensor(target_center)
    delta = target_rotation @ source_rotation.T
    w, x, y, z = Quaternion(matrix=delta).elements
    q = tensor(((w, -x, -y, -z), (x, w, -z, y), (y, z, w, -x), (z, -y, x, w)))
    return inside, moved, rotations[inside] @ q.T, delta


def instance_alpha(model, fields, view, masks):
    """Rasterize labeled alpha with the whole scene present, three labels per pass."""
    import torch

    fx, fy, view_matrix, projection, eye = view
    xyz, rotations, scales, opacity, _ = fields
    for start in range(0, len(masks), 3):
        group = masks[start:start + 3]
        colors = torch.zeros_like(xyz)
        for channel, mask in enumerate(group):
            colors[mask, channel] = 1
        image = model.render_gaussians(fx, fy, H, W, view_matrix, projection, eye, xyz, colors,
                                       rotations, scales, opacity, None, [0., 0., 0.])
        yield from image[:len(group)].cpu().numpy()


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def foreground_depth(boxes, keys, masks, lidar, ego_to_cam, k):
    """Depth of camera-visible lidar returns above the box floor, near each target pixel."""
    import cv2

    z, x, y, visible = carft.view_points(lidar, ego_to_cam, k)
    kernel = probe.disk(LIDAR_RADIUS_PX).astype(np.uint8)

    def nearest(keep):
        image = np.full((H, W), 1e6, np.float32)
        np.minimum.at(image, (y[keep], x[keep]), z[keep])
        return cv2.erode(image, kernel)

    scene_depth = nearest(visible)
    out = {}
    for key in keys:
        box, pose, _ = boxes[key]
        centre = np.array([pose["x"], pose["y"], pose["zb"] + pose["h"] / 2])
        c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
        local = (lidar - centre) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        half = box.wlh[[1, 0, 2]] / 2
        inside = (np.abs(local) <= half + carft.BOX_MARGIN_M).all(axis=1)
        inside &= local[:, 2] >= carft.GROUND_CUT_M - half[2]
        indices = np.flatnonzero(visible & inside)
        inside[indices] &= masks[key][y[indices], x[indices]]
        depth = nearest(visible & inside)
        # Cut off the bottom band geometrically, in addition to requiring a depth match there.
        raised = dict(pose, zb=pose["zb"] + carft.GROUND_CUT_M, h=pose["h"] - carft.GROUND_CUT_M)
        body, _ = carft.pinhole_instance_map([probe.pose_corners(raised, "detected")], ego_to_cam, k)
        foreground = (body >= 0) & masks[key] & (depth < 1e6) & (depth <= scene_depth + DEPTH_ABS_M)
        out[key] = np.where(foreground, depth, np.inf)
    return out


def corroborated(depth, reference):
    return np.isfinite(reference) & (np.abs(depth - reference) <= np.maximum(DEPTH_ABS_M, DEPTH_REL * depth))


def render_warps(model, fields, view, source, target, eligible, target_masks, foreground,
                 world_to_ego, ego_to_cam, photo, sh_utils):
    import torch
    from ffgs_chase import u8, unpremultiply

    xyz, rotations, scales, opacity, sh = fields
    centers, boxes, colors = xyz.clone(), rotations.clone(), sh.clone()
    claimed = torch.zeros_like(xyz[:, 0], dtype=torch.bool)
    frame_rotation = world_to_ego[:3, :3]
    masks, keys = [], []
    for key in eligible:
        src, dst = source[key][0], target[key][0]
        s, t = [frame_rotation @ box.center + world_to_ego[:3, 3] for box in (src, dst)]
        rs, rt = [frame_rotation @ box.rotation_matrix for box in (src, dst)]
        inside, moved, rotated, delta = warp_points(xyz, rotations, s, rs, t, rt, src.wlh, claimed)
        if inside.any():
            centers[inside], boxes[inside] = moved, rotated
            direction = torch.nn.functional.normalize(moved - view[4], dim=-1)
            local_view = direction @ torch.as_tensor(delta, device=xyz.device, dtype=xyz.dtype)
            # Store the rotated SH evaluation in DC for this camera's single render.
            colors[inside] = 0
            colors[inside, 0] = sh_utils.eval_sh(3, sh[inside].transpose(1, 2), local_view) / sh_utils.C0
            claimed |= inside
            masks.append(inside)
            keys.append(key)
    if not keys:
        return None, {}, [], []

    def rgb(cloud):
        cover = model.coverage(cloud, view, (W, H))
        return u8(unpremultiply(model.render(cloud, view, (W, H)), cover)).permute(1, 2, 0).numpy(), cover.cpu().numpy()

    after = (centers, boxes, scales, opacity, colors)
    before_rgb, before_cover = rgb(fields)
    after_rgb, after_cover = rgb(after)
    rot_z = torch.as_tensor(ego_to_cam[2, :3], device=xyz.device, dtype=xyz.dtype)
    # The 2080 Ti CUDA stack rejects GEMV on the full cloud.
    z = (centers * rot_z).sum(dim=-1) + ego_to_cam[2, 3]
    z_rgb = (z / DEPTH_SCALE_M).clamp(0, 1)[:, None].expand(-1, 3).contiguous()
    fx, fy, vm, proj, eye = view
    depth = model.render_gaussians(fx, fy, H, W, vm, proj, eye, centers, z_rgb, boxes, scales, opacity,
                                   None, [0., 0., 0.])[0].cpu().numpy()
    depth = depth * DEPTH_SCALE_M / np.maximum(after_cover, 1e-4)
    error_before, error_after = [np.abs(image.astype(np.int16) - photo) for image in (before_rgb, after_rgb)]
    valid, metrics = {}, []
    before_alpha = instance_alpha(model, fields, view, masks)
    after_alpha = instance_alpha(model, after, view, masks)
    for key, old, new in zip(keys, before_alpha, after_alpha):
        box = target_masks[key]
        old = (old >= MIN_ALPHA) & (old >= DOMINANCE * before_cover)
        new = (new >= MIN_ALPHA) & (new >= DOMINANCE * after_cover)
        overlap = new & box
        precision = float(overlap.sum() / max(1, new.sum()))
        score = iou(new, box)
        supported = overlap & corroborated(depth, foreground[key])
        accepted = score >= MIN_IOU and precision >= MIN_PRECISION and supported.sum() >= MIN_HINT_PIXELS
        if accepted:
            valid[key] = supported
        metrics.append(dict(instance=key, iou_before=iou(old, box), iou_after=score, precision=precision,
                            mae_before=float(error_before[box].mean()), mae_after=float(error_after[box].mean()),
                            mae_hint=float(error_after[supported].mean()) if supported.any() else None,
                            pixels=int(supported.sum()), overlap_pixels=int(overlap.sum()), accepted=bool(accepted)))
    return after_rgb, valid, metrics, keys


def example_weight(moving, blocked, valid):
    groups = np.split(valid[1:], 4)
    fractions = [g.reshape(len(g), g.shape[1] // 8, 8, g.shape[2] // 8, 8).mean((0, 2, 4))
                 for g in [valid[:1], *groups]]
    weight = carft.example_weight(moving, np.zeros_like(valid), blocked, WEIGHT)
    enough = (np.stack(fractions) >= MIN_SUPPORT) & ~carft.latent_cells(blocked)
    weight[0, 0][enough] = WEIGHT
    return weight


def native_pair(meta):
    return meta.get("version") == "pairs2-v1"


def pair_frames(nusc, scene, meta, clip):
    """Return target and source-rig exposures in chronological target order."""
    from mrv.nusc import CAMS
    from realook_pairs import FRAMES, MAX_SYNC_S, MIN_SHIFT_US, nearest, series

    delta = round(meta["delta_s"] * 1e6)
    if abs(delta) < MIN_SHIFT_US:
        raise ValueError(f"{clip}: source shift is below the minimum")
    native = native_pair(meta)
    max_sync = float(meta.get("max_sync_s", MAX_SYNC_S)) if native else MAX_SYNC_S
    if not math.isfinite(max_sync) or max_sync <= 0:
        raise ValueError(f"{clip}: invalid rig sync interval")
    if native:
        cam = meta["cam"]
        short = {"CAM_FRONT": "front", "CAM_BACK": "back"}[cam]
        expected = f"{meta['scene']}_{short}_{meta['start']:03d}"
        if (meta["clip"] != clip or list(meta["wh"]) != [W, H]
                or np.sign(delta) != (1 if cam == "CAM_FRONT" else -1)
                or delta != meta["sign"] * meta["delta_us"]):
            raise ValueError(f"{clip}: invalid native pair metadata")
        targets = [nusc.get("sample_data", t) for t in meta["targets"]]
        rigs = [[nusc.get("sample_data", r[c]) for c in CAMS] for r in meta["rigs"]]
    else:
        cam = "CAM_FRONT"
        expected = f"{meta['scene']}_{meta['start']:03d}"
        streams = {c: series(nusc, scene, c) for c in CAMS}
        stamps = {c: np.array([sd["timestamp"] for sd in stream]) for c, stream in streams.items()}
        targets = streams[cam][meta["start"]:meta["start"] + FRAMES]
        rigs = [[nearest(streams[c], stamps[c], sd["timestamp"] + delta)[0] for c in CAMS] for sd in targets]
    if clip != expected or len(targets) != FRAMES or len(rigs) != FRAMES:
        raise ValueError(f"{clip}: pair name or frame count disagrees with metadata")
    target_tokens = {sd["token"] for sd in targets}
    for i, (sd, rig) in enumerate(zip(targets, rigs)):
        if (rig[CAMS.index(cam)]["token"] in target_tokens
                or any(abs(r["timestamp"] - sd["timestamp"] - delta) > max_sync * 1e6 for r in rig)):
            raise ValueError(f"{clip}: invalid source rig for frame {i}")
        if native:
            for record, channel in [(sd, cam), *zip(rig, CAMS)]:
                same_scene = nusc.get("sample", record["sample_token"])["scene_token"] == scene["token"]
                if record["channel"] != channel or not same_scene:
                    raise ValueError(f"{clip}: wrong scene or camera for frame {i}")
    return cam, targets, rigs


def pair_arrays(pair, meta):
    fields = (("rgb", "rgb"), ("alpha", "alpha"), ("chase_alpha", "alpha"), ("moving", "mask"))
    if native_pair(meta):
        data = {key: pair[key] for key, _ in fields}
        data["target"] = pair["target"]
        for key, arr in data.items():
            shape = (carft.FRAMES, H, W) + ((3,) if key in ("rgb", "target") else ())
            if arr.shape != shape or arr.dtype != (np.bool_ if key == "moving" else np.uint8):
                raise ValueError(f"{meta['clip']}: invalid native {key}: {arr.shape} {arr.dtype}")
        return data
    return {key: carft.to_train_grid(pair[key], kind) for key, kind in fields}


def coverage_choice(clip):
    return random.Random(f"0:{clip}").random() < .5


def prepare_clip(a, nusc, model, scene, path, sh_utils):
    from realook_pairs import LENS_M, series
    from mrv.nusc import CAMS, ego_to_world, sensor_to_world
    import torch

    pair_sha = probe.sha256_file(path)
    with np.load(path) as pair:
        meta = json.loads(str(pair["meta"]))
        against = pair["target"]
        data = pair_arrays(pair, meta)
    cam, targets, rigs = pair_frames(nusc, scene, meta, path.stem)
    files = [sd["filename"] for sd in targets]
    if native_pair(meta):
        photos = data["target"]
        if not np.array_equal(carft.photo_frames(a.dataroot, files), photos):
            raise ValueError(f"{path}: native targets do not match the recorded exposures")
    else:
        for i, filename in enumerate(files):
            with Image.open(a.dataroot / filename) as photo:
                base = photo.convert("RGB").resize(carft.BASE_WH, Image.Resampling.LANCZOS)
            if not np.array_equal(np.asarray(base), against[i]):
                raise ValueError(f"{path}: archived target does not match {filename}")
        photos = carft.photo_frames(a.dataroot, files)

    stream = series(nusc, scene, "LIDAR_TOP")
    times = np.array([sd["timestamp"] for sd in stream])
    moving = data["moving"]
    hint = np.zeros_like(photos)
    valid, blocked = (np.zeros_like(moving) for _ in range(2))
    if path.stem == GROUND_REGRESSION:
        regression_box, regression_body, regression_valid = (np.zeros_like(moving) for _ in range(3))
    else:
        regression_box = regression_body = regression_valid = None
    redraw = moving.copy()
    metrics, counts, accepted_instances = [], Counter(), []

    def intr(record):
        cs = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
        return np.asarray(cs["camera_intrinsic"], float)

    for i, (sd, rig) in enumerate(zip(targets, rigs)):
        source = rig[CAMS.index(cam)]
        origin = rig[CAMS.index("CAM_FRONT")]
        e2w_s, e2w_t = [ego_to_world(nusc, record) for record in (source, sd)]
        baseline = np.linalg.norm(e2w_s[:2, 3] - e2w_t[:2, 3])
        if not (3 <= meta["baseline_m"][i] <= 14 and np.isclose(baseline, meta["baseline_m"][i],
                                                                  atol=.00051 if native_pair(meta) else 0)):
            raise ValueError(f"{path}: baseline differs for frame {i}")
        w2e_s, w2e_t = np.linalg.inv(e2w_s), np.linalg.inv(e2w_t)
        w2origin = np.linalg.inv(ego_to_world(nusc, origin))
        src_boxes, dst_boxes = read_boxes(nusc, source, w2e_s), read_boxes(nusc, sd, w2e_t)
        keys = list(candidates(src_boxes, dst_boxes, (source["timestamp"] - sd["timestamp"]) / 1e6))
        counts["bracketed_moving"] += len(keys)
        k_src, k_dst = [carft.scaled_intrinsic(intr(rec), rec["width"], rec["height"]) for rec in (source, sd)]
        cam_s, cam_t = [sensor_to_world(nusc, rec) for rec in (source, sd)]
        source_view = np.linalg.inv(w2e_s @ cam_s)
        target_view = np.linalg.inv(w2e_t @ cam_t)
        source_in_target = np.linalg.inv(w2e_s @ cam_t)
        if regression_box is not None and REGRESSION_INSTANCE in dst_boxes:
            pose = dst_boxes[REGRESSION_INSTANCE][1]
            ids, _ = carft.pinhole_instance_map([probe.pose_corners(pose, "detected")], target_view, k_dst)
            regression_box[i] = ids >= 0
        render_pose = w2origin @ cam_t
        view_matrix = np.linalg.inv(render_pose)
        accepted, dst_masks = {}, {}
        frame_hint = None
        if keys:
            lidar_s, lidar_t = [carft.frame_lidar(nusc, a.dataroot, stream, times, rec)[0] for rec in (source, sd)]
            src_masks = evidence(src_boxes, source_view, k_src, lidar_s)
            dst_masks = evidence(dst_boxes, target_view, k_dst, lidar_t)
            eligible = [key for key in keys if all(set(carft.gate_failures(b[key][1])) <= {"moving"} and m[key].any()
                                                  for b, m in ((src_boxes, src_masks), (dst_boxes, dst_masks)))]
            counts["dual_view_gate"] += len(eligible)
            if eligible:
                foreground = foreground_depth(dst_boxes, eligible, dst_masks, lidar_t, target_view, k_dst)
                if regression_body is not None and REGRESSION_INSTANCE in foreground:
                    regression_body[i] = np.isfinite(foreground[REGRESSION_INSTANCE])
                inputs = model.batch(a.dataroot, [r["filename"] for r in rig], np.stack([intr(r) for r in rig]),
                                     np.stack([w2origin @ sensor_to_world(nusc, r) for r in rig]))
                fields, _ = model.predict(inputs)
                eye = render_pose[:3, 3]
                xyz = fields[0]
                at_lens = (xyz - torch.as_tensor(eye, dtype=xyz.dtype, device=xyz.device)).norm(dim=-1) < LENS_M
                fields = tuple(field[~at_lens] for field in fields)
                view = model.target(k_dst, view_matrix, eye, (W, H))
                frame_hint, accepted, stats, rendered = render_warps(
                    model, fields, view, src_boxes, dst_boxes, eligible, dst_masks, foreground,
                    w2origin, view_matrix, photos[i], sh_utils)
                counts["rendered"] += len(rendered)
                metrics.extend(dict(item, frame=i) for item in stats)

        # Each unresolved instance projects independently, including under overlaps with a resolved one.
        blocked[i] = (moving_zone(src_boxes, source_in_target, k_dst, accepted)
                      | moving_zone(dst_boxes, target_view, k_dst, accepted))
        for key, mask in accepted.items():
            vacated, _ = carft.pinhole_instance_map([probe.pose_corners(src_boxes[key][1], "detected")],
                                                    source_in_target, k_dst)
            blocked[i] |= (vacated >= 0) & ~dst_masks[key]
            valid[i] |= mask
            redraw[i] |= dst_masks[key]
        accepted_instances.append(list(accepted))
        redraw[i] |= blocked[i]
        valid[i] &= ~blocked[i]
        if regression_valid is not None and REGRESSION_INSTANCE in accepted:
            regression_valid[i] = accepted[REGRESSION_INSTANCE] & ~blocked[i]
        if frame_hint is not None:
            hint[i][valid[i]] = frame_hint[valid[i]]

    weight = example_weight(moving, blocked, valid)
    augmented = coverage_choice(path.stem)
    summary = dict(meta, clip=path.stem, stats_frames=metrics, counts=counts, accepted_instances=accepted_instances,
                   high_cells=int((weight == WEIGHT).sum()), input_sha256=pair_sha,
                   warp_settings=warp_settings(), warp_code=warp_code(), hole_augmented=augmented)
    result = dict(rgb=data["rgb"], coverage=carft.pair_coverage(data, augmented), target=photos, hint=hint,
                  valid=valid, redraw=redraw, weight=weight, blocked=blocked, meta=np.array(json.dumps(summary)))
    if regression_box is not None:
        result.update(regression_box=regression_box, regression_body=regression_body, regression_valid=regression_valid)
    return result


def sample(a):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from ffgs_chase import SingleFrame
    import torch

    paths = sample_paths(a)
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    scenes = {s["name"]: s for s in nusc.scene}
    held_lists = json.loads(a.held_out.read_text())
    held = set().union(*(held_lists[k] for k in ("dev", "decision", "final", "dev_features")))
    train = set(create_splits_scenes()["train"]) - held
    sh_path = a.repo / "models/gaussian/gaussian-splatting/utils/sh_utils.py"
    sh_spec = spec_from_file_location("drivingforward_sh_utils", sh_path)
    sh_utils = module_from_spec(sh_spec)
    sh_spec.loader.exec_module(sh_utils)
    model = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=(W, H))
    model.chase_culls = False
    out = a.out / "examples"
    out.mkdir(parents=True, exist_ok=True)
    for path in paths[a.shard::a.shards]:
        with np.load(path) as pair:
            scene_name = json.loads(str(pair["meta"]))["scene"]
        if scene_name not in train:
            raise ValueError(f"{path}: sampled scene is outside the training split")
        with torch.inference_mode():
            example = prepare_clip(a, nusc, model, scenes[scene_name], path, sh_utils)
        probe.atomic_npz(out / path.name, **example)
        meta = json.loads(str(example["meta"]))
        print(path.stem, meta["high_cells"], meta["counts"], flush=True)


def sample_paths(a):
    paths = sorted(p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if a.clip_list is not None:
        wanted = set(a.clip_list.read_text().split())
        chosen = [path for path in paths if path.stem in wanted]
        if not wanted or {path.stem for path in chosen} != wanted:
            raise ValueError("clip list is empty or includes missing pairs")
        return chosen
    if not 0 < a.count <= len(paths):
        raise ValueError(f"sample size {a.count} for pool of {len(paths)}")
    return sorted(random.Random(a.seed).sample(paths, a.count))


def report(a):
    paths = sample_paths(a)
    out = a.out / "report"
    out.mkdir(parents=True, exist_ok=True)
    stats, rows, crops = [], [], []
    regression = None
    for path in paths:
        with np.load(a.out / "examples" / path.name) as d:
            meta = json.loads(str(d["meta"]))
            if meta["input_sha256"] != probe.sha256_file(path) or meta["warp_code"] != warp_code():
                raise ValueError(f"{path.stem}: moving example is stale")
            stats.append(meta)
            weight, valid = d["weight"][0, 0], d["valid"]
            gains = np.stack([weight[carft.slot_of(i)] == WEIGHT for i in range(len(valid))])
            pixels = valid & np.repeat(np.repeat(gains, 8, axis=1), 8, axis=2)
            share = pixels.sum(axis=(1, 2))
            i = int(np.argmax(share if share.any() else valid.sum(axis=(1, 2)))) if valid.any() else 8
            photo, redraw = d["target"][i], d["redraw"][i]
            control = np.where(d["coverage"][i, ..., None], d["rgb"][i], 0)
            preview = (control * .5).astype(np.uint8)
            preview[valid[i]] = d["hint"][i][valid[i]]
            preview[probe.outline(valid[i])] = (60, 230, 180)
            heat = carft.weight_tile(photo, weight[carft.slot_of(i)], redraw, WEIGHT)
            views = [Image.fromarray(tile) for tile in (photo, preview, heat)]
            labels = [f"{path.stem} f{i} | real target", "Warped hint (cyan outline)", f"Redraw and weights | +{meta['high_cells']} cells"]
            rows.extend(probe.label_tile(img.resize(carft.BASE_WH), label) for img, label in zip(views, labels))
            if path.stem == GROUND_REGRESSION:
                box, body = d["regression_box"], d["regression_body"]
                if not box.any():
                    raise ValueError(f"{path.stem}: regression vehicle is missing")
                # Use the same frame regardless of whether a new hint survives.
                ri = 0
                y, x = np.where(box[ri])
                if not x.size:
                    raise ValueError(f"{path.stem}: regression vehicle is missing in frame 0")
                rect = (max(0, x.min() - 30), max(0, y.min() - 30), min(W, x.max() + 30), min(H, y.max() + 30))
                bg = np.where(d["coverage"][ri, ..., None], d["rgb"][ri] // 2, 0)
                bg[valid[ri]] = d["hint"][ri][valid[ri]]
                bg[probe.outline(valid[ri])] = (60, 230, 180)
                heat = carft.weight_tile(d["target"][ri], weight[0], d["redraw"][ri], WEIGHT)
                body_image = d["target"][ri].copy()
                body_image[probe.outline(box[ri])] = (255, 220, 0)
                body_image[probe.outline(body[ri])] = (60, 230, 180)
                labels = ("f0 real target", "f0 foreground evidence", "f0 valid hint", "f0 redraw and loss weights")
                tiles = [probe.label_tile(Image.fromarray(tile).crop(rect).resize((440, 248)), label)
                         for tile, label in zip((d["target"][ri], body_image, bg.astype(np.uint8), heat), labels)]
                probe.with_header(probe.grid(tiles, 2), f"{path.stem} | white-car pavement regression").save(
                    out / "scene-0397_180-regression.jpg", quality=95)
                regression_valid = d["regression_valid"]
                bad = int((regression_valid & ~body).sum())
                if bad:
                    raise ValueError(f"{path.stem}: {bad} hint pixels lack independent evidence inside the regression box")
                regression = dict(clip=path.stem, old_high_cells=1307, new_high_cells=meta["high_cells"],
                                  box_pixels=int(box.sum()), foreground_pixels=int(body.sum()),
                                  valid_pixels=int(regression_valid.sum()), unsupported_hint_pixels=bad)
            if valid[i].any():
                ys, xs = np.nonzero(pixels[i] if share.any() else valid[i])
                cx, cy = int(np.median(xs)), int(np.median(ys))
                x, y = min(W - 220, max(0, cx - 110)), min(H - 124, max(0, cy - 62))
                crops.extend(probe.label_tile(img.crop((x, y, x + 220, y + 124)).resize((440, 248)), label)
                             for img, label in zip(views, labels))

    for name, tiles in (("contact-sheet", rows), ("vehicle-crops", crops)):
        for start in range(0, len(tiles), 24):
            page = probe.grid(tiles[start:start + 24], 3)
            probe.with_header(page, "Moving vehicle warp | cyan: supported hint | yellow: redraw | green: 2.5 | red: 0").save(
                out / f"{name}-{start // 24 + 1:02d}.jpg", quality=91)

    pool = len([p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz")])
    gained = sum(s["high_cells"] > 0 for s in stats)
    n = len(stats)
    rate, z = gained / n, 1.96
    center = (rate + z*z / (2*n)) / (1 + z*z/n)
    half = z * math.sqrt(rate * (1 - rate) / n + z*z / (4*n*n)) / (1 + z*z/n)
    metrics = [m for s in stats for m in s["stats_frames"]]
    aggregate = {}
    for name, group in (("rendered", metrics), ("accepted", [m for m in metrics if m["accepted"]])):
        aggregate[name] = {"instances": len(group)}
        for key in ("iou_before", "iou_after", "mae_before", "mae_after", "mae_hint"):
            values = [m[key] for m in group if m[key] is not None]
            aggregate[name][key] = dict(n=len(values), median=float(np.median(values)),
                                        mean=float(np.mean(values))) if values else None
    summary = dict(sample=n, seed=a.seed, pool=pool, gained_clips=gained,
                   estimated_gained=round(pool * rate),
                   wilson95_clips=[round(pool * (center - half)), round(pool * (center + half))],
                   high_cells=sum(s["high_cells"] for s in stats), metrics=aggregate, regression=regression, clips=stats)
    (out / "alignment.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))


def pack_check(a):
    """Exercise the real carft conditioning and photo codec on a recorded front/rear pair."""
    import torch
    from mrv.wan_cond import wan_encode
    from train_vace_sim import as_video, load_codec

    device, dtype = carft.codec_device_dtype()
    vae = load_codec(device, dtype)
    for pair_path in sample_paths(a)[a.shard::a.shards]:
        pair, pair_meta = carft.train_pair(a, pair_path.stem)
        motion, meta = carft.load_moving(a.out / "examples" / pair_path.name, probe.sha256_file(pair_path))
        zones = {"car": np.zeros_like(motion["redraw"])}
        with torch.inference_mode():
            inputs = carft.moving_inputs(pair, zones, motion, meta["hole_augmented"], 0)
            context = probe.encode_3zone_context(vae, *inputs)
            x0 = wan_encode(vae, as_video(pair["target"], device))
        assert tuple(x0.shape) == (1, 16, 5, 60, 104) and torch.isfinite(x0).all()
        assert tuple(context.shape) == (1, 96, 5, 60, 104)
        print(f"PACK_OK {pair_path.stem} {pair_meta['cam']} {meta['delta_s']:+.3f}s "
              f"x0={tuple(x0.shape)} context={tuple(context.shape)}", flush=True)


def self_test():
    import torch

    rs, rt = np.eye(3), Quaternion(axis=[0., 0., 1.], angle=np.pi / 2).rotation_matrix
    xyz = torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 0.], [1., 0., -.9]])
    q = torch.tensor([[1., 0., 0., 0.]] * len(xyz))
    mask, centers, quat, rotation = warp_points(xyz, q, np.zeros(3), rs, np.array([3., 4., 0.]), rt,
                                               np.array([2., 4., 2.]), torch.tensor([False, False, True, False]))
    assert mask.tolist() == [True, False, False, False]
    torch.testing.assert_close(centers, torch.tensor([[3., 5., 0.]]))
    np.testing.assert_allclose(Quaternion(quat[0].numpy()).rotation_matrix, rt, atol=1e-6)
    np.testing.assert_allclose(rotation, rt)
    moving = np.zeros((17, 24, 32), bool)
    moving[:, 8:16, 8:32] = True
    valid = moving.copy()
    valid[:, :, 16:] = False
    valid[:, 8, 16] = True
    valid[1:3, 8:16, 24:32] = True
    blocked = np.zeros_like(moving)
    blocked[2, 8, 8] = True
    weight = example_weight(moving, blocked, valid)[0, 0]
    assert weight[:, 1, 1].tolist() == [WEIGHT, 0, WEIGHT, WEIGHT, WEIGHT]
    assert (weight[:, 1, 2] == 0).all() and (weight[:, 2, 2] == 1).all()
    assert weight[:, 1, 3].tolist() == [0, WEIGHT, 0, 0, 0]
    assert corroborated(np.array([14., 19., 14.]), np.array([14.4, 14., np.inf])).tolist() == [True, False, False]
    print("PASS rigid warp, ground exclusion, lidar depth, latent support fraction, and unresolved precedence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("self-test", "sample", "report", "pack-check"))
    p.add_argument("--repo", type=Path, default=Path("ext/DrivingForward"))
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--held-out", type=Path, default=Path("data/temporal_lists.json"))
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clip-list", type=Path)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("invalid shard index/count")
    if carft.WH != (832, 480):
        p.error("set MRV_CARFT_WH=832x480")
    if a.stage == "self-test":
        self_test()
    else:
        globals()[a.stage.replace("-", "_")](a)


if __name__ == "__main__":
    main()
