"""Track-level report for CausVid ego-KEEP renders (scripts/live_egoctl.py arms): more drives / checkpoint transfer.

For each drive and arm (all on accepted ticks only; the same COCO detector as live_egoctl, torchvision Faster R-CNN
ResNet-50 FPN v2, COCO_V1):
  reference objects   detector boxes on the control WITHOUT our car (the splat render, holes black) that lie mostly
                      (>= REF_COVERED) on splat-covered pixels: real traffic the control shows, in its true place
  output objects      detector boxes on the arm's frames, minus our own pasted car (IoU >= EGO_IOU with the sprite box)
  classes             vehicle = car / bus / truck; pedestrian = person (per-class minimum box sizes MIN_WH)
Per frame: reference and output boxes of a class are matched greedily at IoU >= MATCH_IOU. An unmatched reference box
with an unmatched output box of its class whose centre is within DISPLACE_DIST x the reference box's larger side is
DISPLACED (that output box is its partner), otherwise MISSING. An unmatched, non-partner output box with IoU <
INVENT_IOU against every reference box of its class is INVENTED.
Tracks: boxes are linked across accepted ticks (greedy IoU >= TRACK_IOU, gaps up to MAX_GAP ticks); a track counts
from MIN_TRACK boxes. A reference track is persistently DISPLACED when DISPLACED_RUN consecutive boxes are displaced,
else MISSING when >= LOST_FRACTION of its boxes are missing. An output track is INVENTED when >= LOST_FRACTION of its
boxes are invented; it is "in a hole" when its boxes lie mostly (>= 0.5) on control holes, else "on covered pixels"
(the second kind contradicts what the control shows).
Also per drive: rejected / held ticks; the worst visible seam (largest frame change between consecutive accepted ticks
over the local median, divided by the control's own ratio there); our car's colour error (|output - control with our
car| and signed mean RGB on the sprite's KEEP pixels) by lighting (mean luma of the control's covered pixels);
the fastest turn (nuScenes CAN bus yaw rate, smoothed over 1 s) and the strongest crossing traffic (the reference
track with the largest sideways image motion beyond the frame's median motion), each shown next to the synchronized
real CAM_FRONT photo (data/temporal_manifest.json row of the tick) for an eye check.
This is a heuristic: the stills (*_flagged_*.jpg, *_turn_*.jpg, *_crossing_*.jpg, *_seam_*.jpg) are for checking it.

  python scripts/live_tracks.py tracks|self-test --root ROOT --scenes a,b --arms x,y [--old-root DIR]
(--old-root: for arms also rendered there, report whether the frames are bit-identical, e.g. the 03 Dec renders)
"""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
for entry in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

import live_egoctl as E  # noqa: E402
import live_step1 as L  # noqa: E402

GROUPS = {"car": "vehicle", "bus": "vehicle", "truck": "vehicle", "person": "pedestrian"}
MIN_SCORE = 0.5
MIN_WH = {"vehicle": (24, 18), "pedestrian": (8, 16)}
REF_COVERED = 0.5
MATCH_IOU, INVENT_IOU, DISPLACE_DIST, EGO_IOU = 0.3, 0.1, 1.5, 0.5
TRACK_IOU, MAX_GAP, MIN_TRACK = 0.3, 2, 3
LOST_FRACTION, DISPLACED_RUN = 0.6, 5
LUMA_BINS = ((0, 70, "dark"), (70, 110, "dim"), (110, 256, "bright"))
MANIFEST = Path("data/temporal_manifest.json")
DATAROOT = Path("data/nuscenes_full")
COLORS = {"invented": (255, 40, 40), "missing": (255, 220, 0), "displaced": (255, 140, 0), "ok": (60, 220, 90)}


# ------------------------------------------------------------------------------------------------------------ boxes
def keep_boxes(dets, wh):
    """[(x0, y0, x1, y1, label, score)] -> [(x0, y0, x1, y1, group, score)] of the classes we score."""
    out = []
    for x0, y0, x1, y1, label, score in dets:
        group = GROUPS.get(label)
        if group and score >= MIN_SCORE and x1 - x0 >= MIN_WH[group][0] and y1 - y0 >= MIN_WH[group][1]:
            out.append((max(x0, 0.0), max(y0, 0.0), min(x1, wh[0]), min(y1, wh[1]), group, score))
    return out


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def fraction(mask, box):
    """Fraction of the box's pixels where mask is True."""
    h, w = mask.shape
    a, b = int(max(math.floor(box[0]), 0)), int(max(math.floor(box[1]), 0))
    c, d = int(min(math.ceil(box[2]), w)), int(min(math.ceil(box[3]), h))
    return float(mask[b:d, a:c].mean()) if c > a and d > b else 0.0


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def match_frame(refs, outs):
    """-> (ref states [matched|displaced|missing], out states [matched|partner|invented|overlap], ref -> out index)."""
    pairs = sorted(((iou(r, o), i, j) for i, r in enumerate(refs) for j, o in enumerate(outs) if r[4] == o[4]),
                   reverse=True)
    ref_state, out_state, link = ["missing"] * len(refs), [None] * len(outs), {}
    for value, i, j in pairs:
        if value < MATCH_IOU:
            break
        if ref_state[i] == "missing" and out_state[j] is None:
            ref_state[i], out_state[j], link[i] = "matched", "matched", j
    for i, r in enumerate(refs):
        if ref_state[i] != "missing":
            continue
        cx, cy = centre(r)
        reach = DISPLACE_DIST * max(r[2] - r[0], r[3] - r[1])
        near = [(math.hypot(centre(o)[0] - cx, centre(o)[1] - cy), j) for j, o in enumerate(outs)
                if out_state[j] is None and o[4] == r[4]]
        near = [(d, j) for d, j in near if d <= reach]
        if near:
            j = min(near)[1]
            ref_state[i], out_state[j], link[i] = "displaced", "partner", j
    for j, o in enumerate(outs):
        if out_state[j] is None:
            best = max((iou(r, o) for r in refs if r[4] == o[4]), default=0.0)
            out_state[j] = "invented" if best < INVENT_IOU else "overlap"
    return ref_state, out_state, link


def link_tracks(frames):
    """frames: [(tick position, [box])] in time order -> tracks [{"group", "members": [(position, box index)]}]."""
    tracks, active = [], []
    for pos, boxes in frames:
        active = [t for t in active if pos - t["last"] <= MAX_GAP + 1]
        pairs = sorted(((iou(t["box"], b), ti, bi) for ti, t in enumerate(active) for bi, b in enumerate(boxes)
                        if t["group"] == b[4]), reverse=True)
        used_t, used_b = set(), set()
        for value, ti, bi in pairs:
            if value < TRACK_IOU:
                break
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            t = active[ti]
            t["members"].append((pos, bi))
            t["box"], t["last"] = boxes[bi], pos
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                t = {"group": b[4], "members": [(pos, bi)], "box": b, "last": pos}
                tracks.append(t)
                active.append(t)
    return [{"group": t["group"], "members": t["members"]} for t in tracks]


def longest_run(flags):
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def score_arm(ticks, positions, ref_boxes, out_boxes, hole):
    """positions: accepted tick indices; ref_boxes / out_boxes: {position: [box]}; hole: [N, H, W] bool.
    -> per-class counts, track lists and per-frame states (for drawing)."""
    states = {}
    for p in positions:
        states[p] = match_frame(ref_boxes[p], out_boxes[p])
    result = {g: {"reference_tracks": 0, "missing": 0, "displaced": 0, "output_tracks": 0,
                  "invented_on_covered": 0, "invented_in_hole": 0} for g in ("vehicle", "pedestrian")}
    listed = {"missing": [], "displaced": [], "invented": []}
    for t in link_tracks([(p, ref_boxes[p]) for p in positions]):
        if len(t["members"]) < MIN_TRACK:
            continue
        row = result[t["group"]]
        row["reference_tracks"] += 1
        seq = [states[p][0][i] for p, i in t["members"]]
        verdict = None
        if longest_run([s == "displaced" for s in seq]) >= DISPLACED_RUN:
            verdict = "displaced"
        elif sum(s == "missing" for s in seq) >= LOST_FRACTION * len(seq):
            verdict = "missing"
        if verdict:
            row[verdict] += 1
            listed[verdict].append(track_row(t, ticks, ref_boxes, seq))
    for t in link_tracks([(p, out_boxes[p]) for p in positions]):
        if len(t["members"]) < MIN_TRACK:
            continue
        row = result[t["group"]]
        row["output_tracks"] += 1
        seq = [states[p][1][i] for p, i in t["members"]]
        if sum(s == "invented" for s in seq) >= LOST_FRACTION * len(seq):
            in_hole = np.mean([fraction(hole[p], out_boxes[p][i]) for p, i in t["members"]]) >= 0.5
            row["invented_in_hole" if in_hole else "invented_on_covered"] += 1
            listed["invented"].append(track_row(t, ticks, out_boxes, seq) | {"in_hole": bool(in_hole)})
    return result, listed, states


def track_row(t, ticks, boxes, seq):
    first, last = t["members"][0][0], t["members"][-1][0]
    mean = np.mean([boxes[p][i][:4] for p, i in t["members"]], 0)
    return {"class": t["group"], "ticks": [int(ticks[first]), int(ticks[last])], "boxes": len(seq),
            "states": {s: seq.count(s) for s in sorted(set(seq))}, "mean_box": [round(float(v), 1) for v in mean]}


# ------------------------------------------------------------------------------------------------------------ drive
def tick_rows(scene, ticks):
    rows = {r["tick"]: r for r in json.loads(MANIFEST.read_text())[scene]}
    missing = [int(t) for t in ticks if int(t) not in rows]
    if missing:
        raise ValueError(f"{scene}: ticks {missing[:5]} not in {MANIFEST}")
    return [rows[int(t)] for t in ticks]


def front_file(row):
    files = [f for f in row["files"] if "/CAM_FRONT/" in f]
    if len(files) != 1:
        raise ValueError(f"tick {row['tick']}: expected one CAM_FRONT file, got {files}")
    return DATAROOT / files[0]


def front_photo(row, wh):
    """The tick's real CAM_FRONT photo, letterboxed into wh."""
    from PIL import Image

    with Image.open(front_file(row)) as image:
        image = image.convert("RGB")
        h = round(image.height * wh[0] / image.width)
        image = image.resize((wh[0], h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", wh)
    canvas.paste(image, (0, (wh[1] - h) // 2))
    return np.asarray(canvas)


def yaw_rates(scene, rows):
    """Per tick: CAN-bus yaw rate (rad/s, rotation_rate z) averaged over +-0.5 s, or None without CAN data."""
    path = DATAROOT / "can_bus" / f"{scene}_pose.json"
    if not path.exists():
        return None
    poses = json.loads(path.read_text())
    utime = np.array([p["utime"] for p in poses], np.int64)
    rate = np.array([p["rotation_rate"][2] for p in poses], np.float64)
    out = []
    for r in rows:
        window = np.abs(utime - r["t_us"]) <= 500_000
        out.append(float(rate[window].mean()) if window.any() else float("nan"))
    return np.array(out)


def crossing_track(ticks, positions, ref_boxes):
    """The reference track (>= 5 boxes) with the largest sideways image speed beyond the median speed of all boxes in
    the same frames (camera yaw moves every box). -> (row, middle position) or (None, None)."""
    tracks = [t for t in link_tracks([(p, ref_boxes[p]) for p in positions]) if len(t["members"]) >= 5]
    if not tracks:
        return None, None
    by_frame = {}  # median sideways shift per frame, over all tracked boxes
    for t in tracks:
        for (p0, i0), (p1, i1) in zip(t["members"], t["members"][1:]):
            by_frame.setdefault(p1, []).append((centre(ref_boxes[p1][i1])[0] - centre(ref_boxes[p0][i0])[0]) / (p1 - p0))
    median = {p: float(np.median(v)) for p, v in by_frame.items()}
    best, best_speed = None, 0.0
    for t in tracks:
        shifts = [(centre(ref_boxes[p1][i1])[0] - centre(ref_boxes[p0][i0])[0]) / (p1 - p0) - median[p1]
                  for (p0, i0), (p1, i1) in zip(t["members"], t["members"][1:])]
        speed = abs(float(np.mean(shifts)))
        if speed > best_speed:
            best, best_speed = t, speed
    if best is None:
        return None, None
    mid = best["members"][len(best["members"]) // 2][0]
    return {"class": best["group"], "ticks": [int(ticks[best["members"][0][0]]), int(ticks[best["members"][-1][0]])],
            "sideways_px_per_tick": round(best_speed, 2), "shown_tick": int(ticks[mid])}, mid


def frame_changes(frames, selected):
    idx = [i for i in range(len(selected) - 1) if selected[i] and selected[i + 1]]
    change = np.array([float(np.abs(frames[i + 1].astype(np.float32) - frames[i]).mean()) for i in idx])
    return idx, change


def local_ratio(change):
    out = np.ones(len(change))
    for k in range(len(change)):
        around = np.concatenate([change[max(k - 4, 0):k], change[k + 1:k + 5]])
        out[k] = change[k] / max(float(np.median(around)), 1e-6) if len(around) else 1.0
    return out


def worst_seam(frames, control, selected, ticks):
    idx, change = frame_changes(frames, selected)
    if not idx:
        return None
    _, control_change = frame_changes(control, selected)
    ratio, control_ratio = local_ratio(change), local_ratio(control_change)
    score = ratio / np.maximum(control_ratio, 1.0)
    k = int(np.argmax(score))
    return {"tick": int(ticks[idx[k]]), "next_tick": int(ticks[idx[k] + 1]), "index": int(idx[k]),
            "change": round(float(change[k]), 2), "over_local_median": round(float(ratio[k]), 2),
            "control_over_local_median": round(float(control_ratio[k]), 2), "score": round(float(score[k]), 2)}


def ego_colour(frames, ego_rgb, keep, luma, positions):
    """Our car's colour error on the KEEP pixels, by lighting bin of the frame."""
    out = {}
    for lo, hi, name in LUMA_BINS:
        idx = [p for p in positions if lo <= luma[p] < hi]
        if not idx:
            continue
        diff = frames[idx].astype(np.float32)[:, keep] - ego_rgb[idx].astype(np.float32)[:, keep]
        out[name] = {"frames": len(idx), "mae": round(float(np.abs(diff).mean()), 2),
                     "signed_rgb": [round(float(v), 2) for v in diff.reshape(-1, 3).mean(0)],
                     "mean_luma": round(float(np.mean([luma[p] for p in idx])), 1)}
    return out


def held(selected, raw):
    accepted = np.flatnonzero(selected)
    span = selected[accepted[0]:accepted[-1] + 1]
    return {"ticks": int(len(selected)), "accepted": int(selected.sum()), "rejected_not_ok": int((~raw["ok"]).sum()),
            "rejected_hard": int((raw["ok"] & raw["hard"]).sum()), "held_in_span": int((~span).sum()),
            "longest_hold": longest_run(~span)}


# ------------------------------------------------------------------------------------------------------------ drawing
def draw(frame, items):
    """items: [(box, colour, text)]"""
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame)
    pen = ImageDraw.Draw(image)
    for box, colour, text in items:
        pen.rectangle(tuple(box[:4]), outline=colour, width=3)
        pen.text((box[0] + 3, box[1] + 2), text, fill=colour)
    return np.asarray(image)


def frame_marks(p, name, refs, outs, states):
    if p not in states.get(name, {}):
        return []
    ref_state, out_state, _ = states[name][p]
    items = [(outs[p][j], COLORS["invented"], f"invented {outs[p][j][4]}") for j, s in enumerate(out_state)
             if s == "invented"]
    items += [(refs[p][i], COLORS[s], f"{s} {refs[p][i][4]} (real place)") for i, s in enumerate(ref_state)
              if s in ("missing", "displaced")]
    return items


# ------------------------------------------------------------------------------------------------------------ report
def render_inputs(root, names):
    from realook_composite import verify_stamp
    from vace_aligned import coverage_settings

    verify_stamp(E.SPRITE_STAMP)
    L.check_causvid_record(root, L.causvid_path())
    _, noise_sha = E.load_noises()
    threshold, erode = coverage_settings()
    checkpoints = {key: L.sha256_file(E.CHECKPOINTS[key]["path"]) for key in set(map(E.arm_checkpoint, names))}
    return {"noise_sha256": noise_sha, "code": E.code_hashes(),
            "keep_rule": {"alpha_threshold": threshold, "cover_erode": erode, "repaint": False,
                          "sprite_keep_alpha": E.SPRITE_KEEP},
            "sprite": {"file": str(E.SPRITE), "sha256": L.sha256_file(E.SPRITE)},
            "checkpoint_hashes": checkpoints}


def tracks_report(a):
    L.check_env()
    root, compare = a.root, a.root / "compare"
    names = tuple(a.arms)
    for scene in a.scenes:
        for name in names:
            path = root / "arms" / name / f"{scene}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
    shared = render_inputs(root, names)
    render_dtype = None
    compare.mkdir(parents=True, exist_ok=True)
    wh = E.WH
    sprite = E.load_sprite()
    keep = E.sprite_keep(sprite)
    ys, xs = np.nonzero(keep)
    ego_box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    detect, detector = E.load_detector(torch.device(L.DEVICE)) if a.detector is None else a.detector
    if detect is None:
        raise SystemExit(f"detector {detector}")
    print(f"DETECTOR {detector}", flush=True)
    summary = {"detector": detector, "arms": {n: E.ARMS[n]["label"] for n in names}, "drives": {}, "rule": {
        "classes": GROUPS, "min_score": MIN_SCORE, "min_box_wh_px": MIN_WH, "reference_covered_fraction": REF_COVERED,
        "match_iou": MATCH_IOU, "invent_iou": INVENT_IOU, "displace_distance_x_box": DISPLACE_DIST,
        "ego_iou": EGO_IOU, "track_iou": TRACK_IOU, "max_gap": MAX_GAP, "min_track": MIN_TRACK,
        "lost_fraction": LOST_FRACTION, "displaced_run": DISPLACED_RUN, "luma_bins": LUMA_BINS},
        "notes": ["heuristic; check the stills", f"CausVid licence: {L.CAUSVID_LICENSE}"]}
    for scene in a.scenes:
        drive = E.drive_inputs(scene, sprite)
        raw, selected = drive["raw"], drive["selected"]
        ticks = raw["ticks"].numpy()
        (rgb, coverage), (ego_rgb, ego_cov) = drive["variants"][False], drive["variants"][True]
        positions = [int(p) for p in np.flatnonzero(selected)]
        rows = tick_rows(scene, raw["src_ticks"].numpy() if "src_ticks" in raw else ticks)
        control = np.where(coverage[..., None], rgb, 0)
        fed = np.where(ego_cov[..., None], ego_rgb, 0)
        hole = ~coverage
        luma = {p: float((rgb[p].astype(np.float32) @ np.array([.299, .587, .114], np.float32))[coverage[p]].mean())
                if coverage[p].any() else 0.0 for p in positions}
        outputs, identities = {}, {}
        for name in names:
            path = root / "arms" / name / f"{scene}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            recorded = saved["identity"]
            if render_dtype is None:
                render_dtype = recorded["dtype"]
            ck = E.arm_checkpoint(name)
            expected = E.arm_identity(name, shared | {"dtype": render_dtype,
                                      "checkpoint_sha256": shared["checkpoint_hashes"][ck]}, drive["source"])
            if recorded != expected:
                changed = sorted(k for k in recorded.keys() | expected.keys() if recorded.get(k) != expected.get(k))
                raise ValueError(f"{path}: render identity mismatch in {changed}")
            if not torch.equal(saved["ticks"], raw["ticks"]) or not np.array_equal(saved["rendered"].numpy(), selected):
                raise ValueError(f"{path}: frame selection differs from the control")
            identities[name] = recorded
            outputs[name] = saved["rgb"].permute(0, 2, 3, 1).numpy()
        found = detect(control[positions])
        ref_boxes = {p: [b for b in keep_boxes(d, wh) if fraction(coverage[p], b) >= REF_COVERED]
                     for p, d in zip(positions, found)}
        row = {"held": held(selected, {k: raw[k].numpy() for k in ("ok", "hard")}), "arms": {},
               "reference_boxes": int(sum(len(v) for v in ref_boxes.values()))}
        rates = yaw_rates(scene, rows)
        turn = None
        if rates is not None and np.isfinite(rates[positions]).any():
            p = positions[int(np.nanargmax(np.abs(rates[positions])))]
            turn = p
            row["fastest_turn"] = {"tick": int(ticks[p]), "yaw_rate_deg_s": round(math.degrees(rates[p]), 1),
                                   "max_abs_yaw_rate_deg_s": round(math.degrees(np.nanmax(np.abs(rates))), 1)}
        else:
            row["fastest_turn"] = "no CAN bus pose data"
        crossing, cross_pos = crossing_track(ticks, positions, ref_boxes)
        row["crossing"] = crossing or "no reference track with >= 5 boxes"
        states, out_boxes_by = {}, {}
        for name in names:
            frames = outputs[name]
            found = detect(frames[positions])
            out_boxes = {p: [b for b in keep_boxes(d, wh) if not (b[4] == "vehicle" and iou(b, ego_box) >= EGO_IOU)]
                         for p, d in zip(positions, found)}
            counts, listed, states[name] = score_arm(ticks, positions, ref_boxes, out_boxes, hole)
            out_boxes_by[name] = out_boxes
            seam = E.seam_check(frames, selected)
            arm = {"identity": identities[name], "tracks": counts, "listed": listed,
                   "worst_seam": worst_seam(frames, control, selected, ticks),
                   "seam": {k: v for k, v in seam.items() if k != "change_by_phase"},
                   "ego_colour": ego_colour(frames, ego_rgb, keep, luma, positions),
                   "ego_keep_mae": round(float(np.abs(frames[positions].astype(np.float32)[:, keep]
                                                      - ego_rgb[positions].astype(np.float32)[:, keep]).mean()), 2)}
            if a.old_root:
                old = Path(a.old_root) / "arms" / name / f"{scene}.pt"
                if old.exists():
                    before = torch.load(old, map_location="cpu", weights_only=True)["rgb"].permute(0, 2, 3, 1).numpy()
                    arm["vs_old_root"] = {"file": str(old), "bit_identical": bool(np.array_equal(before, frames)),
                                          "max_abs_diff": int(np.abs(before.astype(np.int16) - frames).max())}
            row["arms"][name] = arm
            print(f"ARM {name} {scene} " + json.dumps({"tracks": counts, "seam": arm["worst_seam"],
                                                       "ego": arm["ego_colour"]}), flush=True)
        summary["drives"][scene] = row

        # sheets: real CAM_FRONT | control as fed | arms
        photos = {}

        def photo(i):
            if i not in photos:
                photos[i] = front_photo(rows[i], wh)
            return photos[i]

        columns = max(2, -(-(2 + len(names)) // 2))

        def sheet(i, j, title, marks=False):
            tiles = [L.tile(photo(j), f"real CAM_FRONT t{int(ticks[j]):04d} (synchronized)"),
                     L.tile(fed[j], "control as fed: our car + KEEP (holes black)")]
            for name in names:
                frame = outputs[name][j]
                if marks:
                    frame = draw(frame, frame_marks(j, name, ref_boxes, out_boxes_by[name], states))
                tiles.append(L.tile(frame, f"{E.arm_checkpoint(name)} | {E.ARMS[name]['label']}"))
            while len(tiles) % columns:
                tiles.append(L.tile(np.zeros((wh[1], wh[0], 3), np.uint8), ""))
            return L.grid(tiles, columns, f"{scene} t{int(ticks[i]):04d} | {title}")

        L.write_mp4((sheet(i, j, "CausVid 3-step ego KEEP, 832x480 joined windows") for i, j in
                     L.held_indices(selected)), compare / f"{scene}_side_by_side.mp4")
        mid = positions[len(positions) // 2]
        sheet(mid, mid, "middle tick").convert("RGB").save(compare / f"{scene}_mid_t{int(ticks[mid]):04d}.jpg",
                                                             quality=90)
        if turn is not None:
            sheet(turn, turn, f"fastest turn ({row['fastest_turn']['yaw_rate_deg_s']} deg/s), boxes: red invented, "
                              "yellow missing, orange displaced", marks=True).convert("RGB").save(
                compare / f"{scene}_turn_t{int(ticks[turn]):04d}.jpg", quality=90)
        if cross_pos is not None:
            sheet(cross_pos, cross_pos, f"crossing {crossing['class']} ({crossing['sideways_px_per_tick']} px/tick "
                                        "sideways)", marks=True).convert("RGB").save(
                compare / f"{scene}_crossing_t{int(ticks[cross_pos]):04d}.jpg", quality=90)
        worst = max(names, key=lambda n: (row["arms"][n]["worst_seam"] or {}).get("score", 0), default=None)
        if worst and row["arms"][worst]["worst_seam"]:
            k = row["arms"][worst]["worst_seam"]["index"]
            for j in (k, k + 1):
                sheet(j, j, f"worst seam ({worst}): ticks {int(ticks[k])} -> {int(ticks[k + 1])}").convert("RGB").save(
                    compare / f"{scene}_seam_{worst}_t{int(ticks[j]):04d}.jpg", quality=90)
        for name in names:
            def flagged(p):
                return len(frame_marks(p, name, ref_boxes, out_boxes_by[name], states))
            p = max(positions, key=flagged)
            if flagged(p):
                sheet(p, p, f"most flagged tick for {name}: red invented, yellow missing, orange displaced "
                            "(real place)", marks=True).convert("RGB").save(
                    compare / f"{scene}_flagged_{name}_t{int(ticks[p]):04d}.jpg", quality=90)
    L.atomic_json(summary, compare / "summary.json")
    lines = [f"# CausVid 3-step ego KEEP, {wh[0]}x{wh[1]}: track-level check", "", f"Detector: {detector}", "",
             "| drive | arm | veh tracks (ref) | veh missing | veh displaced | veh invented covered / hole | "
             "ped tracks (ref) | ped missing | ped displaced | ped invented covered / hole | worst seam (tick, x local, "
             "x control) | ego MAE by light |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for scene, row in summary["drives"].items():
        for name, arm in row["arms"].items():
            v, p, s = arm["tracks"]["vehicle"], arm["tracks"]["pedestrian"], arm["worst_seam"] or {}
            light = ", ".join(f"{k} {d['mae']} ({d['frames']})" for k, d in arm["ego_colour"].items())
            lines.append(
                f"| {scene} | {name} | {v['reference_tracks']} | {v['missing']} | {v['displaced']} | "
                f"{v['invented_on_covered']} / {v['invented_in_hole']} | {p['reference_tracks']} | {p['missing']} | "
                f"{p['displaced']} | {p['invented_on_covered']} / {p['invented_in_hole']} | "
                f"t{s.get('tick', '-')} {s.get('over_local_median', '-')} / {s.get('control_over_local_median', '-')} "
                f"| {light} |")
    lines += ["", "| drive | ticks | accepted | rejected (not ok / hard) | longest hold | fastest turn | crossing |",
              "|---|---|---|---|---|---|---|"]
    for scene, row in summary["drives"].items():
        h, t, c = row["held"], row["fastest_turn"], row["crossing"]
        turn_text = t if isinstance(t, str) else f"t{t['tick']} {t['yaw_rate_deg_s']} deg/s"
        cross_text = c if isinstance(c, str) else f"{c['class']} t{c['ticks'][0]}-{c['ticks'][1]} " \
                                                  f"{c['sideways_px_per_tick']} px/tick"
        lines.append(f"| {scene} | {h['ticks']} | {h['accepted']} | {h['rejected_not_ok']} / {h['rejected_hard']} | "
                     f"{h['longest_hold']} | {turn_text} | {cross_text} |")
    (compare / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("REPORT_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ self-test
def self_test():
    global MANIFEST, DATAROOT
    # 1. frame matching and tracks: car A matched, car B displaced for 6 frames, pedestrian P missing, car C invented
    A, B, P = (100, 100, 200, 160, "vehicle", .9), (300, 100, 380, 150, "vehicle", .9), (500, 80, 520, 130, "pedestrian", .9)
    C = (600, 200, 700, 260, "vehicle", .9)
    shifted = (390, 100, 470, 150, "vehicle", .9)  # B moved by its width: IoU 0, centre 90 px away (<= 1.5 * 80)
    ref_state, out_state, link = match_frame([A, B, P], [A, shifted, C])
    assert ref_state == ["matched", "displaced", "missing"] and out_state == ["matched", "partner", "invented"], \
        (ref_state, out_state)
    far = (700, 300, 780, 350, "vehicle", .9)
    assert match_frame([B], [far])[0] == ["missing"]
    assert match_frame([B], [(310, 100, 390, 150, "pedestrian", .9)])[0] == ["missing"]  # other class never pairs
    positions = list(range(10))
    ticks = np.arange(100, 110)
    ref = {p: [A, B, P] for p in positions}
    out = {p: [A, shifted if p < 6 else B, C] for p in positions}
    out[3] = [A, shifted]  # C drops out for one frame: still one track (gap 1)
    hole = np.zeros((10, 480, 832), bool)
    hole[:, 180:300, 580:720] = True  # C sits in a hole
    counts, listed, _ = score_arm(ticks, positions, ref, out, hole)
    v, p = counts["vehicle"], counts["pedestrian"]
    assert v["reference_tracks"] == 2 and v["displaced"] == 1 and v["missing"] == 0, v
    assert v["invented_in_hole"] == 1 and v["invented_on_covered"] == 0, v
    assert p["reference_tracks"] == 1 and p["missing"] == 1, p
    assert listed["displaced"][0]["ticks"] == [100, 109] and listed["invented"][0]["boxes"] == 9
    out2 = {q: [A, shifted if q < 4 else B, C] for q in positions}  # displaced only 4 frames: not persistent
    assert score_arm(ticks, positions, ref, out2, ~hole)[0]["vehicle"]["displaced"] == 0
    assert score_arm(ticks, positions, ref, out2, ~hole)[0]["vehicle"]["invented_on_covered"] == 1
    assert keep_boxes([(0, 0, 30, 20, "car", .9), (0, 0, 20, 20, "car", .9), (0, 0, 10, 20, "person", .9),
                       (0, 0, 10, 20, "person", .4), (0, 0, 50, 50, "dog", .9)], (832, 480)) == \
        [(0, 0, 30, 20, "vehicle", .9), (0, 0, 10, 20, "pedestrian", .9)]
    print("SELFTEST matching, tracks, invented / missing / displaced", flush=True)

    # 2. seams, lighting, held ticks, crossing
    frames = np.zeros((12, 4, 4, 3), np.uint8)
    for i in range(1, 12):
        frames[i] = frames[i - 1] + (40 if i == 7 else 2)
    selected = np.ones(12, bool)
    seam = worst_seam(frames, np.zeros_like(frames), selected, np.arange(12))
    assert seam["tick"] == 6 and seam["next_tick"] == 7 and seam["over_local_median"] == 20.0, seam
    seam = worst_seam(frames, frames, selected, np.arange(12))  # the control jumps there too: not the render's fault
    assert seam["score"] <= 1.0 + 1e-9, seam
    keep = np.zeros((4, 4), bool)
    keep[1:3, 1:3] = True
    out_rgb = np.full((3, 4, 4, 3), 100, np.uint8)
    ego = np.full((3, 4, 4, 3), 90, np.uint8)
    colour = ego_colour(out_rgb, ego, keep, {0: 50.0, 1: 120.0, 2: 130.0}, [0, 1, 2])
    assert colour["dark"]["frames"] == 1 and colour["bright"]["frames"] == 2 and colour["bright"]["mae"] == 10.0
    assert colour["dark"]["signed_rgb"] == [10.0, 10.0, 10.0] and "dim" not in colour
    sel = np.array([0, 1, 1, 0, 0, 0, 1, 1, 0], bool)
    ok = np.array([1, 1, 1, 0, 1, 0, 1, 1, 1], bool)
    hard = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1], bool)
    assert held(sel, {"ok": ok, "hard": hard}) == {"ticks": 9, "accepted": 4, "rejected_not_ok": 2, "rejected_hard": 2,
                                                   "held_in_span": 3, "longest_hold": 3}
    still = [(100 + 60 * k, 300, 140 + 60 * k, 330, "vehicle", .9) for k in range(3)]
    boxes = {q: still + [(300 + 15 * q, 360, 340 + 15 * q, 390, "vehicle", .9)] for q in range(8)}
    cross, mid = crossing_track(np.arange(8), list(range(8)), boxes)
    assert cross["sideways_px_per_tick"] == 15.0 and cross["ticks"] == [0, 7] and mid == 4, cross
    print("SELFTEST seams, ego colour by light, held ticks, crossing traffic", flush=True)

    # 3. manifest rows, real photo, CAN yaw
    from PIL import Image

    saved = (MANIFEST, DATAROOT)
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        try:
            MANIFEST, DATAROOT = tmp / "manifest.json", tmp
            files = [f"samples/{c}/x__{c}__{t}.jpg" for c in ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
                     for t in (1,)]
            MANIFEST.write_text(json.dumps({"scene-x": [{"tick": t, "t_us": 1_000_000 * t, "files": files}
                                                        for t in range(3)]}))
            (tmp / "samples/CAM_FRONT").mkdir(parents=True)
            Image.new("RGB", (160, 90), (200, 10, 10)).save(tmp / files[1])
            rows = tick_rows("scene-x", np.array([0, 2]))
            assert [r["tick"] for r in rows] == [0, 2] and front_file(rows[0]).name.endswith("__CAM_FRONT__1.jpg")
            image = front_photo(rows[0], (64, 48))
            assert image.shape == (48, 64, 3) and np.abs(image[24, 32].astype(int) - (200, 10, 10)).max() <= 8 \
                and not image[0].any() and image[6:42].min(axis=(0, 1))[0] > 150  # JPEG: near, not exact
            try:
                tick_rows("scene-x", np.array([5]))
                raise AssertionError("a tick outside the manifest must be refused")
            except ValueError:
                pass
            assert yaw_rates("scene-x", rows) is None
            (tmp / "can_bus").mkdir()
            (tmp / "can_bus/scene-x_pose.json").write_text(json.dumps(
                [{"utime": 100_000 * k, "rotation_rate": [0, 0, 0.1 * k]} for k in range(30)]))
            rates = yaw_rates("scene-x", rows)
            assert abs(rates[0] - 0.25) < 1e-9 and abs(rates[1] - 2.0) < 1e-9, rates  # k 0..5 and 15..25
        finally:
            MANIFEST, DATAROOT = saved
    print("SELFTEST manifest rows, CAM_FRONT photo, CAN yaw", flush=True)
    end_to_end_test()
    print("SELFTEST_OK", flush=True)


def end_to_end_test():
    """Fake drive + fake arms + a fake detector keyed on pixel marks: the report writes MP4s, stills and counts."""
    from unittest.mock import patch

    from PIL import Image

    global MANIFEST, DATAROOT
    saved = (E.WH, E.drive_inputs, E.load_sprite, MANIFEST, DATAROOT)
    n, wh = 12, (64, 48)
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        try:
            E.WH = wh
            MANIFEST, DATAROOT = tmp / "manifest.json", tmp
            files = ["samples/CAM_FRONT/f.jpg"]
            MANIFEST.write_text(json.dumps({"scene-a": [{"tick": t, "t_us": t, "files": files} for t in range(n)]}))
            (tmp / "samples/CAM_FRONT").mkdir(parents=True)
            Image.new("RGB", (64, 36), (0, 200, 0)).save(tmp / files[0])
            alpha = np.zeros((48, 64), np.float32)
            alpha[36:46, 26:38] = 1
            sprite = {"rgb": np.full((48, 64, 3), .8, np.float32), "alpha": alpha, "shadow": np.zeros((48, 64), np.float32)}
            E.load_sprite = lambda path=None: sprite
            rgb = np.full((n, 48, 64, 3), 120, np.uint8)
            rgb[:, 0, 0, 0] = 1  # stream mark: 1 = control
            rgb[:, 0, 0, 1] = np.arange(n)
            coverage = np.ones((n, 48, 64), bool)
            coverage[:, 30:, 40:] = False
            ok = torch.ones(n, dtype=torch.bool)
            ok[4] = False
            raw = {"ticks": torch.arange(n), "ok": ok, "hard": torch.zeros(n, dtype=torch.bool)}
            ego_cov = coverage | (alpha >= .5)
            ego_rgb = rgb.copy()
            ego_rgb[:, alpha >= .5] = 204
            E.drive_inputs = lambda scene, sp: {"raw": raw, "selected": ok.numpy(), "source": {},
                                                "variants": {False: (rgb, coverage), True: (ego_rgb, ego_cov)}}
            names = ("c_cv3_zeros_s13_egoctl", "carft500_egoctl")
            provenance = {"noise_sha256": {0: "noise-0"}, "code": {}, "keep_rule": {}, "sprite": {},
                          "checkpoint_hashes": {E.arm_checkpoint(name): E.arm_checkpoint(name) for name in names}}
            for k, name in enumerate(names):
                frames = ego_rgb.copy()
                frames[:, 0, 0, 0] = 2 + k
                frames[:, 0, 0, 1] = np.arange(n)
                frames[~ok.numpy()] = 0
                identity = E.arm_identity(name, provenance | {"dtype": "torch.float32",
                                          "checkpoint_sha256": E.arm_checkpoint(name)}, {})
                path = tmp / "root" / "arms" / name / "scene-a.pt"
                L.atomic_torch_save({"ticks": raw["ticks"], "rendered": ok, "identity": identity,
                                     "rgb": torch.from_numpy(frames).permute(0, 3, 1, 2)}, path)
            car, ego_car = (2, 2, 30, 22, "car", .9), (26, 36, 38, 46, "car", .95)

            def detect(frames):  # control: one car; arm 2 (03000): the same car + ours; arm 3 (carft): only ours
                out = []
                for f in frames:
                    stream = int(f[0, 0, 0])
                    out.append({1: [car], 2: [car, ego_car], 3: [ego_car]}.get(stream, []))
                return out

            saved_min = dict(MIN_WH)
            MIN_WH.update(vehicle=(8, 8), pedestrian=(4, 8))
            a = argparse.Namespace(root=tmp / "root", scenes=("scene-a",), arms=names,
                                   detector=(detect, "fake"), old_root=None)
            try:
                with patch(f"{__name__}.render_inputs", return_value=provenance):
                    tracks_report(a)
                    stale = torch.load(path, weights_only=True)
                    stale["identity"]["noise_sha256"] = "different-noise"
                    L.atomic_torch_save(stale, path)
                    try:
                        tracks_report(a)
                    except ValueError as error:
                        assert "render identity mismatch in ['noise_sha256']" in str(error), error
                    else:
                        raise AssertionError("report accepted mismatched noise")
            finally:
                MIN_WH.clear()
                MIN_WH.update(saved_min)
            summary = json.loads((tmp / "root/compare/summary.json").read_text())
            row = summary["drives"]["scene-a"]
            good, bad = row["arms"]["c_cv3_zeros_s13_egoctl"]["tracks"], row["arms"]["carft500_egoctl"]["tracks"]
            assert good["vehicle"] == {"reference_tracks": 1, "missing": 0, "displaced": 0, "output_tracks": 1,
                                       "invented_on_covered": 0, "invented_in_hole": 0}, good  # our car excluded
            assert bad["vehicle"]["missing"] == 1, bad
            assert row["held"]["accepted"] == n - 1 and row["fastest_turn"] == "no CAN bus pose data"
            compare = tmp / "root/compare"
            assert (compare / "scene-a_side_by_side.mp4").stat().st_size > 0
            assert list(compare.glob("scene-a_mid_t*.jpg")) and list(compare.glob("scene-a_flagged_carft500_egoctl_t*.jpg"))
            assert not list(compare.glob("scene-a_flagged_c_cv3_zeros_s13_egoctl_t*.jpg"))
            assert (compare / "summary.md").read_text().count("| scene-a |") == 3
        finally:
            E.WH, E.drive_inputs, E.load_sprite, MANIFEST, DATAROOT = saved
    print("SELFTEST fake end-to-end: report, MP4, stills, our car never counted", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tracks", "self-test"))
    parser.add_argument("--root", type=Path, default=Path("runs/realook/live_egoctl_more"))
    parser.add_argument("--scenes", type=E.scene_list, default=E.SCENES)
    parser.add_argument("--arms", type=E.arm_list, default=("c_cv3_zeros_s13_egoctl", "c_cv3_zeros_s13_egoctl_n1"))
    parser.add_argument("--old-root", type=Path, default=None)
    a = parser.parse_args()
    a.detector = None
    if a.stage == "self-test":
        self_test()
    else:
        tracks_report(a)


if __name__ == "__main__":
    main()
