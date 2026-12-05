"""Plan and measure the empty-road oracle and camera-only road-reach check."""
import argparse
from pathlib import Path
from statistics import mean

from path3_metrics import write_json
from path3_s2_integrity import read, sha256, verify_series

ROOT = Path("runs/path3_empty_s2")
OUT = ROOT / "gate0"
ALIGNED = ROOT / "gate0-aligned"
M1 = Path("runs/path3_m1")
MESH = Path("runs/path3_mesh_s2")
TRAIN = Path("runs/path3_train")


def plan():
    split = read(M1 / "split.json")
    rows = read(M1 / "stage1_manifest.json")
    assert sorted(rows) == sorted(split["scenes"]) and sum(map(len, rows.values())) == 975
    train = read(TRAIN / "stage1_manifest.json")
    assert len(train) == 144 and sum(map(len, train.values())) == 28299
    OUT.mkdir(parents=True, exist_ok=True)
    for scene, frames in rows.items():
        write_json(OUT / f"{scene}.json", {scene: [frame["tick"] for frame in frames]})
    plan = {scene: [row["tick"] for row in frames] for scene, frames in train.items()}
    write_json(ROOT / "train.json", plan)
    scenes = sorted(plan)[::14][:10]
    written = {scene: [plan[scene][len(plan[scene]) * q // 5] for q in range(1, 5)] for scene in scenes}
    assert len(written) == 10 and sum(map(len, written.values())) == 40
    write_json(OUT / "road-sample.json", written)


def capture_audit(scene, folder="val", manifest=None, prefix=None):
    root = OUT / folder / "keys" / scene
    expected = read(manifest or OUT / f"{scene}.json")[scene]
    assert (root / "DONE").is_file()
    receipts = read(root / "empty_capture.json")
    assert sorted(map(int, receipts)) == expected
    assert sorted(path.name for path in root.glob("t*.png")) == [f"t{tick:04d}.png" for tick in expected]
    full_ticks = len(expected)
    full_archive_matches = sum(row["archive_max_abs_rgb"] == 0 for row in receipts.values())
    if prefix is not None:
        assert 17 <= prefix <= full_ticks and expected[:prefix] == list(range(prefix))
        receipts = {str(tick): receipts[str(tick)] for tick in expected[:prefix]}
    fields = ("camera_pose_exact", "ego_pose_exact", "restored_rgb_exact", "outside_geometry_and_shadow_rgb_exact")
    result = {field: all(row[field] for row in receipts.values()) for field in fields}
    result.update(
        archive_jpeg_exact_ticks=sum(row["archive_jpeg_exact"] for row in receipts.values()),
        archive_rgb_exact_ticks=sum(row["archive_max_abs_rgb"] == 0 for row in receipts.values()),
        archive_max_abs_rgb=max(row["archive_max_abs_rgb"] for row in receipts.values()),
        archive_mean_abs_rgb=mean(row["archive_mean_abs_rgb"] for row in receipts.values()),
        restored_rgb_exact_ticks=sum(row["restored_rgb_exact"] for row in receipts.values()),
        ticks=len(receipts), full_drive_ticks=full_ticks, full_drive_archive_rgb_exact_ticks=full_archive_matches,
        actor_instances_hidden=sum(row["actors_hidden"] for row in receipts.values()),
        pixels_changed=sum(row["changed_pixels"] for row in receipts.values()),
        shadow_pixels=sum(row["shadow_pixels"] for row in receipts.values()),
        traffic_roots_visible_during_empty=sum(row["traffic_roots_visible_during_empty"] for row in receipts.values()),
    )
    assert result["actor_instances_hidden"] > 0 and result["pixels_changed"] > 0
    return result


def pack_gate(scene, *, aligned=False):
    import numpy as np
    from PIL import Image
    import torch

    from mrv.carmap import CROP, H, W
    from path3_mesh_ablation import STILLS
    from path3_mesh_s2 import composite
    from path3_panels import open_rgb, sheet

    audit = capture_audit(scene)
    output = ALIGNED if aligned else OUT
    root = output / "parts" / scene
    root.mkdir(parents=True, exist_ok=True)
    mattes = (ALIGNED if aligned else MESH) / "val-sealed/controls" / scene
    name = f"{scene}_s0"
    reference = torch.load(M1 / "a-latents" / f"{name}.pt", map_location="cpu", weights_only=True)
    ticks = reference["ticks"].tolist()
    assert ticks == read(OUT / f"{scene}.json")[scene]
    stems = [f"t{tick:04d}" for tick in ticks]
    mesh_digest = verify_series(mattes, [f"{stem}{suffix}.png" for stem in stems for suffix in ("", ".matte")])
    frames = np.empty((len(ticks), H, W, 3), dtype=np.uint8)
    raw_frames = np.empty_like(frames) if aligned else None
    panels = output / "panels"
    panels.mkdir(parents=True, exist_ok=True)
    for i, (tick, stem) in enumerate(zip(ticks, stems, strict=True)):
        raw = open_rgb(mattes / f"{stem}.png")
        empty = open_rgb(OUT / "val/keys" / scene / f"{stem}.png")
        with Image.open(mattes / f"{stem}.matte.png") as matte:
            assert matte.mode == "RGBA"
            frames[i] = composite(np.asarray(raw), np.asarray(matte), np.asarray(empty))
        if aligned:
            raw_frames[i] = np.asarray(raw)
        if tick == STILLS[scene]:
            key = open_rgb(M1 / "keys" / scene / f"{stem}.jpg")
            cells = (raw, empty, Image.fromarray(frames[i]), key)
            if aligned:
                def ego_bounds(image):
                    r, g, b = np.asarray(image)[170:, 180:333].transpose(2, 0, 1)
                    y, x = np.where((r >= 45) & (r >= 1.5 * g) & (r >= 1.4 * b))
                    return [int(x.min() + 180), int(y.min() + 170), int(x.max() + 180), int(y.max() + 170)]

                raw_bounds, key_bounds = ego_bounds(raw), ego_bounds(empty)
                delta = max(abs(a - b) for a, b in zip(raw_bounds, key_bounds, strict=True))
                assert delta <= 1 and raw_bounds[-1] == H - 1, (scene, tick, raw_bounds, key_bounds)
                write_json(root / "ego-alignment.json", {"tick": tick, "aligned_2x_raw": raw_bounds,
                                                        "empty_game_key": key_bounds, "max_delta_px": delta})
            label = "Aligned 2x Raw Mesh" if aligned else "2x Raw Mesh"
            still_scene = scene.removeprefix("scene-") if aligned else scene
            sheet(cells, scene, tick, True, (label, "Empty Game Key", "Oracle Composite", "Game Key"), "").save(
                panels / f"{still_scene}_{stem}.png")
    metadata = {field: reference[field] for field in ("ticks", "ok", "hard", "restart")}
    variants = ((root / "aligned_gate0", frames), (root / "aligned_2x_raw", raw_frames)) if aligned else ((root, frames),)
    for dest, rgb in variants:
        path = dest / "rgb" / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(metadata | {"rgb": torch.from_numpy(np.ascontiguousarray(rgb[:, CROP:].transpose(0, 3, 1, 2))),
                               "method": dest.name if aligned else "2x mesh over empty game key",
                               "control_sha256": mesh_digest}, path)
    write_json(root / "capture-audit.json", audit)


def score_gate(scene, variant=None):
    from path3_mesh_ablation import score

    root = (OUT if variant is None else ALIGNED) / "parts" / scene
    if variant is not None:
        root /= variant
    score(root, scene, root / "rgb" / f"{scene}_s0.pt")


def merge_aligned():
    from mrv.carmap import CROP
    from path3_mesh_eval import METRICS, RGB_SHA, SCORER_SHA

    old_gate = read(OUT / "summary.json")
    old_raw = read(MESH / "eval/step-02000-ablation/summary.json")
    for source in (old_gate, old_raw):
        assert (source["seed"], source["top_crop_rows"], source["signed_placement_ticks"]) == (0, CROP, 199)
        assert source["score_rgb_sha256"] == RGB_SHA and source["scorer_sha1_prefix"] == SCORER_SHA
    baseline = read(M1 / "model_a_signed.json")
    scenes = read(M1 / "split.json")["scenes"]
    assert len(scenes) == 5 and set(scenes) == set(old_gate["drives"]) == set(old_raw["drives"])
    drives = {}
    for scene in scenes:
        root = ALIGNED / "parts" / scene
        name = f"{scene}_s0"
        base = baseline["drives"][name]
        entries = {"old_2x_raw": old_raw["drives"][scene]["raw_2x"], "old_gate0": old_gate["drives"][scene],
                   "model_a": base}
        for variant in ("aligned_2x_raw", "aligned_gate0"):
            dest = root / variant
            score = read(dest / "score.json")
            binding = score["binding"]
            assert binding["score_rgb"] == RGB_SHA and binding["temporal_metrics"] == baseline["binding"]["temporal_metrics"]
            assert binding["weights"] == baseline["binding"]["weights"] and binding["bound_before_scoring"]
            assert binding["inputs"] == {f"{name}.pt": sha256(dest / "rgb" / f"{name}.pt")}
            measured = score["drives"][name]
            assert measured["scorer_sha"] == SCORER_SHA
            assert all(measured[field] == base[field] for field in ("ticks", "accepted", "placement_ticks"))
            entries[variant] = measured
        ticks = base["placement_ticks"]
        assert ticks == old_raw["drives"][scene]["placement_ticks"] == entries["old_gate0"]["placement_ticks"]
        assert all(base[m] == old_raw["drives"][scene]["model_a"][m] for m in METRICS)
        ego = read(root / "ego-alignment.json")
        assert ego["max_delta_px"] <= 1
        capture = read(root / "capture-audit.json")
        assert capture == entries["old_gate0"]["capture"] and capture["traffic_roots_visible_during_empty"] == 0
        drives[scene] = {"placement_ticks": ticks, "ego_alignment": ego,
                         **{variant: {m: row[m] for m in METRICS} for variant, row in entries.items()}}
    count = sum(len(d["placement_ticks"]) for d in drives.values())
    assert count == 199 and CROP == 32
    macro = {variant: {m: mean(row[variant][m] for row in drives.values()) for m in METRICS} for variant in entries}
    oracle = macro["aligned_gate0"]
    gates = {"car_f1": oracle["car_f1"] >= .53, "road_iou": oracle["road_iou"] >= .85}
    write_json(ALIGNED / "summary.json", {
        "seed": 0, "top_crop_rows": CROP, "signed_placement_ticks": count, "scorer_sha1_prefix": SCORER_SHA,
        "score_rgb_sha256": RGB_SHA, "macro": macro, "numeric_gates": gates, "passed": all(gates.values()),
        "drives": drives,
    })
    print("ALIGNED_EMPTY_ROAD_ORACLE", oracle, gates, flush=True)


def merge():
    from path3_mesh_eval import METRICS, RGB_SHA, SCORER_SHA

    split = read(M1 / "split.json")
    baseline = read(M1 / "model_a_signed.json")["drives"]
    drives = {}
    for scene in split["scenes"]:
        root = OUT / "parts" / scene
        name = f"{scene}_s0"
        score = read(root / "score.json")
        assert score["binding"]["inputs"] == {f"{name}.pt": sha256(root / "rgb" / f"{name}.pt")}
        result = score["drives"][name]
        assert result["scorer_sha"] == SCORER_SHA and result["placement_ticks"] == baseline[name]["placement_ticks"]
        drives[scene] = {key: result[key] for key in (*METRICS, "placement_ticks")}
        drives[scene]["capture"] = read(root / "capture-audit.json")
    placements = sum(len(row["placement_ticks"]) for row in drives.values())
    assert placements == 199 and len(drives) == 5
    macro = {metric: mean(row[metric] for row in drives.values()) for metric in METRICS}
    captures = [row["capture"] for row in drives.values()]
    pilot = read(OUT / "archive-parity.json")
    gates = {"car_f1": macro["car_f1"] >= .53, "road_iou": macro["road_iou"] >= .85,
             "traffic_hidden": all(audit["traffic_roots_visible_during_empty"] == 0 for audit in captures),
             "archived_test_scene_reproduced": pilot["archive_rgb_exact_ticks"] == pilot["ticks"],
             "capture_pose_and_background": all(audit["camera_pose_exact"] and audit["ego_pose_exact"]
                                                and audit["outside_geometry_and_shadow_rgb_exact"] for audit in captures)}
    write_json(OUT / "summary.json", {"seed": 0, "top_crop_rows": 32, "signed_placement_ticks": placements,
                                      "score_rgb_sha256": RGB_SHA, "scorer_sha1_prefix": SCORER_SHA,
                                      "macro": macro, "numeric_gates": gates, "archive_parity": pilot, "drives": drives})
    print("EMPTY_ROAD_ORACLE", macro, gates, flush=True)


def road(shard, shards):
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from transformers import (AutoImageProcessor, Mask2FormerForUniversalSegmentation,
                              SegformerForSemanticSegmentation, SegformerImageProcessor)

    from mrv.nusc import CAMS
    from path3_control import GROUND, ROAD_MODEL, compose_road, road_projection
    from path3_panels import open_rgb

    schedule = read(OUT / "road-sample.json")
    manifest = read(TRAIN / "stage1_manifest.json")
    processor = SegformerImageProcessor.from_pretrained(ROAD_MODEL, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(ROAD_MODEL, local_files_only=True).cuda().half().eval()
    assert model.config.id2label[0].lower() == "road" and model.config.id2label[1].lower() == "sidewalk"
    signed_model = "facebook/mask2former-swin-large-cityscapes-panoptic"
    key_processor = AutoImageProcessor.from_pretrained(signed_model, local_files_only=True)
    key_model = Mask2FormerForUniversalSegmentation.from_pretrained(signed_model, local_files_only=True).cuda().eval()
    road_id = next(key for key, label in key_model.config.id2label.items() if label.lower() == "road")

    @torch.inference_mode()
    def road_prob(images, width, height):
        batch = processor(images=images, size={"width": 800, "height": 448}, return_tensors="pt").pixel_values.cuda().half()
        logits = model(pixel_values=batch).logits.float()
        logits = torch.nn.functional.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits.softmax(1)[:, 0].cpu().numpy()

    @torch.inference_mode()
    def reference_road(image):
        scaled = image.resize((image.width * 2, image.height * 2), Image.Resampling.BICUBIC)
        batch = key_processor(images=scaled, return_tensors="pt").to("cuda")
        pan = key_processor.post_process_panoptic_segmentation(key_model(**batch), threshold=.5,
                                                               target_sizes=[(image.height, image.width)])[0]
        ids = [region["id"] for region in pan["segments_info"] if region["label_id"] == road_id]
        return np.isin(pan["segmentation"].cpu().numpy(), ids)

    kernel = np.ones((7, 7), dtype=np.uint8)
    results = {}
    for scene in sorted(schedule)[shard::shards]:
        calibs = read(Path("runs/path3_s2/train") / f"{scene}_calib.json")
        narrow, wide = ([road_projection(calibs[cam], min_incidence=incidence, max_distance=distance)
                         for cam in CAMS] for incidence, distance in ((.065, 30), (.035, 45)))
        distance = np.linalg.norm(GROUND[..., :2], axis=-1)
        results[scene] = []
        for row in manifest[scene]:
            tick = row["tick"]
            if tick not in schedule[scene]:
                continue
            rgb = [open_rgb(Path("data/nuscenes_full") / file) for file in row["files"]]
            probs = road_prob(rgb, 800, 448)
            support, predictions = [], []
            for projections in (narrow, wide):
                merged = compose_road(rgb, probs, projections)
                predictions.append(((merged != (76, 78, 80)).any(-1) & (merged != (174, 194, 202)).any(-1)))
                support.append(np.logical_or.reduce([
                    (weights > 0) & (uv[..., 0] >= .5) & (uv[..., 0] < image.width - .5)
                    & (uv[..., 1] >= .5) & (uv[..., 1] < image.height - .5)
                    for (uv, weights), image in zip(projections, rgb, strict=True)]))
            empty = open_rgb(OUT / "road-keys/keys" / scene / f"t{tick:04d}.png")
            truth = reference_road(empty)
            boundary = cv2.morphologyEx(truth.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
            new_coverage = support[1] & ~support[0]
            bands = {"0-15m": support[0] & (distance < 15), "15-30m": support[0] & (distance >= 15) & (distance < 30),
                     "new_far": new_coverage & (distance >= 15), "new_far_30m_plus": new_coverage & (distance >= 30)}
            results[scene].append({"tick": tick, "bands": {
                band: [{"intersection": int((candidate & truth & region & boundary).sum()),
                        "union": int(((candidate | truth) & region & boundary).sum())} for candidate in predictions]
                for band, region in bands.items()}})
        assert len(results[scene]) == len(schedule[scene])
        print("ROAD_REACH", scene, flush=True)
    write_json(OUT / f"road-part-{shard}.json", results)


def road_merge(shards):
    drives = {scene: rows for shard in range(shards) for scene, rows in read(OUT / f"road-part-{shard}.json").items()}
    expected = read(OUT / "road-sample.json")
    assert expected == {scene: [row["tick"] for row in rows] for scene, rows in drives.items()}
    rows = [row["bands"] for frames in drives.values() for row in frames]
    metrics = {}
    for band in rows[0]:
        ious = []
        for candidate in range(2):
            intersection = sum(row[band][candidate]["intersection"] for row in rows)
            union = sum(row[band][candidate]["union"] for row in rows)
            ious.append({"intersection": intersection, "union": union, "iou": intersection / union if union else None})
        metrics[band] = ious
    near, middle, far = ([measurement["iou"] for measurement in metrics[band]]
                         for band in ("0-15m", "15-30m", "new_far"))
    use_wide = None not in (*near, *middle, *far) and far[1] > far[0] and near[1] >= near[0] and middle[1] >= middle[0]
    write_json(OUT / "road-reach.json", {"scenes": len(drives), "ticks": len(rows), "boundary_radius_px": 3,
                                        "reference": "Mask2Former road boundaries on empty game keys",
                                        "projection_ranges": [[.065, 30], [.035, 45]], "bands": metrics,
                                        "selected": [.035, 45] if use_wide else [.065, 30], "drives": drives})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("plan")
    audit_command = commands.add_parser("audit")
    audit_command.add_argument("scene")
    audit_command.add_argument("--folder", default="val")
    audit_command.add_argument("--manifest", type=Path)
    audit_command.add_argument("--prefix", type=int, help="audit a contiguous prefix, while recording the full-drive result")
    audit_command.add_argument("--record", type=Path)
    commands.add_parser("gate").add_argument("scene")
    commands.add_parser("merge")
    commands.add_parser("aligned-pack").add_argument("scene")
    cmd = commands.add_parser("aligned-score")
    cmd.add_argument("scene")
    cmd.add_argument("variant", choices=("aligned_gate0", "aligned_2x_raw"))
    commands.add_parser("aligned-merge")
    cmd = commands.add_parser("road")
    cmd.add_argument("shard", type=int)
    cmd.add_argument("shards", type=int)
    commands.add_parser("road-merge").add_argument("shards", type=int)
    args = parser.parse_args()
    if args.mode == "audit":
        audit = capture_audit(args.scene, args.folder, args.manifest, args.prefix)
        print(audit, flush=True)
        assert audit["archive_rgb_exact_ticks"] == audit["ticks"] and audit["traffic_roots_visible_during_empty"] == 0
        assert all(audit[field] for field in ("camera_pose_exact", "ego_pose_exact",
                                             "outside_geometry_and_shadow_rgb_exact"))
        if args.record:
            write_json(args.record, {"scene": args.scene, **audit})
    elif args.mode == "gate":
        pack_gate(args.scene)
        score_gate(args.scene)
    elif args.mode == "aligned-pack":
        pack_gate(args.scene, aligned=True)
    elif args.mode == "aligned-score":
        score_gate(args.scene, args.variant)
    elif args.mode == "aligned-merge":
        merge_aligned()
    elif args.mode == "road":
        road(args.shard, args.shards)
    elif args.mode == "road-merge":
        road_merge(args.shards)
    elif args.mode == "plan":
        plan()
    else:
        merge()
