"""Experiment W (council/PLAN-bev.md): cache BEVFormer-base BEV features for the renderer, and the sanity gate.

Run inside envs/bev from bev/BEVFormer (slurm/bev_extract.sh does this):
  python ../../scripts/bev_extract.py --split val --eval        # val features + official nuScenes detection metrics
  python ../../scripts/bev_extract.py --split train --shard 0/4 # train features, one of 4 shards

The model runs recurrently through each scene in time order (2 Hz keyframes, memory reset at scene start), exactly
as in BEVFormer's own test. After each frame we take its BEV embedding (200 x 200 x 256, 0.512 m cells over
+-51.2 m in the LIDAR_TOP frame) and resample it onto our ego-frame grid in front of the car: x (forward)
-8 .. +41 m, y (left) -16.4 .. +16.4 m, sampled at 96 x 64 points and 2x2 average-pooled -> 48 x 32 cells of
~1.02 m, 256 channels, fp16. Saved as data/bev/<scene>.pt {bev (n,256,32,48), sample_tokens, x_range, y_range}:
row 0 is the left edge (+16.4 m), rows go to the right; column 0 is 8 m behind the car, columns go forward.
"""
import argparse, importlib, json, os, sys
from time import monotonic
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--config", default="projects/configs/bevformer/bevformer_base.py")
p.add_argument("--ckpt", default="../ckpts/bevformer_r101_dcn_24ep.pth")
p.add_argument("--split", default="val", choices=["train", "val"])
p.add_argument("--shard", default="0/1")
p.add_argument("--eval", action="store_true", help="also run the official nuScenes detection evaluation (val, all scenes)")
p.add_argument("--out", default="../../data/bev")
p.add_argument("--limit_scenes", type=int, default=0)
p.add_argument("--scenes_file", default="", help="only these scenes (one name per line)")
p.add_argument("--boxes_out", default="", help="also save detected 3D boxes per sample token to this JSON (lidar frame)")
p.add_argument("--boxes_per_scene", action="store_true", help="with sweep manifests, use --boxes_out as a directory and save each finished scene")
p.add_argument("--no_feats", action="store_true", help="do not save BEV feature caches (boxes only)")
p.add_argument("--zero_canbus", action="store_true", help="P2 (PLAN-carmap): zero the can_bus ego-motion input (no non-camera motion)")
p.add_argument("--no_prev", action="store_true", help="P2: no previous BEV grid (video_test_mode off)")
p.add_argument("--fixed_calib", action="store_true", help="camera-only (drift check 26 Nov): camera -> lidar from the fixed rig calibration only; "
               "the converter's version also uses the per-camera timestamped ego poses (lidar-based localisation)")
p.add_argument("--sweep_manifest", default="", help="10 Hz Path 3 manifest; use each tick's six exposures")
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
if a.fixed_calib:
    a.zero_canbus = True  # the dataset rebuilds can_bus from the ego pose in get_data_info; only the run-time zeroing works
if a.sweep_manifest and not (a.fixed_calib and a.no_feats and a.boxes_out and not a.eval):
    p.error("--sweep_manifest requires --fixed_calib --no_feats --boxes_out and excludes --eval")
if a.boxes_per_scene and not (a.sweep_manifest and a.no_prev):
    p.error("--boxes_per_scene requires single-frame sweep inference (--sweep_manifest --no_prev)")

sys.path.insert(0, os.getcwd())
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from pyquaternion import Quaternion

cfg = Config.fromfile(a.config)
importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
from projects.mmdet3d_plugin.datasets.builder import build_dataloader

X0, X1, Y0, Y1, NX, NY = -8.0, 41.0, -16.4, 16.4, 48, 32
PC = cfg.point_cloud_range  # [-51.2, -51.2, -5, 51.2, 51.2, 3]
BH, BW = cfg.bev_h_, cfg.bev_w_

tcfg = cfg.data.test
tcfg.test_mode = True
tcfg.ann_file = cfg.data_root + f"nuscenes_infos_temporal_{a.split}.pkl"
ds = build_dataset(tcfg)
scenes = json.load(open(os.path.join(cfg.data_root, "v1.0-trainval", "scene.json")))
scene_name = {s["token"]: s["name"] for s in scenes}
names = sorted({scene_name[i["scene_token"]] for i in ds.data_infos})
si, sn = map(int, a.shard.split("/"))
keep = set(names[si::sn][: a.limit_scenes or None]) if not a.eval else set(names[: a.limit_scenes or None])
if a.scenes_file:  # the shard split applies to the listed scenes
    requested = set(open(a.scenes_file).read().split())
    if a.boxes_per_scene and requested - set(names):
        raise ValueError(f"Drives absent from the {a.split} detector dataset: {sorted(requested - set(names))}")
    keep = set(sorted(requested & set(names))[si::sn])
# keep BEVFormer's own (time-sorted) order; drop scenes of other shards and scenes already done
os.makedirs(a.out, exist_ok=True)
done = {n for n in keep if os.path.exists(f"{a.out}/{n}.pt")} if not (a.eval or a.sweep_manifest) else set()
ds.data_infos = [i for i in ds.data_infos if scene_name[i["scene_token"]] in keep - done]
if a.fixed_calib:
    # BEVFormer's converter: sensor -> ego(t_cam) -> global -> ego(t_lidar) -> lidar, i.e. it uses recorded ego poses.
    # Fixed rig: the same formula with the two ego poses taken equal, so only sensor2ego and lidar2ego remain.
    dmax = 0.0
    for info in ds.data_infos:
        l2e_r = Quaternion(info["lidar2ego_rotation"]).rotation_matrix; l2e_t = np.asarray(info["lidar2ego_translation"])
        for cam in info["cams"].values():
            s2e_r = Quaternion(cam["sensor2ego_rotation"]).rotation_matrix; s2e_t = np.asarray(cam["sensor2ego_translation"])
            R = s2e_r.T @ np.linalg.inv(l2e_r).T
            T = (s2e_t - l2e_t) @ np.linalg.inv(l2e_r).T
            dmax = max(dmax, float(np.abs(T - np.asarray(cam["sensor2lidar_translation"])).max()))
            cam["sensor2lidar_rotation"] = R.T; cam["sensor2lidar_translation"] = T
    print(f"fixed calibration: camera->lidar from the rig only (max change vs converter {dmax:.3f} m)", flush=True)
if a.sweep_manifest:
    from mrv.nusc import CAMS

    manifest = json.load(open(a.sweep_manifest))
    assert keep and keep <= manifest.keys()
    keyframes = {info["token"]: info for info in ds.data_infos}
    ds.data_infos = []
    for scene in sorted(keep):
        last = -1
        for row in manifest[scene]:
            assert row["t_us"] > last and len(row["files"]) == len(CAMS)
            assert max(row["off_ms"]) <= 0
            last = row["t_us"]
            anchor = keyframes[row["anchor_token"]]
            assert scene_name[anchor["scene_token"]] == scene
            files = dict(zip(CAMS, row["files"]))
            cams = {name: {**cam, "data_path": os.path.join(cfg.data_root, files[name])}
                    for name, cam in anchor["cams"].items()}
            ds.data_infos.append({**anchor, "cams": cams, "token": f"{scene}/t{row['tick']:04d}",
                                  "tick": row["tick"], "timestamp": row["t_us"], "sample_token": row["token"],
                                  "can_bus": anchor["can_bus"].copy(), "frame_idx": row["tick"]})
ds.flag = np.zeros(len(ds.data_infos), dtype=np.uint8)
print("split", a.split, "scenes", len(keep - done), "frames", len(ds.data_infos), flush=True)
loader = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False,
                          nonshuffler_sampler=cfg.data.nonshuffler_sampler)

model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
load_checkpoint(model, a.ckpt, map_location="cpu")
model = MMDataParallel(model.cuda(), device_ids=[0]).eval()

# ego-frame sample points (96 x 64, z = 0), pooled 2x2 afterwards
xs = np.linspace(X0, X1, 2 * NX + 1)[:-1] + (X1 - X0) / (4 * NX)
ys = np.linspace(Y1, Y0, 2 * NY + 1)[:-1] - (Y1 - Y0) / (4 * NY)  # row 0 = left (+y)
gx, gy = np.meshgrid(xs, ys)
P_ego = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)


def bev_to_grid(bev, info):
    """bev (40000, 1, 256) -> (256, 32, 48) on our ego grid."""
    R = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    t = np.asarray(info["lidar2ego_translation"])
    P_l = (P_ego - t) @ R  # ego -> lidar (R maps lidar -> ego)
    u = (P_l[:, 0] - PC[0]) / (PC[3] - PC[0]) * 2 - 1  # x -> bev column
    v = (P_l[:, 1] - PC[1]) / (PC[4] - PC[1]) * 2 - 1  # y -> bev row
    grid = torch.tensor(np.stack([u, v], 1), dtype=torch.float32, device=bev.device).view(1, 2 * NY, 2 * NX, 2)
    bev = bev.reshape(-1, bev.shape[-1]) if bev.shape[0] == BH * BW or bev.shape[1] == BH * BW else bev
    img = bev.T.reshape(1, -1, BH, BW).float()  # queries are row-major over (y, x)
    out = F.grid_sample(img, grid, mode="bilinear", align_corners=False)
    return F.avg_pool2d(out, 2)[0].half().cpu()


def save_boxes(path, boxes):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(boxes, fh)
    os.replace(tmp, path)
    print("BOXES", len(boxes), "frames ->", path, flush=True)


results, buf, boxes = [], {}, {}
scene_started = monotonic()
with torch.no_grad():
    for i, data in enumerate(loader):
        info = ds.data_infos[i]
        if a.zero_canbus:
            for m_ in data["img_metas"][0].data[0]:
                m_["can_bus"][:] = 0
        if a.no_prev:
            model.module.video_test_mode = False
        res = model(return_loss=False, rescale=True, **data)
        if a.eval:
            results.extend(res)
        if a.boxes_out:  # detected boxes in the LIDAR_TOP frame: x, y, z(bottom), w, l, h, yaw, vx, vy; score; class
            pb = res[0]["pts_bbox"]; b = pb["boxes_3d"].tensor.cpu().numpy(); sco = pb["scores_3d"].cpu().numpy(); lab = pb["labels_3d"].cpu().numpy()
            m = sco >= 0.2
            boxes[info["token"]] = {"scene": scene_name[info["scene_token"]], "boxes": b[m].round(3).tolist(),
                                    "scores": sco[m].round(3).tolist(), "labels": [cfg.class_names[int(l)] for l in lab[m]],
                                    "lidar2ego_t": list(info["lidar2ego_translation"]), "lidar2ego_r": list(info["lidar2ego_rotation"])}
            if a.sweep_manifest:
                boxes[info["token"]].update(tick=info["tick"], t_us=info["timestamp"], sample_token=info["sample_token"])
            if a.boxes_per_scene and (
                i + 1 == len(ds.data_infos) or ds.data_infos[i + 1]["scene_token"] != info["scene_token"]
            ):
                scene = scene_name[info["scene_token"]]
                save_boxes(os.path.join(a.boxes_out, f"{scene}-boxes.json"), boxes)
                print(f"DRIVE {scene} {len(boxes)} ticks in {monotonic() - scene_started:.1f} s", flush=True)
                boxes.clear()
                scene_started = monotonic()
        if a.no_feats:
            if (i + 1) % 25 == 0:
                print("boxes", i + 1, "/", len(ds.data_infos), flush=True)
            continue
        bev = model.module.prev_frame_info["prev_bev"]
        sc = scene_name[info["scene_token"]]
        b = buf.setdefault(sc, {"bev": [], "sample_tokens": []})
        b["bev"].append(bev_to_grid(bev, info)); b["sample_tokens"].append(info["token"])
        nxt = ds.data_infos[i + 1]["scene_token"] if i + 1 < len(ds.data_infos) else None
        if nxt != info["scene_token"]:
            torch.save({"bev": torch.stack(b["bev"]), "sample_tokens": b["sample_tokens"],
                        "x_range": (X0, X1), "y_range": (Y1, Y0)}, f"{a.out}/{sc}.pt")
            del buf[sc]
            print(sc, len(b["sample_tokens"]), "frames", i + 1, "/", len(ds.data_infos), flush=True)
if a.boxes_out and not a.boxes_per_scene:
    save_boxes(a.boxes_out, boxes)
if a.eval:
    print("EVAL", ds.evaluate(results, jsonfile_prefix="../../tmp/bev_eval"), flush=True)
print("BEV_EXTRACT_DONE")
