"""Where does the rain blob in front of the chase camera come from, and which cull removes it?

Run with ext/DrivingForward/.venv/bin/python, PYTHONPATH=scripts_realook:scripts:. . Writes per-camera point counts for
the corridor between the chase camera and our car, and chase renders for a few cull variants, for one tick.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

import ffgs_chase as f
from mrv.guide import SceneIndex

# Between the chase lens (x = -7.5) and our rear bumper (x = -2.6), above the road surface.
CORRIDOR = dict(x=(-7.5, -2.6), y=2.0, z=0.25)


@torch.inference_mode()
def main(a):
    from nuscenes.nuscenes import NuScenes

    model = f.SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True)
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    row = next(r for r in json.loads(f.MANIFEST.read_text())[a.scene] if r["tick"] == a.tick)
    inputs = model.batch(a.dataroot, *f.tick_geometry(SceneIndex(nusc, a.scene), row))

    out = model.model.depth_net(inputs)
    model.model.compute_depth_maps(inputs, out)
    clouds, tags, depths = [], [], []
    for cam in range(model.model.num_cams):
        model.model.get_gaussian_data(inputs, out, cam)
        g = out["cam", cam]
        valid = g["pts_valid", 0, 0][0] & ~f.flying_pixels(g["depth", 0, 0]).reshape(-1)
        fields = (g["xyz", 0, 0][0], g["rot_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 4),
                  g["scale_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 3),
                  g["opacity_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 1),
                  model.rearrange(g["sh_maps", 0, 0][0], "p s r rgb sh -> (p s r) sh rgb"))
        clouds.append(tuple(x[valid] for x in fields))
        tags.append(torch.full((int(valid.sum()),), cam, device="cuda"))
        depths.append(g["depth", 0, 0].reshape(-1)[valid])
    fields = model.cull(tuple(torch.cat(x) for x in zip(*clouds)))
    keep_mask = None  # recompute the same cull to carry tags and depths along
    xyz_all = torch.cat([c[0] for c in clouds])
    x, y, z = xyz_all.unbind(-1)
    box = f.EGO_BOX
    ego = (x > box["x"][0]) & (x < box["x"][1]) & (y.abs() < box["y"]) & (z < box["z"])
    eye = torch.as_tensor(model.chase[4], dtype=xyz_all.dtype, device="cuda")
    lens = (xyz_all - eye).norm(dim=-1) < f.LENS_CLEARANCE_M
    faint = torch.cat([c[3] for c in clouds]).reshape(-1) < f.FAINT_OPACITY
    keep_mask = ~(ego | lens | faint)
    tag = torch.cat(tags)[keep_mask]
    depth = torch.cat(depths)[keep_mask]
    xyz = fields[0]
    corridor = ((xyz[:, 0] > CORRIDOR["x"][0]) & (xyz[:, 0] < CORRIDOR["x"][1]) &
                (xyz[:, 1].abs() < CORRIDOR["y"]) & (xyz[:, 2] > CORRIDOR["z"]))
    report = {"corridor_points": int(corridor.sum()), "by_camera": {}}
    for cam, name in enumerate(model.order):
        sel = corridor & (tag == cam)
        if sel.any():
            report["by_camera"][name] = {
                "points": int(sel.sum()),
                "source_depth_m_pct10_50_90": [round(float(v), 2) for v in
                                               torch.quantile(depth[sel].float(), torch.tensor([.1, .5, .9], device="cuda"))],
                "z_m_pct10_50_90": [round(float(v), 2) for v in
                                    torch.quantile(xyz[sel, 2].float(), torch.tensor([.1, .5, .9], device="cuda"))],
            }
    print("BLOB", json.dumps(report), flush=True)

    variants = {
        "clean": torch.ones_like(corridor),
        "corridor_cull": ~corridor,
        "near_depth_2m": depth > 2.0,
        "near_depth_3m": depth > 3.0,
    }
    tiles = []
    for name, keep in variants.items():
        sub = tuple(field[keep] for field in fields)
        frame = model.render(sub, model.chase, f.CHASE_WH)[:, f.CROP_TOP:]
        frame = f.unpremultiply(frame, model.coverage(sub, model.chase, f.CHASE_WH)[f.CROP_TOP:])
        tile = f.rgb_image(f.u8(frame))
        ImageDraw.Draw(tile).text((6, 4), f"{name} ({int(keep.sum())} pts)", fill="yellow", font=f.font(16))
        tiles.append(np.asarray(tile))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    a.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(a.out / f"{a.scene}_t{a.tick:04d}_variants.png")
    (a.out / f"{a.scene}_t{a.tick:04d}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=f.ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=f.ROOT / "data/nuscenes_full")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--tick", type=int, required=True)
    main(p.parse_args())
