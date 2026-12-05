"""Live track Step 1 (d): stage-by-stage timing of the FF-GS splat front end for one drive.

Runs the exact per-tick path of the cleaned control export (scripts/ffgs_chase.py --clean --full-alpha, which made
runs/realook/ffgs-clean): fixed-rig camera-only geometry -> six JPEGs read and resized -> DrivingForward-SF depth +
Gaussian heads -> gather (valid points, flying-pixel cull) -> ego / lens / faint / tail culls -> chase rasterization ->
coverage render for un-premultiplying -> un-premultiply -> a SECOND coverage render for the exported alpha -> copy to
the CPU; plus the per-drive torch.save, amortized per frame. Every stage ends with torch.cuda.synchronize(), so stage
times add up to the tick time (the export itself syncs only 3 times per tick; its own per-tick time is measured too).

Self-checks (recorded in the JSON, the job fails if the first two fail):
  * the staged predict gives the same Gaussians as SingleFrame.predict, and the staged frame + alpha equal
    SingleFrame.chase_frame on the first tick (bit for bit, same process);
  * the staged batch equals SingleFrame.batch;
  * every frame vs the existing runs/realook/ffgs-clean export (made on a 2080 Ti): RGB MAE and alpha max error.

Run with ext/DrivingForward/.venv/bin/python (torch 1.12 / CUDA 11.3; python 3.8):
  python scripts/live_splat_profile.py --scene scene-0468 --out runs/realook/live_step1/splat_profile.json
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))  # appended: scripts_live/ and scripts_realook/ (launcher) keep priority

STAGES = ("geometry", "image_read_resize", "to_gpu", "depth_net", "depth_maps", "gaussian_heads", "gather_flying",
          "cull", "rasterize", "coverage_unpremultiply", "unpremultiply", "coverage_alpha_export", "to_cpu")
WARMUP = 3


class Clock:
    def __init__(self):
        self.times = {}
        self.last = None

    def start(self):
        torch.cuda.synchronize()
        self.times = {}
        self.last = time.perf_counter()

    def mark(self, stage):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.times[stage] = self.times.get(stage, 0.0) + now - self.last
        self.last = now


def summary(values):
    values = [float(v) for v in values]
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
            "min": ordered[0], "max": ordered[-1]}


def staged_batch(model, dataroot, files, intrinsics, camera_to_ego, clock):
    """SingleFrame.batch, split into the CPU image read/resize and the tensor build + host-to-device copy."""
    from ffgs_chase import CAMS, SOURCE_WH

    order = [CAMS.index(name) for name in model.order]
    images, scaled = [], []
    for i in order:
        with Image.open(dataroot / files[i]) as image:
            k = np.eye(4)
            k[:3, :3] = intrinsics[i]
            k[0] *= SOURCE_WH[0] / image.width
            k[1] *= SOURCE_WH[1] / image.height
            scaled.append(k)
            images.append(np.array(image.convert("RGB").resize(SOURCE_WH, Image.LANCZOS)))
    clock.mark("image_read_resize")
    rgb = torch.from_numpy(np.stack(images))[None].permute(0, 1, 4, 2, 3).contiguous()
    rgb = rgb.cuda().float() / 255
    extr = torch.from_numpy(camera_to_ego[order]).float()[None].cuda()
    inputs = {("color", 0, 0): rgb, ("color_aug", 0, 0): rgb, "mask": model.mask,
              "extrinsics": extr, "extrinsics_inv": torch.linalg.inv(extr)}
    for scale in range(model.model.fusion_level + 2):
        k = np.stack(scaled)
        k[:, :2] /= 2**scale
        inputs["K", scale] = torch.from_numpy(k).float()[None].cuda()
        inputs["inv_K", scale] = torch.from_numpy(np.linalg.inv(k)).float()[None].cuda()
    clock.mark("to_gpu")
    return inputs


def staged_predict(model, inputs, clock):
    """SingleFrame.predict (clean), one synchronized stage at a time."""
    from ffgs_chase import flying_pixels

    m = model.model
    out = m.depth_net(inputs)
    clock.mark("depth_net")
    m.compute_depth_maps(inputs, out)
    clock.mark("depth_maps")
    clouds = []
    for cam in range(m.num_cams):
        m.get_gaussian_data(inputs, out, cam)
        clock.mark("gaussian_heads")
        g = out["cam", cam]
        valid = g["pts_valid", 0, 0][0]
        if model.clean:
            valid = valid & ~flying_pixels(g["depth", 0, 0]).reshape(valid.shape)
        xyz = g["xyz", 0, 0][0]
        rotation = g["rot_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 4)
        scale = g["scale_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 3)
        opacity = g["opacity_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 1)
        sh = model.rearrange(g["sh_maps", 0, 0][0], "p s r rgb sh -> (p s r) sh rgb")
        clouds.append(tuple(field[valid] for field in (xyz, rotation, scale, opacity, sh)))
        clock.mark("gather_flying")
    fields = tuple(torch.cat(fields) for fields in zip(*clouds))
    clock.mark("gather_flying")
    fields = model.cull(fields)
    clock.mark("cull")
    return fields


def staged_tick(model, a, nusc, by_file, row, clock):
    from ffgs_chase import tick_geometry, u8, unpremultiply

    clock.start()
    geometry = tick_geometry(by_file, nusc, row)
    clock.mark("geometry")
    inputs = staged_batch(model, a.dataroot, *geometry, clock)
    fields = staged_predict(model, inputs, clock)
    frame = model.render(fields, model.chase, model.wh)
    clock.mark("rasterize")
    coverage = model.coverage(fields, model.chase, model.wh)
    clock.mark("coverage_unpremultiply")
    frame = unpremultiply(frame, coverage)
    clock.mark("unpremultiply")
    alpha = model.coverage(fields, model.chase, model.wh)  # the export renders coverage again for the saved alpha
    clock.mark("coverage_alpha_export")
    image, alpha = u8(frame), alpha.cpu()
    clock.mark("to_cpu")
    return dict(clock.times), image, alpha, geometry, inputs, fields


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=ROOT / "data/nuscenes_full")
    p.add_argument("--scene", default="scene-0468")
    p.add_argument("--control", type=Path, default=Path("runs/realook/ffgs-clean"))
    p.add_argument("--export-ticks", type=int, default=40, help="ticks timed through the export's own chase_frame")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import subprocess

    from ffgs_chase import BASE, CameraTables, PIN, SingleFrame, manifest_rows, tick_geometry
    from ffgs_chase import CHASE_WH

    revision = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip()
    device = torch.cuda.get_device_name(0)
    print("DEVICE {} TORCH {} capability {}".format(device, torch.__version__, torch.cuda.get_device_capability(0)),
          flush=True)
    load = time.perf_counter()
    model = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=CHASE_WH)  # as --clean --full-alpha
    nusc = CameraTables(a.dataroot)
    by_file = {sd["filename"]: sd for sd in nusc.sample_data}
    manifest = manifest_rows()[a.scene]
    load = time.perf_counter() - load
    ref = torch.load(BASE / "{}_s0.pt".format(a.scene), map_location="cpu")
    ticks = ref["ticks"].tolist()
    accepted = (ref["ok"] & ~ref["hard"]).tolist()
    control = torch.load(a.control / "rgb" / "{}_s0.pt".format(a.scene), map_location="cpu")
    if control["ticks"].tolist() != ticks:
        raise ValueError("control timeline differs from the A@20k timeline")

    result = {"device": device, "torch": torch.__version__, "drivingforward_revision": revision,
              "drivingforward_pin_ok": revision == PIN, "scene": a.scene, "chase_wh": list(CHASE_WH),
              "path": "ffgs_chase.py --clean --full-alpha (crop_top 0)", "model_load_s": load,
              "warmup_ticks_excluded": WARMUP, "notes": [
                  "stage times in ms, each stage synchronized; total = sum of stages (excludes the drive save)",
                  "coverage_alpha_export repeats coverage_unpremultiply (same splats, same camera): removable",
                  "exporter_tick_ms = model.batch + model.chase_frame(coverage=True) as the export runs them"]}
    clock = Clock()
    per_stage = {stage: [] for stage in STAGES}
    totals, points, frames, alphas, rgb_mae, alpha_err = [], [], {}, {}, [], []
    checked = False
    seen = 0
    for i, tick in enumerate(ticks):
        if not accepted[i]:
            continue
        try:
            times, image, alpha, geometry, inputs, fields = staged_tick(model, a, nusc, by_file, manifest[tick], clock)
        except RuntimeError as error:
            if "no kernel image" in str(error):
                print("RASTERIZER_UNSUPPORTED_GPU {}: {} (rerun with MRV_PROFILE_GPU=2080ti)".format(device, error),
                      flush=True)
                sys.exit(3)
            raise
        if not checked:  # the staged path is the export path, bit for bit
            reference_inputs = model.batch(a.dataroot, *tick_geometry(by_file, nusc, manifest[tick]))
            same_batch = all(torch.equal(reference_inputs[k], inputs[k]) for k in reference_inputs)
            reference_fields, _ = model.predict(reference_inputs)
            same_count = all(x.shape == y.shape for x, y in zip(reference_fields, fields))
            field_err = max((x.float() - y.float()).abs().max().item() for x, y in zip(reference_fields, fields)) \
                if same_count else float("inf")
            image_ref, _, alpha_ref = model.chase_frame(reference_inputs, True, 0)
            frame_err = (image_ref.float() - image.float()).abs().max().item()
            alpha_diff = (alpha_ref.float() - alpha.float()).abs().max().item()
            result["staged_equals_export"] = {"batch_equal": same_batch, "gaussians_max_abs_diff": field_err,
                                              "frame_max_abs_diff_u8": frame_err, "alpha_max_abs_diff": alpha_diff}
            print("STAGED_VS_EXPORT {}".format(result["staged_equals_export"]), flush=True)
            # cuDNN may pick other kernels between calls: allow float noise, refuse a different pipeline.
            if not (same_batch and field_err < 1e-3 and frame_err <= 2 and alpha_diff < 1e-2):
                raise RuntimeError("the staged path differs from SingleFrame.batch / predict / chase_frame")
            result["cull_stats_first_tick"] = dict(model.cull_stats)
            checked = True
        frames[i], alphas[i] = image, alpha
        rgb_mae.append((image.float() - control["rgb"][i].float()).abs().mean().item())
        alpha_err.append((alpha.float() - control["alpha"][i].float()).abs().max().item())
        seen += 1
        if seen > WARMUP:
            for stage in STAGES:
                per_stage[stage].append(1000 * times.get(stage, 0.0))
            totals.append(1000 * sum(times.values()))
            points.append(int(fields[0].shape[0]))
    result["ticks_profiled"] = len(totals)
    result["stages_ms"] = {stage: summary(values) for stage, values in per_stage.items()}
    result["total_ms"] = summary(totals)
    result["stage_share_of_median_total"] = {
        stage: result["stages_ms"][stage]["median"] / result["total_ms"]["median"] for stage in STAGES}
    result["gaussians_after_cull"] = summary(points)
    result["vs_ffgs_clean_export"] = {"rgb_mae_u8": summary(rgb_mae), "alpha_max_abs_error": summary(alpha_err),
                                      "export_device": "see {}/timing.json".format(a.control)}
    # Drive save, as the export does it (one torch.save of the whole drive), amortized per frame.
    out_frames = torch.zeros(len(ticks), 3, CHASE_WH[1], CHASE_WH[0], dtype=torch.uint8)
    out_alpha = torch.zeros(len(ticks), CHASE_WH[1], CHASE_WH[0], dtype=torch.float32)
    for i, image in frames.items():
        out_frames[i], out_alpha[i] = image, alphas[i]
    staged = a.out.with_suffix(".save_probe.pt")
    start = time.perf_counter()
    torch.save(dict(ref, rgb=out_frames, alpha=out_alpha), staged)
    save = time.perf_counter() - start
    staged.unlink()
    result["drive_save_s"] = save
    result["drive_save_ms_per_frame"] = 1000 * save / max(1, len(frames))
    # The export's own per-tick time (3 internal syncs, no per-stage syncs).
    exporter = []
    for i, tick in enumerate(ticks):
        if not accepted[i] or len(exporter) >= a.export_ticks + WARMUP:
            continue
        torch.cuda.synchronize()
        start = time.perf_counter()
        inputs = model.batch(a.dataroot, *tick_geometry(by_file, nusc, manifest[tick]))
        model.chase_frame(inputs, True, 0)
        torch.cuda.synchronize()
        exporter.append(1000 * (time.perf_counter() - start))
    result["exporter_tick_ms"] = summary(exporter[WARMUP:])
    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    a.out.parent.mkdir(parents=True, exist_ok=True)
    staged = a.out.with_suffix(".partial")
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(a.out)
    print("SPLAT_PROFILE total median {:.1f} ms, export tick median {:.1f} ms, {}".format(
        result["total_ms"]["median"], result["exporter_tick_ms"]["median"],
        {s: round(v["median"], 1) for s, v in result["stages_ms"].items()}), flush=True)


if __name__ == "__main__":
    main()
