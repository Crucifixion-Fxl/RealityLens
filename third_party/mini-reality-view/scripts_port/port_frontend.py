"""DrivingForward-SF splat front end, ported to torch 2.x / CUDA 13 (H200 sm_90), with its equivalence gate.

The per-tick path is exactly the cleaned control export, scripts/ffgs_chase.py --clean --full-alpha (crop_top 0):
fixed-rig camera-only geometry -> six JPEGs read + LANCZOS resize -> depth net -> Gaussian heads -> gather with the
flying-pixel cull -> ego / lens / faint / tail culls -> chase rasterization over black -> coverage render ->
un-premultiply -> (second coverage render for the exported alpha, as the export does) -> CPU. It runs the SAME code
in both venvs: ffgs_chase.SingleFrame and live_splat_profile.staged_tick (both copied unchanged next to this file),
so the stage boundaries and names match runs/realook/live_step1/splat_profile.json.

What makes it run under torch 2.x (ext/DrivingForward/.venv-modern, built by setup_modern.sh):
  * the original graphdeco diff-gaussian-rasterization (DrivingForward's submodule) rebuilt for sm_75/86/90;
  * port_env.prepare(): vendored pytorch3d rotation helpers, training-only imports stubbed, torch.load as in 1.12.
The DrivingForward model code itself runs unchanged.

Commands (same script, either venv; outputs never mix: every run writes its own --out):
  run      --out DIR [--sizes 512x288:1 832x480:10] [--scenes ...] [--precision fp32|fp16|bf16|fp16-heads|bf16-heads]
           [--tf32 default|off|on] [--dump-ticks 2] [--fields-from REF_RUN_DIR]
           -> DIR/<WxH>/<scene>.pt (ticks, rgb u8, alpha f32, Gaussian counts), DIR/run.json (versions, stage timing
              per tick as in splat_profile.json, the export's own unsynchronised tick time, peak memory),
              DIR/fields/<scene>_tNNNN.pt (culled Gaussians + depth + rgb/alpha of a few ticks), and with
              --fields-from: DIR/raster/<scene>_tNNNN.pt = the REFERENCE run's Gaussians rasterised by THIS process
              (rasterizer-only equivalence).
  compare  --ref DIR --new DIR [--new DIR ...] --out JSON [--stills DIR]   (CPU; the gate numbers + side-by-sides)
  selftest                                                                  (CPU; shims, imports, metric code)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))  # the ffgs_chase.py / live_splat_profile.py copies next to this file win
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))
import port_env  # noqa: E402

DRIVES = ("scene-0468", "scene-0234")
PRECISIONS = ("fp32", "fp16", "bf16", "fp16-heads", "bf16-heads")
WARMUP = 3
GATE = {"rgb_mae_u8": 1.0, "alpha_max_abs": 0.01}


# ----------------------------------------------------------------------------------------------- helpers
def parse_size(text):
    wh, _, stride = text.partition(":")
    w, h = (int(v) for v in wh.lower().split("x"))
    return (w, h), int(stride or 1)


def size_tag(wh):
    return "{}x{}".format(*wh)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values):
    values = sorted(float(v) for v in values)
    if not values:
        return None
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))],
            "min": values[0], "max": values[-1]}


def cast_float(value):
    """Floating tensors back to fp32, in place for dicts (DrivingForward passes nested dicts / lists of features)."""
    if torch.is_tensor(value):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        for key in list(value):
            value[key] = cast_float(value[key])
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(cast_float(v) for v in value)
    return value


def autocast_module(module, dtype):
    forward = module.forward

    def wrapped(*args, **kwargs):
        with torch.autocast("cuda", dtype=dtype):
            out = forward(*args, **kwargs)
        return cast_float(out)

    module.forward = wrapped


def set_precision(model, precision):
    """Mixed precision only where it is pure convolution: the ResNet encoder, its 1x1 fusion input conv, the depth
    decoder and the Gaussian network. The voxel fusion (back-projection, grid_sample geometry), depth from
    disparity, point clouds, SH rotation, culls and rasterization stay fp32. '-heads': only the Gaussian network."""
    if precision == "fp32":
        return []
    dtype = torch.float16 if precision.startswith("fp16") else torch.bfloat16
    m = model.model
    modules = [("gs_net", m.gs_net)]
    if not precision.endswith("-heads"):
        modules += [("depth_net.encoder", m.depth_net.encoder), ("depth_net.conv1x1", m.depth_net.conv1x1),
                    ("depth_net.decoder", m.depth_net.decoder)]
    for _, module in modules:
        autocast_module(module, dtype)
    return [name for name, _ in modules]


def set_tf32(mode):
    if mode == "on":
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    elif mode == "off":
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    return {"cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}


def accepted_ticks(scene, stride):
    from ffgs_chase import BASE

    ref = torch.load(BASE / "{}_s0.pt".format(scene), map_location="cpu")
    ticks = ref["ticks"].tolist()
    accepted = (ref["ok"] & ~ref["hard"]).tolist()
    return [t for t, ok in zip(ticks, accepted) if ok][::stride]


def environment(repo):
    import diff_gaussian_rasterization

    ext = next(Path(diff_gaussian_rasterization.__file__).parent.glob("_C*.so"))
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return {"python": platform.python_version(), "executable": sys.executable, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
            "rasterizer": {"module": str(ext), "sha256": sha256(ext)},
            "drivingforward_revision": revision, "host": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "gres": os.environ.get("MRV_PORT_GRES"),
            "code_sha256": {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))}}


# ----------------------------------------------------------------------------------------------- run
def set_size(model, wh):
    from ffgs_chase import chase_geometry

    intrinsics, extr, eye = chase_geometry("tpv", wh)
    model.wh, model.intrinsics = tuple(wh), intrinsics
    model.chase = model.target(intrinsics, extr, eye, tuple(wh))


def dump_fields(model, inputs, fields, image, alpha, path):
    out = model.model.depth_net(inputs)  # recompute depth for the record (same inputs, same process)
    model.model.compute_depth_maps(inputs, out)
    depth = torch.stack([out["cam", c]["depth", 0, 0][0, 0] for c in range(model.model.num_cams)]).cpu()
    torch.save({"fields": [f.float().cpu() for f in fields], "depth": depth, "rgb": image, "alpha": alpha,
                "cull_stats": dict(model.cull_stats)}, path)


def raster_fields(model, src, dst):
    from ffgs_chase import u8, unpremultiply

    ref = torch.load(src, map_location="cpu")
    fields = tuple(f.cuda() for f in ref["fields"])
    frame = model.render(fields, model.chase, model.wh)
    frame = unpremultiply(frame, model.coverage(fields, model.chase, model.wh))
    alpha = model.coverage(fields, model.chase, model.wh)
    torch.save({"rgb": u8(frame), "alpha": alpha.cpu()}, dst)


@torch.inference_mode()
def run(a):
    torch.backends.cudnn.benchmark = False
    replaced = port_env.prepare(a.repo)
    from ffgs_chase import CameraTables, PIN, SingleFrame, manifest_rows, tick_geometry
    from live_splat_profile import Clock, STAGES, staged_tick

    tf32 = set_tf32(a.tf32)
    load = time.perf_counter()
    model = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True)  # as --clean --full-alpha
    autocast = set_precision(model, a.precision)
    nusc = CameraTables(a.dataroot)
    by_file = {sd["filename"]: sd for sd in nusc.sample_data}
    manifest = manifest_rows()
    load = time.perf_counter() - load
    env = environment(a.repo)
    print("PORT_RUN {device} torch {torch} cuda {torch_cuda} cudnn {cudnn} capability {capability}".format(**env),
          "precision", a.precision, "tf32", tf32, "replaced", sorted(replaced), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"env": env, "drivingforward_pin_ok": env["drivingforward_revision"] == PIN, "precision": a.precision,
              "autocast_modules": autocast, "tf32": tf32, "port_env_replaced": replaced, "model_load_s": load,
              "path": "ffgs_chase.py --clean --full-alpha per-tick path (live_splat_profile.staged_tick)",
              "warmup_ticks_excluded_per_size": WARMUP, "scenes": a.scenes, "sizes": {}}
    if a.fields_from:
        result["fields_from"] = str(a.fields_from)
    clock = Clock()
    for wh, stride in a.sizes:
        set_size(model, wh)
        tag = size_tag(wh)
        (a.out / tag).mkdir(exist_ok=True)
        per_stage = {stage: [] for stage in STAGES}
        totals, exporter, seen = [], [], 0
        torch.cuda.reset_peak_memory_stats()
        for scene in a.scenes:
            ticks = accepted_ticks(scene, stride)
            if a.max_ticks:
                ticks = ticks[:a.max_ticks]
            rgb = torch.zeros(len(ticks), 3, wh[1], wh[0], dtype=torch.uint8)
            alpha = torch.zeros(len(ticks), wh[1], wh[0], dtype=torch.float32)
            counts, culls = [], []
            dump = {ticks[0], ticks[len(ticks) // 2]} if a.dump_ticks >= 2 else ({ticks[0]} if a.dump_ticks else set())
            for i, tick in enumerate(ticks):
                times, image, mask, _, inputs, fields = staged_tick(model, a, nusc, by_file, manifest[scene][tick], clock)
                rgb[i], alpha[i] = image, mask
                counts.append(int(fields[0].shape[0]))
                culls.append(dict(model.cull_stats))
                seen += 1
                if seen > WARMUP:
                    for stage in STAGES:
                        per_stage[stage].append(1000 * times.get(stage, 0.0))
                    totals.append(1000 * sum(times.values()))
                if tick in dump and tag == size_tag(a.sizes[0][0]):
                    (a.out / "fields").mkdir(exist_ok=True)
                    dump_fields(model, inputs, fields, image, mask, a.out / "fields" / "{}_t{:04d}.pt".format(scene, tick))
                del inputs, fields
            torch.save({"scene": scene, "chase_wh": list(wh), "ticks": ticks, "rgb": rgb, "alpha": alpha,
                        "gaussians": counts, "cull_stats": culls}, a.out / tag / "{}.pt".format(scene))
            print("PORT_SCENE {} {} ticks={} gaussians_median={}".format(tag, scene, len(ticks),
                                                                        int(statistics.median(counts))), flush=True)
        # The export's own per-tick time: model.batch + chase_frame(coverage=True), 3 internal syncs, no stage syncs.
        scene = a.scenes[0]
        for tick in accepted_ticks(scene, 1)[:a.exporter_ticks + WARMUP]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            inputs = model.batch(a.dataroot, *tick_geometry(by_file, nusc, manifest[scene][tick]))
            model.chase_frame(inputs, True, 0)
            torch.cuda.synchronize()
            exporter.append(1000 * (time.perf_counter() - start))
        stages = {stage: summary(values) for stage, values in per_stage.items()}
        total = summary(totals)
        gpu = [sum(per_stage[s][i] for s in STAGES if s not in ("geometry", "image_read_resize"))
               for i in range(len(totals))]
        result["sizes"][tag] = {
            "stride": stride, "ticks_profiled": len(totals), "stages_ms": stages, "total_ms": total,
            "gpu_path_ms": summary(gpu),
            "stage_share_of_median_total": {s: stages[s]["median"] / total["median"] for s in STAGES} if total else None,
            "exporter_tick_ms": summary(exporter[WARMUP:]),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
        print("PORT_PROFILE {} total median {:.1f} ms (gpu path {:.1f} ms), export tick median {:.1f} ms, {}".format(
            tag, total["median"], summary(gpu)["median"], summary(exporter[WARMUP:])["median"],
            {s: round(v["median"], 1) for s, v in stages.items()}), flush=True)
    if a.fields_from:
        set_size(model, a.sizes[0][0])
        (a.out / "raster").mkdir(exist_ok=True)
        for src in sorted((a.fields_from / "fields").glob("*.pt")):
            raster_fields(model, src, a.out / "raster" / src.name)
            print("PORT_RASTER_FROM", src, flush=True)
    staged = a.out / "run.json.partial"
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(a.out / "run.json")
    print("PORT_RUN_OK", a.out, flush=True)


# ----------------------------------------------------------------------------------------------- compare
def frame_metrics(ref_rgb, ref_alpha, rgb, alpha):
    """Per frame: RGB MAE in u8 levels, max abs RGB diff, alpha max / mean abs error, keep-mask (alpha >= 0.10) flips."""
    d = (rgb.float() - ref_rgb.float()).abs()
    e = (alpha.float() - ref_alpha.float()).abs()
    keep_flip = ((alpha >= 0.10) != (ref_alpha >= 0.10)).float()
    dims = tuple(range(1, d.dim()))
    return {"rgb_mae_u8": d.mean(dims), "rgb_max_u8": d.amax(dims),
            "rgb_frac_gt8": (d > 8).float().mean(dims),
            "alpha_max_abs": e.amax(tuple(range(1, e.dim()))), "alpha_mean_abs": e.mean(tuple(range(1, e.dim()))),
            "keep_flip_frac": keep_flip.mean(tuple(range(1, e.dim())))}


def side_by_side(ref, new, title, path):
    from PIL import Image, ImageDraw

    rgb_r, a_r = ref
    rgb_n, a_n = new
    diff = ((rgb_n.float() - rgb_r.float()).abs().amax(0) * 8).clamp(0, 255).byte()
    adiff = ((a_n.float() - a_r.float()).abs() * 255 * 8).clamp(0, 255).byte()
    cells = [rgb_r.permute(1, 2, 0).numpy(), rgb_n.permute(1, 2, 0).numpy(),
             np.repeat(diff.numpy()[..., None], 3, -1),
             np.repeat((a_r.float() * 255).round().byte().numpy()[..., None], 3, -1),
             np.repeat((a_n.float() * 255).round().byte().numpy()[..., None], 3, -1),
             np.repeat(adiff.numpy()[..., None], 3, -1)]
    labels = ["old path RGB", "new path RGB", "|RGB diff| x8", "old alpha", "new alpha", "|alpha diff| x8 (u8)"]
    h, w = cells[0].shape[:2]
    header = 20
    sheet = Image.new("RGB", (3 * w, 2 * (h + header) + header), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), title, fill=(255, 255, 255))
    for i, (cell, label) in enumerate(zip(cells, labels)):
        x, y = (i % 3) * w, header + (i // 3) * (h + header)
        draw.text((x + 6, y + 4), label, fill=(255, 220, 120))
        sheet.paste(Image.fromarray(cell), (x, y + header))
    sheet.save(path)


def compare_pair(ref_dir, new_dir, stills=None, label=None):
    out = {"ref": str(ref_dir), "new": str(new_dir), "sizes": {}}
    ref_run, new_run = (json.loads((directory / "run.json").read_text()) for directory in (ref_dir, new_dir))
    ref_sizes, new_sizes = ref_run["sizes"].keys(), new_run["sizes"].keys()
    if not new_sizes or not new_sizes <= ref_sizes:
        raise ValueError("Candidate has no matching reference sizes: {} vs {}".format(ref_dir, new_dir))
    out["complete_size_coverage"] = new_sizes == ref_sizes
    scenes = ref_run.get("scenes", list(DRIVES))
    if set(scenes) != set(new_run.get("scenes", DRIVES)):
        raise ValueError("Scenes differ: {} vs {}".format(ref_dir, new_dir))
    for key, run_info in (("ref_env", ref_run), ("new_env", new_run)):
        out[key] = {k: run_info["env"].get(k) for k in ("device", "torch", "torch_cuda", "cudnn")}
        out[key].update(precision=run_info.get("precision"), tf32=run_info.get("tf32"))
    for size in sorted(new_sizes):
        size_dir = ref_dir / size
        per_scene, pooled = {}, {}
        for scene in scenes:
            ref_path = size_dir / "{}.pt".format(scene)
            new_path = new_dir / size_dir.name / ref_path.name
            ref = torch.load(ref_path, map_location="cpu")
            new = torch.load(new_path, map_location="cpu")
            common = ref["ticks"]
            if not common or len(common) != len(set(common)) or new["ticks"] != common:
                raise ValueError("Missing, duplicate or mismatched ticks: {} vs {}".format(ref_path, new_path))
            for key in ("rgb", "alpha"):
                if new[key].shape != ref[key].shape or new[key].shape[0] != len(common):
                    raise ValueError("Mismatched {} shape: {} vs {}".format(key, ref_path, new_path))
            if not (ref["alpha"].isfinite().all() and new["alpha"].isfinite().all()):
                raise ValueError("Non-finite alpha: {} vs {}".format(ref_path, new_path))
            m = frame_metrics(ref["rgb"], ref["alpha"], new["rgb"], new["alpha"])
            gauss = np.array(new["gaussians"]) - np.array(ref["gaussians"])
            worst = int(m["rgb_mae_u8"].argmax())
            per_scene[scene] = {
                "ticks": len(common),
                "rgb_mae_u8": float(m["rgb_mae_u8"].mean()), "rgb_mae_u8_worst_frame": float(m["rgb_mae_u8"].max()),
                "rgb_max_abs_u8": float(m["rgb_max_u8"].max()), "rgb_frac_gt8": float(m["rgb_frac_gt8"].mean()),
                "alpha_max_abs": float(m["alpha_max_abs"].max()), "alpha_mean_abs": float(m["alpha_mean_abs"].mean()),
                "alpha_max_abs_median_frame": float(m["alpha_max_abs"].median()),
                "keep_flip_frac": float(m["keep_flip_frac"].mean()),
                "gaussian_count_diff": {"mean": float(gauss.mean()), "max_abs": int(np.abs(gauss).max()),
                                        "ref_median": float(np.median(ref["gaussians"]))},
                "worst_tick": common[worst], "worst_alpha_tick": common[int(m["alpha_max_abs"].argmax())]}
            for key, value in m.items():
                pooled.setdefault(key, []).append(value)
            if stills is not None:
                stills.mkdir(parents=True, exist_ok=True)
                for kind, j in (("worst", worst), ("median", int(m["rgb_mae_u8"].argsort()[len(common) // 2])),
                                ("worst_alpha", int(m["alpha_max_abs"].argmax()))):
                    name = "{}_{}_{}_{}_t{:04d}.png".format(label or new_dir.name, size_dir.name, scene, kind, common[j])
                    side_by_side((ref["rgb"][j], ref["alpha"][j]), (new["rgb"][j], new["alpha"][j]),
                                 "{} | {} | {} t{:04d} | RGB MAE {:.3f}/255, alpha max err {:.4f}".format(
                                     label or new_dir.name, size_dir.name, scene, common[j],
                                     float(m["rgb_mae_u8"][j]), float(m["alpha_max_abs"][j])), stills / name)
                    per_scene[scene]["still_" + kind] = name
        pooled = {k: torch.cat(v) for k, v in pooled.items()}
        overall = {"rgb_mae_u8": float(pooled["rgb_mae_u8"].mean()), "rgb_max_abs_u8": float(pooled["rgb_max_u8"].max()),
                   "alpha_max_abs": float(pooled["alpha_max_abs"].max()),
                   "alpha_mean_abs": float(pooled["alpha_mean_abs"].mean()),
                   "keep_flip_frac": float(pooled["keep_flip_frac"].mean()), "frames": int(pooled["rgb_mae_u8"].numel())}
        overall["gate"] = {"rgb_mae_lt_1_255": all(row["rgb_mae_u8"] < GATE["rgb_mae_u8"] for row in per_scene.values()),
                           "alpha_max_lt_0p01": overall["alpha_max_abs"] < GATE["alpha_max_abs"]}
        overall["gate"]["pass"] = all(overall["gate"].values())
        out["sizes"][size_dir.name] = {"overall": overall, "scenes": per_scene}
    out["pass"] = out["complete_size_coverage"] and all(row["overall"]["gate"]["pass"] for row in out["sizes"].values())
    # Rasterizer only: the reference run's own Gaussians through the new run's rasterizer.
    raster = sorted((new_dir / "raster").glob("*.pt")) if (new_dir / "raster").is_dir() else []
    if raster and Path(new_run.get("fields_from", "")).resolve() == ref_dir.resolve():
        rows = {}
        for path in raster:
            ref = torch.load(ref_dir / "fields" / path.name, map_location="cpu")
            new = torch.load(path, map_location="cpu")
            m = frame_metrics(ref["rgb"][None], ref["alpha"][None], new["rgb"][None], new["alpha"][None])
            rows[path.stem] = {k: float(v[0]) for k, v in m.items()}
        out["rasterizer_only"] = rows
    # Network only: depth of the dumped ticks (same tick in both runs).
    fields = sorted((new_dir / "fields").glob("*.pt")) if (new_dir / "fields").is_dir() else []
    rows = {}
    for path in fields:
        if (ref_dir / "fields" / path.name).exists():
            ref = torch.load(ref_dir / "fields" / path.name, map_location="cpu")
            new = torch.load(path, map_location="cpu")
            rel = ((new["depth"] - ref["depth"]).abs() / ref["depth"].clamp(min=1e-3))
            rows[path.stem] = {"depth_rel_err_median": float(rel.median()), "depth_rel_err_p99": float(rel.flatten().kthvalue(int(0.99 * rel.numel())).values),
                               "depth_rel_err_max": float(rel.max()),
                               "gaussians_ref": int(ref["fields"][0].shape[0]), "gaussians_new": int(new["fields"][0].shape[0]),
                               "cull_ref": ref["cull_stats"], "cull_new": new["cull_stats"]}
    if rows:
        out["network_depth"] = rows
    return out


def compare(a):
    report = {"gate": {"rgb_mae": "< 1/255 (mean over pixels, channels and frames within each scene)", "alpha": "max abs error < 0.01"},
              "pairs": {}}
    for new_dir in a.new:
        label = new_dir.name
        report["pairs"][label] = compare_pair(a.ref, new_dir, a.stills, label)
        for tag, data in report["pairs"][label]["sizes"].items():
            o = data["overall"]
            print("COMPARE {} vs {} [{}] frames={} rgb_mae={:.4f}/255 rgb_max={:.0f} alpha_max={:.5f} alpha_mean={:.2e} "
                  "keep_flip={:.2e} gate={}".format(label, a.ref.name, tag, o["frames"], o["rgb_mae_u8"],
                                                   o["rgb_max_abs_u8"], o["alpha_max_abs"], o["alpha_mean_abs"],
                                                   o["keep_flip_frac"], "PASS" if o["gate"]["pass"] else "FAIL"),
                  flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    if a.profile:
        write_profile([a.ref] + list(a.new), report, a.profile)


def write_profile(run_dirs, equivalence, path):
    """Per run and size: the splat_profile.json stage table (medians, ms), plus the gate verdict for that run."""
    profile = {"stages": None, "notes": [
        "stage times in ms (median over ticks after 3 warm-up ticks), each stage synchronised, as splat_profile.json",
        "gpu_path_ms = total minus geometry and image_read_resize (CPU JPEG decode + LANCZOS, a pipeline issue)",
        "exporter_tick_ms = model.batch + chase_frame(coverage=True), unsynchronised, as the export runs it",
        "coverage_alpha_export repeats coverage_unpremultiply (removable); kept so the table matches the old profile"],
        "runs": {}}
    for run_dir in run_dirs:
        info = json.loads((run_dir / "run.json").read_text())
        rows = {}
        for tag, size in info["sizes"].items():
            if profile["stages"] is None:
                profile["stages"] = list(size["stages_ms"])
            rows[tag] = {"stages_ms": {s: round(v["median"], 3) for s, v in size["stages_ms"].items()},
                         "total_ms": size["total_ms"], "gpu_path_ms": size["gpu_path_ms"],
                         "exporter_tick_ms": size["exporter_tick_ms"], "ticks_profiled": size["ticks_profiled"],
                         "peak_allocated_gib": size["peak_allocated_gib"]}
            pair = equivalence["pairs"].get(run_dir.name, {}).get("sizes", {}).get(tag)
            if pair:
                rows[tag]["gate_vs_reference"] = {k: pair["overall"][k] for k in ("rgb_mae_u8", "alpha_max_abs", "gate")}
        env = info["env"]
        profile["runs"][run_dir.name] = {
            "device": env["device"], "torch": env["torch"], "slurm_job_id": env.get("slurm_job_id"),
            "gres": env.get("gres"), "host": env.get("host"), "precision": info["precision"], "tf32": info["tf32"],
            "model_load_s": info["model_load_s"], "sizes": rows}
    path.write_text(json.dumps(profile, indent=2) + "\n")
    print("PORT_PROFILE_WRITTEN", path, flush=True)


# ----------------------------------------------------------------------------------------------- selftest
def selftest(a):
    """CPU: the shims import and match a direct Rodrigues formula, the model package imports, metrics are right."""
    replaced = port_env.prepare(a.repo)
    from pytorch3d.transforms import axis_angle_to_matrix

    torch.manual_seed(0)
    v = torch.randn(64, 3, dtype=torch.float64)
    theta = v.norm(dim=-1, keepdim=True)
    k = v / theta
    kx = torch.zeros(64, 3, 3, dtype=torch.float64)
    kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    kx = kx - kx.transpose(1, 2)
    rodrigues = torch.eye(3, dtype=torch.float64) + theta[..., None].sin() * kx + (1 - theta[..., None].cos()) * kx @ kx
    assert (axis_angle_to_matrix(v) - rodrigues).abs().max() < 1e-12
    from models import DrivingForwardModel  # noqa: F401  the unchanged model code imports
    from models.gaussian import rotate_sh  # noqa: F401
    from utils import get_config

    cfg = get_config(a.repo / "configs/nuscenes/main.yaml", mode="eval", novel_view_mode="SF")
    assert cfg["data"]["cameras"][0] == "CAM_FRONT"
    rgb = torch.zeros(2, 3, 4, 4, dtype=torch.uint8)
    alpha = torch.zeros(2, 4, 4)
    rgb2, alpha2 = rgb.clone(), alpha.clone()
    rgb2[0, :, 0, 0] = 48
    alpha2[1, 1, 1] = 0.5
    m = frame_metrics(rgb, alpha, rgb2, alpha2)
    assert abs(float(m["rgb_mae_u8"][0]) - 48 * 3 / 48) < 1e-6 and float(m["rgb_mae_u8"][1]) == 0
    assert float(m["alpha_max_abs"][1]) == 0.5 and float(m["keep_flip_frac"][1]) == 1 / 16
    print("PORT_SELFTEST_OK torch", torch.__version__, "replaced", sorted(replaced), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("run", "compare", "selftest"))
    p.add_argument("--repo", type=Path, default=ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=ROOT / "data/nuscenes_full")
    p.add_argument("--out", type=Path)
    p.add_argument("--scenes", nargs="+", default=list(DRIVES))
    p.add_argument("--sizes", nargs="+", default=["512x288:1"], help="WxH[:tick stride], first size gets the dumps")
    p.add_argument("--max-ticks", type=int, default=0)
    p.add_argument("--precision", choices=PRECISIONS, default="fp32")
    p.add_argument("--tf32", choices=("default", "off", "on"), default="default")
    p.add_argument("--dump-ticks", type=int, default=2, help="ticks per scene whose Gaussians + depth are saved (0-2)")
    p.add_argument("--fields-from", type=Path, help="rasterise this run's dumped Gaussians too (rasterizer-only check)")
    p.add_argument("--exporter-ticks", type=int, default=40)
    p.add_argument("--ref", type=Path)
    p.add_argument("--new", type=Path, nargs="+")
    p.add_argument("--stills", type=Path)
    p.add_argument("--profile", type=Path, help="compare: also write the per-run stage timing table here")
    a = p.parse_args()
    if a.command == "run":
        if a.out is None:
            p.error("run needs --out")
        a.sizes = [parse_size(s) for s in a.sizes]
        run(a)
    elif a.command == "compare":
        if not (a.ref and a.new and a.out):
            p.error("compare needs --ref, --new and --out")
        compare(a)
    else:
        selftest(a)


if __name__ == "__main__":
    main()
