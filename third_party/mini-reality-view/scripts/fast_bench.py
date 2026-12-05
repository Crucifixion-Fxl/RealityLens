"""Splat front-end speed-up ladder: the baseline per-tick path (live_splat_profile.staged_tick = ffgs_chase.py --clean
--full-alpha) and the fast path, one change at a time, on the same ticks and the same GPU, in one process.

For every variant:
  * per-stage times (each stage synchronised, like the baseline profile; medians over the timed ticks);
  * the unsynchronised tick latency (only the syncs the path itself needs, one sync at the end);
  * peak GPU memory;
  * the correctness gate against the current --clean path run here (SingleFrame, the reference): RGB MAE / max and
    alpha max / mean error per tick (the frames of the unsynchronised pass, i.e. the production path), and a
    side-by-side still (reference | variant | |difference| x8, RGB and alpha rows).
Then the chosen default at 512x288 and 832x480: latency from JPEG files, from frames already in host memory (the live
car), from frames already on the GPU, pipelined throughput with tick t+1 decoded during tick t, and a full-drive
equivalence pass.

Run with ext/DrivingForward/.venv/bin/python (torch 1.12 / CUDA 11.3; python 3.8):
  python fast_bench.py --scene scene-0468 --out runs/realook/fast_frontend --tag a6000
"""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

from ffgs_fast import FastFrontEnd, FrameLoader, GpuLanczos, chase_target, compare, model_order_files, nvjpeg_decode  # noqa: E402

WARMUP = 3
BASE_STAGES = ("image_read_resize", "to_gpu", "depth_net", "depth_maps", "gaussian_heads", "gather_flying", "cull",
               "rasterize", "coverage_unpremultiply", "unpremultiply", "coverage_alpha_export", "to_cpu")
# fast stage -> the baseline row it replaces (table)
ROWS = (("image_read_resize", ("image_read_resize", "image_decode_wait", "upload_resize")),
        ("to_gpu", ("to_gpu", "rig")),
        ("SingleFrame.predict, unchanged (variants 1, 2a)", ("predict_singleframe",)),
        ("depth_net", ("depth_net", "dn_encoder", "dn_fusion_voxel", "dn_fusion_project", "dn_reduce_dim",
                       "dn_decoder")),
        ("depth_maps", ("depth_maps",)),
        ("gaussian_heads", ("gaussian_heads", "heads_unet")),
        ("network (CUDA graph: depth net + maps + heads + culls)", ("network_graph",)),
        ("gather_flying + cull", ("gather_flying", "cull", "masks_cull", "gather")),
        ("rasterize", ("rasterize",)),
        ("coverage (unpremultiply)", ("coverage_unpremultiply", "coverage")),
        ("unpremultiply + u8", ("unpremultiply",)),
        ("coverage_alpha_export (duplicate)", ("coverage_alpha_export",)),
        ("to_cpu", ("to_cpu",)))
RGB_MAE_GATE = 2.0  # u8 levels (2/255), max over ticks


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
    values = sorted(float(v) for v in values)
    if not values:
        return None
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))], "min": values[0],
            "max": values[-1]}


class Context:
    def __init__(self, a):
        from ffgs_chase import BASE, CHASE_WH, CameraTables, SingleFrame, manifest_rows, tick_geometry

        self.a = a
        start = time.perf_counter()
        self.sf = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=CHASE_WH)
        nusc = CameraTables(a.dataroot)
        by_file = {sd["filename"]: sd for sd in nusc.sample_data}
        manifest = manifest_rows()[a.scene]
        self.load_s = time.perf_counter() - start
        ref = torch.load(BASE / f"{a.scene}_s0.pt", map_location="cpu")
        self.all_ticks = [t for t, ok in zip(ref["ticks"].tolist(), (ref["ok"] & ~ref["hard"]).tolist()) if ok]
        self.index = {t: i for i, t in enumerate(ref["ticks"].tolist())}
        step = max(1, len(self.all_ticks) // (a.ticks + WARMUP))
        self.ticks = self.all_ticks[::step][: a.ticks + WARMUP]
        self.geometry = {t: tick_geometry(by_file, nusc, manifest[t]) for t in self.all_ticks}
        self.targets = {wh: (self.sf.chase, self.sf.wh) if wh == tuple(CHASE_WH) else (chase_target(self.sf, wh), wh)
                        for wh in ((512, 288), (832, 480))}
        self.loader = FrameLoader(a.dataroot, workers=a.workers, decoder="pil")  # the reference decoder
        self.loaders = {"pil": self.loader, "cv2": FrameLoader(a.dataroot, workers=a.workers, decoder="cv2")}
        self.reference = {}  # (wh, tick) -> (rgb u8 cpu, alpha cpu) from the baseline export path
        self.use({})
        from ffgs_fast import calibrate_voxel_tf32

        tick = self.ticks[0]
        frames = self.loader.submit(self.files(tick)).result()[0].cuda().permute(0, 3, 1, 2)
        self.voxel_tf32, self.voxel_tf32_errors = calibrate_voxel_tf32(self.sf, a.dataroot, self.geometry[tick], frames)
        print(f"VOXEL_TF32 {self.voxel_tf32} {self.voxel_tf32_errors}", flush=True)

    def use(self, cfg):
        """The frame loader of a variant: decoder (pil | cv2) and whether t+1 is copied to the GPU on a side stream."""
        self.cur = self.loaders[cfg.get("decoder", "pil")]
        self.upload = bool(cfg.get("upload", False))

    def files(self, tick):
        return model_order_files(self.sf, self.geometry[tick][0])


# ----------------------------------------------------------------------------------------------- baseline
def baseline_tick(ctx, tick, wh, clock):
    """live_splat_profile.staged_tick with the chase target swapped for 832x480 (render size only)."""
    sf = ctx.sf
    saved = sf.chase, sf.wh
    sf.chase, sf.wh = ctx.targets[wh]
    try:
        times, image, alpha, _, _, fields = _staged(sf, ctx, tick, clock)
    finally:
        sf.chase, sf.wh = saved
    return times, image, alpha, int(fields[0].shape[0])


def _staged(sf, ctx, tick, clock):
    """live_splat_profile.staged_tick minus the geometry stage (tick geometry is precomputed here)."""
    from live_splat_profile import staged_batch, staged_predict
    from ffgs_chase import u8, unpremultiply

    clock.start()
    inputs = staged_batch(sf, ctx.a.dataroot, *ctx.geometry[tick], clock)
    fields = staged_predict(sf, inputs, clock)
    frame = sf.render(fields, sf.chase, sf.wh)
    clock.mark("rasterize")
    coverage = sf.coverage(fields, sf.chase, sf.wh)
    clock.mark("coverage_unpremultiply")
    frame = unpremultiply(frame, coverage)
    clock.mark("unpremultiply")
    alpha = sf.coverage(fields, sf.chase, sf.wh)
    clock.mark("coverage_alpha_export")
    image, alpha = u8(frame), alpha.cpu()
    clock.mark("to_cpu")
    return dict(clock.times), image, alpha, None, inputs, fields


def baseline_export_tick(ctx, tick, wh):
    """The export's own tick (SingleFrame.batch + chase_frame(coverage=True), crop_top 0), unsynchronised."""
    sf = ctx.sf
    saved = sf.chase, sf.wh
    sf.chase, sf.wh = ctx.targets[wh]
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        inputs = sf.batch(ctx.a.dataroot, *ctx.geometry[tick])
        image, _, alpha = sf.chase_frame(inputs, True, 0)
        torch.cuda.synchronize()
        return time.perf_counter() - start, image, alpha
    finally:
        sf.chase, sf.wh = saved


# ----------------------------------------------------------------------------------------------- variants
def image_only_tick(ctx, fast, tick, wh, clock, pending, next_files, dedupe):
    """Variant 1/2a: threaded Pillow decode + exact GPU LANCZOS, then the unchanged SingleFrame predict + render."""
    from ffgs_chase import u8, unpremultiply

    sf = ctx.sf
    target, _ = ctx.targets[wh]
    if clock:
        clock.start()
    host, sizes = (pending or ctx.cur.submit(ctx.files(tick), ctx.upload)).result()
    nxt = ctx.cur.submit(next_files, ctx.upload) if next_files else None
    if clock:
        clock.mark("image_decode_wait")
    geometry = ctx.geometry[tick]
    fast.set_rig(geometry[1], geometry[2], sizes[0])
    rgb = fast.resize(fast.upload(host))
    inputs = dict(fast.inputs)
    rgb = (rgb.float() / 255)[None]
    inputs["color", 0, 0] = inputs["color_aug", 0, 0] = rgb
    if clock:
        clock.mark("upload_resize")
    fields, _ = sf.predict(inputs)
    if clock:
        clock.mark("predict_singleframe")  # unchanged SingleFrame.predict (depth net + maps + heads + gather + cull)
    frame = sf.render(fields, target, wh)
    if clock:
        clock.mark("rasterize")
    coverage = sf.coverage(fields, target, wh)
    if clock:
        clock.mark("coverage_unpremultiply")
    frame = unpremultiply(frame, coverage)
    if clock:
        clock.mark("unpremultiply")
    alpha = coverage if dedupe else sf.coverage(fields, target, wh)
    if clock and not dedupe:
        clock.mark("coverage_alpha_export")
    image, alpha = u8(frame), alpha.cpu()
    if clock:
        clock.mark("to_cpu")
    return image, alpha, nxt


def fast_tick(ctx, fast, tick, wh, clock, pending, next_files, source="pil", to_cpu=True):
    target, _ = ctx.targets[wh]
    geometry = ctx.geometry[tick]
    if clock:
        clock.start()
    nxt = None
    if source == "nvjpeg":
        frames = nvjpeg_decode(ctx.a.dataroot, ctx.files(tick))
        if clock:
            clock.mark("image_decode_wait")
        fast.set_rig(geometry[1], geometry[2], (frames.shape[-1], frames.shape[-2]))
    elif source == "gpu":  # frames already decoded and resident on the GPU
        frames = pending
        fast.set_rig(geometry[1], geometry[2], (frames.shape[-1], frames.shape[-2]))
    else:
        if source == "memory":  # decoded frames already in (pinned) host memory: the live car
            host, sizes = pending
        else:
            host, sizes = (pending or ctx.cur.submit(ctx.files(tick), ctx.upload)).result()
            nxt = ctx.cur.submit(next_files, ctx.upload) if next_files else None
        if clock:
            clock.mark("image_decode_wait")
        fast.set_rig(geometry[1], geometry[2], sizes[0])
        frames = None
    if clock:
        clock.mark("rig")
    if frames is None:
        frames = fast.upload(host)  # timed with the resize (upload_resize)
    fast.clock = clock
    try:
        rgb, alpha = fast.tick(frames, target, wh, chase_culls=True)
        if to_cpu:
            rgb, alpha = rgb.cpu(), alpha.cpu()
            if clock:
                clock.mark("to_cpu")
    finally:
        fast.clock = None
    return rgb, alpha, nxt


def make_fast(ctx, cfg):
    fast = FastFrontEnd(ctx.sf, fp16=cfg.get("precision") == "fp16", graphs=cfg.get("graphs", False),
                        benchmark=cfg.get("benchmark", False), channels_last=cfg.get("channels_last", False),
                        net_wh=cfg.get("net_wh"), repo=ctx.a.repo, sparse=cfg.get("sparse", True),
                        voxel_tf32=cfg.get("voxel_tf32", ctx.voxel_tf32), jit=cfg.get("jit", False))
    if cfg.get("jit"):
        geometry = ctx.geometry[ctx.ticks[0]]
        with Image.open(ctx.a.dataroot / geometry[0][0]) as image:
            fast.set_rig(geometry[1], geometry[2], image.size)
    return fast


def restore_layout(ctx):
    for module in (ctx.sf.model.depth_net, ctx.sf.model.gs_net):
        module.to(memory_format=torch.contiguous_format)


def still(ctx, name, wh, tick, rgb, alpha, out):
    ref_rgb, ref_alpha = ctx.reference[wh, tick]
    to_img = lambda chw: Image.fromarray(chw.permute(1, 2, 0).numpy())  # noqa: E731
    gray = lambda a: Image.fromarray((a.float().clamp(0, 1) * 255).round().byte().numpy()).convert("RGB")  # noqa: E731
    diff = ((rgb.float() - ref_rgb.float()).abs() * 8).clamp(0, 255).byte()
    adiff = ((alpha.float() - ref_alpha.float()).abs() * 8).clamp(0, 1)
    cells = [to_img(ref_rgb), to_img(rgb), to_img(diff), gray(ref_alpha), gray(alpha), gray(adiff)]
    labels = ["reference --clean RGB", f"{name} RGB", "|RGB diff| x8", "reference alpha", f"{name} alpha",
              "|alpha diff| x8"]
    w, h = cells[0].size
    sheet = Image.new("RGB", (3 * w, 2 * (h + 18)), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (cell, label) in enumerate(zip(cells, labels)):
        x, y = (i % 3) * w, (i // 3) * (h + 18)
        sheet.paste(cell, (x, y + 18))
        draw.text((x + 4, y + 3), label, fill=(255, 220, 120))
    path = out / "stills" / f"{ctx.a.tag}_{name}_{wh[0]}x{wh[1]}_t{tick:04d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return str(path)


def measure(ctx, name, cfg, wh, out):
    """Staged pass (per-stage times) + unsynchronised pass (latency, correctness) over ctx.ticks."""
    kind = cfg["kind"]
    ctx.use(cfg)
    torch.backends.cudnn.benchmark = False  # FastFrontEnd sets its own; the baseline runs as exported
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, "wh": list(wh)}
    fast = None
    if kind != "baseline":
        fast = make_fast(ctx, cfg) if kind == "fast" else FastFrontEnd(ctx.sf)
        if getattr(fast, "jit_error", None):
            result["jit_error"] = fast.jit_error
    stages, latency, metrics, points = {}, [], [], []
    for passno in ("staged", "latency"):
        clock = Clock() if passno == "staged" else None
        pending = None
        for n, tick in enumerate(ctx.ticks):
            next_files = ctx.files(ctx.ticks[n + 1]) if (cfg.get("prefetch") and n + 1 < len(ctx.ticks)) else None
            torch.cuda.synchronize()
            start = time.perf_counter()
            if kind == "baseline":
                if clock:
                    times, rgb, alpha, npts = baseline_tick(ctx, tick, wh, clock)
                else:
                    _, rgb, alpha = baseline_export_tick(ctx, tick, wh)
            elif kind == "image":
                rgb, alpha, pending = image_only_tick(ctx, fast, tick, wh, clock, pending, next_files, cfg.get("dedupe"))
            else:
                source = cfg.get("source", "pil")
                arg = pending
                if source == "memory":
                    arg = ctx.cur.submit(ctx.files(tick)).result()  # decoded before the clock (live car)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                rgb, alpha, pending = fast_tick(ctx, fast, tick, wh, clock, arg, next_files, source)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if n < WARMUP:
                continue
            if clock:
                for stage, value in clock.times.items():
                    stages.setdefault(stage, []).append(1000 * value)
                stages.setdefault("total", []).append(1000 * sum(clock.times.values()))
            else:
                latency.append(1000 * elapsed)
                if (wh, tick) not in ctx.reference:
                    if kind != "baseline":
                        raise RuntimeError(f"no baseline reference for {wh} tick {tick}")
                    ctx.reference[wh, tick] = (rgb, alpha)  # the baseline's own unsynchronised pass
                metrics.append(compare(*ctx.reference[wh, tick], rgb, alpha))
                if fast is not None and kind == "fast":
                    points.append(int(fast.last["keep"].sum()))
        if pending is not None and hasattr(pending, "result"):
            pending.result()
    result["stages_ms"] = {k: summary(v) for k, v in stages.items()}
    result["tick_ms"] = summary(latency)
    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    result["vs_reference"] = {k: summary([m[k] for m in metrics]) for k in metrics[0]}
    if points:
        result["gaussians"] = summary(points)
    if fast is not None and getattr(fast, "v_stats", None) and kind == "fast":
        result["voxel_stats"] = dict(fast.v_stats, sparse=fast.sparse)
    gate = result["vs_reference"]["rgb_mae_u8"]["max"] < RGB_MAE_GATE
    result["gate_rgb_mae_lt_2"] = bool(gate)
    mid = ctx.ticks[WARMUP + (len(ctx.ticks) - WARMUP) // 2]
    if kind != "baseline":
        rgb, alpha = rerun(ctx, fast, cfg, mid, wh)
        result["still"] = still(ctx, name, wh, mid, rgb, alpha, out)
    if cfg.get("channels_last"):
        restore_layout(ctx)
    print(f"VARIANT {name} {wh[0]}x{wh[1]} tick median {result['tick_ms']['median']:.1f} ms | staged "
          f"{result['stages_ms']['total']['median']:.1f} ms | rgb MAE max {result['vs_reference']['rgb_mae_u8']['max']:.3f}"
          f" | alpha max {result['vs_reference']['alpha_max_abs']['max']:.4f} | peak {result['peak_allocated_gib']:.2f} GiB"
          f"{' | JIT ' + result['jit_error'] if result.get('jit_error') else ''}", flush=True)
    return result, fast


def rerun(ctx, fast, cfg, tick, wh):
    if cfg["kind"] == "image":
        rgb, alpha, _ = image_only_tick(ctx, fast, tick, wh, None, None, None, cfg.get("dedupe"))
        return rgb, alpha
    source = cfg.get("source", "pil")
    arg = ctx.cur.submit(ctx.files(tick)).result() if source == "memory" else None
    rgb, alpha, _ = fast_tick(ctx, fast, tick, wh, None, arg, None, source)
    return rgb, alpha


def kernel_profile(ctx, name, cfg, out, n=4):
    """torch.profiler over n ticks: where the GPU time goes, and GPU-busy vs wall time (a wall
    time well above the summed kernel time means the tick is CPU / launch bound)."""
    from torch.profiler import ProfilerActivity, profile

    torch.backends.cudnn.benchmark = False
    ctx.use(cfg)
    fast = make_fast(ctx, cfg) if cfg["kind"] == "fast" else None
    wh = (512, 288)

    def one(tick):
        if fast is None:
            baseline_export_tick(ctx, tick, wh)
        else:
            fast_tick(ctx, fast, tick, wh, None, None, None, cfg.get("source", "pil"))
        torch.cuda.synchronize()

    for tick in ctx.ticks[:2]:
        one(tick)
    ticks = ctx.ticks[2:2 + n]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        start = time.perf_counter()
        for tick in ticks:
            one(tick)
        wall = (time.perf_counter() - start) / n
    events = prof.key_averages()
    gpu_total = sum(e.self_cuda_time_total for e in events) / 1000 / n
    top = sorted(events, key=lambda e: -e.self_cuda_time_total)[:30]
    path = out / f"kernels_{ctx.a.tag}_{name}.txt"
    path.write_text(f"wall {1000 * wall:.1f} ms/tick (under the profiler), GPU kernel time {gpu_total:.1f} ms/tick\n\n"
                    + events.table(sort_by="self_cuda_time_total", row_limit=45) + "\n")
    result = {"wall_ms_per_tick_profiled": 1000 * wall, "gpu_kernel_ms_per_tick": gpu_total, "file": str(path),
              "top": [{"name": e.key[:120], "self_cuda_ms_per_tick": e.self_cuda_time_total / 1000 / n,
                       "calls_per_tick": e.count / n} for e in top]}
    print(f"KERNELS {name}: wall {1000 * wall:.1f} ms, GPU {gpu_total:.1f} ms; top "
          + "; ".join(f"{t['name'][:50]} {t['self_cuda_ms_per_tick']:.1f}" for t in result["top"][:8]), flush=True)
    return result


# ----------------------------------------------------------------------------------------------- image micro-bench
def image_bench(ctx):
    """Image input alone (ms per tick of six cameras)."""
    from ffgs_chase import SOURCE_WH

    res = {}
    files = [ctx.files(t) for t in ctx.ticks]
    root = ctx.a.dataroot

    def timed(fn, n=len(files)):
        out = []
        for i in range(n):
            torch.cuda.synchronize()
            start = time.perf_counter()
            fn(i)
            torch.cuda.synchronize()
            out.append(1000 * (time.perf_counter() - start))
        return summary(out[WARMUP:])

    def pil_serial(i):
        for name in files[i]:
            with Image.open(root / name) as image:
                np.array(image.convert("RGB").resize(SOURCE_WH, Image.LANCZOS))

    def pil_decode_serial(i):
        for name in files[i]:
            with Image.open(root / name) as image:
                np.asarray(image.convert("RGB"))

    resize = GpuLanczos((1600, 900), SOURCE_WH)
    res["pil_decode_resize_serial (baseline)"] = timed(pil_serial)
    res["pil_decode_only_serial"] = timed(pil_decode_serial)
    res["pil_decode_6_threads"] = timed(lambda i: ctx.loader.submit(files[i]).result())
    try:
        cv2_loader = FrameLoader(root, workers=ctx.a.workers, decoder="cv2")
        res["cv2_decode_6_threads"] = timed(lambda i: cv2_loader.submit(files[i]).result())
        same = []
        for i in range(len(files)):
            a = cv2_loader.submit(files[i]).result()[0].clone()
            b = ctx.loader.submit(files[i]).result()[0]
            same.append(bool(torch.equal(a, b)))
        res["cv2_equals_pil_decode_ticks"] = f"{sum(same)}/{len(same)}"
        cv2_loader.close()
    except Exception as error:  # noqa: BLE001
        res["cv2_error"] = f"{type(error).__name__}: {error}"[:300]
    host = ctx.loader.submit(files[0]).result()[0]
    res["upload_full_res_pinned"] = timed(lambda i: host.cuda(non_blocking=True))
    gpu = host.cuda().permute(0, 3, 1, 2)
    res["gpu_lanczos_exact"] = timed(lambda i: resize(gpu))
    res["upload_plus_gpu_lanczos (frames in host memory)"] = timed(lambda i: resize(host.cuda(non_blocking=True).permute(0, 3, 1, 2)))
    try:
        res["nvjpeg_decode_plus_gpu_lanczos"] = timed(lambda i: resize(nvjpeg_decode(root, files[i])))
        diffs = []
        for i in range(WARMUP, len(files)):
            a = resize(nvjpeg_decode(root, files[i])).float()
            b = resize(ctx.loader.submit(files[i]).result()[0].cuda().permute(0, 3, 1, 2)).float()
            diffs.append(((a - b).abs().mean().item(), (a - b).abs().max().item()))
        res["nvjpeg_vs_pil_network_input"] = {"mae_u8": summary([d[0] for d in diffs]),
                                              "max_u8": summary([d[1] for d in diffs])}
    except Exception as error:  # noqa: BLE001
        res["nvjpeg_error"] = f"{type(error).__name__}: {error}"[:300]
    print(f"IMAGE_BENCH {json.dumps({k: (v['median'] if isinstance(v, dict) and 'median' in v else v) for k, v in res.items()})}",
          flush=True)
    return res


# ----------------------------------------------------------------------------------------------- final numbers
def final_numbers(ctx, cfg, wh, out):
    """The default: latency from files, from host memory, from GPU frames; pipelined throughput; full drive."""
    ticks_all = ctx.all_ticks if ctx.a.full_drive and cfg.get("full", True) else ()
    if ticks_all:
        torch.backends.cudnn.benchmark = False  # SingleFrame exporter settings, before fast layout/algorithms
        for tick in ticks_all:
            if (wh, tick) not in ctx.reference:
                _, rgb_ref, alpha_ref = baseline_export_tick(ctx, tick, wh)
                ctx.reference[wh, tick] = (rgb_ref, alpha_ref)
    fast = make_fast(ctx, cfg)
    ctx.use(cfg)
    res = {}
    ticks = ctx.ticks

    def run(source, prefetch, to_cpu):
        times, pending = [], None
        for n, tick in enumerate(ticks):
            arg = pending
            if source == "memory":
                arg = ctx.cur.submit(ctx.files(tick)).result()
            elif source == "gpu":
                host = ctx.cur.submit(ctx.files(tick)).result()[0]
                arg = host.cuda().permute(0, 3, 1, 2)
            torch.cuda.synchronize()
            start = time.perf_counter()
            nxt = ctx.files(ticks[n + 1]) if prefetch and n + 1 < len(ticks) else None
            _, _, pending = fast_tick(ctx, fast, tick, wh, None, arg if source != "pil" or prefetch else None, nxt,
                                      source, to_cpu)
            torch.cuda.synchronize()
            if n >= WARMUP:
                times.append(1000 * (time.perf_counter() - start))
        return summary(times)

    res["latency_from_jpeg_files_ms"] = run("pil", False, True)
    res["throughput_prefetch_ms_per_tick"] = run("pil", True, True)
    res["latency_from_host_memory_ms"] = run("memory", False, False)
    res["latency_from_gpu_frames_ms"] = run("gpu", False, False)
    res["latency_from_host_memory_to_cpu_ms"] = run("memory", False, True)
    # full drive: every accepted tick vs the reference path (export tick), with prefetch
    if ticks_all:
        metrics, pending = [], None
        for n, tick in enumerate(ticks_all):
            nxt = ctx.files(ticks_all[n + 1]) if n + 1 < len(ticks_all) else None
            rgb, alpha, pending = fast_tick(ctx, fast, tick, wh, None, pending, nxt, "pil", True)
            metrics.append(compare(*ctx.reference[wh, tick], rgb, alpha))
        res["full_drive_vs_reference"] = {k: summary([m[k] for m in metrics]) for k in metrics[0]}
        res["full_drive_ticks"] = len(ticks_all)
    print(f"FINAL {wh[0]}x{wh[1]} {json.dumps({k: (v['median'] if isinstance(v, dict) and 'median' in v else v) for k, v in res.items() if k != 'full_drive_vs_reference'})}"
          f" full-drive rgb MAE max {res.get('full_drive_vs_reference', {}).get('rgb_mae_u8', {}).get('max')}", flush=True)
    return res


def table(profile):
    """Markdown: per-stage medians (ms) for every variant at 512x288, then the final numbers."""
    variants = [(name, v) for name, v in profile["variants"].items() if v["wh"] == [512, 288]]
    lines = [f"# Splat front-end speed-up: {profile['device']} ({profile['tag']}), {profile['scene']}, "
             f"{profile['ticks_timed']} ticks", "",
             "Per-stage medians in ms (each stage synchronised, as in the baseline profile). `tick` is the "
             "unsynchronised latency per tick (median); correctness is against the current `--clean` path run in the "
             "same process (RGB MAE in u8 levels, max over ticks; alpha max abs error, max over ticks).", ""]
    head = "| stage | " + " | ".join(name for name, _ in variants) + " |"
    lines += [head, "|" + "---|" * (len(variants) + 1)]
    for row, keys in ROWS:
        cells = []
        for _, v in variants:
            total = sum(v["stages_ms"][k]["median"] for k in keys if v["stages_ms"].get(k))
            cells.append(f"{total:.1f}" if any(v["stages_ms"].get(k) for k in keys) else "–")
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    for label, fn in (("**sum of stages**", lambda v: f"**{v['stages_ms']['total']['median']:.1f}**"),
                      ("**tick (unsynced)**", lambda v: f"**{v['tick_ms']['median']:.1f}**"),
                      ("peak GiB", lambda v: f"{v['peak_allocated_gib']:.2f}"),
                      ("RGB MAE max (u8)", lambda v: f"{v['vs_reference']['rgb_mae_u8']['max']:.3f}"),
                      ("alpha max err", lambda v: f"{v['vs_reference']['alpha_max_abs']['max']:.4f}"),
                      ("alpha MAE max", lambda v: f"{v['vs_reference']['alpha_mae']['max']:.5f}"),
                      ("px with alpha err > 0.05 (max)", lambda v: f"{100 * v['vs_reference']['alpha_frac_gt_0p05']['max']:.3f}%"),
                      ("gate (MAE < 2/255)", lambda v: "pass" if v["gate_rgb_mae_lt_2"] else "**FAIL**")):
        lines.append(f"| {label} | " + " | ".join(fn(v) for _, v in variants) + " |")
    subs = ("dn_encoder", "dn_fusion_voxel", "dn_fusion_project", "dn_reduce_dim", "dn_decoder", "heads_unet",
            "gaussian_heads", "masks_cull", "gather")
    eager = [(name, v) for name, v in variants if any(v["stages_ms"].get(k) for k in subs)]
    if eager:
        lines += ["", "Sub-stages of the eager fast path (ms, medians): " + "; ".join(
            f"`{name}`: " + ", ".join(f"{k} {v['stages_ms'][k]['median']:.1f}" for k in subs if v["stages_ms"].get(k))
            for name, v in eager)]
    for kname, k in profile.get("kernels", {}).items():
        lines.append(f"\nKernel profile `{kname}`: wall {k['wall_ms_per_tick_profiled']:.1f} ms/tick, GPU kernels "
                     f"{k['gpu_kernel_ms_per_tick']:.1f} ms/tick; top: " + "; ".join(
                         f"{t['name'][:60]} {t['self_cuda_ms_per_tick']:.1f}" for t in k["top"][:8]))
    lines += ["", "## Variants", ""]
    for name, v in profile["variants"].items():
        lines.append(f"- `{name}` ({v['wh'][0]}x{v['wh'][1]}): {json.dumps(v['config'])}"
                     + (f" — jit error: {v['jit_error']}" if v.get("jit_error") else ""))
    finals = [(f"Default ({profile['default_name']})", wh, res) for wh, res in profile.get("final", {}).items()]
    finals += [("fp16 + jit-free graphs (not the default)", wh, res) for wh, res in (profile.get("final_fp16") or {}).items()]
    for label, wh, res in finals:
        lines += ["", f"## {label} at {wh}", "", "| measure | median ms | p95 ms |", "|---|---|---|"]
        for key, val in res.items():
            if isinstance(val, dict) and "median" in val:
                lines.append(f"| {key} | {val['median']:.1f} | {val['p95']:.1f} |")
        if "full_drive_vs_reference" in res:
            f = res["full_drive_vs_reference"]
            lines.append(f"\nFull drive ({res['full_drive_ticks']} ticks) vs reference: RGB MAE mean {f['rgb_mae_u8']['mean']:.3f} "
                         f"max {f['rgb_mae_u8']['max']:.3f} u8; RGB max abs {f['rgb_max_u8']['max']:.0f}; alpha max abs "
                         f"{f['alpha_max_abs']['max']:.4f}, alpha MAE mean {f['alpha_mae']['mean']:.5f}.")
    if profile.get("baseline_832"):
        b = profile["baseline_832"]
        lines.append(f"\nBaseline at 832x480: tick {b['tick_ms']['median']:.1f} ms (sum of stages "
                     f"{b['stages_ms']['total']['median']:.1f}).")
    ib = profile.get("image_bench", {})
    if ib:
        lines += ["", "## Image input alone (six cameras, ms per tick)", "", "| path | median ms |", "|---|---|"]
        for key, val in ib.items():
            if isinstance(val, dict) and "median" in val:
                lines.append(f"| {key} | {val['median']:.1f} |")
        if "nvjpeg_vs_pil_network_input" in ib:
            d = ib["nvjpeg_vs_pil_network_input"]
            lines.append(f"\nnvjpeg vs Pillow decode at the network input: MAE {d['mae_u8']['mean']:.3f} u8, max "
                         f"{d['max_u8']['max']:.0f} u8 (not bit-exact; not the default).")
    return "\n".join(lines) + "\n"


def final_runs(ctx, profile, default, fp16, out, save):
    profile["final"], profile["final_fp16"] = {}, {}
    for wh in ((512, 288), (832, 480)):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            profile["final"][f"{wh[0]}x{wh[1]}"] = final_numbers(ctx, default, wh, out)
            if fp16:
                profile["final_fp16"][f"{wh[0]}x{wh[1]}"] = final_numbers(ctx, dict(fp16, full=False), wh, out)
        except Exception as error:  # noqa: BLE001
            profile["errors"][f"final_{wh[0]}x{wh[1]}"] = traceback.format_exc()[-2000:]
            print(f"FINAL_FAILED {wh}: {error}", flush=True)
        save()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=ROOT / "data/nuscenes_full")
    p.add_argument("--scene", default="scene-0468")
    p.add_argument("--ticks", type=int, default=40, help="timed ticks per variant (plus 3 warm-up)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--no-full-drive", dest="full_drive", action="store_false")
    p.add_argument("--variants", nargs="*", help="subset of variant names (default: all)")
    p.add_argument("--default-precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--no-final", dest="final", action="store_false", help="ladder only (run --only-final after)")
    p.add_argument("--only-final", action="store_true", help="final numbers for the default of an existing profile")
    p.add_argument("--channels-last", action="store_true", help="also try channels_last (cuDNN BAD_PARAM on a 2080 Ti)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name(0)
    print(f"DEVICE {device} TORCH {torch.__version__} capability {torch.cuda.get_device_capability(0)}", flush=True)
    ctx = Context(a)
    profile = {"device": device, "torch": torch.__version__, "tag": a.tag, "scene": a.scene, "ticks_timed": a.ticks,
               "warmup": WARMUP, "ticks": ctx.ticks, "model_load_s": ctx.load_s, "cudnn_allow_tf32":
               torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
               "variants": {}, "errors": {}, "voxel_tf32": {"chosen": ctx.voxel_tf32, "max_rel_depth_error": {
                   str(k): v for k, v in ctx.voxel_tf32_errors.items()}}}
    out_json = a.out / f"profile_{a.tag}.json"

    def save():
        staged = out_json.with_suffix(".partial")
        staged.write_text(json.dumps(profile, indent=2) + "\n")
        staged.replace(out_json)
        (a.out / f"table_{a.tag}.md").write_text(table(profile))

    def run(name, cfg, wh=(512, 288)):
        if a.variants and name not in a.variants and not name.startswith("0_"):
            return None
        gc.collect()
        torch.cuda.empty_cache()  # graph pools of earlier variants
        try:
            result, _ = measure(ctx, name, cfg, wh, a.out)
            profile["variants"][name] = result
            save()
            return result
        except Exception as error:  # noqa: BLE001  (a failed variant is reported, the ladder goes on)
            profile["errors"][name] = traceback.format_exc()[-2000:]
            print(f"VARIANT_FAILED {name}: {error}", flush=True)
            torch.cuda.empty_cache()
            if cfg.get("channels_last"):
                restore_layout(ctx)
            return None

    if a.only_final:  # a fresh process (the 2080 Ti runs out of memory after the whole ladder)
        previous = json.loads(out_json.read_text())
        previous["errors"] = {k: v for k, v in previous.get("errors", {}).items() if not k.startswith("final")}
        profile = previous
        final_runs(ctx, profile, profile["default_config"], profile.get("fp16_config"), a.out, save)
        for loader in ctx.loaders.values():
            loader.close()
        print(f"FAST_BENCH_FINAL_DONE {out_json}", flush=True)
        return
    run("0_baseline", {"kind": "baseline"})
    profile["image_bench"] = image_bench(ctx)
    run("1_image_threads_gpu_lanczos", {"kind": "image", "prefetch": False})
    run("1b_image_prefetch", {"kind": "image", "prefetch": True})
    io = {"prefetch": True, "decoder": "cv2", "upload": True}  # cv2 == Pillow decode (image_bench), copy overlapped
    run("1c_cv2_async_upload", dict(io, kind="image"))
    run("2a_dedupe_coverage", dict(io, kind="image", dedupe=True))
    run("2_gpu_path_fp32_dense_voxels", dict(io, kind="fast", sparse=False))
    run("2b_sparse_voxels", dict(io, kind="fast"))
    fp16 = run("3_fp16", dict(io, kind="fast", precision="fp16"))
    precision = "fp16" if fp16 and fp16["gate_rgb_mae_lt_2"] else "fp32"
    profile["kernels"] = {}
    for kname, kcfg in (("baseline", {"kind": "baseline"}), ("fast_fp32", dict(io, kind="fast")),
                        ("fast_fp16", dict(io, kind="fast", precision="fp16")),
                        ("fast_fp16_graphs", dict(io, kind="fast", precision="fp16", benchmark=True, graphs=True))):
        try:
            profile["kernels"][kname] = kernel_profile(ctx, kname, kcfg, a.out)
        except Exception as error:  # noqa: BLE001
            profile["errors"][f"kernels_{kname}"] = traceback.format_exc()[-2000:]
            print(f"KERNELS_FAILED {kname}: {error}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    save()
    run("4_cudnn_benchmark", dict(io, kind="fast", precision=precision, benchmark=True))
    best = dict(io, kind="fast", precision=precision, benchmark=True, graphs=True)
    graphs = run("5_cuda_graphs", best)
    fp32_best = dict(best, precision="fp32")
    if precision == "fp16":
        run("5_fp32_graphs", fp32_best)
    if a.channels_last:
        run("5b_channels_last", dict(best, channels_last=True))
    run("5c_jit_heads", dict(best, graphs=False, jit=True))
    run("5d_jit_heads_graphs", dict(best, jit=True))
    run("6_net_512x288", dict(best, net_wh=(512, 288)))
    run("6_net_448x256", dict(best, net_wh=(448, 256)))
    run("7_memory_input", dict(best, source="memory", prefetch=False))
    if not graphs:
        best, fp32_best = dict(best, graphs=False), dict(fp32_best, graphs=False)
    # The default is fp32; fp16 is reported next to it (it passes the 2/255 MAE gate but moves
    # ~0.5% of alpha pixels by > 0.05 where a splat crosses a cull threshold).
    default = fp32_best if a.default_precision == "fp32" else best
    profile["default_name"] = f"graphs_{default['precision']}"
    profile["default_config"] = default
    profile["baseline_832"] = run("0_baseline_832", {"kind": "baseline"}, (832, 480))
    run("5_default_832", default, (832, 480))
    if default is not best:
        run("5_fp16_832", best, (832, 480))
    profile["fp16_config"] = best if default is not best else None
    save()
    if a.final:
        final_runs(ctx, profile, default, profile["fp16_config"], a.out, save)
    # nvjpeg last: on a 2080 Ti it fails (nvjpegDecode 5) and its allocations outlive the failure
    run("8_nvjpeg", dict(default, source="nvjpeg", prefetch=False, upload=False))
    for loader in ctx.loaders.values():
        loader.close()
    save()
    print(f"FAST_BENCH_DONE {out_json}", flush=True)


if __name__ == "__main__":
    main()
