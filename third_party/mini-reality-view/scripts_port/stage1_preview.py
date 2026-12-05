"""Owner preview video of the Stage-1 (Wan2.1-T2V-1.3B teacher) production run: PREVIEW ONLY (no verdict, no gate, no ledger).

One COPIED checkpoint -> a few fixed UNSEEN dev drives, each rendered as one strip per frame:
    real cameras (6-view montage at that tick) | answer key | model
with "update <step>" and the drive name stamped on every frame, 10 fps, drives one after another. Writes
    <out_dir>/preview_u<step>.mp4, <out_dir>/preview_u<step>.gif (downscaled, <= --gif_max_mb), <out_dir>/preview_u<step>.json

Sampling / decode = scripts/overfit_clips_video.py (= scripts/train_wan_teacher.py): aligned mid-stream 5-latent windows,
flow-Euler sampling with the checkpoint's shift, causal-context VAE decode with the answer-key latents BEFORE the window as
context, so no rollout-window seam cuts a clip. For --seconds > 2 a drive gets n CONSECUTIVE aligned windows (n x 20 frames)
sampled independently (S1 has no history input) and decoded in ONE causal pass; a window boundary is where a training clip
starts, and it is stamped on the frame ("window 1/2").
Drives: the trainer's dev split = sorted(data/temporal_lists.json "dev") (held out of training; asserted not in train /
decision / final). Default = the first --n_drives of dev positions 0, 2, 4, 1, 3, 5 that have a valid run of windows; window
position = the valid run whose middle is closest to the drive's middle. Fixed noise per (drive, window): previews of
different checkpoints differ only by the weights.
Memory (2080 Ti, 11 GB): exactly the overfit script's approach (bf16 if supported else fp16 transformer, fp32 VAE, batch 1,
one 5-latent window per forward). Wan loads from the HF cache with local_files_only (run with HF_HUB_OFFLINE=1); nothing
reads /dev/shm.
  python scripts/stage1_preview.py --ckpt runs/previews/wan_s1/ckpt_4000.pt --out_dir runs/previews/wan_s1
  python scripts/stage1_preview.py --selftest            # CPU, no torch, no data: fake frames through the same writer
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
VW, VH = 228, 128            # one camera view in the montage (1600x900 -> 228x128); montage 3 x 2 = 684 x 256
KW, KH = 512, 256            # answer key / model frame (scored size)
HDR = 44                     # two header lines: stamp + column labels
DEV_ORDER = [0, 2, 4, 1, 3, 5]
FPS = 10


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="", help="a COPIED checkpoint (never the live run folder's file)")
    p.add_argument("--out_dir", default="")
    p.add_argument("--drives", default="", help="comma list of dev drives (default: picked from the dev split, see the docstring)")
    p.add_argument("--n_drives", type=int, default=3)
    p.add_argument("--seconds", type=float, default=4.0, help="per drive; rounded to whole 2 s windows (20 frames each)")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cache", default="data/wan_cache_v1")
    p.add_argument("--tokens", default="data/wan_tok_v1")
    p.add_argument("--keys", default="data/sim/keys_tpv10")
    p.add_argument("--lists", default="data/temporal_lists.json")
    p.add_argument("--manifest", default="data/temporal_manifest.json", help="6 camera files per tick (scripts/build_guides.py)")
    p.add_argument("--dataroot", default="data/nuscenes_full")
    p.add_argument("--gif_max_mb", type=float, default=6.0)
    p.add_argument("--selftest", action="store_true")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
def sha256_file(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:n] if n else h.hexdigest()


def plan_drive(streams, ok, hard, nl, n_win):
    """streams [{"pos0", "L"}], ok / hard per cache frame -> (stream, j0, n) for n consecutive aligned windows (n = n_win, else
    fewer): j0 >= 1, every covered frame (pos0 + 4 j0 - 3 .. pos0 + 4 (j0 + n nl) - 4) ok and not hard (= wan_plan.mid_candidates
    for each window); the run whose middle frame is closest to the drive's middle; None if not even one window fits"""
    bad = np.concatenate([[0], np.cumsum([(not o) or bool(h) for o, h in zip(ok, hard)])])
    mid = len(ok) / 2.0
    for n in range(n_win, 0, -1):
        best = None
        for k, st in enumerate(streams):
            p0, L = int(st["pos0"]), int(st["L"])
            for j0 in range(1, L - n * nl + 1):
                f0, f1 = p0 + 4 * j0 - 3, p0 + 4 * (j0 + n * nl) - 3
                if f0 < 0 or f1 > len(ok) or bad[f1] - bad[f0]:
                    continue
                key = (abs((f0 + f1) / 2.0 - mid), k, j0)
                if best is None or key < best[0]:
                    best = (key, (k, j0, n))
        if best:
            return best[1]
    return None


def dev_split(lists):
    train, dev = set(lists["train"]), sorted(lists["dev"])
    sealed = set(lists.get("decision", [])) | set(lists.get("final", []))
    assert not train & set(dev), "train / dev overlap"
    assert not sealed & set(dev), "sealed drives in dev"
    return dev, train


def choose_drives(lists, want, n, has_plan):
    """explicit `want` (each must be a dev drive, never train) or the first n of dev positions DEV_ORDER with a valid plan"""
    dev, train = dev_split(lists)
    if want:
        for d in want:
            if d in train or d not in dev:
                raise SystemExit(f"PREVIEW refused: {d} is not an unseen dev drive (train={d in train})")
        return [d for d in want if has_plan(d)]
    order = [dev[i] for i in DEV_ORDER if i < len(dev)] + [d for i, d in enumerate(dev) if i not in DEV_ORDER]
    out = []
    for d in order:
        if len(out) == n:
            break
        if has_plan(d):
            out.append(d)
    return out


def font(sz=15):
    for f in ("DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:  # noqa: BLE001
            pass
    return ImageFont.load_default()


def grey(w, h, text, fnt):
    im = Image.new("RGB", (w, h), (40, 40, 40))
    ImageDraw.Draw(im).text((8, h // 2 - 8), text, fill=(200, 200, 200), font=fnt)
    return im


def montage(views, fnt):
    """6 PIL images (CAMS order) or None each -> 684 x 256: front-left / front / front-right over back-left / back / back-right"""
    m = Image.new("RGB", (3 * VW, 2 * VH))
    for i, v in enumerate(views):
        tile = v.resize((VW, VH), Image.BILINEAR) if v is not None else grey(VW, VH, "n/a", fnt)
        m.paste(tile, ((i % 3) * VW, (i // 3) * VH))
    return m


def compose(cams, key, model, stamp, fnt, fnt_s, guide=None):
    """one frame, a 2 x 2 grid (owner 29 Nov: the 1-row strip was far too wide to watch):
       stamp row, then [real cameras | guide (model input, decoded)] over [answer key | model]"""
    ST, LB = 22, 22
    W, H = 2 * KW, ST + 2 * (LB + KH)
    fr = Image.new("RGB", (W, H), (0, 0, 0))
    cw = KW; ch = int(round(cams.height * KW / cams.width))
    cells = [(cams.resize((cw, ch), Image.BILINEAR), "real cameras (6 views)", (KH - ch) // 2),
             (guide if guide is not None else grey(KW, KH, "guide n/a", fnt), "guide (model input)", 0),
             (key if key is not None else grey(KW, KH, "answer key missing", fnt), "answer key", 0),
             (model, "model (Wan S1 preview)", 0)]
    d = ImageDraw.Draw(fr)
    d.text((8, 3), stamp, fill=(255, 255, 255), font=fnt)
    for i, (im, lab, dy) in enumerate(cells):
        x, y = (i % 2) * KW, ST + (i // 2) * (LB + KH)
        fr.paste(im, (x, y + LB + dy))
        d.text((x + 8, y + 4), lab, fill=(255, 220, 120), font=fnt_s)
    return fr


def write_media(frames, mp4, gif, gif_max_mb):
    """frames (PIL) -> mp4 (x264, 10 fps) + gif (downscaled until <= gif_max_mb); returns gif settings"""
    tmp_root = os.environ.get("TMPDIR") or None
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        for i, f in enumerate(frames):
            f.save(f"{tmp}/f{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", mp4 + ".part.mp4"], check=True)
        os.replace(mp4 + ".part.mp4", mp4)
        for w, fps, colors in ((854, 10, 128), (640, 10, 128), (640, 5, 96), (480, 5, 64), (360, 5, 48)):
            vf = (f"fps={fps},scale={w}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
                  f"[b][p]paletteuse=dither=bayer:bayer_scale=4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf", vf, "-loop", "0", gif + ".part.gif"], check=True)
            mb = os.path.getsize(gif + ".part.gif") / 1e6
            if mb <= gif_max_mb:
                break
        os.replace(gif + ".part.gif", gif)
    return {"width": w, "fps": fps, "colors": colors, "mb": round(mb, 2), "within_limit": mb <= gif_max_mb}


def finish(a, step, frames, rec):
    os.makedirs(a.out_dir, exist_ok=True)
    mp4, gif, js = (f"{a.out_dir}/preview_u{step}.{e}" for e in ("mp4", "gif", "json"))
    rec["gif"] = write_media(frames, mp4, gif, a.gif_max_mb)
    rec.update(mp4=mp4, gif_path=gif, frames=len(frames), mp4_mb=round(os.path.getsize(mp4) / 1e6, 2))
    rec["wall_s"] = round(time.time() - rec.pop("_t0"), 1)
    json.dump(rec, open(js + ".part", "w"), indent=1); os.replace(js + ".part", js)  # the JSON last = "this preview is complete"
    print("PREVIEW_DONE", json.dumps({k: rec[k] for k in ("step", "ckpt_sha16", "drives", "frames", "wall_s")}), "->", mp4, flush=True)


# ------------------------------------------------------------------------------------------------------- real render
def render(a):
    t0 = time.time()
    if not (a.ckpt and a.out_dir):
        raise SystemExit("give --ckpt and --out_dir (or --selftest)")
    if a.ckpt.startswith("/dev/shm"):
        raise SystemExit("PREVIEW refused: never read /dev/shm")
    import torch
    from mrv import guide as GD, wan_cond as WC, wan_plan as WP

    ck_sha = sha256_file(a.ckpt)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ck.pop("opt", None)
    CFG, step = ck["cfg"], int(ck["step"])
    NL, USE_TOK, TT, SHIFT = int(CFG.get("nl", 5)), bool(CFG["use_tokens"]), CFG["tok_ticks"], float(CFG["shift"])
    S_SLOTS = WC.SLOTS[TT]
    n_win = max(1, int(round(a.seconds * FPS / (4 * NL))))
    lists = json.load(open(a.lists))

    plans = {}

    def has_plan(sc):
        if not (os.path.exists(f"{a.cache}/{sc}.pt") and (not USE_TOK or os.path.exists(f"{a.tokens}/{sc}.pt"))):
            print(f"skip {sc}: cache / token file missing", flush=True); return False
        C = torch.load(f"{a.cache}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
        st = [{"pos0": int(s["pos0"]), "L": int(s["key"].shape[1])} for s in C["streams"]]
        pl = plan_drive(st, C["ok"].tolist(), C["hard"].tolist(), NL, n_win)
        if pl is None:
            print(f"skip {sc}: no valid aligned window", flush=True); return False
        plans[sc] = pl; return True

    drives = choose_drives(lists, [s for s in a.drives.split(",") if s], a.n_drives, has_plan)
    if not drives:
        raise SystemExit("PREVIEW: no drive with a valid window")
    print(f"update {step}: drives {drives} plans {[plans[d] for d in drives]}", flush=True)
    MAN = json.load(open(a.manifest)) if os.path.exists(a.manifest) else {}
    if not MAN:
        print(f"NOTE {a.manifest} missing: camera panels show n/a", flush=True)

    dev = "cuda"
    DT = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    prompt = torch.load(CFG["prompt_embed"], map_location="cpu") if CFG.get("prompt_embed") else None
    model = WC.build(CFG["wan"], rank=CFG["rank"], tok_ticks=TT, use_tokens=USE_TOK, dtype=DT, device=dev, prompt=prompt,
                     seed=CFG.get("seed", 0))
    model.load_trainable(ck["trainable"]); model.eval()
    del ck
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(CFG["wan"], subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev).eval()
    sg = WC.sigma_shift(torch.linspace(1.0, 0.0, a.steps + 1), SHIFT).to(dev)
    fnt, fnt_s = font(15), font(13)

    def cams_at(sc, tick):
        row = next((r for r in MAN.get(sc, []) if int(r["tick"]) == tick), None)
        views = [None] * 6
        for i, f in enumerate((row or {}).get("files", [])[:6]):
            try:
                im = Image.open(f"{a.dataroot}/{f}"); im.draft("RGB", (VW * 2, VH * 2)); views[i] = im.convert("RGB")
            except Exception:  # noqa: BLE001
                pass
        return montage(views, fnt)

    frames, used = [], []
    for di, sc in enumerate(drives):
        si, j0, n = plans[sc]
        C = torch.load(f"{a.cache}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
        T = torch.load(f"{a.tokens}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True) if USE_TOK else None
        st = C["streams"][si]
        zs, frame_idxs = [], []
        for w in range(n):
            jw = j0 + w * NL
            gd = st["guide"][:, jw:jw + NL].float()
            spans = [[int(st["pos0"]) + 4 * j - 3 + k for k in range(4)] for j in range(jw, jw + NL)]
            frame_idxs += [i for sp in spans for i in sp]
            ex = torch.cat([gd, WC.fold_src(C["src_lr"].float(), spans)], 0)[None].to(dev)
            tok = ray = None
            if USE_TOK:
                idx = torch.tensor([i for sp in spans for i in WP.token_slots(sp, TT)])
                tk, ry = T["tokens"][idx], T["rays"][idx]
                tok = tk.view(1, NL, S_SLOTS, *tk.shape[1:]).to(dev)
                ray = ry.view(1, NL, S_SLOTS, *ry.shape[1:]).float().to(dev)
            tkeep = torch.ones(1, dtype=torch.bool, device=dev)
            zz = torch.randn(1, 16, NL, 32, 64, generator=torch.Generator().manual_seed(31337 + 1000 * di + w)).to(dev)
            with torch.no_grad():
                for i in range(a.steps):
                    with torch.autocast("cuda", dtype=DT):
                        v = model(zz, ex, (sg[i] * 1000).view(1), tok, ray, tkeep).float()
                    zz = zz + (sg[i + 1] - sg[i]) * v
            zs.append(zz)
        ctx = st["key"][:, :j0].float().to(dev)[None]
        with torch.no_grad():
            xs = WC.wan_decode(vae, torch.cat([ctx] + zs, 2))[0][:, 4 * j0 - 3:4 * (j0 + n * NL) - 3]
        del zs, ctx
        torch.cuda.empty_cache()
        gxs = None
        try:  # the guide planes the model saw, decoded the same way as the key (same frame slice)
            with torch.no_grad():
                gxs = WC.wan_decode(vae, st["guide"][:, :j0 + n * NL].float().to(dev)[None])[0][:, 4 * j0 - 3:4 * (j0 + n * NL) - 3].cpu()
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 — a preview never fails on its extra column
            print(f"NOTE guide column skipped ({type(e).__name__}: {e})", flush=True); gxs = None; torch.cuda.empty_cache()
        ticks = C["ticks"]
        for q, fi in enumerate(frame_idxs):
            t = int(ticks[fi])
            im = Image.fromarray(((xs[:, q] + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy())
            stamp = (f"update {step}   ·   {sc}  (dev, unseen)   ·   tick {t}   ·   window {q // (4 * NL) + 1}/{n}   ·   "
                     f"drive {di + 1}/{len(drives)}   ·   preview only")
            gim = None if gxs is None else Image.fromarray(((gxs[:, q] + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy())
            frames.append(compose(cams_at(sc, t), GD.key_image(a.keys, sc, t), im, stamp, fnt, fnt_s, guide=gim))
        used.append({"drive": sc, "stream": si, "j0": j0, "windows": n, "ticks": [int(ticks[frame_idxs[0]]), int(ticks[frame_idxs[-1]])]})
        print(f"rendered {sc} ({n} window(s), {len(frame_idxs)} frames)", flush=True)

    finish(a, step, frames, {"_t0": t0, "step": step, "ckpt": a.ckpt, "ckpt_sha16": ck_sha[:16], "drives": used,
                             "seconds_per_drive": n_win * 4 * NL / FPS, "sampler_steps": a.steps, "dtype": str(DT),
                             "gpu": torch.cuda.get_device_name(), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                             "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"), "note": "preview only: no verdict"})


# ---------------------------------------------------------------------------------------------------------- self-test
def selftest(a):
    fails = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg); cond or fails.append(msg)

    # plan_drive: a 100-frame drive, one stream pos0 0 L 25; bad frames 40-44 -> the 2-window run avoids them
    ok = [True] * 100; hard = [False] * 100
    st = [{"pos0": 0, "L": 25}]
    pl = plan_drive(st, ok, hard, 5, 2)
    check(pl is not None and pl[2] == 2, f"2 windows fit a clean drive: {pl}")
    f0, f1 = 4 * pl[1] - 3, 4 * (pl[1] + 10) - 3
    check(f0 >= 1 and f1 <= 100 and abs((f0 + f1) / 2 - 50) <= 2, f"run centred: frames {f0}..{f1 - 1}")
    for i in range(40, 45):
        ok[i] = False
    pl2 = plan_drive(st, ok, hard, 5, 2)
    if pl2:
        g0, g1 = 4 * pl2[1] - 3, 4 * (pl2[1] + 5 * pl2[2]) - 3
        check(not any(g0 <= i < g1 for i in range(40, 45)), f"run avoids bad frames: {pl2} -> {g0}..{g1 - 1}")
    hard2 = [i % 15 == 0 for i in range(100)]
    pl3 = plan_drive(st, [True] * 100, hard2, 5, 2)
    check(pl3 is None or pl3[2] < 2, f"falls back to fewer windows when 40 clean frames never occur: {pl3}")
    check(plan_drive(st, [False] * 100, hard, 5, 2) is None, "no plan on an all-bad drive")
    # drive choice: never train, dev positions 0, 2, 4 first, skips drives without a plan
    L = {"train": ["scene-0001", "scene-0002"], "dev": [f"scene-01{i}0" for i in range(6)], "decision": ["scene-0900"]}
    got = choose_drives(L, [], 3, lambda d: d != "scene-0120")
    check(got == ["scene-0100", "scene-0140", "scene-0110"], f"default dev picks (0120 has no plan): {got}")
    try:
        choose_drives(L, ["scene-0001"], 3, lambda d: True); check(False, "train drive refused")
    except SystemExit:
        check(True, "train drive refused")
    try:
        dev_split({"train": ["x"], "dev": ["x"]}); check(False, "overlap asserted")
    except AssertionError:
        check(True, "train / dev overlap asserted")
    # fake render through the real writer: 3 drives x 40 frames
    fnt, fnt_s = font(15), font(13)
    rng = np.random.default_rng(0)
    frames = []
    for di in range(3):
        for q in range(40):
            views = [Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)) for _ in range(6)]
            views[4] = None
            key = Image.fromarray(np.full((KH, KW, 3), 60 + 3 * q, np.uint8))
            mod = Image.fromarray(rng.integers(0, 255, (KH, KW, 3), dtype=np.uint8))
            frames.append(compose(montage(views, fnt), key if q % 7 else None, mod,
                                  f"update 3000   ·   scene-01{di}0  (dev, unseen)   ·   tick {q}   ·   window {q // 20 + 1}/2", fnt, fnt_s))
    check(frames[0].size == (2 * KW, 22 + 2 * (22 + KH)) and frames[0].size[0] % 2 == 0 and frames[0].size[1] % 2 == 0,
          f"grid size {frames[0].size} (even for yuv420p)")
    out = a.out_dir or tempfile.mkdtemp(prefix="s1prev_selftest_", dir=os.environ.get("TMPDIR"))
    a.out_dir = out
    finish(a, 3000, frames, {"_t0": time.time(), "step": 3000, "ckpt": "FAKE", "ckpt_sha16": "0" * 16,
                             "drives": [{"drive": f"scene-01{i}0"} for i in range(3)], "note": "SELFTEST fake render"})
    js = json.load(open(f"{out}/preview_u3000.json"))
    check(os.path.getsize(f"{out}/preview_u3000.mp4") > 0, f"mp4 written ({js['mp4_mb']} MB, {js['frames']} frames)")
    check(js["gif"]["within_limit"] and os.path.getsize(f"{out}/preview_u3000.gif") <= a.gif_max_mb * 1e6,
          f"gif <= {a.gif_max_mb} MB ({js['gif']})")
    check(not [f for f in os.listdir(out) if ".part" in f], "no .part files left")
    frames[0].save(f"{out}/frame0.png")
    print(f"SELFTEST {'PASS' if not fails else 'FAIL'} ({len(fails)} failures); outputs in {out}")
    return 0 if not fails else 1


if __name__ == "__main__":
    A = parse()
    if A.selftest:
        sys.exit(selftest(A))
    render(A)
