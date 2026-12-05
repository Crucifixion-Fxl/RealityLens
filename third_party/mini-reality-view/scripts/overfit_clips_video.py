"""Owner video (not a gate, off the S1 ledger): render aligned Wan S1 overfit clips directly from the overfit checkpoint
(exact same aligned 5-latent sampling + causal-context VAE decode as scripts/train_wan_teacher.py, so no unaligned rollout
window seam cuts through a clip), side by side with the answer key at 10 fps.
  python scripts/overfit_clips_video.py --run runs/wan_ctest_overfit_3757187 --out runs/overfit_vid/overfit_clips.mp4 \
         --clips scene-0192,scene-0684,scene-0402,scene-0251
"""
import argparse, json, os, subprocess, tempfile
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from mrv import guide as GD, wan_cond as WC, wan_plan as WP

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--out", required=True)
p.add_argument("--cache", default="data/wan_cache_v1")
p.add_argument("--tokens", default="data/wan_tok_v1")
p.add_argument("--keys", default="data/sim/keys_tpv10")
p.add_argument("--clips", default="scene-0192,scene-0684,scene-0402", help="comma list of scenes (empty = all 8 overfit clips)")
p.add_argument("--steps", type=int, default=30)
a = p.parse_args()

O = json.load(open(f"{a.run}/overfit.json"))
ck = torch.load(f"{a.run}/ckpt.pt", map_location="cpu", weights_only=False)
CFG = ck["cfg"]
NL = int(CFG.get("nl", 5))
USE_TOK = bool(CFG["use_tokens"])
TT = CFG["tok_ticks"]
S_SLOTS = WC.SLOTS[TT]
SHIFT = float(CFG["shift"])
dev = "cuda"
DT = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

want = [s for s in a.clips.split(",") if s] if a.clips else None
selected = []
for b, (kind, d) in enumerate(O["clips"]):
    sc = d[0]
    if want is None or sc in want:
        selected.append((b, kind, d))
if want is not None:
    order = {s: i for i, s in enumerate(want)}
    selected.sort(key=lambda x: order.get(x[2][0], 999))
if not selected:
    raise SystemExit("no matching clips")

prompt = torch.load(CFG["prompt_embed"], map_location="cpu") if CFG.get("prompt_embed") else None
model = WC.build(CFG["wan"], rank=CFG["rank"], tok_ticks=TT, use_tokens=USE_TOK, dtype=DT, device=dev, prompt=prompt,
                 seed=CFG.get("seed", 0))
model.load_trainable(ck["trainable"])
model.eval()
from diffusers import AutoencoderKLWan
vae = AutoencoderKLWan.from_pretrained(CFG["wan"], subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev).eval()

z_all = torch.randn(len(O["clips"]), 16, NL, 32, 64, generator=torch.Generator().manual_seed(31337))
sg = WC.sigma_shift(torch.linspace(1.0, 0.0, a.steps + 1), SHIFT).to(dev)

try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 15)
except Exception:  # noqa: BLE001
    FONT = ImageFont.load_default()

frames = []
for ci, (b, kind, d) in enumerate(selected, 1):
    sc = d[0]
    C = torch.load(f"{a.cache}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
    if kind == "mid":
        si, j0 = int(d[1]), int(d[2])
        st = C["streams"][si]
        gd = st["guide"][:, j0:j0 + NL].float()
        spans = [[int(st["pos0"]) + 4 * j - 3 + k for k in range(4)] for j in range(j0, j0 + NL)]
        ctx = st["key"][:, :j0].float().to(dev)[None]
        frame_idxs = [i for sp in spans for i in sp]
    else:
        k_ = int(d[1])
        s0 = int(C["starts"][k_])
        gd = C["start_guide"][k_].float()
        spans = [[s0 + f for f in sp] for sp in WP.latent_spans(NL, first_single=True)]
        ctx = None
        frame_idxs = [spans[0][0]] + [i for sp in spans[1:] for i in sp]

    src = WC.fold_src(C["src_lr"].float(), spans)
    ex = torch.cat([gd, src], 0)[None].to(dev)
    tok = ray = None
    if USE_TOK:
        T = torch.load(f"{a.tokens}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
        idx = torch.tensor([i for sp in spans for i in WP.token_slots(sp, TT)])
        tk, ry = T["tokens"][idx], T["rays"][idx]
        tok = tk.view(1, NL, S_SLOTS, *tk.shape[1:]).to(dev)
        ray = ry.view(1, NL, S_SLOTS, *ry.shape[1:]).float().to(dev)
    tkeep = torch.ones(1, dtype=torch.bool, device=dev)

    zz = z_all[b:b + 1].to(dev)
    with torch.no_grad():
        for i in range(a.steps):
            with torch.autocast("cuda", dtype=DT):
                v = model(zz, ex, (sg[i] * 1000).view(1), tok, ray, tkeep).float()
            zz = zz + (sg[i + 1] - sg[i]) * v
        if ctx is not None:
            xs = WC.wan_decode(vae, torch.cat([ctx, zz], 2))[0][:, 4 * j0 - 3:4 * j0 + 4 * NL - 3]
        else:
            xs = WC.wan_decode(vae, zz)[0]

    ticks = C["ticks"]
    for q, fi in enumerate(frame_idxs):
        t = int(ticks[fi])
        im = ((xs[:, q] + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        kimg = np.asarray(GD.key_image(a.keys, sc, t))
        fr = Image.fromarray(np.concatenate([im, kimg], 1))
        dr = ImageDraw.Draw(fr)
        dr.rectangle((0, 0, fr.width, 24), fill=(0, 0, 0))
        dr.text((8, 4), f"clip {ci}/{len(selected)} · {sc} tick {t}   left: Wan S1 model (memorised clip, 2k)   right: answer key",
                fill=(255, 255, 255), font=FONT)
        frames.append(fr)
    print(f"rendered clip {ci}/{len(selected)}: {sc} ({kind}, {len(frame_idxs)} frames)", flush=True)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    for i, f in enumerate(frames):
        f.save(f"{tmp}/f{i:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{tmp}/f%04d.png",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", a.out], check=True)
print("WROTE", a.out, len(frames), "frames", flush=True)
