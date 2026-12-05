"""S2 inputs from REAL S1 training clips (Astra 17:30: "a Neon-verified CPU cycle with real data"). NEW file. The S1 loaders live
inside the frozen trainer (scripts/train_wan_teacher.py: sidecar / load_split / candidates / clip), which cannot be imported (it
runs on import), so they are restated here with the SAME checks and the SAME assembly, generalised from 5 latents to
n = lead_in + planes latents per window:
  - drives: data/temporal_lists.json "train" only (sorted; never dev / sealed); latent caches data/wan_cache_v1/<scene>.pt and
    token caches data/wan_tok_v1/<scene>.pt + their sidecars (scripts/wan_cache.py / wan_tokens.py);
  - trust (F2): every cache / token file opened is hashed in full and must equal the read-only manifest
    (data/wan_manifest_v1.json, mrv.wan_stage); its sidecar is complete and records the same sha; the latent and token caches
    were built from the same guide / enc files and those are the manifest's; one guide version across drives; the token cache
    carries the shared-depth / weight-hash evidence; token ticks == cache ticks;
  - windows: mid-stream only (mrv.wan_plan.mid_candidates with clip_latents = n: j0 >= 1, every covered tick ok and not hard),
    because a true-start clip has only 5 latents; a window = latents j0 .. j0 + n - 1 of one whole-segment stream;
  - per window: key [16, n, 32, 64] (kept for diagnostics only: DMD never reads it), extra = [guide latent (16) | folded source
    planes (8)] = the S1 "extra" input [24, n, 32, 64], tokens [n, S, 6, 777, 384] fp16 and rays [n, S, 6, 777, 6] at the S1
    checkpoint's tok_ticks slots (mrv.wan_plan.token_slots), tok_keep True, guide present: the HYBRID input, no dropout.
  - optional crop (CPU cycle only): a latent-space window [y0:y0+h, x0:x0+w] and a strided subset of the 777 token patches.
A Pool pre-assembles --data_pool windows into CPU memory at set-up (like the S1 producer thread: no Lustre read inside a timed
part); batches draw windows from it with the cycle's CPU generator. Synthetic (torch.randn) inputs are the same interface.
make_standin() writes fake drives IN THE REAL FILE FORMAT (+ sidecars + a manifest) so the loader's logic runs locally.
"""
import hashlib, json, os
import torch
from mrv import wan_cond as WC, wan_plan as WP, wan_stage as WS

DEFAULTS = {"cache": "data/wan_cache_v1", "tokens": "data/wan_tok_v1", "guides": "data/guides_v1", "enc": "data/enc_tpv10",
            "lists": "data/temporal_lists.json", "manifest": "data/wan_manifest_v1.json"}


def _sidecar(path, man, root, sc):
    j = json.load(open(f"{path}/{sc}.json"))
    if not j.get("complete"):
        raise SystemExit(f"{path}/{sc}.json not complete")
    if man is not None and j.get("sha256") != WS.entry(man, f"{root}/{sc}.pt")["sha256"]:
        raise SystemExit(f"{root}/{sc}.json: sidecar sha differs from the manifest")
    return j


def load_drives(drives, roots, man, tok_ticks="last", use_tokens=True, verify=True, log=print):
    """-> (C, T, provenance). The trainer's load_split checks (see the module docstring); verify=True hashes every opened file in
    full against the manifest (man None = no manifest: refused unless the caller allows it, recorded as unverified)."""
    C, T, prov = {}, {}, {"drives": list(drives), "files": {}, "manifest_verified": bool(man is not None and verify), "guide_version": None}
    for sc in drives:
        jc = _sidecar(roots["cache"], man, roots["cache"], sc)
        jt = _sidecar(roots["tokens"], man, roots["tokens"], sc) if use_tokens else None
        for j_ in [jc] + ([jt] if jt else []):
            if prov["guide_version"] is None:
                prov["guide_version"] = j_.get("guide_version")
            if j_.get("guide_version") != prov["guide_version"]:
                raise SystemExit(f"{sc}: mixed guide versions across drives / caches")
        if jt is not None and (jt.get("guide_sha") != jc.get("guide_sha") or jt.get("enc_sha") != jc.get("enc_sha")):
            raise SystemExit(f"{sc}: latent cache and token cache were built from different guide / enc files")
        if jt is not None and not (jt.get("shared_pass_ok") and jt.get("weights_sha")):
            raise SystemExit(f"{sc}: token cache lacks the shared-depth / weight-hash evidence")
        if man is not None and (WS.entry(man, f"{roots['guides']}/{sc}.pt")["sha256"] != jc.get("guide_sha")
                                or WS.entry(man, f"{roots['enc']}/{sc}.pt")["sha256"] != jc.get("enc_sha")):
            raise SystemExit(f"{sc}: guide / enc file in the manifest differs from the one the caches were built from")
        files = [("cache", f"{roots['cache']}/{sc}.pt", jc)] + ([("tokens", f"{roots['tokens']}/{sc}.pt", jt)] if use_tokens else [])
        for kind, f, j_ in files:
            rec = {"sidecar_sha256": j_.get("sha256")}
            if verify and man is not None:
                got = WS.sha256_file(f)
                want = WS.entry(man, f)["sha256"]
                if got != want:
                    raise SystemExit(f"{f}: sha256 {got[:16]} != manifest {str(want)[:16]}")
                rec["sha256"] = got
            prov["files"][WS.norm(f)] = rec
        C[sc] = torch.load(f"{roots['cache']}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
        if use_tokens:
            T[sc] = torch.load(f"{roots['tokens']}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
            if not torch.equal(T[sc]["ticks"], C[sc]["ticks"]):
                raise SystemExit(f"{sc}: token ticks != cache ticks")
            if tuple(T[sc]["tokens"].shape[2:]) != (WC.TOK_P, WC.TOK_DIM):
                raise SystemExit(f"{sc}: token grid {tuple(T[sc]['tokens'].shape)}")
        log(f"S2DATA loaded {sc}" + (" (sha256 = manifest)" if verify and man is not None else " (NOT hashed)"))
    return C, T, prov


def candidates(C, n):
    """mid-stream windows of n latents: [(scene, stream index, j0)] (the trainer's candidates() with clip_latents = n)"""
    out = []
    for sc in sorted(C):
        c = C[sc]
        ok, hard = c["ok"].tolist(), c["hard"].tolist()
        st = [{"pos0": s_["pos0"], "L": s_["key"].shape[1]} for s_ in c["streams"]]
        out += [(sc, k, j0) for k, j0 in WP.mid_candidates(st, ok, hard, n)]
    return out


def window(C, T, desc, n, tok_ticks="last", use_tokens=True, crop=None, tok_idx=None):
    """the trainer's clip() for a mid-stream window of n latents -> dict of CPU tensors (no batch axis)"""
    sc, si, j0 = desc
    c = C[sc]; st = c["streams"][si]
    key, gd = st["key"][:, j0:j0 + n].float(), st["guide"][:, j0:j0 + n].float()
    spans = [[st["pos0"] + 4 * j - 3 + k for k in range(4)] for j in range(j0, j0 + n)]
    lo, hi = min(min(sp) for sp in spans), max(max(sp) for sp in spans)
    src = WC.fold_src(c["src_lr"][lo:hi + 1].float(), [[i - lo for i in sp] for sp in spans])
    extra = torch.cat([gd, src], 0)
    tok = ray = None
    if use_tokens:
        S = WC.SLOTS[tok_ticks]
        idx = torch.tensor([i for sp in spans for i in WP.token_slots(sp, tok_ticks)])
        tk, ry = T[sc]["tokens"][idx], T[sc]["rays"][idx]
        if tok_idx is not None:
            tk, ry = tk[:, :, tok_idx], ry[:, :, tok_idx]
        tok = tk.reshape(n, S, *tk.shape[1:]).half().contiguous()
        ray = ry.reshape(n, S, *ry.shape[1:]).float().contiguous()
    if crop is not None:
        y0, x0, h, w = crop
        key, extra = key[..., y0:y0 + h, x0:x0 + w].contiguous(), extra[..., y0:y0 + h, x0:x0 + w].contiguous()
    return {"key": key, "extra": extra, "tok": tok, "ray": ray, "desc": [sc, int(si), int(j0)], "ticks": [int(c["ticks"][i]) for i in (lo, hi)]}


class Pool:
    """pre-assembled real windows; batch(B, g, dev) draws B of them (with the cycle's CPU generator)"""

    def __init__(s, wins, info):
        s.wins, s.info = wins, info
        w0 = wins[0]
        s.n = w0["extra"].shape[1]
        s.geom = (w0["extra"].shape[2], w0["extra"].shape[3]) + ((tuple(w0["tok"].shape[1:4]) + (w0["tok"].shape[4],)) if w0["tok"] is not None else ())

    def batch(s, B, g, dev, n=None):
        """B windows -> ((extra [B,24,n,h,w], tok [B,n,S,V,P,D] | None, ray | None, keep [B]), descs); n <= the pool's latents takes
        the FIRST n latents of each window (still a valid mid-stream window: every covered tick ok)"""
        n = s.n if n is None else int(n)
        if not 1 <= n <= s.n:
            raise ValueError(f"windows of {n} latents asked from a pool of {s.n}-latent windows")
        ix = torch.randint(0, len(s.wins), (B,), generator=g).tolist()

        def st(k, ax):
            if s.wins[0][k] is None:
                return None
            return torch.stack([s.wins[i][k].narrow(ax, 0, n) for i in ix]).to(dev)
        return (st("extra", 1), st("tok", 0), st("ray", 0), torch.ones(B, dtype=torch.bool, device=dev)), [s.wins[i]["desc"] for i in ix]

    def keys(s, descs):
        """the key latents of drawn windows (diagnostics only)"""
        m = {tuple(w["desc"]): w["key"] for w in s.wins}
        return torch.stack([m[tuple(d)] for d in descs])


class Synthetic:
    """torch.randn inputs of a given geometry (the old timing inputs; --data synthetic)"""

    def __init__(s, n, HH, WW, S, V, P, D, use_tokens=True):
        s.n, s.geo, s.use_tokens = n, (HH, WW, S, V, P, D), use_tokens
        s.info = {"data": "synthetic", "note": "torch.randn inputs (cost only)"}

    def batch(s, B, g, dev, n=None):
        HH, WW, S, V, P, D = s.geo
        n = s.n if n is None else int(n)
        extra = torch.randn(B, WC.N_EXTRA, n, HH, WW, generator=g).to(dev)
        tok = torch.randn(B, n, S, V, P, D, generator=g).half().to(dev) if s.use_tokens else None
        ray = torch.randn(B, n, S, V, P, 6, generator=g).to(dev) if s.use_tokens else None
        return (extra, tok, ray, torch.ones(B, dtype=torch.bool, device=dev)), None


def real_pool(n, tok_ticks="last", use_tokens=True, n_drives=2, pool=16, seed=0, roots=None, lists=None, manifest=None, verify=True,
              allow_no_manifest=False, crop=None, tok_patches=0, log=print):
    """load n_drives train drives (sorted train list, first drives that HAVE an n-latent mid-stream window), pre-assemble `pool`
    windows chosen with torch.Generator(seed) -> Pool. crop (y0, x0, h, w) / tok_patches (strided subset of 777) for the CPU cycle."""
    roots = {**{k: DEFAULTS[k] for k in ("cache", "tokens", "guides", "enc")}, **(roots or {})}
    roots = {k: WS.norm(v) for k, v in roots.items()}
    man, man_sha = (None, None)
    manifest = DEFAULTS["manifest"] if manifest is None else manifest
    if manifest:
        man, man_sha = WS.load_manifest(manifest)
        if {k: (man.get("roots") or {}).get(k) for k in roots} != roots:
            raise SystemExit(f"manifest roots {man.get('roots')} != the data folders {roots}")
    elif not allow_no_manifest:
        raise SystemExit("--data real needs the read-only manifest (--manifest); '' only for the local stand-in")
    L = json.load(open(lists or DEFAULTS["lists"]))
    train = sorted(L["train"])
    sealed = set(L.get("dev", [])) | set(L.get("decision", [])) | set(L.get("final", []))
    if set(train) & sealed:
        raise SystemExit("train list overlaps dev / sealed drives")
    chosen, C, T, prov = [], {}, {}, None
    for sc in train:  # first drives with a window long enough (n latents), never more than n_drives
        if len(chosen) >= n_drives:
            break
        C1, T1, p1 = load_drives([sc], roots, man, tok_ticks, use_tokens, verify, log)
        if not candidates(C1, n):
            log(f"S2DATA {sc}: no mid-stream window of {n} latents, skipped"); continue
        chosen.append(sc); C.update(C1); T.update(T1)
        if prov is None:
            prov = p1
        else:
            if p1["guide_version"] != prov["guide_version"]:
                raise SystemExit(f"{sc}: guide version differs from the other drives")
            prov["files"].update(p1["files"]); prov["drives"] += p1["drives"]
    if not chosen:
        raise SystemExit(f"no train drive has a mid-stream window of {n} latents")
    cand = candidates(C, n)
    g = torch.Generator().manual_seed(seed)
    pick = [cand[i] for i in torch.randperm(len(cand), generator=g)[:pool].tolist()]
    tok_idx = None
    if tok_patches and tok_patches < WC.TOK_P:
        tok_idx = torch.linspace(0, WC.TOK_P - 1, tok_patches).round().long().unique()
    wins = [window(C, T, d, n, tok_ticks, use_tokens, crop, tok_idx) for d in pick]
    info = {"data": "real", "drives": chosen, "candidates": len(cand), "pool": [w["desc"] for w in wins], "latents_per_window": n,
            "tok_ticks": tok_ticks, "use_tokens": use_tokens, "manifest": manifest or None, "manifest_sha16": (man_sha or "")[:16] or None,
            "manifest_verified": prov["manifest_verified"], "files": prov["files"], "guide_version": prov["guide_version"],
            "crop": list(crop) if crop else None, "tok_patches": int(tok_idx.numel()) if tok_idx is not None else WC.TOK_P,
            "inputs": "hybrid: guide latent + source planes + tokens, tok_keep True, no dropout; keys unused by the losses"}
    return Pool(wins, info)


# ------------------------------------------------------------------------------------------------------------ local stand-in
def make_standin(root, scenes=("scene-standin-a", "scene-standin-b"), n_ticks=48, seed=0):
    """fake drives in the REAL file format (cache + token .pt, sidecars, guide / enc placeholders, lists, manifest) under root ->
    (roots, lists path, manifest path). Random values; the structure follows scripts/wan_cache.py / wan_tokens.py."""
    g = torch.Generator().manual_seed(seed)
    roots = {k: os.path.join(root, k) for k in ("cache", "tokens", "guides", "enc")}
    for d in roots.values():
        os.makedirs(d, exist_ok=True)
    files = {}

    def put(path, obj=None, text=None):
        if text is not None:
            open(path, "w").write(text)
        else:
            torch.save(obj, path)
        files[WS.norm(path)] = {"size": os.path.getsize(path), "mtime": os.path.getmtime(path), "sha256": WS.sha256_file(path)}
        return files[WS.norm(path)]["sha256"]

    gv = {"depth_model_id": "standin", "scale_sha": "standin"}
    for sc in scenes:
        n = n_ticks
        ticks = torch.arange(n); hard = torch.zeros(n, dtype=torch.bool); ok = torch.ones(n, dtype=torch.bool)
        gsha = put(f"{roots['guides']}/{sc}.pt", {"standin": True}); put(f"{roots['guides']}/{sc}.json", text="{}")
        esha = put(f"{roots['enc']}/{sc}.pt", {"standin": True})
        streams = []
        for ph in range(4):
            Ls = 1 + (n - ph - 1) // 4
            streams.append({"pos0": ph, "phase": ph, "n_frames": 4 * Ls - 3, "key": torch.randn(16, Ls, 32, 64, generator=g).bfloat16(),
                            "guide": torch.randn(16, Ls, 32, 64, generator=g).bfloat16()})
        src = torch.randint(0, 3, (n, 1, 256, 512), generator=g).to(torch.uint8)
        cache = {"scene": sc, "ticks": ticks, "ok": ok, "hard": hard, "seq": torch.zeros(n, dtype=torch.long), "src_lr": WC.src_lowres(src).half(),
                 "streams": streams, "starts": torch.zeros(0, dtype=torch.long), "start_key": torch.zeros(0, 16, 5, 32, 64, dtype=torch.bfloat16),
                 "start_guide": torch.zeros(0, 16, 5, 32, 64, dtype=torch.bfloat16), "meta": {"vae_sha": "standin", "guide_version": gv}}
        csha = put(f"{roots['cache']}/{sc}.pt", cache)
        put(f"{roots['cache']}/{sc}.json", text=json.dumps({"scene": sc, "sha256": csha, "complete": True, "guide_version": gv, "guide_sha": gsha, "enc_sha": esha}))
        tok = {"scene": sc, "ticks": ticks.clone(), "hard": hard.clone(), "tokens": torch.randn(n, WC.N_VIEWS, WC.TOK_P, WC.TOK_DIM, generator=g).half(),
               "rays": torch.randn(n, WC.N_VIEWS, WC.TOK_P, 6, generator=g), "grid": WC.TOK_GRID}
        tsha = put(f"{roots['tokens']}/{sc}.pt", tok)
        put(f"{roots['tokens']}/{sc}.json", text=json.dumps({"scene": sc, "sha256": tsha, "complete": True, "guide_version": gv, "guide_sha": gsha,
                                                             "enc_sha": esha, "shared_pass_ok": True, "weights_sha": "standin"}))
    lists = os.path.join(root, "lists.json")
    json.dump({"train": list(scenes), "dev": [], "decision": [], "final": []}, open(lists, "w"))
    mpath = os.path.join(root, "manifest.json")
    json.dump({"version": WS.MANIFEST_VERSION, "files": files, "roots": {k: WS.norm(v) for k, v in roots.items()}}, open(mpath, "w"))
    return roots, lists, mpath


def file_sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
