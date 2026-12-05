"""Deterministic-replay launcher for the FROZEN trainer (council/review-20261128-1730-fable.md option (iii), amended by
council/review-20261128-1730-swap-astra.md; Neon 17:30 torch 2.15 facts). NOT signed yet: prepared only. NEW file:
scripts/train_wan_teacher.py is executed UNCHANGED (runpy.run_path with its own path and the original argv), so CODE_SHA /
EVIDENCE_SHA / the gate key (6a01139c7338c56b), which hash file bytes, are unchanged.

Set in EVERY trainer process, from outside, before the trainer runs:
  - CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment BEFORE torch / CUDA is initialised (repeatable cuBLAS);
  - torch.use_deterministic_algorithms(True, warn_only=False): strict; an op without a deterministic implementation RAISES
    (warn_only=True would silently leave fused attention on non-deterministic paths: never used);
  - torch.backends.cudnn.deterministic = True, benchmark = False;
  - attention (--sdpa): "default" leaves the backend choice to torch: under strict mode cuDNN attention is disabled and FLASH
    (FA2) / EFFICIENT attention take their deterministic O(N) backward paths (Neon 17:30); "math" restricts SDPA to the math
    backend (fallback only, O(N^2) memory) through the process-global torch.backends.cuda.enable_*_sdp switches.
--smoke 1 also runs the target under torch.profiler and records which attention ops ACTUALLY dispatched on forward and backward
(e.g. aten::_scaled_dot_product_flash_attention / _backward, aten::_efficient_attention_forward / _backward,
aten::_scaled_dot_product_attention_math): used for the 2-update strict smoke leg, so the real dispatch on Wan is on record.
A sidecar json (--sidecar) records what torch reports was set, the dispatch (smoke), the target's sha256, the exit code and, if
an op refused deterministic mode, its error and the op name. Exit: the trainer's own code; 11 = an op refused deterministic
mode (DET_OP_REFUSED, also when it surfaces through the trainer's data thread); 12 = another exception.
  python scripts/wan_det_launch.py --sidecar runs/x/det_S.json [--sdpa default|math] [--smoke 1] -- <trainer arguments>
"""
import hashlib, json, os, re, sys, time

TRAINER = "scripts/train_wan_teacher.py"
CUBLAS = ":4096:8"
OPTS = {"--sidecar": None, "--target": TRAINER, "--sdpa": "default", "--smoke": "0"}


def parse(argv):
    if "--" not in argv:
        raise SystemExit("usage: wan_det_launch.py --sidecar PATH [--sdpa default|math] [--smoke 0|1] [--target SCRIPT] -- <trainer arguments>")
    i = argv.index("--")
    own, rest = argv[:i], argv[i + 1:]
    opts = dict(OPTS)
    k = 0
    while k < len(own):
        if own[k] not in opts or k + 1 >= len(own):
            raise SystemExit(f"unknown launcher option {own[k]}")
        opts[own[k]] = own[k + 1]; k += 2
    if not opts["--sidecar"]:
        raise SystemExit("--sidecar is required")
    if opts["--sdpa"] not in ("default", "math"):
        raise SystemExit("--sdpa must be default or math")
    return opts["--sidecar"], opts["--target"], opts["--sdpa"], opts["--smoke"] == "1", rest


def refused_op(msg):
    """the op named in torch's 'does not have a deterministic implementation' error (or None)"""
    m = re.search(r"([\w.:]+) does not have a deterministic implementation", msg)
    return m.group(1) if m else ("unknown" if "deterministic" in msg else None)


def apply_switches(sdpa="default"):
    """set the repeatable-arithmetic switches; returns what torch reports afterwards"""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS  # before any CUDA context: read at cuBLAS handle creation
    import torch
    cuda_before = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sdp = {}
    for name in ("flash", "mem_efficient", "cudnn", "math"):
        if sdpa == "math":
            fn = getattr(torch.backends.cuda, f"enable_{name}_sdp", None)
            if fn is not None:
                fn(name == "math")
        q = getattr(torch.backends.cuda, f"{name}_sdp_enabled", None)
        sdp[name] = bool(q()) if q is not None else None
    return {"torch": torch.__version__, "cuda_initialized_before_switches": cuda_before, "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "sdpa_mode": sdpa, "sdp_enabled_flags": sdp}


ATTN_PAT = re.compile(r"scaled_dot_product|efficient_attention|flash_attention|cudnn_attention", re.I)


def attention_dispatch(prof):
    """{op name: calls} of the attention ops the profiler saw (forward and backward kernels are separate aten ops)"""
    out = {}
    for e in prof.key_averages():
        if ATTN_PAT.search(e.key):
            out[e.key] = out.get(e.key, 0) + int(e.count)
    return {"ops": dict(sorted(out.items())), "backward_seen": any("backward" in k for k in out),
            "backends": sorted({b for k in out for b, pat in (("flash", "flash"), ("efficient", "efficient"), ("cudnn", "cudnn"), ("math", "_math"))
                                if pat in k.lower()})}


def main(argv=None):
    sidecar, target, sdpa, smoke, rest = parse(sys.argv[1:] if argv is None else argv)
    t0 = time.time()
    rec = {"target": target, "target_sha256": hashlib.sha256(open(target, "rb").read()).hexdigest(), "argv": rest, "smoke": smoke,
           "launcher_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "t0": t0,
           "job": os.environ.get("SLURM_JOB_ID"), "label": "deterministic replay"}
    rec["switches"] = apply_switches(sdpa)
    os.makedirs(os.path.dirname(sidecar) or ".", exist_ok=True)
    json.dump({**rec, "status": "running"}, open(sidecar, "w"), indent=1)
    import runpy
    code, err, prof = 0, None, None
    sys.argv = [target] + list(rest)
    try:
        if smoke:
            import torch
            acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
            with torch.profiler.profile(activities=acts) as prof:
                runpy.run_path(target, run_name="__main__")
        else:
            runpy.run_path(target, run_name="__main__")
    except SystemExit as e:  # the trainer ends with SystemExit(<code>) on every path; a refused op in its data thread arrives as
        # SystemExit("data producer failed: RuntimeError(... does not have a deterministic implementation ...)")
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, (int, type(None))):
            err = str(e.code)
            if refused_op(err):
                rec["refused_op"] = refused_op(err); code = 11
    except RuntimeError as e:
        err = str(e); op = refused_op(err)
        code = 11 if op else 12
        rec["refused_op"] = op
    except BaseException as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"; code = 12
    if smoke and prof is not None:
        try:
            rec["attention_dispatch"] = attention_dispatch(prof)
        except Exception as e:  # noqa: BLE001  (a profiler that did not finish: recorded, never hidden)
            rec["attention_dispatch"] = {"error": f"{type(e).__name__}: {e}"}
    rec.update(status="DET_OP_REFUSED" if code == 11 else ("ok" if code == 0 else "exit"), exit_code=code, error=(err or "")[-2000:] or None,
               wall_s=round(time.time() - t0, 1))
    json.dump(rec, open(sidecar, "w"), indent=1)
    if code == 11:
        print(f"DET_OP_REFUSED {rec.get('refused_op')}: {err[-400:]}", flush=True)
    if smoke:
        print("DET_SMOKE", json.dumps({"exit": code, "attention_dispatch": rec.get("attention_dispatch")}), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
