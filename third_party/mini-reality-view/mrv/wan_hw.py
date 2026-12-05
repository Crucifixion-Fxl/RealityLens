"""Rehearsal-hardware check for off-ledger dry runs (Fable 18:30 rule: records only on CPU, 2080 Ti, A6000 or a 1g slice; Neon 21:30:
a 3g slice is production hardware). NEW file, no torch import here (detect_gpu asks a subprocess).
  gpu_class(name, mem_gb) : CUDA-visible device name -> '2080ti' | 'a6000' | 'h200_1g' | 'h200_<n>g' | 'h200_full' | 'none' | 'unknown'
                            (torch names a MIG slice "NVIDIA H200 MIG 1g.18gb"; a "1g" name with > 24 GB visible is inconsistent -> unknown)
  detect_gpu(py)          : (name, visible GB, source) from torch in a subprocess (the device THIS process sees), else nvidia-smi -L
                            resolved through CUDA_VISIBLE_DEVICES (pick_smi): a listing with several GPUs / MIG slices passes only
                            when CUDA_VISIBLE_DEVICES names exactly one of them by UUID; anything ambiguous -> no name (refused).
                            Neon 22:30 M2: a multi-MIG listing joined into one string could match "MIG 1g." and pass a 3g job.
  python -m mrv.wan_hw    : prints the class; exit 0 on rehearsal hardware, 2 otherwise
"""
import json, re, subprocess, sys

ALLOWED = ("2080ti", "a6000", "h200_1g")


def gpu_class(name, mem_gb=None):
    t = name or ""
    if not t:
        return "none"
    if "2080 Ti" in t:
        return "2080ti"
    if "A6000" in t:
        return "a6000"
    if "H200" in t:
        m = re.search(r"MIG (\d)g\.", t)
        if not m:
            return "h200_full"
        c = f"h200_{m.group(1)}g"
        if c == "h200_1g" and mem_gb is not None and mem_gb > 24:
            return "unknown"
        return c
    return "unknown"


def detect_gpu(py=sys.executable):
    try:
        r = subprocess.run([py, "-c", "import json, torch; ok = torch.cuda.is_available(); print(json.dumps({'name': torch.cuda.get_device_name() if ok else '', "
                                      "'mem': torch.cuda.get_device_properties(0).total_memory / 1e9 if ok else None, 'n': torch.cuda.device_count() if ok else 0}))"],
                           capture_output=True, text=True, timeout=300)
        j = json.loads(r.stdout.strip().splitlines()[-1])
        if j.get("name") and j.get("n", 1) > 1:   # several devices visible: which one runs is not determined -> refused
            return "", None, f"torch (ambiguous: {j['n']} CUDA devices visible; refused)"
        if j.get("name"):
            return j["name"], j.get("mem"), "torch"
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
        import os
        name, src = pick_smi(r.stdout, os.environ.get("CUDA_VISIBLE_DEVICES"))
        return name, None, src
    except Exception:  # noqa: BLE001
        return "", None, "none"


def pick_smi(listing, cvd=None):
    """nvidia-smi -L text -> (the ONE device this process sees, source). Lines: 'GPU 0: NVIDIA H200 (UUID: GPU-...)' and, under a
    GPU, '  MIG 1g.18gb     Device  0: (UUID: MIG-...)'. Exactly one GPU and at most one MIG slice listed -> that device. Several:
    only when CUDA_VISIBLE_DEVICES is ONE UUID that appears in the listing (that MIG slice with its parent GPU, or that GPU without
    slices); anything else (several entries, an index, no match) is ambiguous -> ("", reason): refused, never a joined string. Pure."""
    lines = [l.strip() for l in (listing or "").splitlines() if l.strip()]
    gpus, cur = [], None
    for l in lines:
        if l.startswith("GPU "):
            cur = {"line": l, "migs": []}; gpus.append(cur)
        elif l.startswith("MIG ") and cur is not None:
            cur["migs"].append(l)
    if not gpus:
        return "", "nvidia-smi -L (no GPU listed)"
    if len(gpus) == 1 and len(gpus[0]["migs"]) <= 1:
        g = gpus[0]
        return (f"{_gpu_name(g['line'])} {_mig_name(g['migs'][0])}" if g["migs"] else _gpu_name(g["line"])), "nvidia-smi -L"
    ids = [x.strip() for x in (cvd or "").split(",") if x.strip()]
    if len(ids) == 1 and not ids[0].isdigit():
        for g in gpus:
            for m in g["migs"]:
                if f"UUID: {ids[0]})" in m:
                    return f"{_gpu_name(g['line'])} {_mig_name(m)}", "nvidia-smi -L + CUDA_VISIBLE_DEVICES"
            if f"UUID: {ids[0]})" in g["line"] and not g["migs"]:
                return _gpu_name(g["line"]), "nvidia-smi -L + CUDA_VISIBLE_DEVICES"
    n = sum(max(1, len(g["migs"])) for g in gpus)
    return "", f"nvidia-smi -L (ambiguous: {n} devices listed, CUDA_VISIBLE_DEVICES={cvd!r}; refused)"


def _gpu_name(line):
    """'GPU 0: NVIDIA H200 (UUID: GPU-x)' -> 'NVIDIA H200'"""
    m = re.match(r"GPU \d+: (.*?)(?: \(UUID:.*)?$", line)
    return m.group(1) if m else line


def _mig_name(line):
    """'MIG 1g.18gb Device 0: (UUID: MIG-x)' -> 'MIG 1g.18gb' (torch's form: 'NVIDIA H200 MIG 1g.18gb')"""
    m = re.match(r"(MIG \S+)", line)
    return m.group(1) if m else line


def main():
    name, mem, src = detect_gpu()
    cls = gpu_class(name, mem)
    print(f"WAN_HW {name!r} ({cls}, {mem} GB, from {src}) -> {'rehearsal hardware' if cls in ALLOWED else 'REFUSED: not 2080 Ti / A6000 / h200 1g'}", flush=True)
    return 0 if cls in ALLOWED else 2


if __name__ == "__main__":
    sys.exit(main())
