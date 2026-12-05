"""End-to-end CPU test of the real-look render path (vace_aligned.render_real) for 512 / 832 arms.

Probe VAE, fake controls and fake panels: checks render identity reuse and refusals, camera-only controls,
the pilot peak record (kept on reuse; the submit-rest release gate refuses a missing or zero-frame one), the
submit cap (only mrv-* jobs count, at most 16 after submitting) and
vace_aligned --verify (expected inputs, exact panel frame span). Needs ffmpeg.
  PYTHONPATH=scripts:. python scripts/test_realook_832.py
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
import vace_aligned as va
from train_vace_sim import atomic_save, record_render_peak
from mrv.chase_wh import BASE_WH, GEOMETRY_MODE

class ProbeVAE:
    device = torch.device("cpu"); dtype = torch.float32
    config = SimpleNamespace(z_dim=16, latents_mean=[0] * 16, latents_std=[1] * 16)
    def encode(self, video):
        latent = video.new_zeros((1, 16, 5, video.shape[-2] // 8, video.shape[-1] // 8))
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

root = Path(tempfile.mkdtemp()); va.RAW = root / "raw"; n, scene = 30, "scene-0234"
os.environ["MRV_DRIVES"] = scene
meta = {"ticks": torch.arange(n), "ok": torch.ones(n, dtype=torch.bool), "hard": torch.zeros(n, dtype=torch.bool)}
(va.RAW / "rgb").mkdir(parents=True)
torch.save(meta | {"rgb": torch.zeros(n, 3, 256, 512, dtype=torch.uint8)}, va.RAW / "rgb" / f"{scene}_s0.pt")
def export(wh, geometry=GEOMETRY_MODE, seed=0):
    folder = root / f"ff{wh[0]}-{geometry}-{seed}"; (folder / "rgb").mkdir(parents=True, exist_ok=True)
    (folder / "timing.json").write_text(json.dumps({"chase": "tpv", "crop_top": 0, "clean": {"x": 1}, "chase_wh": list(wh)} | ({"geometry_mode": geometry} if geometry else {})))
    g = torch.Generator().manual_seed(seed)
    torch.save(meta | {"rgb": torch.randint(1, 255, (n, 3, wh[1], wh[0]), dtype=torch.uint8, generator=g),
                       "alpha": torch.rand(n, wh[1], wh[0], generator=g), "chase_wh": list(wh)} | ({"geometry_mode": geometry} if geometry else {}),
               folder / "rgb" / f"{scene}_s0.pt")
    return folder
def panels(scene, ticks, selected, manifest, rgb, coverage, output, out, **k):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-frames:v", str(PANEL_FRAMES[0]), "-pix_fmt", "yuv420p", str(out / f"{scene}.mp4")], check=True)
PANEL_FRAMES = [n]
va.manifest_rows = lambda: {scene: {}}; va.real_panels = panels
def run(render_wh, mode, ffgs, out, camera_only=True, seed=0, steps=24):
    calls = []
    def windows(contexts):
        calls.append(tuple(contexts[0].shape))
        return np.full((8 * (len(contexts) - 1) + 17, render_wh[1], render_wh[0], 3), 7, np.uint8)
    args = SimpleNamespace(out=out, ffgs_control=ffgs, checkpoint_sha256=CK, revision="r", sample_steps=steps, seed=seed,
                           blend_windows=True, noise_sha256=NZ, text_id=None, render_wh=render_wh, control_mode=mode,
                           sample_windows=windows, camera_only=camera_only)
    RENDERED.append(va.render_real(args, ProbeVAE(), None, atomic_save, lambda: False))
    return calls
RENDERED = []
big = (832, 480)
import hashlib
ckpt, noise = root / "ckpt.pt", root / "noise.pt"; ckpt.write_bytes(b"ck"); noise.write_bytes(b"nz")
CK, NZ = (hashlib.sha256(x.read_bytes()).hexdigest() for x in (ckpt, noise))
f512, f832 = export(BASE_WH), export(big)
for wh, mode, ffgs in ((BASE_WH, "native", f512), (big, "upscaled512", f512), (big, "native", f832)):
    out = root / f"out-{wh[0]}-{mode}"
    assert len(run(wh, mode, ffgs, out)) == 1
    va.verify_output(out, scene, wh, mode, expected=va.expected_identity(ffgs, ckpt, noise, "r", wh, mode, scene))
    other = root / "noise2.pt"; other.write_bytes(b"other")
    try:  # a stale render (made with other noise than today's) fails verification
        va.verify_output(out, scene, wh, mode, expected=va.expected_identity(ffgs, ckpt, other, "r", wh, mode, scene))
    except ValueError as e:
        print("  verify refused stale:", str(e)[-40:])
    else:
        raise AssertionError("stale render verified")
    assert RENDERED[-1] == n, RENDERED  # every accepted frame was sampled
    assert run(wh, mode, ffgs, out) == []  # identical identity -> reused
    assert RENDERED[-1] == 0, RENDERED  # a reused drive samples nothing
    for label, change in (("seed", dict(seed=1)), ("steps", dict(steps=36)), ("geometry/control", dict(ffgs=export(wh if mode == "native" else BASE_WH, seed=7)))):
        kwargs = dict(render_wh=wh, mode=mode, ffgs=ffgs, out=out) | {k: v for k, v in change.items() if k == "ffgs"}
        try:
            run(**kwargs, **{k: v for k, v in change.items() if k != "ffgs"})
        except ValueError as e:
            print(f"  refused {label}: {str(e)[-90:]}")
        else:
            raise AssertionError(f"reuse with changed {label}")
# legacy GT-pose 512 control refused for camera-only renders
legacy = export(BASE_WH, geometry=None, seed=3)
for wh, mode in ((BASE_WH, "native"), (big, "upscaled512")):
    try:
        run(wh, mode, legacy, root / f"legacy-{wh[0]}")
    except ValueError as e:
        print("  refused legacy:", str(e)[-80:])
    else:
        raise AssertionError("legacy accepted")
# output without identity is never reused
out = root / "out-512-native"; p = out / "rgb" / f"{scene}_s0.pt"; d = torch.load(p, weights_only=True); d.pop("render_identity"); torch.save(d, p)
try:
    run(BASE_WH, "native", f512, out)
except ValueError as e:
    print("  refused no-identity:", str(e)[-70:])
else:
    raise AssertionError("legacy output reused")
# a truncated panel video (one frame short) fails verification
PANEL_FRAMES[0] = n - 1
out = root / "short"; run(big, "native", f832, out)
try:
    va.verify_output(out, scene, big, "native")
except ValueError as e:
    print("  verify refused short video:", str(e)[-45:])
else:
    raise AssertionError("short video verified")
# peak record: a retry that reused the render keeps the pilot's record; the release gate needs one that sampled
peak_dir = root / "peak"; peak_dir.mkdir()
record = {"allocated_gib": 30.0, "reserved_gib": 40.0, "total_gib": 47.5, "device": "A6000", "render_wh": [832, 480],
          "drives": scene, "stopped": False}
assert record_render_peak(peak_dir, record | {"rendered_frames": n})
original = (peak_dir / "peak_memory.json").read_text()
assert not record_render_peak(peak_dir, record | {"reserved_gib": 1.0, "rendered_frames": 0})
assert (peak_dir / "peak_memory.json").read_text() == original, "reuse overwrote the pilot peak"
script = (Path(__file__).resolve().parent.parent / "slurm" / "realook_832.sh").read_text()
gate = script[script.index("verify_peak() {"):]; gate = gate[:gate.index("\nEOF\n}\n") + 6]
(root / ".venv" / "bin").mkdir(parents=True); (root / ".venv" / "bin" / "python").symlink_to(sys.executable)
def gate_ok(*paths):
    done = subprocess.run(["bash", "-c", gate + '\nverify_peak "$@"', "gate", *map(str, paths)], cwd=root,
                          capture_output=True, text=True)
    print("   ", (done.stdout + done.stderr).strip().splitlines()[-1][-90:])
    return done.returncode == 0
zero = root / "zero.json"; zero.write_text(json.dumps(record | {"rendered_frames": 0}))
legacy_peak = root / "legacy.json"; legacy_peak.write_text(json.dumps(record))
assert gate_ok(peak_dir / "peak_memory.json")
for label, path in (("missing", root / "absent.json"), ("zero frames", zero), ("no rendered_frames", legacy_peak)):
    assert not gate_ok(peak_dir / "peak_memory.json", path), label
    print(f"  release gate refused {label}")
# submit cap: only this user's mrv-* jobs count (array tasks one each); other projects' jobs on the shared account
# do not. Stub squeue / sbatch / flock and run the real launcher's --pilot-one-drive submit (needs 3 jobs).
repo = Path(__file__).resolve().parent.parent
launch = root / "launch"; (launch / "slurm").mkdir(parents=True); stub = root / "stub"; stub.mkdir()
(launch / "slurm" / "realook_832.sha256").write_text((repo / "slurm" / "realook_832.sha256").read_text())
for line in (repo / "slurm" / "realook_832.sha256").read_text().split("\n"):  # the deployed files, checked at submit
    if line.strip():
        deployed = line.split()[1]; source = deployed.replace("scripts_realook/", "scripts/", 1)
        (launch / deployed).parent.mkdir(parents=True, exist_ok=True)
        (launch / deployed).write_bytes((repo / source).read_bytes())
(launch / ".venv").symlink_to(root / ".venv")
for rel in ("runs/realook/fit-warm3e5/checkpoint-03000.pt", "runs/realook/noise_seed0_a6000.pt",
            "runs/realook/composite/sprite.npz"):
    (launch / rel).parent.mkdir(parents=True, exist_ok=True); (launch / rel).write_bytes(b"stub")
for name, body in (("squeue", 'cat "$STUB_QUEUE"'), ("flock", "exit 0"),
                   ("sbatch", 'echo "$*" >> "$STUB_SBATCH"; n=$(wc -l < "$STUB_SBATCH"); echo $((900 + n))')):
    (stub / name).write_text(f"#!/bin/bash\n{body}\n"); (stub / name).chmod(0o755)
def submit(queue, lock=None):
    (root / "queue.txt").write_text("".join(line + "\n" for line in queue))
    (root / "sbatch.txt").write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_") and k != "MRV_SUBMIT_LOCK"}
    env.update(PATH=f"{stub}:{os.environ['PATH']}", HOME=str(root / "home"), USER="tester",
               SLURM_SUBMIT_DIR=str(launch), STUB_QUEUE=str(root / "queue.txt"), STUB_SBATCH=str(root / "sbatch.txt"),
               **({"MRV_SUBMIT_LOCK": str(lock)} if lock else {}))
    done = subprocess.run(["bash", "slurm/realook_832.sh", "submit", "--pilot-one-drive"], cwd=launch, env=env,
                          capture_output=True, text=True)
    print("   ", (done.stdout + done.stderr).strip().splitlines()[-1][-100:])
    sbatched = (root / "sbatch.txt").read_text().splitlines()
    # A refusal submits nothing at all; a pilot submission is exactly ffgs + sprite + one eval.
    assert len(sbatched) == (3 if done.returncode == 0 else 0), (done.returncode, sbatched)
    return done.returncode == 0
others = [f"{700 + i} dd-sweep" for i in range(10)] + [f"800_{i} halo-train" for i in range(6)] + ["810 srm-eval"]
mrv = lambda k: [f"600_{i} mrv-vace-preview" for i in range(k)]
assert submit(others), "other projects' jobs counted against the MRV cap"
assert submit(others + mrv(13)), "13 mrv + 3 = 16 refused"
assert not submit(others + mrv(14)), "14 mrv + 3 = 17 submitted"
assert not submit(mrv(2) + ["601 mrv-realook-832-ffgs"]), "duplicate real-look chain submitted"
# The submit lock follows MRV_SUBMIT_LOCK (shared with realook_car_probe.sh), else ~/.cache/mrv-slurm-submit.lock.
assert (root / "home" / ".cache" / "mrv-slurm-submit.lock").is_file(), "default submit lock not used"
custom = root / "locks" / "shared.lock"
assert submit(others, lock=custom) and custom.is_file(), "MRV_SUBMIT_LOCK ignored"
print("  submit lock: MRV_SUBMIT_LOCK honoured, default ~/.cache/mrv-slurm-submit.lock")
print("  submit cap counts only mrv-* jobs (13 + 3 allowed, 14 + 3 refused)")
print("E2E2_OK")
