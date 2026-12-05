"""Cache, fit and render reactive-only Path 3 controls with fresh dual-family Wan LoRA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import re
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from peft import LoraConfig
import torch
import torch.nn.functional as F

import train_vace_sim as vace
from mrv import wan_cond
from mrv.carmap import CROP, H, W
from mrv.vace_windows import FRAMES
from path3_metrics import write_json
from path3_s2_integrity import (SWAP_DONOR, SWAP_RECEIVER, bind, eval_identity, json_sha, seal, seal_file,
                               sha256, verified_summary, verify_file, verify_series)
from path3_s2_stages import STEPS, next_stage, stage_gate

RUN = Path("runs/path3_s2")
M1 = Path("runs/path3_m1")
TRAIN = RUN / "train"
FIT = RUN / "fit"
SIZE = (W, H)
DEVICE = "cuda"
DTYPE = torch.bfloat16
REVISION = "ec4d2cb062b548996b179d493fdd05340de702a1"
TARGETS = (
    r"(?:blocks|vace_blocks)\.\d+\.(?:attn[12]\.(?:to_[qkv]|to_out\.0)|ffn\.net\.(?:0\.proj|2))"
    r"|vace_blocks\.\d+\.proj_(?:in|out)"
)
FORMAT = {"conditioning": "path3-grounded-track-reactive-v3", "revision": REVISION,
          "vae_revision": vace.BASE_REVISION, "size": list(SIZE), "frames": FRAMES,
          "dtype": str(DTYPE), "target_modules": TARGETS}
SCORE_RGB_SHA = "a99309e3d39ae08f9bc8d567a3c318974f9b4bfd14638e2ccfeea52b714a6d7f"
SCORER_SHA = "764dd3ec95db"
METRICS = ("car_f1", "recall", "road_iou", "ghosts", "flips")


def read(path):
    return json.loads(path.read_text())


def windows():
    return read(TRAIN / "windows.json")["windows"]


def val_scenes():
    return read(M1 / "split.json")["scenes"]


def control_clip(root, scene, first):
    return np.stack([np.asarray(vace.open_rgb(root / scene / f"t{t:04d}.png", SIZE))
                     for t in range(first, first + FRAMES)])


def cache_path(scene, first):
    return RUN / "cache-sealed" / scene / f"t{first:04d}.pt"


def encode_control(vae, clip, zero):
    return vace.encode_source(vae, clip, zero, DEVICE).to(DTYPE)


def control_dir(scene, *, training=False):
    return (TRAIN / "controls-sealed" if training else RUN / "val-sealed" / "controls") / scene


def cache_identity(scene, *, check_contents):
    target_files = sorted((TRAIN / "keys" / scene).glob("t[0-9]*.jpg"))
    return {
        "training_format": FORMAT, "windows_sha256": sha256(TRAIN / "windows.json"),
        "control_sha256": verify_series(control_dir(scene, training=True), check_contents=check_contents),
        "encoder_source_sha256": sha256(Path(vace.__file__)),
        "vae_normalization_source_sha256": sha256(Path(wan_cond.__file__)),
        "target_keys_sha256": json_sha([(p.name, sha256(p)) for p in target_files]),
    }


def validate_pair(pair):
    for tensor, shape in zip(pair, ((1, 16, 5, 36, 64), (1, 96, 5, 36, 64)), strict=True):
        if tensor.shape != shape or tensor.dtype != DTYPE or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid latent tensor {tensor.shape} / {tensor.dtype}")


@torch.inference_mode()
def prove_condition(scene, first):
    root = TRAIN / "controls-sealed"
    vae = vace.load_codec(DEVICE, DTYPE, disable_mmap=True)
    zero = vace.zero_latent(vae, DEVICE, SIZE)
    source = control_clip(root, scene, first)
    other = control_clip(root, scene, first + FRAMES)
    a, b = (encode_control(vae, clip, zero) for clip in (source, other))
    assert a.shape == b.shape == (1, 96, 5, 36, 64)
    assert a.dtype == b.dtype == DTYPE and torch.isfinite(a).all() and torch.isfinite(b).all()
    same_bytes = lambda left, right: torch.equal(left.contiguous().view(torch.uint8),
                                                  right.contiguous().view(torch.uint8))
    assert not same_bytes(a[:, 16:32], b[:, 16:32])
    assert same_bytes(a[:, :16], b[:, :16]) and same_bytes(a[:, 32:], b[:, 32:])
    assert torch.all(a[:, 32:] == 1)
    proof = {"format": FORMAT, "scene": scene, "starts": [first, first + FRAMES], "shape": list(a.shape),
             "reactive_channels_changed": "16:32", "byte_identical_channels": ["0:16", "32:96"],
             "reactive_max_abs_delta": (a[:, 16:32].float() - b[:, 16:32].float()).abs().max().item()}
    write_json(RUN / "conditioning-proof-sealed.json", proof)
    print("REACTIVE_PROOF", json.dumps(proof), flush=True)


@torch.inference_mode()
def cache(scenes):
    assert read(RUN / "conditioning-proof-sealed.json")["format"] == json.loads(json.dumps(FORMAT))
    vae = vace.load_codec(DEVICE, DTYPE, disable_mmap=True)
    zero = vace.zero_latent(vae, DEVICE, SIZE)
    ordered = windows()
    for scene in sorted(scenes):
        base = RUN / "cache-sealed" / scene
        bind(base, cache_identity(scene, check_contents=True))
        paths = []
        for name, first in ordered:
            if name != scene:
                continue
            path = cache_path(scene, first)
            paths.append(path)
            if path.is_file():
                try:
                    validate_pair(torch.load(path, map_location="cpu", weights_only=True))
                except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
                    print(f"RECACHE {path}: {error}", flush=True)
                else:
                    continue
            source = control_clip(control_dir(scene, training=True).parent, scene, first)
            keys = vace.load_keys(TRAIN, scene, first, SIZE)
            target = vace.wan_encode(vae, vace.as_video(keys, DEVICE)).to(DTYPE)
            condition = encode_control(vae, source, zero)
            vace.atomic_save((target.cpu(), condition.cpu()), path)
            validate_pair(torch.load(path, map_location="cpu", weights_only=True))
        seal(base, paths)
        print(f"CACHE {scene} {len(paths)} verified windows", flush=True)


def model_and_adapter():
    model = vace.load_transformer(REVISION, DTYPE, disable_mmap=True).to(DEVICE)
    model.requires_grad_(False)
    candidates = {name for name, mod in model.named_modules()
                  if re.fullmatch(TARGETS, name) and isinstance(mod, torch.nn.Linear)}
    model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=TARGETS))
    matched = {name for name, mod in model.named_modules() if hasattr(mod, "lora_A")}
    assert matched == candidates
    expected = {"blocks": 10 * len(model.blocks), "vace_blocks": 11 * len(model.vace_blocks) + 1}
    counts = {family: sum(name.startswith(family + ".") for name in matched) for family in expected}
    assert counts == expected, (counts, expected, sorted(matched))
    assert all(f"vace_blocks.{i}.proj_out" in matched for i in range(len(model.vace_blocks)))
    assert "vace_blocks.0.proj_in" in matched and model.config.vace_in_channels == 96
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert parameters and all("lora_" in name for name in parameters)
    for p in parameters.values():
        p.data = p.data.float()
    text = torch.zeros((1, 1, model.config.text_dim), dtype=DTYPE, device=DEVICE)
    return model, parameters, text, counts


def fit(last_step):
    assert last_step in STEPS
    assert next_stage(RUN, val_scenes())[0] == last_step
    stage_index = STEPS.index(last_step)
    first_step = STEPS[stage_index - 1] if stage_index else 0
    ordered = windows()
    clips = [cache_path(scene, first) for scene, first in ordered]
    assert len(clips) == 3208
    receipts = {}
    for scene in sorted({s for s, _ in ordered}):
        path = RUN / "cache-sealed" / scene
        assert read(path / "input.json") == cache_identity(scene, check_contents=True)
        receipts[scene] = verify_series(path, [p.name for p in clips if p.parent == path])
    identity = FORMAT | {"windows_sha256": sha256(TRAIN / "windows.json"),
                         "augmentation_sha256": sha256(TRAIN / "augmentation-summary-sealed.json"),
                         "cache_sha256": json_sha(receipts)}
    assert (RUN / "val-sealed" / "phase-gate.json").is_file() and read(RUN / "val-sealed" / "phase-gate.json")["pass"]
    assert read(RUN / "conditioning-proof-sealed.json")["format"] == json.loads(json.dumps(FORMAT))
    fit_cached(FIT, first_step, last_step, clips, identity)


def fit_cached(directory, first_step, last_step, clips, identity, *, shuffled_epochs=False):
    signal.signal(signal.SIGUSR1, vace.request_stop)
    signal.signal(signal.SIGTERM, vace.request_stop)
    directory.mkdir(exist_ok=True)
    checkpoints = sorted(directory.glob("checkpoint-*.pt"))
    rng = random.Random(0)
    torch.manual_seed(0)
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    model, parameters, text, counts = model_and_adapter()
    model.train()
    model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-4)
    start = 0
    if checkpoints:
        if not checkpoints[-1].with_suffix(".sha256.json").is_file():
            seal_file(checkpoints[-1])
        verify_file(checkpoints[-1])
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        assert state["identity"] == identity and state["lora"].keys() == parameters.keys()
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(state["lora"][name])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        assert checkpoints[-1].stem == f"checkpoint-{start:05d}"
        rng.setstate(state["rng"])
        generator.set_state(state["generator"])
        del state
    step1 = directory / "step-1-proof.json"
    proof_path = directory / "preflight.json"
    if start >= 20:
        assert step1.is_file() and proof_path.is_file()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    complete = saved = start
    assert first_step <= start <= last_step
    print(f"FIT_STAGE {first_step}->{last_step}, resumed at {start} on {torch.cuda.get_device_name()}", flush=True)

    def save(step):
        path = directory / f"checkpoint-{step:05d}.pt"
        vace.save_checkpoint(path, parameters, optimizer, step, identity, rng, generator)
        seal_file(path)

    for step in range(start + 1, last_step + 1):
        if vace.STOP:
            break
        optimizer.zero_grad(set_to_none=True)
        if shuffled_epochs:
            epoch, offset = divmod(step - 1, len(clips))
            if step == start + 1 or offset == 0:
                order = list(clips)
                random.Random(epoch).shuffle(order)
            x0, unanchored, anchored = torch.load(order[offset], map_location="cpu", weights_only=True)
            context = (unanchored, anchored)[(epoch + offset) % 2]
        else:
            x0, context = torch.load(rng.choice(clips), map_location="cpu", weights_only=True)
        x0, context = x0.to(DEVICE), context.to(DEVICE)
        sigma = vace.sigma_shift(torch.rand(1, device=DEVICE, generator=generator), 3.)
        noise = torch.randn(x0.shape, device=DEVICE, generator=generator)
        latent = torch.lerp(x0.float(), noise, sigma.view(1, 1, 1, 1, 1))
        loss = F.mse_loss(vace.predict(model, latent, sigma * 1000, context, text), noise - x0.float())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters.values(), 1., error_if_nonfinite=True)
        probes = {}
        if step == 1:
            for name, param in parameters.items():
                family = name.partition(".")[0]
                if family not in probes and param.grad is not None and torch.count_nonzero(param.grad):
                    probes[family] = name, param.detach().clone(), param.grad.norm().item()
            assert set(probes) == set(counts)
        optimizer.step()
        if probes:
            proof = {}
            for family, (name, before, gradient) in probes.items():
                update = (parameters[name].detach() - before).abs().max().item()
                assert gradient > 0 and update > 0
                proof[family] = {"matched_modules": counts[family], "parameter": name,
                                 "grad_l2": gradient, "max_abs_update": update}
            write_json(step1, proof)
            print("ADAPTER_PROOF", json.dumps(proof), flush=True)
        complete = step
        if step == 20 or step % 20 == 0 or step == start + 1:
            torch.cuda.synchronize()
            seconds = (perf_counter() - started) / (step - start)
            peak = torch.cuda.max_memory_reserved() / 2**30
            print(f"step {step} loss {loss.item():.5f} grad {norm.item():.5f} {seconds:.3f} s/update "
                  f"peak reserved {peak:.2f} GiB", flush=True)
        if step == 20:
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            assert total - peak >= 1, f"Only {total - peak:.2f} GiB headroom after 20 updates"
            proof = {"job_id": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(),
                     "peak_reserved_gib": peak, "total_gib": total, "headroom_gib": total - peak,
                     "seconds_per_update": seconds, "eta_to_2000_sec": (2000 - step) * seconds}
            write_json(proof_path, proof)
            print("PREFLIGHT_PASS", json.dumps(proof), flush=True)
        if step == 20 or step % 500 == 0:
            save(step)
            print(f"saved checkpoint {step}", flush=True)
            saved = step
    if complete != saved:
        save(complete)
        print(f"saved checkpoint {complete} on stop", flush=True)


def render_starts(length):
    assert length >= FRAMES
    starts = list(range(0, length - FRAMES + 1, FRAMES))
    if starts[-1] + FRAMES < length:
        starts.append(length - FRAMES)
    return starts


@torch.inference_mode()
def rollout(step, part):
    scene = SWAP_RECEIVER if part == "swap" else part
    source = SWAP_DONOR if part == "swap" else scene
    target = RUN / "eval" / f"step-{step:05d}" / "parts" / part
    rgb_dir = target / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    path = rgb_dir / f"{scene}_s0.pt"
    checkpoint = FIT / f"checkpoint-{step:05d}.pt"
    binding = eval_identity(RUN, step, part, check_contents=True)
    identity = {**binding, "seed": 0, "sample_steps": 24}
    if path.is_file():
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert all(data[key] == value for key, value in identity.items())
        assert data["full_sha256"] == sha256(target / "full.pt")
        return
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["step"] == step and all(state["identity"][key] == value for key, value in FORMAT.items())
    model, parameters, text, _ = model_and_adapter()
    assert state["lora"].keys() == parameters.keys()
    for name, parameter in parameters.items():
        parameter.copy_(state["lora"][name])
    del state
    model.eval()
    vae = vace.load_codec(DEVICE, DTYPE, disable_mmap=True)
    zero = vace.zero_latent(vae, DEVICE, SIZE)
    reference = torch.load(M1 / "a-latents" / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
    source_count = len(read(M1 / "stage1_manifest.json")[source])
    length = len(reference["ticks"])
    assert reference["ticks"].tolist() == list(range(length))
    assert len(read(M1 / "stage1_manifest.json")[scene]) == length
    assert source_count >= length
    settings = argparse.Namespace(revision=REVISION, seed=0, sample_steps=24, sixview=False)
    controls = RUN / "val-sealed" / "controls"
    full = []
    for first in render_starts(length):
        clip = control_clip(controls, source, first)
        condition = encode_control(vae, clip, zero)
        assert condition.shape == (1, 96, 5, 36, 64)
        generated = vace.sample_rgb(model, vae, condition, text, settings)
        full.extend(generated[len(full) - first:])
        print(f"RENDER {step} {part} {first}: {len(full)}/{length}", flush=True)
    assert len(full) == length
    full = torch.from_numpy(np.stack(full))
    vace.atomic_save(full, target / "full.pt")
    metadata = {key: reference[key] for key in ("ticks", "ok", "hard", "restart")}
    vace.atomic_save(metadata | identity | {"rgb": full[:, CROP:].permute(0, 3, 1, 2).contiguous(),
                                             "full_sha256": sha256(target / "full.pt"),
                                             "method": "path3-s2-reactive"}, path)


def signed_score(path, part, rgb_path):
    from mrv.wan_plan import weights_resolved

    payload = read(path)
    binding = payload["binding"]
    baseline = read(M1 / "model_a_signed.json")
    assert binding["score_rgb"] == SCORE_RGB_SHA and binding["bound_before_scoring"]
    assert weights_resolved(binding["weights"]) and binding["weights"] == baseline["binding"]["weights"]
    assert binding["inputs"][rgb_path.name] == sha256(rgb_path)
    scene = SWAP_RECEIVER if part == "swap" else part
    ref = baseline["drives"][f"{scene}_s0"]
    result = payload["drives"][f"{scene}_s0"]
    assert result["scorer_sha"] == SCORER_SHA
    assert result["accepted"] == ref["accepted"] and result["placement_ticks"] == ref["placement_ticks"]
    return payload


def score(step, part, *, run=RUN):
    cwd = run / "signed"
    target = (run / "eval" / f"step-{step:05d}" / "parts" / part).absolute()
    repo = Path.cwd()
    assert sha256(repo / "scripts/score_rgb.py") == SCORE_RGB_SHA
    assert hashlib.sha1((repo / "scripts/temporal_metrics.py").read_bytes()).hexdigest()[:12] == SCORER_SHA
    scene = SWAP_RECEIVER if part == "swap" else part
    rgb_path = target / "rgb" / f"{scene}_s0.pt"
    rgb = torch.load(rgb_path, map_location="cpu", weights_only=True)
    identity = eval_identity(run, step, part)
    assert all(rgb[key] == value for key, value in identity.items())
    cwd.mkdir(exist_ok=True)
    (cwd / "data/sim").mkdir(parents=True, exist_ok=True)
    for dest, source in ((cwd / "scripts", repo / "scripts"),
                         (cwd / "data/sim/keys_tpv10", (M1 / "keys").absolute())):
        try:
            dest.symlink_to(source, target_is_directory=True)
        except FileExistsError:
            assert dest.resolve() == source.resolve()
    import sys
    with TemporaryDirectory(dir=target, prefix="pending-score-") as temporary:
        staged = Path(temporary) / "score.json"
        subprocess.run([sys.executable, "scripts/score_rgb.py", "--rgb", target / "rgb",
                        "--out", staged], cwd=cwd, check=True)
        payload = signed_score(staged, part, rgb_path)
        write_json(target / "score.json", payload | {"path3_s2_input": identity})


def merge(step):
    root = RUN / "eval" / f"step-{step:05d}"
    baseline = read(M1 / "model_a_signed.json")
    digest = verify_file(FIT / f"checkpoint-{step:05d}.pt")
    drives = {}
    swap = None
    inputs = {}
    for part in val_scenes() + (["swap"] if step == 2000 else []):
        scene = SWAP_RECEIVER if part == "swap" else part
        result = read(root / "parts" / part / "receipt.json")
        inputs[part] = eval_identity(RUN, step, part)
        assert result["input_binding"] == inputs[part] and result["scorer_sha"] == SCORER_SHA
        ref = baseline["drives"][f"{scene}_s0"]
        assert result["accepted"] == ref["accepted"] and result["placement_ticks"] == ref["placement_ticks"]
        entry = {key: result[key] for key in METRICS}
        if part == "swap":
            swap = entry | {"receiver": scene, "donor": SWAP_DONOR}
        else:
            drives[part] = entry | {"model_a": {key: ref[key] for key in METRICS},
                                    "accepted": result["accepted"], "placement_ticks": result["placement_ticks"]}
    macro = {key: sum(row[key] for row in drives.values()) / len(drives) for key in METRICS}
    model_a = {key: sum(row["model_a"][key] for row in drives.values()) / len(drives) for key in METRICS}
    count = sum(len(d["placement_ticks"]) for d in drives.values())
    assert count == 199
    wins = sum(d["car_f1"] > d["model_a"]["car_f1"] for d in drives.values())
    if swap is not None:
        matched = drives[SWAP_RECEIVER]["car_f1"]
        swap.update(matched_car_f1=matched, car_f1_drop=matched - swap["car_f1"],
                    passed=swap["car_f1"] <= .5 * matched and matched > 0)
    summary = {"step": step, "seed": 0, "checkpoint_sha256": digest, "input_bindings": inputs,
               "signed_placement_ticks": count,
               "drives": drives, "macro": macro, "model_a_macro": model_a, "drive_wins": wins, "swap": swap,
               "kill_switch": step == 2000 and (macro["car_f1"] < .42 or not swap["passed"]),
               "win_bar": False}
    if step > 2000:
        assert verified_summary(RUN, 2000, val_scenes())
        summary["stage_gate"] = stage_gate(summary, read(RUN / "eval/step-02000/summary.json"))
        summary["win_bar"] = summary["stage_gate"]["verdict"] == "win"
    write_json(root / "summary.json", summary)
    print("EVAL", step, json.dumps(summary | {"drives": list(drives)}), flush=True)


def panels_and_receipt(step, part, *, run=RUN, labels=None):
    from path3_panels import montage, open_rgb, sheet

    scene = SWAP_RECEIVER if part == "swap" else part
    root = run / "eval" / f"step-{step:05d}"
    target = root / "parts" / part
    rgb_path = target / "rgb" / f"{scene}_s0.pt"
    rgb = torch.load(rgb_path, map_location="cpu", weights_only=True)
    summary = signed_score(target / "score.json", part, rgb_path)
    result = summary["drives"][f"{scene}_s0"]
    identity = eval_identity(run, step, part)
    assert summary["path3_s2_input"] == identity
    assert all(rgb[key] == value for key, value in identity.items())
    if part != "swap":
        from PIL import Image

        rows = read(M1 / "stage1_manifest.json")[scene]
        assert rgb["full_sha256"] == sha256(target / "full.pt")
        full = torch.load(target / "full.pt", map_location="cpu", weights_only=True).numpy()
        assert len(rows) == len(full) >= 100 and full.shape[1:] == (H, W, 3)
        out = root / "panels"
        out.mkdir(exist_ok=True)
        temporary = out / f".{scene}.{os.getpid()}.mp4"
        dest = out / f"{scene}.mp4"
        ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                  "-s", "1024x578", "-r", "10", "-i", "-", "-threads", "2", "-c:v", "libx264",
                  "-pix_fmt", "yuv420p", "-crf", "19", str(temporary)]
        score_ticks = result["placement_ticks"]
        stills = {score_ticks[int(q * len(score_ticks))] for q in (.2, .5, .8)}
        with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as process:
            try:
                for row, image in zip(rows, full, strict=True):
                    tick = row["tick"]
                    stem = f"t{tick:04d}"
                    cells = (montage(Path("data/nuscenes_full"), row["files"]),
                             open_rgb(run / "val-sealed" / "controls" / scene / f"{stem}.png"),
                             open_rgb(M1 / "keys" / scene / f"{stem}.jpg"), Image.fromarray(image))
                    panel = sheet(cells, scene, tick, True,
                                  labels or ("6 Real Cameras", "Stage-1 3D Chase Control", "MetaDrive Ground Truth Key", "Stage-2 VACE"),
                                  f" · {step // 1000}k, seed 0")
                    process.stdin.write(panel.tobytes())
                    if tick in stills:
                        panel.save(out / f"{scene}_{stem}.png")
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError(f"ffmpeg failed for {scene}")
        streams = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,duration,nb_frames", "-of", "json", str(temporary),
        ]))["streams"]
        assert len(streams) == 1
        video = streams[0]
        assert (video["width"], video["height"], video["avg_frame_rate"]) == (1024, 578, "10/1")
        assert float(video["duration"]) >= 10 and int(video["nb_frames"]) == len(rows)
        temporary.replace(dest)
    write_json(target / "receipt.json", {key: result[key] for key in (*METRICS, "placement_ticks", "accepted", "scorer_sha")}
               | {"input_binding": identity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prove", "cache", "fit", "rollout", "score", "panels", "merge"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    if args.mode == "prove":
        prove_condition(args.args[0], int(args.args[1]))
    elif args.mode == "cache":
        cache(set(Path(args.args[0]).read_text().split()))
    elif args.mode == "fit":
        fit(int(args.args[0]))
    elif args.mode == "merge":
        merge(int(args.args[0]))
    else:
        {"rollout": rollout, "score": score, "panels": panels_and_receipt}[args.mode](int(args.args[0]), args.args[1])
