"""S2 CPU cycle (Astra 17:30, council/review-20261128-1730-astra.md line 15: "First require a Neon-verified CPU cycle with real data,
losses and role isolation."). NEW file. No GPU, no ledger, no Wan weights.

Model: a TINY random-init diffusers WanTransformer3DModel (2 layers, width 24; the same class as Wan 1.3B) with a peft LoRA on the
S1 targets (mrv.wan_cond.LORA_TARGET_REGEX), wrapped by mrv.wan_cond.WanCond (guide channels + raw-view token cross-attention with
the REAL token width 384 and 6 views) and by mrv.wan_causal.CausalWan (block = one latent plane, 4-plane cache). The S1-trained
tensors (LoRA, guide conv, gates, projector) are randomised (seeded) to stand in for a trained S1 checkpoint, so the conditioning
is live (checked: the output moves when the real guide / tokens are removed).
Data: --data real = real S1 training windows (mrv.wan_s2data: train drives, every opened file hashed against the read-only
manifest, mid-stream windows of lead_in + planes latents, hybrid inputs), cropped to fit (latent window 8 x 16, a strided subset
of the 777 token patches); --data standin = fake drives written in the real file format to a temp folder and read by the SAME
loader (local logic test only: NOT evidence for Astra's condition).
Cycle (the code the billed timing runs: mrv.wan_dmd rollout / generator_loss / critic_loss / build_roles), per layout (shared and
separate, all three roles resident), own-history lead-in >= 1, 4 substeps, ONE exit per window shared by its planes, stop at the
exit, clean commit, guidance 1.0, then for cycle c in 0, 1:  1 generator update (DMD) -> 5 critic updates (each on a FRESH no-grad
rollout, flow matching). At cycle 0 the critic equals the real score, so the DMD direction is exactly zero (checked: a wiring
check); the nonzero student-gradient check is read at cycle 1 (after 5 critic AdamW steps). Asserted per layout:
  losses finite (every DMD and critic loss);
  after each generator step: student gradients present (cycle 1: NONZERO), critic gradients empty, real score gradients empty;
  after each critic update: critic gradients NONZERO, student gradients empty, real score gradients empty;
  critic parameters changed over the critic phase; real score parameters (incl. the frozen trunk) bit-identical from start to
  end; the student changed after the cycle-1 generator step; one append per plane per window (lead_in + planes);
  the causal processors restored after the layout.
Writes --out (JSON: every check, losses, data provenance with the file hashes, code sha256 of every file involved) and prints ONE
line "CPU_CYCLE PASS" or "CPU_CYCLE FAIL <failed checks>"; exit 0 / 1 (2 = could not run).
  python scripts/wan_s2_cpu_cycle.py --data standin --out /tmp/s2cycle.json                    # local logic test
  sbatch --cpus-per-task=4 --mem=24G -J wan-s2cpu -o logs2/%x-%j.out slurm/wan_s2_cpu_cycle.sh   # real data, cluster CPU job
"""
import argparse, hashlib, json, os, platform, random, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

CODE = ("scripts/wan_s2_cpu_cycle.py", "mrv/wan_dmd.py", "mrv/wan_s2data.py", "mrv/wan_causal.py", "mrv/wan_cond.py", "mrv/wan_plan.py",
        "mrv/wan_stage.py", "scripts/wan_s2_step_timing.py", "slurm/wan_s2_cpu_cycle.sh")


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None


def build_tiny(seed, tok_slots=1, rank=4):
    """tiny WanCond: same classes and wrapping as WC.build (LoRA on the 10 S1 targets, extended patch conv, DualCrossAttn), real
    token width / views; the S1-trained tensors randomised (stand-in for a trained checkpoint), trainable in fp32"""
    from diffusers import WanTransformer3DModel
    from peft import LoraConfig
    from mrv import wan_cond as WC
    torch.manual_seed(seed)
    tf = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
                               text_dim=WC.TEXT_DIM, freq_dim=32, ffn_dim=48, num_layers=2, cross_attn_norm=True,
                               qk_norm="rms_norm_across_heads", rope_max_seq_len=64)
    tf.requires_grad_(False)
    tf.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights=True, target_modules=WC.LORA_TARGET_REGEX))
    m = WC.WanCond(tf, tok_ticks={1: "last", 2: "ends", 4: "all"}[tok_slots], use_tokens=True, prompt=None)
    m.proj = WC.TokenProjector(tok_slots, d_tok=WC.TOK_DIM, d=16, d_out=WC.TEXT_DIM, n_views=WC.N_VIEWS)
    g = torch.Generator().manual_seed(seed + 1)
    for n, p in m.named_parameters():
        new = ("lora_" in n) or n.startswith("proj.") or ".patch_embedding.extra." in n or n.endswith(".attn2.gate")
        p.requires_grad_(new)
        if new:
            p.data = p.data.float()
            if "lora_B" in n or ".patch_embedding.extra." in n or n.endswith(".attn2.gate"):  # zero-init in S1: make them live
                p.data = 0.05 * torch.randn(p.shape, generator=g)
    n_lora = sum(1 for n, _ in m.named_parameters() if "lora_A" in n)
    return m, n_lora


def grads(params):
    """(any present, any nonzero, all empty)"""
    pres = [q.grad is not None for q in params]
    nz = any(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in params)
    return any(pres), nz, not any(pres)


def run_layout(layout, student, pool, spec, a, WK, DMD, log):
    holder = {"cw": WK.CausalWan(student)}
    snap = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
    rec = {"layout": layout, "checks": {}, "losses": {"dmd": [], "critic": []}, "cycles": []}
    ck = rec["checks"]

    def put(name, ok):
        ck[name] = bool(ck.get(name, True) and ok)
    try:
        R = DMD.build_roles(student, holder, layout, WK)
        cw = holder["cw"]
        S_TR = [q for _, q in student.named_parameters() if q.requires_grad]
        s_opt = torch.optim.AdamW(S_TR, lr=a.lr)
        f_opt = torch.optim.AdamW(R["critic_params"], lr=a.lr_critic)
        real_sha0 = DMD.tensors_sha(R["real_named"])
        rng = random.Random(a.seed)
        dev = "cpu"
        # conditioning is live: the real guide / tokens change the real score's output (a dead input path would make "real data" moot)
        g0 = torch.Generator().manual_seed(a.seed + 7)
        inp0, _ = pool.batch(1, g0, dev)
        x0 = torch.randn(1, 16, spec.planes, *inp0[0].shape[3:], generator=g0)
        sg = torch.full((1,), 0.6)
        with torch.no_grad():
            v_full = DMD.score_v(R["real_fwd"], x0, sg, DMD.scored(inp0, spec.lead_in), spec)
            v_none = DMD.score_v(R["real_fwd"], x0, sg, DMD.scored(inp0, spec.lead_in), spec, uncond=True)
        rec["conditioning_effect"] = float((v_full - v_none).abs().mean())
        put("real_inputs_reach_the_model", rec["conditioning_effect"] > 1e-6)
        for c in range(2):
            g = torch.Generator().manual_seed(a.seed * 1000 + c)
            cyc = {"cycle": c}
            # ---------------- generator update
            s_opt.zero_grad(set_to_none=True); f_opt.zero_grad(set_to_none=True)
            inp, descs = pool.batch(a.batch, g, dev)
            x = DMD.rollout(cw, inp, spec, g, rng, True, dev)
            put("one_append_per_plane", cw.appends() == [spec.lead_in + spec.planes] * len(cw.appends()))
            put("rollout_has_graph", x.requires_grad)
            loss, st = DMD.generator_loss(x, DMD.scored(inp, spec.lead_in), R["real_fwd"], R["fake_fwd"], spec, g)
            loss.backward()
            rec["losses"]["dmd"].append(st["dmd_loss"]); cyc["generator"] = {**st, "windows": descs}
            put("losses_finite", DMD.finite(st["dmd_loss"]))
            s_pres, s_nz, _ = grads(S_TR)
            _, _, c_empty = grads(R["critic_params"])
            _, _, r_empty = grads(R["real_params"])
            put("gen_step_student_grads_present", s_pres)
            put("gen_step_critic_grads_empty", c_empty)
            put("gen_step_real_grads_empty", r_empty)
            if c == 0:
                put("cycle0_dmd_direction_exactly_zero_(critic_equals_real)", st["dmd_dir_zero"])
            else:
                put("gen_step_student_grads_nonzero", s_nz)
                before = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
            cyc["student_grads_nonzero"] = s_nz
            s_opt.step(); s_opt.zero_grad(set_to_none=True)
            if c == 1:
                put("student_changed_by_generator_step", any(not torch.equal(before[n], q) for n, q in student.named_parameters() if q.requires_grad))
            # ---------------- critic updates (fresh rollouts)
            crit0 = [q.detach().clone() for q in R["critic_params"]]
            cyc["critic"] = []
            for k in range(a.critic_steps):
                f_opt.zero_grad(set_to_none=True)
                inp, descs = pool.batch(a.batch, g, dev)
                with torch.no_grad():
                    xg = DMD.rollout(cw, inp, spec, g, rng, False, dev)
                put("critic_rollout_no_graph", not xg.requires_grad)
                lc, stc = DMD.critic_loss(xg, DMD.scored(inp, spec.lead_in), R["fake_fwd"], spec, g)
                lc.backward()
                rec["losses"]["critic"].append(float(lc.detach())); cyc["critic"].append({"loss": float(lc.detach()), **stc, "windows": descs})
                put("losses_finite", DMD.finite(float(lc.detach())))
                _, c_nz, _ = grads(R["critic_params"])
                _, _, s_empty = grads(S_TR)
                _, _, r_empty = grads(R["real_params"])
                put("critic_step_critic_grads_nonzero", c_nz)
                put("critic_step_student_grads_empty", s_empty)
                put("critic_step_real_grads_empty", r_empty)
                f_opt.step()
            put("critic_params_changed", any(not torch.equal(p0, q) for p0, q in zip(crit0, R["critic_params"])))
            rec["cycles"].append(cyc)
        put("real_score_params_unchanged", DMD.tensors_sha(R["real_named"]) == real_sha0)
        put("real_score_never_requires_grad", all(not q.requires_grad for q in R["real_params"]))
        rec["real_sha16"] = real_sha0
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        ck["ran_without_error"] = False
    finally:
        holder["cw"].uninstall(); holder["cw"].reset()
        with torch.no_grad():
            for n, q in student.named_parameters():
                if n in snap:
                    q.copy_(snap[n])
                q.grad = None
    tf = student.tf
    put("causal_processors_restored", all(not isinstance(b.attn1.processor, WK.CausalSelfAttnProcessor) for b in tf.blocks))
    rec["ok"] = all(ck.values())
    log(f"CPU_CYCLE layout {layout}: " + ("ok" if rec["ok"] else "FAILED " + str([k for k, v in ck.items() if not v])))
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="real", choices=["real", "standin"])
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--lists", default="data/temporal_lists.json")
    p.add_argument("--cache", default="data/wan_cache_v1"); p.add_argument("--tokens", default="data/wan_tok_v1")
    p.add_argument("--guides", default="data/guides_v1"); p.add_argument("--enc", default="data/enc_tpv10")
    p.add_argument("--drives", type=int, default=2, help="train drives read (1-2: the first sorted train drives with a long enough window)")
    p.add_argument("--pool", type=int, default=4, help="real windows pre-assembled")
    p.add_argument("--crop", default="12,24,8,16", help="latent crop y0,x0,h,w of the 32 x 64 latent")
    p.add_argument("--tok_patches", type=int, default=48, help="strided subset of the 777 token patches (CPU size)")
    p.add_argument("--tok_ticks", default="last", choices=["last", "ends", "all"])
    p.add_argument("--planes", type=int, default=2); p.add_argument("--lead_in", type=int, default=1)
    p.add_argument("--substeps", default="1000,857,667,400"); p.add_argument("--t_commit", type=float, default=0.0)
    p.add_argument("--stop_at_exit", type=int, default=1); p.add_argument("--shared_exit", type=int, default=1)
    p.add_argument("--critic_steps", type=int, default=5); p.add_argument("--batch", type=int, default=1)
    p.add_argument("--guidance", type=float, default=1.0); p.add_argument("--real_passes", type=int, default=1, choices=[1, 2])
    p.add_argument("--dmd_tmin", type=float, default=0.02); p.add_argument("--dmd_tmax", type=float, default=0.98)
    p.add_argument("--dmd_shift", type=float, default=2.0, help="default = the S1 teacher's training shift (2.0)")
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--lr_critic", type=float, default=1e-3)
    p.add_argument("--layouts", default="shared,separate"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args(argv)
    if a.lead_in < 1:
        raise SystemExit("--lead_in must be >= 1 (Astra: own-history lead-in)")
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    from mrv import wan_causal as WK, wan_dmd as DMD, wan_s2data as SD
    log = lambda m: print(m, flush=True)
    out = {"what": "S2 CPU cycle (Astra 17:30 precondition): tiny Wan, real S1 data, DMD + flow-matching critic, role isolation",
           "data": a.data, "args": vars(a), "host": platform.node(), "torch": torch.__version__, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "code_sha16": {f: sha16(f) for f in CODE}, "evidence": a.data == "real"}
    try:
        import diffusers, peft
        out["diffusers"], out["peft"] = diffusers.__version__, peft.__version__
        n = a.lead_in + a.planes
        crop = tuple(int(x) for x in a.crop.split(",")) if a.crop else None
        td = None
        if a.data == "standin":
            td = tempfile.mkdtemp(prefix="s2standin_")
            roots, lists, man = SD.make_standin(td, n_ticks=4 * n + 12, seed=a.seed)
            pool = SD.real_pool(n, a.tok_ticks, True, a.drives, a.pool, a.seed, roots=roots, lists=lists, manifest=man, crop=crop,
                                tok_patches=a.tok_patches, log=log)
        else:
            pool = SD.real_pool(n, a.tok_ticks, True, a.drives, a.pool, a.seed,
                                roots={"cache": a.cache, "tokens": a.tokens, "guides": a.guides, "enc": a.enc}, lists=a.lists,
                                manifest=a.manifest, crop=crop, tok_patches=a.tok_patches, log=log)
        out["data_info"] = pool.info
        student, n_lora = build_tiny(a.seed, {"last": 1, "ends": 2, "all": 4}[a.tok_ticks])
        student.train()
        out["model"] = {"class": type(student.tf).__name__, "layers": len(student.tf.blocks), "width": student.tf.config.num_attention_heads * student.tf.config.attention_head_dim,
                        "lora_tensors_A": n_lora, "trainable_M": round(sum(q.numel() for q in student.parameters() if q.requires_grad) / 1e6, 4)}
        spec = DMD.Spec([float(x) for x in a.substeps.split(",")], a.t_commit, a.stop_at_exit, a.shared_exit, a.lead_in, a.planes,
                        a.guidance, a.real_passes, a.dmd_tmin, a.dmd_tmax, a.dmd_shift, None, "cpu")
        out["spec"] = spec.record()
        out["layouts"] = {}
        for lay in [x for x in a.layouts.split(",") if x]:
            out["layouts"][lay] = run_layout(lay, student, pool, spec, a, WK, DMD, log)
        failed = [f"{l}:{k}" for l, r in out["layouts"].items() for k, v in r["checks"].items() if not v]
        out["ok"] = bool(out["layouts"]) and not failed
        out["failed_checks"] = failed
    except SystemExit as e:
        out["ok"], out["failed_checks"], out["error"] = False, ["could_not_run"], str(e)
    out["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    tag = "" if a.data == "real" else f" (data={a.data}: logic test, not evidence)"
    if out.get("error"):
        print(f"CPU_CYCLE FAIL could not run: {out['error']}{tag}", flush=True)
        return 2
    print(("CPU_CYCLE PASS" if out["ok"] else f"CPU_CYCLE FAIL {out['failed_checks']}") + tag + f" -> {a.out}", flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
