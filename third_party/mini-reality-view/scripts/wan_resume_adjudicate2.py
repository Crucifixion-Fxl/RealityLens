"""Adjudicated resume_test PASS (council/resume-r2-fable.md, signed by Fable as reviewer of record; re-presented to Astra, who may
overrule). CPU only. Exit-6-adjudicator pattern (scripts/wan_gate_adjudicate.py): refuses unless its own sha256 and every input
script are pinned in council/FREEZE-s1.md; appends AT MOST ONE same-key resume_test PASS marked
{"adjudicated": true, "astra_countersign": "pending", ...} by an append-only write that never alters existing lines; a repeat call
(or any existing resume_test PASS for the key) refuses. NEW file.

Numbers fixed BEFORE any fork exists (Fable 19:24). ALL six must hold:
  G1 RESTORE : the PINNED scripts/wan_restore_check2.py restore record of the control job is a bitwise PASS ("ran": true, built from
               the staged folder) on A1's step-8 file, whose sha256 equals A1's line in step8.sha256 of the A1 / A2 job (3757463).
  G2 INPUTS  : update 9: batch_sha / pick_chain / lr identical in F1-F4, equal to old leg B's update-9 record (a2b76c77d5 /
               4adb91c42dc6 / 1.8e-06) and lr == the warm-up formula; update 16: identical in F1-F4 and equal to A1's STRAIGHT
               update-16 record (672f2e80b1 / 37a99ac30110 / 3.2e-06), lr == the warm-up formula.
  G3 STRUCTURE: every Fi vs A1 clears every non-tolerance condition of the FROZEN checker (step 16, chain, init, Adam steps, gate
               key 6a01139c7338c56b), every value of A1 / F1-F4 finite, and each fork's copy was sha-verified equal to A1's step-8
               file (FORK_COPY Fi ok <sha> in the control job log, scripts/wan_fork_copy.py).
  G4 REPLAY  : the PINNED comparator scripts/wan_det_compare.py, re-run here on the replay job, reads EXACT (S, D1, D2 raw-byte identical
               at 9 and 16, strict mode in every process, pins and the same gate key).
  G5 CEILING : the frozen checker (scripts/wan_resume_check.py, no --gates) on all TEN pairs among A1 and F1-F4 (A1 first, then the
               lower fork) -> worst weight ratio <= 17.195 AND worst Adam-moment ratio <= 17.862 in every pair. Read UNROUNDED (the
               checker's own formula, recomputed here and checked against its 3-decimal print): 17.195 passes, 17.1951 fails.
  G6 NO SHIFT: Astra's signed distance d (mrv.wan_resume_ctl.distance) and ranking (five_way: mean over each endpoint's four pairs,
               unrounded): A1 is NOT the highest and NOT tied for the highest.
If all four forks PASS the frozen tolerance vs A1, no adjudication is needed: the plain-PASS path (scripts/wan_resume_control_verdict2.py,
the frozen checker appends the PASS itself) stays as signed and this tool refuses.
Neon pin-verify 21:38 item 3: a restore that did not run (ran not true / COULD_NOT_RUN), a restore record from another script or for
another file, A1's step-8 file no longer matching step8.sha256, and any missing G2 log record are INPUT gaps -> INVALID (never
FAIL_RESTORE); a NaN / inf tensor skips the printed-ratio cross-check (it cannot agree) and reads FAIL_RESTORE through G3.
Fable 22:30 item 3 (CONFIRMED): FAIL_RESTORE means only "the pinned check RAN on A1's step-8 file and reported a mismatch". So
  (iii) a restore NOT built from the staged scratch folder is a tooling gap -> INVALID (moved out of G1's FAIL_RESTORE path);
  (i)   INVALID is never a pass and never a quiet retry: every cause is printed ("RESUME_ADJUDICATE INVALID_CAUSE ...") BEFORE the
        label, the evidence file or anything else;
  (ii)  A1's step-8 file no longer matching its line in step8.sha256 is an INCIDENT (a checkpoint changed on disk): the reference
        stays the line written by job 3757463 (read only, never regenerated: this tool never writes step8.sha256), and every fork
        whose FORK_COPY sha is not that reference line (e.g. copied from the changed file) is VOID and refused.
Any miss -> nothing appended; Astra's / Fable's label is printed: INVALID (input missing / unpinned / crashed / replay void),
FAIL_RESTORE (G1-G3), FAIL (G4: a restart changes the computation), DIAGNOSE (G5 / G6 miss and A1 uniquely farthest) or
INCONCLUSIVE (every other G5 / G6 miss). Exit 0 = appended; 1 = refused (label printed).
  python scripts/wan_resume_adjudicate2.py --control_job <reuse control job> --ab_job 3757463 --replay_job <replay job>
--scope job1 (Fable 23:30 option B, 00:30 PLAN (2); BUILT, NOT PINNED: Astra checks this mode herself before any pin): "an exact
deterministic replay unlocks production job 1 ONLY". No forks exist under B, so G2 / G3 / G5 / G6 are NOT RUN. It needs BOTH
  R1 (the replay's own restore): runs/wan_det_resume_<replay>/restore.json is a bitwise PASS that RAN, by the pinned
     scripts/wan_restore_check2.py, built from the staged folder, on S's step-8 file (sha256 = the job's step8.sha256 line = the file);
  G4 (bitwise EXACT at updates 9 and 16): the pinned comparator re-run here reads EXACT;
and no resume_test PASS (scoped or full) for the key yet. It appends AT MOST ONE line {"status": "PASS", "adjudicated": true,
"scope": "job 1 only", "gates": {G1: replay restore PASS, G4: EXACT, G2 / G3 / G5 / G6: "not run"}, ...}. The frozen trainer reads
it as the resume_test PASS it needs to start (gates_ok: kind + status + key); slurm/wan_s1_submit.sh (scripts/wan_s1_guards.py
scope) reads any PASS carrying "scope" as job 1 ONLY: --jobs > 1 then needs a full G1-G6 (or plain) PASS + Astra's countersign. The
full mode still runs after a scoped line (only a FULL resume_test PASS blocks it), so the forks can follow a crash.
  python scripts/wan_resume_adjudicate2.py --scope job1 --replay_job <replay job>
"""
import argparse, hashlib, json, math, os, re, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIS = "scripts/wan_resume_adjudicate2.py"
RESTORE = "scripts/wan_restore_check2.py"
INPUTS = (THIS, RESTORE, "scripts/wan_det_compare.py", "scripts/wan_det_launch.py", "scripts/wan_resume_check.py", "mrv/wan_resume_ctl.py",
          "scripts/wan_fork_copy.py")
RULE = "council/resume-r2-fable.md"
SCOPED_RULE = "council/review-20261128-2330-fable.md option B; council/review-20261129-0030-fable.md PLAN (2)"
SCOPE_JOB1 = "job 1 only"
GATE_KEY = "6a01139c7338c56b"
ORIGINAL_JOB = "3757188"
W_MAX, A_MAX = 17.195, 17.862            # largest restart-free ratios on disk (A / A1 / A2), no margin
EXPECT = {9: ("a2b76c77d5", "4adb91c42dc6", 1.8e-06), 16: ("672f2e80b1", "37a99ac30110", 3.2e-06)}   # read by Fable (prefixes)
FORKS = ("F1", "F2", "F3", "F4")
NAMES = ("A1",) + FORKS
PAIRS = [(x, y) for i, x in enumerate(NAMES) for y in NAMES[i + 1:]]   # ten pairs, first = reference (A1, then the lower fork)
REL, ABS = 1e-3, 1e-6                      # the frozen checker's defaults


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def records(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def log_record(path, update):
    """the FIRST record of <path> for `update` carrying batch_sha (as mrv.wan_resume_ctl.log_record)"""
    return next((r for r in records(path) if r.get("update") == update and "batch_sha" in r), None)


# --------------------------------------------------------------------------------------------------------------- gates
def g1(rst, a1_8_sha, step8_sha, restore_sha):
    why = []
    if not isinstance(rst, dict):
        return False, ["no restore record"]
    if rst.get("restore_check_sha256") != restore_sha:
        why.append("restore record not produced by the pinned scripts/wan_restore_check2.py")
    if rst.get("ran") is not True or rst.get("status") != "PASS" or rst.get("ok") is not True:
        why.append(f"restore not a bitwise PASS (status {rst.get('status')!r}, ran {rst.get('ran')!r})")
    if rst.get("wan_source") != "staged folder":
        why.append(f"restore built from {rst.get('wan_source')!r}, not the job's staged scratch folder")
    if not a1_8_sha or a1_8_sha != step8_sha or rst.get("ckpt_sha256") != a1_8_sha:
        why.append("A1's step-8 file differs from step8.sha256, or the restore record is for another file")
    return not why, why


def _same(recs, ref, update, lr_formula):
    why = []
    if any(r is None for r in recs.values()):
        return [f"update-{update} record missing in {[k for k, r in recs.items() if r is None]}"]
    if ref is None:
        return [f"reference update-{update} record missing"]
    pre_b, pre_c, lr_e = EXPECT[update]
    for fld in ("batch_sha", "pick_chain", "lr"):
        vals = {k: r.get(fld) for k, r in recs.items()}
        if len(set(map(str, vals.values()))) != 1:
            why.append(f"update {update}: forks disagree on {fld}: {vals}")
        if str(vals["F1"]) != str(ref.get(fld)):
            why.append(f"update {update}: {fld} {vals['F1']} != reference {ref.get(fld)}")
    b, c, lr = str(ref.get("batch_sha")), str(ref.get("pick_chain")), ref.get("lr")
    if not b.startswith(pre_b) or not c.startswith(pre_c) or not fin(lr) or abs(lr - lr_e) > 1e-12:
        why.append(f"update {update}: reference ({b[:10]}, {c[:12]}, {lr}) != the values read before the forks ({pre_b}, {pre_c}, {lr_e})")
    if not fin(lr) or abs(lr - lr_formula) > 1e-12 * max(1.0, abs(lr_formula)):
        why.append(f"update {update}: lr {lr} != warm-up formula {lr_formula}")
    return why


def g2(forks9, ref9, forks16, a1_16, base_lr, warmup):
    if not (fin(base_lr) and fin(warmup) and warmup > 0):
        return False, ["checkpoint lr / warmup unreadable"]
    why = _same(forks9, ref9, 9, base_lr * min(1.0, 9 / warmup)) + _same(forks16, a1_16, 16, base_lr * min(1.0, 16 / warmup))
    return not why, why


def g3(fork_checks, nonfinite, copies, a1_8_sha, gate_key=GATE_KEY):
    from mrv import wan_resume_ctl as RC
    why = []
    if set(fork_checks) != set(FORKS):
        return False, [f"frozen-checker results for {sorted(fork_checks)} (need F1-F4)"]
    for f in FORKS:
        c = fork_checks[f]
        if "error" in c or not RC.structural_ok(c):
            why.append(f"{f} vs A1: a non-tolerance condition of the frozen checker failed (step / chain / init / Adam steps / key)")
        gk = (c.get("gate_key") or [None, None])
        if not (str(gk[0]).startswith(gate_key) and gk[0] == gk[1]):
            why.append(f"{f} vs A1: gate key {gk} is not {gate_key}")
    if nonfinite:
        why.append("a non-finite value in A1 / F1-F4")
    bad = [f for f in FORKS if not a1_8_sha or copies.get(f) != a1_8_sha]
    if bad:
        why.append(f"fork copy not sha-verified equal to A1's step-8 file: {bad}")
    return not why, why


def g4(reading):
    if reading == "EXACT":
        return True, []
    return False, [f"deterministic replay reads {reading!r}, not EXACT"]


def g5(ratios):
    """ratios: {"A1-F1": (worst weight ratio, worst Adam ratio) unrounded, ...} for all ten pairs"""
    why = []
    need = {f"{x}-{y}" for x, y in PAIRS}
    if set(ratios) != need:
        return False, [f"ratios for {sorted(ratios)} (need the ten pairs)"]
    for k in sorted(need):
        w, a = ratios[k]
        if not (fin(w) and w <= W_MAX):
            why.append(f"{k}: worst weight ratio {w} > {W_MAX}")
        if not (fin(a) and a <= A_MAX):
            why.append(f"{k}: worst Adam ratio {a} > {A_MAX}")
    return not why, why


def g6(five):
    if not five or "A1" not in (five.get("scores") or {}):
        return False, ["no five-way distances"]
    if "A1" in (five.get("leaders") or []):
        return False, [f"A1's continuation is the highest or tied for the highest by Astra's distance ({five.get('leaders')})"]
    return True, []


def incident(F):
    """Fable 22:30 item 3 (ii): A1's step-8 file and its reference line (step8.sha256 written by job 3757463) both exist but differ ->
    the checkpoint changed on disk. -> list of incident lines (empty = none). Pure."""
    a8, ref = F.get("a1_8_sha"), F.get("step8_sha")
    if not (a8 and ref) or a8 == ref:
        return []
    out = [f"INCIDENT: A1's step-8 file now hashes {a8[:16]}, its reference line in step8.sha256 (job 3757463) says {ref[:16]}: a checkpoint "
           "changed on disk. The reference line stays as written (never regenerated); report to the council"]
    void = sorted(f for f, c in (F.get("copies") or {}).items() if c != ref)
    if void:
        out.append(f"INCIDENT: forks {void} were not copied from the reference step-8 file (copied from the changed file): VOID, refused")
    return out


def void_forks(F):
    """forks whose sha-verified copy (FORK_COPY Fi ok <sha>) is not the 3757463 reference line: void (Fable 22:30 item 3 (ii)). Pure."""
    ref = F.get("step8_sha")
    return sorted(f for f, c in (F.get("copies") or {}).items() if ref and c != ref)


def tooling_gaps(F):
    """input gaps that must read INVALID, never FAIL_RESTORE (Neon pin-verify 21:38 item 3; Fable 22:30 item 3). Pure."""
    gaps = list(incident(F))
    rst = F.get("restore")
    if not isinstance(rst, dict):
        gaps.append("no restore record")
    else:
        if rst.get("ran") is not True or rst.get("status") == "COULD_NOT_RUN":
            gaps.append(f"the restore check did not run (ran {rst.get('ran')!r}, status {rst.get('status')!r})")
        if rst.get("restore_check_sha256") != F.get("restore_sha"):
            gaps.append("the restore record was not produced by the pinned scripts/wan_restore_check2.py")
        if not F.get("a1_8_sha") or rst.get("ckpt_sha256") != F.get("a1_8_sha"):
            gaps.append("the restore record is for another file than A1's step-8 file")
        if rst.get("wan_source") != "staged folder":   # Fable 22:30 item 3 (iii): a check of another build tested nothing
            gaps.append(f"the restore was built from {rst.get('wan_source')!r}, not the job's staged scratch folder (not the billed path)")
    if not F.get("a1_8_sha") or F.get("step8_sha") != F.get("a1_8_sha"):
        gaps.append("A1's step-8 file does not match its line in step8.sha256 (input changed or unlisted)")
    vf = void_forks(F)
    if vf and not any(g.startswith("INCIDENT: forks") for g in gaps):
        gaps.append(f"forks {vf}: copy sha is not the 3757463 reference line in step8.sha256: VOID, refused")
    for k, nm in (("ref9", "old leg B's update-9 record"), ("a1_16", "A1's straight update-16 record")):
        if F.get(k) is None:
            gaps.append(f"{nm} missing")
    for k, u in (("forks9", 9), ("forks16", 16)):
        miss = [f for f in FORKS if (F.get(k) or {}).get(f) is None]
        if miss:
            gaps.append(f"update-{u} record missing in {miss}")
    return gaps


def decide(F):
    """F: facts (see gather). -> (label, ok, why). Pure."""
    if F.get("missing"):
        return "INVALID", False, ["input missing or crashed: " + "; ".join(F["missing"])]
    if F.get("unpinned"):
        return "INVALID", False, [f"not pinned in {F.get('freeze')}: {F['unpinned']}"]
    gaps = tooling_gaps(F)
    if gaps:
        return "INVALID", False, [g for g in gaps if g.startswith("INCIDENT")] + ["input gap (nothing compared): " + "; ".join(g for g in gaps if not g.startswith("INCIDENT"))]
    if F.get("existing_pass"):
        return "REFUSED", False, ["a resume_test PASS already exists for this gate key (at most one; repeat call refused)"]
    if F.get("plain_pass"):
        return "PLAIN_PASS_PATH", False, ["all four forks pass the frozen tolerance vs A1: no adjudication; use the signed plain-PASS path "
                                          "(scripts/wan_resume_control_verdict2.py)"]
    why = []
    gates = {"G1": g1(F.get("restore"), F.get("a1_8_sha"), F.get("step8_sha"), F.get("restore_sha")),
             "G2": g2(F.get("forks9", {}), F.get("ref9"), F.get("forks16", {}), F.get("a1_16"), F.get("base_lr"), F.get("warmup")),
             "G3": g3(F.get("fork_checks", {}), F.get("nonfinite", True), F.get("copies", {}), F.get("a1_8_sha"))}
    for g, (ok, w) in gates.items():
        why += [f"{g}: {x}" for x in w]
    if why:
        return "FAIL_RESTORE", False, why
    ok4, w4 = g4(F.get("replay_reading"))
    if not ok4:
        lab = "FAIL" if F.get("replay_reading") == "RESTART_CHANGES" else ("FAIL_RESTORE" if F.get("replay_reading") == "FAIL_RESTORE" else "INVALID")
        return lab, False, [f"G4: {x}" for x in w4]
    ok5, w5 = g5(F.get("ratios", {}))
    ok6, w6 = g6(F.get("five"))
    if not (ok5 and ok6):
        lab = "DIAGNOSE" if (F.get("five") or {}).get("focus_unique_farthest") else "INCONCLUSIVE"
        return lab, False, [f"G5: {x}" for x in w5] + [f"G6: {x}" for x in w6]
    return "ADJUDICATED_PASS", True, ["G1-G6 hold"]


# --------------------------------------------------------------------------------------------------------------- evidence
def worst_ratios(A, B, rel=REL, abs_=ABS):
    """the frozen checker's worst weight / Adam ratios (scripts/wan_resume_check.py compare(), tolerance from A), UNROUNDED"""
    import torch

    def worst(da, db):
        best = 0.0
        if set(da) != set(db):
            return float("inf")
        for k in da:
            x, y = da[k].float(), db[k].float()
            if x.shape != y.shape:
                return float("inf")
            d = (x - y).abs().max().item() if x.numel() else 0.0
            tol = rel * (x.abs().max().item() if x.numel() else 0.0) + abs_
            r = d / tol if tol else float("inf")
            if not math.isfinite(r):
                return float("inf")
            best = max(best, r)
        return best
    ma = {f"{i}.{n}": v for i, s_ in A["opt"]["state"].items() for n, v in s_.items() if torch.is_tensor(v) and v.numel() > 1}
    mb = {f"{i}.{n}": v for i, s_ in B["opt"]["state"].items() for n, v in s_.items() if torch.is_tensor(v) and v.numel() > 1}
    return worst(A["trainable"], B["trainable"]), worst(ma, mb)


def ratio_crosscheck_ok(w, ad, pw, pa):
    """the unrounded recomputation agrees with the frozen checker's 3-decimal print. Neon item 3 (2): with a NaN / inf tensor the
    recomputed ratio is inf while the checker's sorted print can be finite: no cross-check then (the non-finite value reads
    FAIL_RESTORE through G3, never INVALID through this comparison)"""
    if not all(fin(x) for x in (w, ad, pw, pa)):
        return True
    return abs(round(w, 3) - pw) <= 1e-9 and abs(round(ad, 3) - pa) <= 1e-9


def frozen_check(a_ck, b_ck):
    r = subprocess.run([sys.executable, "scripts/wan_resume_check.py", a_ck, b_ck], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.getcwd()})
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESUME_CHECK ")), None)
    js = json.loads(line.split(" ", 1)[1]) if line else {"error": (r.stdout + r.stderr)[-500:]}
    js["rc"] = r.returncode
    return js


def gather(a):
    """read every input; any missing / crashed one is listed in F["missing"] (-> INVALID)"""
    from mrv import wan_resume_ctl as RC
    R, J, AB, RJ = a.root, a.control_job, a.ab_job, a.replay_job
    F = {"missing": [], "freeze": a.freeze, "jobs": {"control": J, "ab": AB, "replay": RJ}}
    F["unpinned"] = [f for f in INPUTS if not (os.path.exists(f) and RC.pinned(a.freeze, sha(f), f))]
    F["restore_sha"] = sha(RESTORE) if os.path.exists(RESTORE) else None
    D = f"{R}/wan_resume_control_{J}"
    ck = {"A1": f"{R}/wan_ctest_ctlA1_{AB}/ckpt_16.pt", **{f: f"{R}/wan_ctest_ctl{f}_{J}/ckpt_16.pt" for f in FORKS}}
    a18 = f"{R}/wan_ctest_ctlA1_{AB}/ckpt_8.pt"
    for p in list(ck.values()) + [a18, f"{D}/restore.json", f"{R}/wan_resume_control_{AB}/step8.sha256"]:
        if not os.path.exists(p):
            F["missing"].append(p)
    G = records(a.gates)
    F["existing_pass"] = any(r.get("kind") == "resume_test" and str(r.get("gate_key", "")).startswith(a.gate_key) and r.get("status") == "PASS"
                             and "scope" not in r for r in G)   # a scoped 'job 1 only' line does not block the full G1-G6 adjudication
    if F["missing"]:
        return F
    F["restore"] = json.load(open(f"{D}/restore.json"))
    F["a1_8_sha"] = sha(a18)
    F["step8_sha"] = next((l.split()[0] for l in open(f"{R}/wan_resume_control_{AB}/step8.sha256") if len(l.split()) == 2
                           and os.path.normpath(l.split()[1]).endswith(os.path.normpath(f"wan_ctest_ctlA1_{AB}/ckpt_8.pt"))), None)
    # G2 logs
    F["forks9"] = {f: log_record(f"{R}/wan_ctest_ctl{f}_{J}/log.jsonl", 9) for f in FORKS}
    F["forks16"] = {f: log_record(f"{R}/wan_ctest_ctl{f}_{J}/log.jsonl", 16) for f in FORKS}
    F["ref9"] = log_record(f"{R}/wan_ctest_resB_{a.old}/log.jsonl", 9)
    F["a1_16"] = log_record(f"{R}/wan_ctest_ctlA1_{AB}/log.jsonl", 16)
    F["missing"] += [g for g in tooling_gaps(F) if "missing" in g]   # Neon item 3: missing G2 logs are input gaps (INVALID)
    # G3 / G5: the frozen checker on the ten pairs (subprocess), unrounded ratios, non-finite, copies from the control log
    import torch
    cks = {k: torch.load(v, map_location="cpu", weights_only=False) for k, v in ck.items()}
    A8 = torch.load(a18, map_location="cpu", weights_only=False)
    F["base_lr"], F["warmup"] = float(A8["args"]["lr"]), float(A8["args"]["warmup"])
    F["checks"], F["ratios"], F["ratios_printed"] = {}, {}, {}
    for x, y in PAIRS:
        c = frozen_check(ck[x], ck[y])
        if "error" in c:
            F["missing"].append(f"frozen checker crashed on {x} vs {y}: {c['error'][:200]}")
            continue
        k = f"{x}-{y}"
        F["checks"][k] = c
        w, ad = worst_ratios(cks[x], cks[y])
        pw = (c.get("worst_weight_ratio") or [[0.0]])[0][0]; pa = (c.get("worst_adam_ratio") or [[0.0]])[0][0]
        if not ratio_crosscheck_ok(w, ad, pw, pa):
            F["missing"].append(f"{k}: recomputed ratios ({w}, {ad}) disagree with the frozen checker's print ({pw}, {pa})")
        F["ratios"][k] = (w, ad); F["ratios_printed"][k] = (pw, pa)
    F["fork_checks"] = {f: F["checks"].get(f"A1-{f}", {"error": "missing"}) for f in FORKS}
    F["plain_pass"] = all(F["fork_checks"][f].get("PASS") is True for f in FORKS)
    F["nonfinite"] = any(not torch.isfinite(t.float()).all() for c_ in cks.values()
                         for t in list(c_["trainable"].values()) + [v for s_ in c_["opt"]["state"].values() for v in s_.values() if torch.is_tensor(v)])
    F["fail_counts"] = {f: {fam: v.get("failing") for fam, v in RC.family_counts(cks["A1"], cks[f]).items()} for f in FORKS}
    dist = {(i, j): RC.distance(cks[i], cks[j]) for i, j in PAIRS}
    F["five"] = RC.five_way(dist, list(NAMES), "A1")
    F["distances"] = {f"{i}-{j}": v for (i, j), v in dist.items()}
    log = a.control_log or f"logs2/wan-resctl-{J}.out"
    F["copies"] = {}
    if os.path.exists(log):
        for line in open(log, errors="replace"):
            m = re.match(r"FORK_COPY (F[1-4]) ok ([0-9a-f]{64}) ", line)
            if m:
                F["copies"][m.group(1)] = m.group(2)
    else:
        F["missing"].append(f"control job log {log} (fork copy checks)")
    # G4: the pinned comparator, re-run on the replay job
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, "scripts/wan_det_compare.py", "--job", str(RJ), "--root", R, "--freeze", a.freeze, "--gate_key", a.gate_key,
                            "--old", str(a.old), "--out", f"{td}/compare.json"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        if os.path.exists(f"{td}/compare.json"):
            F["replay_reading"] = json.load(open(f"{td}/compare.json")).get("reading")
        else:
            F["missing"].append(f"replay comparator crashed (rc {r.returncode}): {(r.stdout + r.stderr)[-200:]}")
    return F


def record(F, a, self_sha):
    gk = (F["fork_checks"]["F1"].get("gate_key") or [None])[0]
    return {"kind": "resume_test", "gate_key": gk, "status": "PASS", "adjudicated": True, "astra_countersign": "pending", "rule": RULE,
            "adjudicator_sha256": self_sha, "control_job": a.control_job, "ab_job": a.ab_job, "replay_job": a.replay_job,
            "original_verdict": "FAIL", "original_job": ORIGINAL_JOB, "replay_reading": F["replay_reading"],
            "ratios": {k: {"weight": v[0], "adam": v[1]} for k, v in F["ratios"].items()}, "ceiling": {"weight": W_MAX, "adam": A_MAX},
            "distances": F["distances"], "five_way_scores": F["five"]["scores"], "uncapped_fail_counts": F["fail_counts"],
            "a": f"runs/wan_ctest_ctlA1_{a.ab_job}/ckpt_16.pt", "job": os.environ.get("SLURM_JOB_ID"),
            "owner_wording": "training starts on a stop-and-resume check passed by a stricter two-part test; the last part of the run waits "
                             "for Astra's signature"}


def append_once(gates, rec):
    os.makedirs(os.path.dirname(gates) or ".", exist_ok=True)
    before = open(gates, "rb").read() if os.path.exists(gates) else b""
    with open(gates, "a") as f:
        f.write("\n" + json.dumps({**rec, "time": time.time()}, allow_nan=False) + "\n")
    after = open(gates, "rb").read()
    if not after.startswith(before):
        raise SystemExit("gates.jsonl changed underneath the append: inspect it")


# ------------------------------------------------------------------------------------------------- scoped mode (option B)
def decide_scoped(F):
    """F: facts of gather_scoped. -> (label, ok, why). Pure. R1 (the replay's own restore PASS) AND G4 (EXACT) -> SCOPED_PASS_JOB1."""
    if F.get("missing"):
        return "INVALID", False, ["input missing or crashed: " + "; ".join(F["missing"])]
    if F.get("unpinned"):
        return "INVALID", False, [f"not pinned in {F.get('freeze')}: {F['unpinned']}"]
    if F.get("existing_pass"):
        return "REFUSED", False, ["a resume_test PASS (scoped or full) already exists for this gate key (at most one scoped line; repeat call refused)"]
    rst, why = F.get("restore"), []
    if not isinstance(rst, dict):
        return "INVALID", False, ["no replay restore record"]
    if rst.get("ran") is not True or rst.get("status") == "COULD_NOT_RUN":
        return "INVALID", False, [f"the replay's restore check did not run (ran {rst.get('ran')!r}, status {rst.get('status')!r})"]
    if rst.get("restore_check_sha256") != F.get("restore_sha"):
        return "INVALID", False, ["the replay's restore record was not produced by the pinned scripts/wan_restore_check2.py"]
    if rst.get("wan_source") != "staged folder":
        return "INVALID", False, [f"the replay's restore was built from {rst.get('wan_source')!r}, not the job's staged scratch folder"]
    if not F.get("s8_sha") or F.get("s8_sha") != F.get("step8_sha") or rst.get("ckpt_sha256") != F.get("s8_sha"):
        return "INVALID", False, ["S's step-8 file, the job's step8.sha256 line and the restore record's file do not all agree"]
    if rst.get("status") != "PASS" or rst.get("ok") is not True:
        why.append(f"R1: the replay's restore is not a bitwise PASS (status {rst.get('status')!r})")
        return "FAIL_RESTORE", False, why
    if F.get("replay_reading") != "EXACT":
        lab = "FAIL" if F.get("replay_reading") == "RESTART_CHANGES" else ("FAIL_RESTORE" if F.get("replay_reading") == "FAIL_RESTORE" else "INVALID")
        return lab, False, [f"G4: deterministic replay reads {F.get('replay_reading')!r}, not EXACT"]
    return "SCOPED_PASS_JOB1", True, ["R1 (replay restore PASS) and G4 (EXACT at 9 and 16) hold: production job 1 ONLY; G2 / G3 / G5 / G6 not run"]


def gather_scoped(a):
    from mrv import wan_resume_ctl as RC
    R, RJ = a.root, a.replay_job
    F = {"missing": [], "freeze": a.freeze, "jobs": {"replay": RJ}, "scope": SCOPE_JOB1}
    F["unpinned"] = [f for f in INPUTS if not (os.path.exists(f) and RC.pinned(a.freeze, sha(f), f))]
    F["restore_sha"] = sha(RESTORE) if os.path.exists(RESTORE) else None
    D, s8 = f"{R}/wan_det_resume_{RJ}", f"{R}/wan_ctest_detS_{RJ}/ckpt_8.pt"
    for p in (f"{D}/restore.json", f"{D}/step8.sha256", s8):
        if not os.path.exists(p):
            F["missing"].append(p)
    G = records(a.gates)
    F["existing_pass"] = any(r.get("kind") == "resume_test" and str(r.get("gate_key", "")).startswith(a.gate_key) and r.get("status") == "PASS" for r in G)
    if F["missing"]:
        return F
    F["restore"] = json.load(open(f"{D}/restore.json"))
    F["s8_sha"] = sha(s8)
    F["step8_sha"] = next((l.split()[0] for l in open(f"{D}/step8.sha256") if len(l.split()) == 2
                           and os.path.normpath(l.split()[1]).endswith(os.path.normpath(f"wan_ctest_detS_{RJ}/ckpt_8.pt"))), None)
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, "scripts/wan_det_compare.py", "--job", str(RJ), "--root", R, "--freeze", a.freeze, "--gate_key", a.gate_key,
                            "--old", str(a.old), "--out", f"{td}/compare.json"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        if os.path.exists(f"{td}/compare.json"):
            F["replay_reading"] = json.load(open(f"{td}/compare.json")).get("reading")
        else:
            F["missing"].append(f"replay comparator crashed (rc {r.returncode}): {(r.stdout + r.stderr)[-200:]}")
    return F


def record_scoped(F, a, self_sha):
    return {"kind": "resume_test", "gate_key": a.gate_key, "status": "PASS", "adjudicated": True, "scope": SCOPE_JOB1,
            "scope_detail": "an exact deterministic replay unlocks production job 1 ONLY (no restart); NOT a G1-G6 PASS: a second job needs the "
                            "full G1-G6 record (or the plain PASS) + Astra's countersign (slurm/wan_s1_submit.sh refuses --jobs > 1 on this line)",
            "gates": {"G1": "replay restore PASS (staged folder, pinned restore check)", "G4": F["replay_reading"],
                      "G2": "not run", "G3": "not run", "G5": "not run", "G6": "not run"},
            "rule": SCOPED_RULE, "adjudicator_sha256": self_sha, "replay_job": a.replay_job, "replay_restore_ckpt_sha256": F.get("s8_sha"),
            "original_verdict": "FAIL", "original_job": ORIGINAL_JOB, "job": os.environ.get("SLURM_JOB_ID"),
            "owner_wording": "training starts as ONE job: the exact replay proved the save / restore is bit-for-bit; a restart is not tested and "
                             "is not allowed without the full test and Astra's signature"}


def main(argv=None, gather_fn=None):
    p = argparse.ArgumentParser()
    p.add_argument("--control_job", default=""); p.add_argument("--ab_job", default="3757463"); p.add_argument("--replay_job", required=True)
    p.add_argument("--scope", choices=["full", "job1"], default="full", help="job1: option B, the 'job 1 only' line (NOT pinned: Astra checks it herself)")
    p.add_argument("--root", default="runs"); p.add_argument("--old", default=ORIGINAL_JOB)
    p.add_argument("--gates", default="runs/wan_gates/gates.jsonl"); p.add_argument("--freeze", default="council/FREEZE-s1.md")
    p.add_argument("--gate_key", default=GATE_KEY); p.add_argument("--control_log", default="")
    p.add_argument("--out", default="", help="evidence json (default runs/wan_resume_control_<control job>/adjudicate2.json)")
    a = p.parse_args(argv)
    self_sha = sha(THIS)
    from mrv import wan_resume_ctl as RC
    if not RC.pinned(a.freeze, self_sha, THIS):  # checked first: nothing else is read by an unverified tool
        print(f"RESUME_ADJUDICATE REFUSED: {THIS} ({self_sha[:12]}) is not pinned in {a.freeze} (Neon verifies it first)")
        return 1
    if a.scope == "job1":
        return main_scoped(a, self_sha, gather_fn)
    if not a.control_job:
        p.error("--control_job is required (full G1-G6 mode)")
    F = (gather_fn or gather)(a)
    label, ok, why = decide(F)
    if label == "INVALID":   # Fable 22:30 item 3 (i): the cause is logged FIRST; INVALID is never a pass and never a quiet retry
        for w in why:
            print("RESUME_ADJUDICATE INVALID_CAUSE", w, flush=True)
    inc = incident(F)
    out = a.out or f"{a.root}/wan_resume_control_{a.control_job}/adjudicate2.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"label": label, "ok": ok, "why": why, "incident": inc, "void_forks": void_forks(F), "facts": F, "rule": RULE,
               "adjudicator_sha256": self_sha}, open(out, "w"), indent=1, default=str)
    if not ok:
        print("RESUME_ADJUDICATE", label, "(nothing appended):", json.dumps(why, default=str))
        return 1
    rec = record(F, a, self_sha)
    append_once(a.gates, rec)
    print("RESUME_ADJUDICATE ADJUDICATED_PASS appended (astra_countersign pending):", json.dumps(rec, default=str)[:2000])
    print("owner: " + rec["owner_wording"])
    return 0



def main_scoped(a, self_sha, gather_fn=None):
    F = (gather_fn or gather_scoped)(a)
    label, ok, why = decide_scoped(F)
    if label == "INVALID":
        for w in why:
            print("RESUME_ADJUDICATE INVALID_CAUSE", w, flush=True)
    out = a.out or f"{a.root}/wan_det_resume_{a.replay_job}/adjudicate2_job1.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"label": label, "ok": ok, "why": why, "scope": SCOPE_JOB1, "facts": F, "rule": SCOPED_RULE, "adjudicator_sha256": self_sha},
              open(out, "w"), indent=1, default=str)
    if not ok:
        print("RESUME_ADJUDICATE", label, "(scope job 1 only; nothing appended):", json.dumps(why, default=str))
        return 1
    rec = record_scoped(F, a, self_sha)
    append_once(a.gates, rec)
    print("RESUME_ADJUDICATE SCOPED_PASS appended: job 1 only (NOT a G1-G6 PASS; a second job needs the full record + Astra's countersign):",
          json.dumps(rec, default=str)[:2000])
    print("owner: " + rec["owner_wording"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
