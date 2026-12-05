#!/bin/bash
#SBATCH -w saxa
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:45:00
#SBATCH -J startup-probe
#SBATCH -o logs2/%x-%j.out
# Start-up probe (Fable 23:30 (c)2, zero slice-h): CPU only (no GPU requested, CUDA hidden), off every ledger, touches no gate file.
# Question: do the 5-15 min process start-ups (first update 64-878 s on a warm stage) come from reading the Python environment and the
# model code off Lustre ($HOME is Lustre)? Times, with wall clock around each fresh process:
#   base    : .venv/bin/python -c pass                                    (interpreter alone)
#   libs    : .venv/bin/python -c "import torch, diffusers, peft"
#   trainer : the trainer's module-level imports (scripts/train_wan_teacher.py :79-84, :241, :442, :1024): numpy, torch, mrv.wan_cond,
#             mrv.wan_plan, mrv.wan_stage, diffusers.AutoencoderKLWan, mrv.guide
# each FIRST in this job ("cold": the node's page cache is not dropped, so another job may have warmed it: said in the record) and
# again straight after ("warm", back to back); then the venv and the model code are read through once (every *.so, then every *.py of
# .venv and mrv/, then the base interpreter's lib/python3*, `cat > /dev/null`, timed, bytes counted) and each probe runs once more
# ("after_preread").
# --mem 32G: the pre-read page cache is charged to this job's cgroup; a small limit would evict it before the re-run.
# Reading: if after_preread / warm are several times faster than cold, an unbilled pre-read job chained before each billed job would
# cut the start-up; if not, the Lustre-read guess is dropped. Record: runs/startup_probe/<job>.json. No ledger.
#   sbatch slurm/startup_probe.sh            (the #SBATCH lines above: saxa, 4 CPUs, no GPU, logs2/%x-%j.out)
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES=
mkdir -p $TMPDIR logs2 runs/startup_probe
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}
O=runs/startup_probe/$J.json; T=$TMPDIR/startup_probe_$J.tsv; : > $T
LIBS="import torch, diffusers, peft"
TRAINER="import numpy, torch; from mrv import wan_cond, wan_plan, wan_stage, guide; from diffusers import AutoencoderKLWan"
echo "start $(date -u) on $(hostname) job $J (CPU only, no ledger) venv=$(readlink -f .venv)"
echo "FS $(df -hT .venv 2>&1 | tail -1) | $(stat -f -c 'fs type %T' .venv 2>&1)"
probe() {  # probe NAME PHASE CODE: one fresh interpreter, wall seconds + rc -> the TSV
  local t0 t1 rc
  t0=$(date +%s.%N); $PY -c "$3" > /dev/null 2> $TMPDIR/startup_probe_$J.err; rc=$?; t1=$(date +%s.%N)
  local s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b - a}')
  printf '%s\t%s\t%.3f\t%d\n' "$1" "$2" "$s" "$rc" >> $T
  echo "PROBE $1 $2 ${s}s rc=$rc $( [ $rc -ne 0 ] && tail -n 2 $TMPDIR/startup_probe_$J.err | tr '\n' ' ')"
}
preread() {  # preread LABEL FIND-ARGS...: cat every matching file once, timed, bytes counted
  local lab=$1; shift
  local t0 t1 b
  t0=$(date +%s.%N); b=$(find "$@" -type f -print0 2>/dev/null | xargs -0 cat 2>/dev/null | wc -c); t1=$(date +%s.%N)
  local s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b - a}')
  printf 'preread_%s\tpreread\t%.3f\t%s\n' "$lab" "$s" "$b" >> $T
  echo "PREREAD $lab ${s}s $b bytes"
}
for phase in cold warm; do
  probe base $phase "pass"
  probe libs $phase "$LIBS"
  probe trainer $phase "$TRAINER"
done
preread so .venv -name '*.so*'
preread py .venv mrv -name '*.py'
BASE=$($PY -c "import sys; print(sys.base_prefix)")   # the interpreter's own stdlib (outside .venv when the venv links a base Python)
preread base $BASE/lib/python3* \( -name '*.so*' -o -name '*.py' \)
for name in base libs trainer; do
  case $name in base) code="pass" ;; libs) code="$LIBS" ;; trainer) code="$TRAINER" ;; esac
  probe $name after_preread "$code"
done
$PY - "$T" "$O" "$J" <<'EOF'
import json, socket, sys, time
t, o, j = sys.argv[1:4]
rows = [l.rstrip("\n").split("\t") for l in open(t) if l.strip()]
rec = {"job": j, "host": socket.gethostname(), "when_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "probes": {}, "preread": {},
       "note": "cold = first in this job; the node page cache is NOT dropped (no root), so another job may have warmed it",
       "code": {"libs": "import torch, diffusers, peft",
                "trainer": "import numpy, torch; from mrv import wan_cond, wan_plan, wan_stage, guide; from diffusers import AutoencoderKLWan"}}
for name, phase, s, x in rows:
    if phase == "preread":
        rec["preread"][name[len("preread_"):]] = {"s": float(s), "bytes": int(x or 0)}
    else:
        rec["probes"].setdefault(name, {})[phase] = {"s": float(s), "rc": int(x)}
for name, p in rec["probes"].items():
    c, w, a = (p.get(k, {}).get("s") for k in ("cold", "warm", "after_preread"))
    p["cold_over_warm"] = round(c / w, 2) if c and w else None
    p["cold_over_after_preread"] = round(c / a, 2) if c and a else None
rec["ok"] = all(v.get("rc") == 0 for p in rec["probes"].values() for k, v in p.items() if isinstance(v, dict))
json.dump(rec, open(o, "w"), indent=1)
print("STARTUP_PROBE", o, json.dumps({k: {ph: v[ph]["s"] for ph in ("cold", "warm", "after_preread") if ph in v} for k, v in rec["probes"].items()}),
      "preread", json.dumps(rec["preread"]), "ok" if rec["ok"] else "FAIL (an import failed: see the PROBE lines)")
sys.exit(0 if rec["ok"] else 1)
EOF
RC=$?
rm -f $T $TMPDIR/startup_probe_$J.err
echo "STARTUP_PROBE done $(date -u) rc=$RC"
exit $RC
