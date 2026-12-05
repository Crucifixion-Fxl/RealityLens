#!/bin/bash
#SBATCH --time=1:00:00
#SBATCH --signal=B:USR1@120
export MRV_ALLOC_T0=$(date +%s.%N)
# ===== HARD CAP: 1.0 slice-h = the --time=1:00:00 above (Neon 21:30: now enforced by Slurm, and re-checked at start: a command-line
# ===== --time above 1:00:00 is refused unbilled). GATE (Fable 22:30 item 1): the FIRST configuration (16:2:shared) priced at speed 1.0
# ===== from the rehearsal record must be <= 50 min billed, else the job refuses unbilled; no speed ratio. Every later layout reads the
# ===== job's own clock first (elapsed + 1.15 x its priced time x measured / priced so far <= 54 min) else SKIPPED_FOR_TIME (a result).
# S2 full-cycle timing in an idle slice (council/review-20261128-1730-astra.md, -1730-fable.md, -1630-swap-*.md; Fable-approved). The
# cycle now runs the REAL S2 losses (mrv/wan_dmd.py: DMD generator, flow-matching critic) on REAL S1 windows (--data real: 2 train
# drives read from Lustre, every opened file hashed against $MANIFEST, pre-assembled before timing); Astra 17:30's precondition also
# needs the Neon-verified CPU cycle (slurm/wan_s2_cpu_cycle.sh PASS) before billed use, Fable 21:30 (a)3. The S2 ledger ONLY (runs/wan_s2_ledger.jsonl,
# one outer heartbeat, kind alloc_s2_timing), NEVER ahead of an S1 job that is verified and ready.
# Weights do not matter for cost: the overfit checkpoint (runs/wan_ctest_overfit_3757187/ckpt.pt). Converged settings, passed
# explicitly: 5 scored planes, 4 substeps (1.0 / 0.857 / 0.667 / 0.4), ONE exit per window shared by its planes, stop at the exit,
# clean cache commit (t 0), 5 FRESH critic updates per generator update, real-score guidance 1.0 (one cond forward), hybrid inputs.
# ONE Python process (Wan built once; Neon S1 / Fable (a)4), configurations in decisive order, the JSON rewritten after every layout:
#   CONFIGS (default) 16:2:shared, 16:2:shared:cf0, 16:2:shared:nb, 8:2:shared, 16:0:shared, 16:0:separate, 8:2:separate
#   (global_batch:lead_in:roles[:nb|:cf0]; lead-in 2 = council 16:39 Q4 mean from update 250; the decisive 16:2:shared first; ':cf0' =
#   the ONE OPTIONAL --critic_fresh 0 row right after it (guard 23:30 M5 / Fable 22:30 (c)2: a METHOD change, priced only, recorded
#   apart as 'shared_cf0', never the S2 decision; priced as the plain method = an upper bound, so the clock check may skip it);
#   ':nb' = the OPTIONAL batched gradient-free critic rollouts (Fable 22:30 (c)1; same samples / loss; the plan's method stays the
#   default) after that; the separate
#   layouts LAST (they decide nothing about the price; each has a shared twin at the same batch + lead-in: Neon M1). Warm-up = ONE
#   window per layout (WARM_WINDOWS=1, Fable 22:30), then REPS=2 timed cycles; every row logs the exits it drew.
# then scripts/wan_s2_forecast.py (reading rule fixed before any number: +-10 % UNRESOLVED, overhead 1.5 h, no lead-in price never
# PASS) -> forecast.json. Per part: seconds per generator update + peak allocated / reserved GB (scripts/wan_s2_step_timing.py).
# Before the heartbeat (all unbilled, exit 2): the FREEZE pin check (guard 23:30 M3: this script and every helper of
# scripts/wan_s2_dryrun.py HELPERS must be pinned in council/FREEZE-s1.md with their current sha256); the time-limit check; the dry-run record (Fable 18:30 rule: runs/dryrun/<sha256 of this
# script>.json matching this script and every helper, made OFF-LEDGER on rehearsal hardware); a recent passing CPU test record for
# the current files (runs/tests/<key>.json from slurm/wan_cpu_tests.sh: the suites never run inside this allocation); the wall
# forecast from the rehearsal record (scripts/wan_s2_wall_forecast.py: stage-in + model load + scaled cycles, assumptions printed;
# > 50 min or not computable -> refuse); sweep, exists, >= 150 GB free.
# Exit: 0 = every configuration ran or was SKIPPED_FOR_TIME (OOM / skipped layouts are results); 2 = refused unbilled; 3 = staging failed or the forecast had no usable
# record; 4 = a layout errored / failed its gradient check (timing exit 4); 143 = stopped at the time limit (finished layouts kept).
# Stage (council/shm-r1-fable.md C1-C5, mrv.wan_scratch): only the Wan folder (the 2 data drives are read + hashed in place), staged to
# /disk/scratch/$USER/mrv_stage_<job> with the frozen staging code; exact cleanup; folder + receipt printed after every process.
# REHEARSAL=1 (off-ledger, no heartbeat; refuses unless the GPU is a 2080 Ti, an A6000 or an h200 1g slice: never 3g / full H200):
#   sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G -J wan-s2dry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_s2_timing.sh
#   (on a 1g slice the "separate" layout is listed NOT_REHEARSED (rule (ii)); on an A6000 both layouts run)
# CPU tests first (no GPU):   sbatch --cpus-per-task=4 --mem=32G -J wan-cput -o logs2/%x-%j.out slurm/wan_cpu_tests.sh
# Real run (S2 ledger):       sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=64G -J wan-s2t -o logs2/%x-%j.out slurm/wan_s2_timing.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}; LEDGER=runs/wan_s2_ledger.jsonl
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}; CKPT=${CKPT:-runs/wan_ctest_overfit_3757187/ckpt.pt}
REHEARSAL=${REHEARSAL:-0}
CONFIGS=${CONFIGS:-16:2:shared,16:2:shared:cf0,16:2:shared:nb,8:2:shared,16:0:shared,16:0:separate,8:2:separate}; REPS=${REPS:-2}; WARM=${WARM:-0}; WARM_WINDOWS=${WARM_WINDOWS:-1}
DEADLINE_MIN=54   # later layouts must be priced to end by here (6 min kept for the forecast + cleanup)
CAP_MIN=50
STAGE=$($PY -m mrv.wan_scratch path $J)   # C1
O=runs/wan_s2_timing_$J
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
[ -s "$CKPT" ] || { echo "checkpoint $CKPT missing"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
sha256sum slurm/wan_s2_timing.sh scripts/wan_s2_step_timing.py mrv/wan_dmd.py mrv/wan_s2data.py scripts/wan_s2_forecast.py scripts/wan_s2_wall_forecast.py scripts/wan_s2_dryrun.py \
          scripts/wan_test_record.py mrv/wan_causal.py mrv/wan_scratch.py $CKPT
if [ "$REHEARSAL" = 1 ]; then  # off-ledger: no heartbeat, tiny settings on the real model, rehearsal hardware only
  echo "S2 REHEARSAL start $(date -u) on $(hostname) job $J stage=$STAGE (off-ledger)"
  $PY scripts/wan_s2_dryrun.py --gpu_check || { echo "S2 REHEARSAL refused: not rehearsal hardware (2080 Ti / A6000 / h200 1g only; Fable 18:30 rule)"; exit 2; }
  trap '$PY -m mrv.wan_scratch rm "$STAGE"' EXIT
  $PY scripts/wan_s2_dryrun.py --make --stage $STAGE --manifest $MANIFEST --ckpt $CKPT; RC=$?
  echo "S2 REHEARSAL done $(date -u) rc=$RC"; exit $RC
fi
# guard 23:30 M3: the 18:30 rule's "pinned hashes" for S2: this script itself and every helper (= scripts/wan_s2_dryrun.py HELPERS)
for f in slurm/wan_s2_timing.sh scripts/wan_s2_step_timing.py scripts/wan_s2_forecast.py scripts/wan_s2_wall_forecast.py scripts/wan_s2_dryrun.py \
         mrv/wan_causal.py mrv/wan_scratch.py scripts/wan_tests.py scripts/wan_tests_r2.py slurm/wan_cpu_tests.sh scripts/wan_test_record.py mrv/wan_hw.py \
         mrv/wan_dmd.py mrv/wan_s2data.py; do
  grep -q "$(sha256sum $f | cut -d' ' -f1)  $f" council/FREEZE-s1.md || { echo "S2_TIMING refused (unbilled): $f not pinned in council/FREEZE-s1.md"; exit 2; }
done
TL=$(squeue -h -j $J -o %l 2>/dev/null)   # the hard cap even if --time was overridden on the command line
$PY -c "import sys; t = sys.argv[1]; d, _, h = t.rpartition('-'); p = [int(x) for x in h.split(':')]; p = [0] * (3 - len(p)) + p
s = (int(d) if d else 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2]; sys.exit(0 if 0 < s <= 3600 else 1)" "$TL" \
  || { echo "S2_TIMING refused (unbilled): job time limit '$TL' is not <= 1:00:00 (the 1.0 slice-h hard cap)"; exit 2; }
$PY scripts/wan_s2_dryrun.py --check || { echo "S2_TIMING refused (unbilled): no matching off-ledger dry-run record (run REHEARSAL=1 first)"; exit 2; }
$PY scripts/wan_test_record.py check || { echo "S2_TIMING refused (unbilled): no recent passing CPU test record (run slurm/wan_cpu_tests.sh first)"; exit 2; }
mkdir -p $O
DRY=runs/dryrun/$(sha256sum slurm/wan_s2_timing.sh | cut -d' ' -f1).json
$PY scripts/wan_s2_wall_forecast.py --rehearsal $DRY --configs "$CONFIGS" --reps $REPS --warm $WARM --warm_windows $WARM_WINDOWS --planes 5 --substeps 1000,857,667,400 \
    --stop_at_exit 1 --real_passes 1 --critic_steps 5 --micro 1 --cap_min $CAP_MIN --out $O/wall_forecast.json \
  || { echo "S2_TIMING refused (unbilled): the FIRST configuration is above $CAP_MIN min billed at speed 1.0 or cannot be computed (see above / $O/wall_forecast.json)"; exit 2; }
echo "start $(date -u) on $(hostname) S2 timing ckpt=$CKPT stage=$STAGE ledger=$LEDGER configs=$CONFIGS reps=$REPS warm=$WARM"
$PY -m mrv.wan_scratch sweep                                                     # C2
[ -e "$STAGE" ] && { echo "$STAGE exists before this job staged: refusing"; exit 2; }
$PY -m mrv.wan_scratch free --min_gb 150 || { echo "S2_TIMING refused (unbilled): < 150 GB free on /disk/scratch"; exit 2; }   # C3
export WAN_LEDGER_OUTER=1
$PY -m mrv.wan_plan beat $LEDGER alloc_s2_timing & BEAT=$!
stop_beat() { kill -TERM $BEAT 2>/dev/null; wait $BEAT 2>/dev/null; }
cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }   # C2: exactly this job's folder
trap cleanup EXIT
TPID=
on_sig() {
  if [ -n "$TPID" ] && kill -0 $TPID 2>/dev/null; then echo "forwarding $1 to $TPID"; kill -$1 $TPID
  elif [ "$1" != USR1 ]; then cleanup; exit 143; fi
}
trap 'on_sig USR1' USR1
trap 'on_sig TERM' TERM
trap 'on_sig INT' INT
run_fg() { "$@" & TPID=$!; local rc; while :; do wait $TPID; rc=$?; kill -0 $TPID 2>/dev/null || break; done; TPID=; return $rc; }
echo "== $(date -u +%H:%M:%S) stage-wan"
$PY -m mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --wan_only --out $O/stage_wan.json || { echo "S2_TIMING INVALID: staging Wan failed"; exit 3; }
[ -f $STAGE/wan/transformer/config.json ] && [ -f $STAGE/wan/vae/config.json ] || { echo "S2_TIMING INVALID: $STAGE/wan not loadable"; exit 3; }
$PY -m mrv.wan_scratch report "$STAGE"
echo "== $(date -u +%H:%M:%S) timing (one process): $CONFIGS"
run_fg $PY scripts/wan_s2_step_timing.py --ckpt $CKPT --wan $STAGE/wan --planes 5 --substeps 1000,857,667,400 --t_commit 0 --stop_at_exit 1 --shared_exit 1 \
   --critic_steps 5 --critic_fresh 1 --real_passes 1 --guidance 1.0 --data real --manifest $MANIFEST --micro 1 --ledger $LEDGER --configs "$CONFIGS" \
   --reps $REPS --warm $WARM --warm_windows $WARM_WINDOWS --budget $O/wall_forecast.json --deadline_min $DEADLINE_MIN --out $O/timing.json
TRC=$?
echo "== $(date -u +%H:%M:%S) timing exit $TRC"
$PY -m mrv.wan_scratch report "$STAGE"
$PY scripts/wan_s2_forecast.py --timing $O/timing.json --overhead_h 1.5 --out $O/forecast.json; FRC=$?
echo "S2_TIMING done $(date -u) timing rc=$TRC forecast rc=$FRC (forecast: 0 PASS somewhere, 1 every priced layout MISS, 2 UNRESOLVED / NOT_PRICED, 3 no record)"
[ $TRC -eq 0 ] || { echo "S2_TIMING FAILED: the timing process exited $TRC (4 = a layout errored / failed its gradient check; 143 = stopped)"; exit $TRC; }
[ $FRC -eq 3 ] && { echo "S2_TIMING FAILED: the forecast found no usable timing record"; exit 3; }
exit 0
