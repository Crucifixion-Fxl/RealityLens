#!/bin/bash
#SBATCH --signal=B:USR1@300
export MRV_ALLOC_T0=$(date +%s.%N)
# S1 resume CONTROL (council/s1-resume-r1-swap-astra.md, -swap-fable.md; signed council/s1-resume-r1-sign-astra.md + amendment): ONE
# slice allocation, the FROZEN trainer and checker as they are, new ctest dirs only (the old legs of 3757188 stay untouched):
#   A1, A2 : two straight 16-update runs, the exact frozen resume-test recipe (--resume_test --kind resume_test --steps 16
#            --save_every 8 --val_every 0) + --save_at 8,16 (outside the recipe and the gate key) so each keeps ckpt_8.pt
#   sha256 : of both step-8 files -> runs/wan_resume_control_<job>/step8.sha256
#   R      : scripts/wan_restore_check2.py restore on A1's ckpt_8.pt (fresh process; bitwise by name): exit 5 = mismatch ->
#            FAIL_RESTORE, stop; exit 3 = the check could NOT run (tooling) -> INVALID, stop (job 3757463: v1 crashed loading Wan
#            and its exit was misread as FAIL_RESTORE)
#   F1..F4 : four fresh processes, each --resume from a byte COPY of A1's ckpt_8.pt (sha-checked) to update 16 (--save_at 16)
#   U9     : scripts/wan_restore_check2.py update9 (forks' update-9 batch hash / lr vs each other, old leg B, the warm-up formula)
# REUSE_JOB=<job> (e.g. 3757463): skip A1 / A2 and reuse that job's runs/wan_ctest_ctl{A1,A2}_<job>: their step-8 files must match
#   runs/wan_resume_control_<job>/step8.sha256, their step-16 files (ckpt_16.pt, ckpt.pt) must be at update 16 under the same gate
#   key with an update-16 log record; their hashes are recorded; then R + F1..F4 (+ U9) run in this allocation (~55 min).
# Stage (council/shm-r1-fable.md C1-C5): node-local /disk/scratch/$USER/mrv_stage_<job> via mrv.wan_scratch (/dev/shm on saxa
# is wiped every few minutes): leftovers swept by exact name (job not in squeue), >= 150 GB free or exit 2 unbilled, --mem stays
# 170G, cleanup removes ONLY that folder (reds-v1 lives beside it), folder + receipt printed after every process, every trainer
# process after this job's first must report a WARM stage (cold -> stage vanished -> INVALID, exit 3). Fork copies are checked by
# scripts/wan_fork_copy.py (exit 6 = differs, 3 = could not run).
# Same staging (one stage-in, re-hashed on reuse by every later trainer process of this job), MICRO=1 GRAD_CKPT=0 (the re-time
# selection; the trainer refuses anything else), manifest and gate key as the signed setting; ONE outer heartbeat charges the
# whole allocation to the S1 ledger (kind alloc_resume_control). The verdict (frozen checker on every pair, uncapped summary,
# the frozen checker appends the plain PASS only when everything passes) runs afterwards on CPU:
#   M=$(.venv/bin/python -m mrv.wan_stage need --manifest data/wan_manifest_v1.json --no_dev)      # ~170G
#   sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<see below> -J wan-resctl -o logs2/%x-%j.out \
#          slurm/wan_resume_control.sh
#   sbatch -d afterany:<that job> --cpus-per-task=4 --mem=32G --time=0:45:00 -J wan-resvd -o logs2/%x-%j.out \
#          slurm/py.sbatch scripts/wan_resume_control_verdict2.py --job <that job> [--ab_job <REUSE_JOB>]
# reuse run: sbatch ... --time=<time_limit printed by scripts/wan_fork_forecast.py --replay_job <det job>> --export=ALL,REUSE_JOB=3757463 \
#            slurm/wan_resume_control.sh       (no fixed --time here: the forecast tool's time_limit, which must say GO; a fresh A1 / A2
#            run is not priced by any tool and needs its own council price)
# Refuses to start unless the four control files are pinned in council/FREEZE-s1.md (Neon-verified); since the guard 23:30 round also
# this script itself, scripts/wan_tests.py and scripts/wan_s1_guards.py. Guard 23:30 M2 (scripts/wan_s1_guards.py budget): BEFORE the
# heartbeat this job's time LEFT at that moment (squeue %L; Fable 00:30 (a)5) must be <= S1_TOTAL_CAP_H - the S1 ledger, the cap read
# from the signed, pinned council/S1-caps.md (absent: 7.5; present but unsigned / unpinned: refused, exit 2, also checked right after
# the pin loop), else it refuses unbilled (exit 2).
# Fable 18:30 signed dry-run rule (Neon pin-verify 21:38 item 2): the real run also refuses to start (before its heartbeat) unless the
# OFF-LEDGER dry-run record runs/dryrun/<sha256 of this script>.json exists, passed, was made on rehearsal hardware and pins exactly the
# current hashes of this script and every helper (scripts/wan_resume_dryrun.py --check). The record is made by the SAME script with
# REHEARSAL=1 on a 2080 Ti / A6000 / h200 1g slice, no ledger (scratch sweep / free / refusals, Wan staged to this job's scratch folder,
# memcheck, the reuse check and its refusal, restore PASS from the staged folder + the staged-source check, MISMATCH / COULD_NOT_RUN,
# fork copy 0 / 6 / 3, update9 could-not-run, the verdict's refusal; trainer legs A1 / A2 / F1-F4 listed NOT rehearsed):
#   sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=0:30:00 -J wan-resdry -o logs2/%x-%j.out \
#          --export=ALL,REHEARSAL=1 slurm/wan_resume_control.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}; LEDGER=runs/wan_s1_ledger.jsonl
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}; export MRV_MANIFEST=$MANIFEST
MICRO=${MICRO:-1}; GRAD_CKPT=${GRAD_CKPT:-0}
OLD=${OLD:-3757188}; REHEARSAL=${REHEARSAL:-0}
STAGE=$($PY -m mrv.wan_scratch path $J)   # C1: /disk/scratch/$USER/mrv_stage_<job>
if [ "$REHEARSAL" = 1 ]; then  # off-ledger dry run: no pin check (Neon verifies the record), no heartbeat, no trainer
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
  sha256sum slurm/wan_resume_control.sh scripts/wan_restore_check2.py scripts/wan_resume_summary.py scripts/wan_resume_control_verdict2.py mrv/wan_resume_ctl.py \
            scripts/wan_resume_reuse_check.py scripts/wan_fork_copy.py mrv/wan_scratch.py scripts/wan_resume_dryrun.py mrv/wan_hw.py scripts/wan_tests.py \
            scripts/wan_s1_guards.py
  echo "REHEARSAL start $(date -u) on $(hostname) job $J (off-ledger) stage=$STAGE"
  $PY scripts/wan_resume_dryrun.py --gpu_check || { echo "REHEARSAL refused: not rehearsal hardware (2080 Ti / A6000 / h200 1g only; Fable 18:30 rule)"; exit 2; }
  $PY scripts/wan_tests.py > /dev/null || { echo "WAN_TESTS failed"; exit 3; }
  # guard 23:30 M2: the stop's refusal paths, then this job's real limit vs the real ledger (reported only: no bill here)
  $PY scripts/wan_s1_guards.py selftest || { echo "REHEARSAL FAIL: scripts/wan_s1_guards.py selftest"; exit 3; }
  $PY scripts/wan_s1_guards.py budget --job $J --ledger $LEDGER --report || { echo "REHEARSAL FAIL: the budget stop could not read this job's time limit"; exit 3; }
  trap '$PY -m mrv.wan_scratch rm "$STAGE"' EXIT
  $PY scripts/wan_resume_dryrun.py --make --stage $STAGE --manifest $MANIFEST --reuse_job ${REUSE_JOB:-3757463}; RC=$?
  echo "REHEARSAL done $(date -u) rc=$RC"; exit $RC
fi
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
for f in slurm/wan_resume_control.sh scripts/wan_restore_check2.py scripts/wan_resume_summary.py scripts/wan_resume_control_verdict2.py mrv/wan_resume_ctl.py \
         scripts/wan_resume_reuse_check.py scripts/wan_fork_copy.py mrv/wan_scratch.py scripts/wan_resume_dryrun.py mrv/wan_hw.py scripts/wan_tests.py \
         scripts/wan_s1_guards.py; do
  grep -q "$(sha256sum $f | cut -d' ' -f1)  $f" council/FREEZE-s1.md || { echo "RESUME_CONTROL refused: $f not pinned in council/FREEZE-s1.md"; exit 2; }
done
$PY scripts/wan_resume_dryrun.py --check || { echo "RESUME_CONTROL refused: no matching off-ledger dry-run record (run REHEARSAL=1 first)"; exit 2; }
$PY scripts/wan_s1_guards.py caps || { echo "RESUME_CONTROL refused (unbilled): council/S1-caps.md is present but not signed by Astra / not pinned, see above"; exit 2; }
[ -s runs/wan_ctest_resB_$OLD/log.jsonl ] || { echo "old leg B log runs/wan_ctest_resB_$OLD/log.jsonl missing (update-9 reference)"; exit 2; }
O=runs/wan_resume_control_$J; mkdir -p $O
REUSE_JOB=${REUSE_JOB:-}; AB=${REUSE_JOB:-$J}
A1=runs/wan_ctest_ctlA1_$AB; A2=runs/wan_ctest_ctlA2_$AB
for d in runs/wan_ctest_ctlF{1,2,3,4}_$J; do [ -e $d ] && { echo "$d exists: refusing to reuse"; exit 2; }; done
if [ -z "$REUSE_JOB" ]; then
  for d in $A1 $A2; do [ -e $d ] && { echo "$d exists: refusing to reuse"; exit 2; }; done
else  # reuse: A1 / A2 of job $REUSE_JOB must be exactly what that job wrote (step-8 hashes) and complete at update 16
  $PY scripts/wan_resume_reuse_check.py --job $REUSE_JOB --out $O/reuse.json || { echo "REUSE refused (see above): nothing run"; exit 2; }
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
sha256sum scripts/train_wan_teacher.py scripts/wan_resume_check.py scripts/wan_restore_check2.py scripts/wan_resume_summary.py \
          scripts/wan_resume_control_verdict2.py mrv/wan_resume_ctl.py scripts/wan_fork_copy.py mrv/wan_scratch.py slurm/wan_resume_control.sh \
          scripts/wan_s1_guards.py $MANIFEST
echo "start $(date -u) on $(hostname) resume control micro=$MICRO grad_ckpt=$GRAD_CKPT manifest=$MANIFEST stage=$STAGE reuse=${REUSE_JOB:-no}"
$PY scripts/wan_tests.py > /dev/null || { echo "WAN_TESTS failed"; exit 3; }   # BEFORE the billed heartbeat (Neon 17:30)
$PY -m mrv.wan_stage memcheck --manifest $MANIFEST --no_dev || { echo "memory request too small for the stage-in"; exit 9; }   # C4: --mem stays 170G
$PY -m mrv.wan_scratch sweep                                        # C2: leftovers of jobs no longer in squeue, exact names only
[ -e "$STAGE" ] && { echo "$STAGE exists before this job staged: refusing"; exit 2; }
$PY -m mrv.wan_scratch free --min_gb 150 || { echo "RESUME_CONTROL refused (unbilled): < 150 GB free on /disk/scratch"; exit 2; }   # C3
# guard 23:30 M2 / Fable 00:30 (a)5: the LAST check before the bill: this job's time LEFT now must fit in the S1 cap (council/S1-caps.md or 7.5) - ledger
$PY scripts/wan_s1_guards.py budget --job $J --ledger $LEDGER --out $O/budget.json \
  || { echo "RESUME_CONTROL refused (unbilled): this job's time left at billing start exceeds the S1 budget left (cap - ledger), or the caps file is refused, see above"; exit 2; }
export WAN_LEDGER_OUTER=1
$PY -m mrv.wan_plan beat $LEDGER alloc_resume_control & BEAT=$!
stop_beat() { kill -TERM $BEAT 2>/dev/null; wait $BEAT 2>/dev/null; }
cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }   # C2: exactly this job's folder, by name check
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
T="$PY scripts/train_wan_teacher.py --ledger $LEDGER --manifest $MANIFEST --micro $MICRO --grad_ckpt $GRAD_CKPT --stage_dir $STAGE --keep_stage 1"
C="--resume_test --kind resume_test --steps 16 --save_every 8 --val_every 0"   # the frozen resume-test recipe (slurm/wan_teacher.sh)
step() { echo "== $(date -u +%H:%M:%S) $*"; }
NPROC=0
staged() {  # staged RUN_DIR NAME: C5 after every trainer process (folder, wan/, receipt); after this job's first process: warm only
  NPROC=$((NPROC + 1)); $PY -m mrv.wan_scratch report "$STAGE"
  if [ $NPROC -gt 1 ]; then
    $PY -m mrv.wan_scratch cold $1; local c=$?
    [ $c -eq 0 ] || { echo "RESUME_CONTROL INVALID (stage vanished or unreadable): $2 did not reuse $STAGE (cold rc $c)"; exit 3; }
  fi
}
if [ -z "$REUSE_JOB" ]; then
  step A1; run_fg $T --out $A1 $C --save_at 8,16 || { echo "RESUME_CONTROL A1 failed"; exit 4; }; staged $A1 A1
  step A2; run_fg $T --out $A2 $C --save_at 8,16 || { echo "RESUME_CONTROL A2 failed"; exit 4; }; staged $A2 A2
  sha256sum $A1/ckpt_8.pt $A2/ckpt_8.pt | tee $O/step8.sha256
else
  cp runs/wan_resume_control_$REUSE_JOB/step8.sha256 $O/step8.sha256
fi
[ -s $A1/ckpt_8.pt ] || { echo "RESUME_CONTROL INVALID (tooling): $A1/ckpt_8.pt missing"; exit 3; }
S8=$(sha256sum $A1/ckpt_8.pt | cut -d' ' -f1)
# Fable resume-r2 (iii): the restore never loads Wan from Lustre inside this billed allocation (18+ min seen). Reuse mode runs it
# before any trainer process, so the Wan folder is staged to this job's scratch folder FIRST (frozen staging code, hashed on copy,
# ~6 GB); without a receipt only (after A1 / A2 the trainer's receipt already covers it: re-staging would shrink the receipt and
# make F1 re-copy everything). The restore must then report the staged folder as its source, else INVALID.
if [ ! -f "$STAGE/STAGED.json" ]; then
  step stage-wan; $PY -m mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --wan_only --out $O/stage_wan.json \
    || { echo "RESUME_CONTROL INVALID (tooling): staging the Wan folder to $STAGE failed"; exit 3; }
fi
[ -f $STAGE/wan/transformer/config.json ] && [ -f $STAGE/wan/vae/config.json ] \
  || { echo "RESUME_CONTROL INVALID (tooling): $STAGE/wan is not a loadable Wan folder; the restore would load from Lustre"; exit 3; }
step restore; run_fg $PY scripts/wan_restore_check2.py restore --ckpt $A1/ckpt_8.pt --wan $STAGE/wan --out $O/restore.json
RST=$?; $PY -m mrv.wan_scratch report "$STAGE"
case $RST in
  0) $PY -c "import json,sys;s=json.load(open('$O/restore.json')).get('wan_source');print('restore wan source:',s);sys.exit(0 if s=='staged folder' else 1)" \
       || { echo "RESUME_CONTROL INVALID (tooling): the restore did not build from the staged scratch folder"; exit 3; } ;;
  5) echo "RESUME_CONTROL FAIL_RESTORE: the restore ran and is not bitwise (see $O/restore.json); forks not run"; exit 5 ;;
  3) echo "RESUME_CONTROL INVALID (tooling): the restore check could NOT run (see $O/restore.json); nothing compared, forks not run"; exit 3 ;;
  *) echo "RESUME_CONTROL INVALID (tooling): the restore check exited $RST (see $O/restore.json); forks not run"; exit 3 ;;
esac
for i in 1 2 3 4; do
  F=runs/wan_ctest_ctlF${i}_$J
  $PY scripts/wan_fork_copy.py --src $A1/ckpt_8.pt --want $S8 --dst $F/ckpt.pt --name F$i; CP=$?
  [ $CP -eq 0 ] || { [ $CP -eq 6 ] && { echo "RESUME_CONTROL fork $i copy differs from A1/ckpt_8.pt"; exit 6; }; echo "RESUME_CONTROL INVALID (tooling): fork $i copy could not run"; exit 3; }
  step F$i; run_fg $T --out $F $C --save_at 16 --resume || { echo "RESUME_CONTROL fork $i failed"; exit 4; }; staged $F F$i
done
step update9
$PY scripts/wan_restore_check2.py update9 --ckpt $A1/ckpt_8.pt --forks F1=runs/wan_ctest_ctlF1_$J F2=runs/wan_ctest_ctlF2_$J F3=runs/wan_ctest_ctlF3_$J \
    F4=runs/wan_ctest_ctlF4_$J --ref_log runs/wan_ctest_resB_$OLD/log.jsonl --out $O/update9.json
U9=$?; [ $U9 -eq 3 ] && echo "RESUME_CONTROL update-9 check could NOT run (tooling): the verdict will read INVALID"
echo "RESUME_CONTROL done $(date -u); next (CPU): scripts/wan_resume_control_verdict2.py --job $J${REUSE_JOB:+ --ab_job $REUSE_JOB}"
exit 0
