#!/bin/bash
#SBATCH --signal=B:USR1@300
export MRV_ALLOC_T0=$(date +%s.%N)
# Deterministic replay (council/review-20261128-1730-fable.md option (iii) as amended by -swap-astra.md; NOT signed yet: prepare
# only). ONE slice allocation; the FROZEN trainer runs UNCHANGED under scripts/wan_det_launch.py in every process (strict
# deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA init, cudnn deterministic / no benchmark; attention:
# SDPA=default lets torch pick its deterministic FA2 / efficient backward (Neon 17:30), SDPA=math is the fallback). Same staging
# (one stage-in, re-hashed on reuse), manifest, MICRO=1 GRAD_CKPT=0 and gate key as the signed setting.
# Stage (council/shm-r1-fable.md C1-C5; this account's /dev/shm on saxa is wiped every few minutes): node-local
# /disk/scratch/$USER/mrv_stage_<job> (mrv.wan_scratch): leftovers of jobs no longer in squeue swept by exact name, >= 150 GB free
# or exit 2 unbilled (before the heartbeat), --mem stays 170G (the frozen trainer's memcheck), cleanup removes ONLY that exact
# folder (never the parent: reds-v1 lives there); after every process the folder, its wan/ and the STAGED.json receipt are printed,
# and every leg after smoke must report a WARM stage in its own startup record (cold -> stage vanished -> INVALID, exit 3).
#   smoke  : 2 strict updates under the profiler (--smoke 1): fails loudly with the offending op (exit 11) and records the
#            ACTUAL attention dispatch on Wan's forward / backward in runs/wan_det_resume_<job>/det_smoke.json
#   S      : 16 straight updates, the frozen resume-test recipe + --save_at 8,9,16 (outside the recipe and the gate key)
#   R      : scripts/wan_restore_check2.py restore on S's ckpt_8.pt (exact, by name): a mismatch stops the job (exit 5, FAIL_RESTORE);
#            a check that could NOT run stops it as INVALID (tooling, exit 3)
#   D1, D2 : fresh processes, each --resume from a SHA-verified byte copy of S's ckpt_8.pt to update 16, --save_at 9,16 (the copy
#            check is scripts/wan_fork_copy.py, the same helper the rehearsal drives into its exit-6 path)
# The CPU test suite runs BEFORE the billed outer heartbeat (Neon 17:30); the heartbeat (S1 ledger, kind alloc_det_resume)
# then charges everything else. Nothing is written to the gate registry; the CPU comparison (bitwise at 9 and 16, the two
# frozen-checker reports archived as "deterministic replay", uncapped counts, per-update cost) records evidence only:
#   M=$(.venv/bin/python -m mrv.wan_stage need --manifest data/wan_manifest_v1.json --no_dev)      # ~170G
#   sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<time_limit printed by scripts/wan_replay_forecast.py> \
#          -J wan-det -o logs2/%x-%j.out slurm/wan_det_resume.sh
#   sbatch -d afterany:<that job> --cpus-per-task=4 --mem=32G --time=0:30:00 -J wan-detcmp -o logs2/%x-%j.out \
#          slurm/py.sbatch scripts/wan_det_compare.py --job <that job>
# Refuses to start unless the launcher and the comparison are pinned in council/FREEZE-s1.md (Neon-verified); since the guard 23:30
# round also this script itself, scripts/wan_tests.py and scripts/wan_s1_guards.py. Guard 23:30 mechanical stops
# (scripts/wan_s1_guards.py): M2 BEFORE the heartbeat, this job's time LEFT at that moment (squeue %L; Fable 00:30 (a)5) must be
# <= S1_TOTAL_CAP_H - the S1 ledger, the cap read from the signed, pinned council/S1-caps.md (absent: 7.5; present but unsigned /
# unpinned: refused, exit 2, checked again right after the pin loop), else it refuses unbilled (exit 2); M1 after R, the restore record must say it built Wan from the staged scratch folder, else the replay
# is INVALID (exit 3: never a silent Lustre / HF-cache load inside the bill).
# Fable 18:30 signed dry-run rule: the real run also refuses to start (before its heartbeat) unless the OFF-LEDGER dry-run record
# runs/dryrun/<sha256 of this script>.json exists, passed, and pins exactly the current hashes of this script and every helper
# (scripts/wan_det_dryrun.py --check). The record is made by the SAME script with REHEARSAL=1 on a non-slice GPU, no ledger
# (scripts/wan_det_dryrun.py --make: scratch sweep / free check / exact-name cleanup refusals, the Wan folder staged to this job's
# scratch folder with the frozen staging code, strict smoke of the real Wan + WanCond under the launcher (2 updates, checkpointing
# on so it fits 18 GB; must exit 0: an op refused -> record FAIL), restore PASS / MISMATCH / COULD_NOT_RUN on control job 3757463's
# sha-verified A1 step-8 file with --wan <stage>/wan as here, the real copy check driven into exit 6, the comparator; the frozen
# trainer legs are listed NOT rehearsed: ~28 GB at the signed setting, refused at any other):
#   sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=0:30:00 -J wan-detdry -o logs2/%x-%j.out \
#          --export=ALL,REHEARSAL=1 slurm/wan_det_resume.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # also set by the launcher before torch initialises CUDA
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}; LEDGER=runs/wan_s1_ledger.jsonl
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}; export MRV_MANIFEST=$MANIFEST
MICRO=${MICRO:-1}; GRAD_CKPT=${GRAD_CKPT:-0}; SDPA=${SDPA:-default}
OLD=${OLD:-3757188}; REHEARSAL=${REHEARSAL:-0}
STAGE=$($PY -m mrv.wan_scratch path $J)   # C1: /disk/scratch/$USER/mrv_stage_<job>
if [ "$REHEARSAL" = 1 ]; then  # off-ledger dry run: no pin check (Neon verifies the record), no heartbeat, no trainer
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
  sha256sum slurm/wan_det_resume.sh scripts/wan_det_launch.py scripts/wan_det_compare.py scripts/wan_restore_check2.py \
            scripts/wan_det_smoke_model.py scripts/wan_det_dryrun.py scripts/wan_fork_copy.py mrv/wan_scratch.py scripts/wan_tests.py scripts/wan_s1_guards.py
  echo "REHEARSAL start $(date -u) on $(hostname) job $J (off-ledger) stage=$STAGE"
  $PY scripts/wan_tests.py > /dev/null || { echo "WAN_TESTS failed"; exit 3; }
  # guard 23:30 M1 / M2: the stops' refusal paths, then this job's real limit vs the real ledger (reported only: no bill here)
  $PY scripts/wan_s1_guards.py selftest || { echo "REHEARSAL FAIL: scripts/wan_s1_guards.py selftest"; exit 3; }
  $PY scripts/wan_s1_guards.py budget --job $J --ledger $LEDGER --report || { echo "REHEARSAL FAIL: the budget stop could not read this job's time limit"; exit 3; }
  trap '$PY -m mrv.wan_scratch rm "$STAGE"' EXIT
  $PY scripts/wan_det_dryrun.py --make --stage $STAGE --manifest $MANIFEST; RC=$?
  echo "REHEARSAL done $(date -u) rc=$RC"; exit $RC
fi
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
[ -s runs/wan_ctest_resB_$OLD/log.jsonl ] || { echo "old leg B log runs/wan_ctest_resB_$OLD/log.jsonl missing (update-9 reference)"; exit 2; }
for f in slurm/wan_det_resume.sh scripts/wan_det_launch.py scripts/wan_det_compare.py scripts/wan_restore_check2.py scripts/wan_det_dryrun.py \
         scripts/wan_det_smoke_model.py scripts/wan_fork_copy.py mrv/wan_scratch.py scripts/wan_tests.py scripts/wan_s1_guards.py; do
  grep -q "$(sha256sum $f | cut -d' ' -f1)  $f" council/FREEZE-s1.md || { echo "DET_RESUME refused: $f not pinned in council/FREEZE-s1.md"; exit 2; }
done
$PY scripts/wan_det_dryrun.py --check || { echo "DET_RESUME refused: no matching off-ledger dry-run record (run REHEARSAL=1 first)"; exit 2; }
$PY scripts/wan_s1_guards.py caps || { echo "DET_RESUME refused (unbilled): council/S1-caps.md is present but not signed by Astra / not pinned, see above"; exit 2; }
O=runs/wan_det_resume_$J; mkdir -p $O
SM=runs/wan_ctest_detsmoke_$J; S=runs/wan_ctest_detS_$J; D1=runs/wan_ctest_detD1_$J; D2=runs/wan_ctest_detD2_$J
for d in $SM $S $D1 $D2; do [ -e $d ] && { echo "$d exists: refusing to reuse"; exit 2; }; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
sha256sum scripts/train_wan_teacher.py scripts/wan_det_launch.py scripts/wan_det_compare.py scripts/wan_restore_check2.py scripts/wan_fork_copy.py \
          mrv/wan_scratch.py slurm/wan_det_resume.sh scripts/wan_s1_guards.py $MANIFEST
echo "start $(date -u) on $(hostname) deterministic replay micro=$MICRO grad_ckpt=$GRAD_CKPT sdpa=$SDPA manifest=$MANIFEST stage=$STAGE"
echo "MRV_ALLOC_T0 $MRV_ALLOC_T0"   # Fable 00:30 (a)6: scripts/wan_fork_forecast.py prices each launcher start from its "== HH:MM:SS" line with this
$PY scripts/wan_tests.py > /dev/null || { echo "WAN_TESTS failed"; exit 3; }   # BEFORE the billed heartbeat (Neon 17:30)
$PY -m mrv.wan_stage memcheck --manifest $MANIFEST --no_dev || { echo "memory request too small for the stage-in"; exit 9; }   # C4: --mem stays 170G
$PY -m mrv.wan_scratch sweep                                        # C2: leftovers of jobs no longer in squeue, exact names only
[ -e "$STAGE" ] && { echo "$STAGE exists before this job staged: refusing"; exit 2; }
$PY -m mrv.wan_scratch free --min_gb 150 || { echo "DET_RESUME refused (unbilled): < 150 GB free on /disk/scratch"; exit 2; }   # C3
# guard 23:30 M2 / Fable 00:30 (a)5: the LAST check before the bill: this job's time LEFT now must fit in the S1 cap (council/S1-caps.md or 7.5) - ledger
$PY scripts/wan_s1_guards.py budget --job $J --ledger $LEDGER --out $O/budget.json \
  || { echo "DET_RESUME refused (unbilled): this job's time left at billing start exceeds the S1 budget left (cap - ledger), or the caps file is refused, see above"; exit 2; }
export WAN_LEDGER_OUTER=1
$PY -m mrv.wan_plan beat $LEDGER alloc_det_resume & BEAT=$!
stop_beat() { kill -TERM $BEAT 2>/dev/null; wait $BEAT 2>/dev/null; }
cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }   # C2: exactly this job's folder, by name check (no recursive delete of a variable)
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
L="$PY scripts/wan_det_launch.py --sdpa $SDPA"
TA="--ledger $LEDGER --manifest $MANIFEST --micro $MICRO --grad_ckpt $GRAD_CKPT --stage_dir $STAGE --keep_stage 1"
C="--resume_test --kind resume_test --save_every 8 --val_every 0"   # the frozen resume-test recipe (slurm/wan_teacher.sh) minus --steps
leg() {  # leg NAME SMOKE OUT extra-trainer-args...
  local name=$1 smoke=$2 out=$3; shift 3
  echo "== $(date -u +%H:%M:%S) $name"
  run_fg $L --smoke $smoke --sidecar $O/det_$name.json -- $TA --out $out $C "$@"; local rc=$?
  if [ $rc -eq 11 ]; then echo "DET_RESUME $name: DET_OP_REFUSED (see $O/det_$name.json); replay void, no further legs"; exit 11; fi
  [ $rc -eq 0 ] || { echo "DET_RESUME $name failed rc=$rc (see $O/det_$name.json)"; exit 4; }
  $PY -m mrv.wan_scratch report "$STAGE"                             # C5: folder, wan/, receipt after every process
  if [ "$name" != smoke ]; then  # C5: every leg after smoke must have REUSED the stage (re-hashed); a cold stage = it vanished
    $PY -m mrv.wan_scratch cold $out; local c=$?
    [ $c -eq 0 ] || { echo "DET_RESUME INVALID (stage vanished or unreadable): leg $name did not reuse $STAGE (cold rc $c)"; exit 3; }
  fi
}
leg smoke 1 $SM --steps 2 --save_at 2
leg S 0 $S --steps 16 --save_at 8,9,16
[ -s $S/ckpt_8.pt ] || { echo "DET_RESUME INVALID (tooling): S finished but $S/ckpt_8.pt is missing"; exit 3; }
S8=$(sha256sum $S/ckpt_8.pt | cut -d' ' -f1); echo "$S8  $S/ckpt_8.pt" | tee $O/step8.sha256
# Neon F1: the control's exact restore check (by name: values / dtypes / order, Adam slots / steps / groups, four RNG states) on
# S's step-8 file BEFORE any restart; a mismatch stops the job (the replay would test nothing)
# guard 23:30 M1: never let the restore fall back to Lustre: the staged Wan folder must be loadable before R starts
[ -f $STAGE/wan/transformer/config.json ] && [ -f $STAGE/wan/vae/config.json ] \
  || { echo "DET_RESUME INVALID (tooling): $STAGE/wan is not a loadable Wan folder; the restore would load from Lustre"; exit 3; }
echo "== $(date -u +%H:%M:%S) restore"
run_fg $PY scripts/wan_restore_check2.py restore --ckpt $S/ckpt_8.pt --wan $STAGE/wan --out $O/restore.json
RST=$?; $PY -m mrv.wan_scratch report "$STAGE"
# guard 23:30 M1: a restore that RAN (PASS 0 / MISMATCH 5) counts only if its record says it built Wan from the staged folder
if [ $RST -eq 0 ] || [ $RST -eq 5 ]; then
  $PY scripts/wan_s1_guards.py staged --restore $O/restore.json \
    || { echo "DET_RESUME INVALID (tooling): the restore did not build Wan from the staged scratch folder (rc $RST); nothing compared, no restarts run"; exit 3; }
fi
case $RST in
  0) ;;
  5) echo "DET_RESUME FAIL_RESTORE: S/ckpt_8.pt was restored and is not bitwise (see $O/restore.json); no restarts run"; exit 5 ;;
  *) echo "DET_RESUME INVALID (tooling): the restore check could NOT run (rc $RST, see $O/restore.json); nothing compared, no restarts run"; exit 3 ;;
esac
for n in 1 2; do
  eval F=\$D$n
  $PY scripts/wan_fork_copy.py --src $S/ckpt_8.pt --want $S8 --dst $F/ckpt.pt --name D$n; CP=$?   # guard F4b: the rehearsed check
  [ $CP -eq 0 ] || { [ $CP -eq 6 ] && { echo "DET_RESUME D$n copy differs from S/ckpt_8.pt"; exit 6; }; echo "DET_RESUME INVALID (tooling): D$n copy could not run"; exit 3; }
  leg D$n 0 $F --steps 16 --save_at 9,16 --resume
done
sha256sum $S/ckpt_9.pt $S/ckpt_16.pt $D1/ckpt_9.pt $D1/ckpt_16.pt $D2/ckpt_9.pt $D2/ckpt_16.pt | tee $O/checkpoints.sha256
echo "DET_RESUME done $(date -u); next (CPU): scripts/wan_det_compare.py --job $J"
exit 0
