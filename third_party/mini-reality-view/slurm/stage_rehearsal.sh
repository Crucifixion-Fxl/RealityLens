#!/bin/bash
# OFF-LEDGER CPU stage rehearsal on /disk/scratch (council/shm-r1-fable.md C7, signed pass lines). No GPU, no ledger, on saxa:
#   process 1: the full production file set (144 train + 6 dev drives, tokens, latents, Wan) staged COLD to
#              /disk/scratch/$USER/mrv_stage_<job> with the frozen mrv.wan_stage stage_plan + stage_reuse (mrv.wan_scratch stage)
#   process 2: the same command again: must re-hash and REUSE every file (0 re-copied, cold false)
# Recorded (runs/stage_rehearsal_<job>/): MB/s, re-hash seconds, the job cgroup peak + file (page cache) / anon / shmem / dirty
# split + OOM kills after each process, a job-level memory sampler from the start, df before / after, the folder + receipt; the
# cleanup removes exactly that folder and the siblings (reds-v1) are checked unchanged.
# Pass lines (Fable, signed; 19:30 (a4) amended): re-hash <= 5 min, no OOM, peak <= the request; stage-in MB/s is recorded with its
# band (>= 55 / 45-55 cost / < 45 flag), not a fail. A miss of the other lines goes back to council.
# Memory (council/resume-r2-fable.md (3)(iii), strict reading): the 85 % rule for production is read LITERALLY on the WHOLE-JOB peak
# recorded here (job cgroup memory.peak / the job sampler, cached stage pages counted), never on the trainer RSS alone.
#   sbatch -w saxa --cpus-per-task=8 --mem=170G --time=1:00:00 -J wan-stagereh -o logs2/%x-%j.out slurm/stage_rehearsal.sh
export MRV_ALLOC_T0=$(date +%s.%N)
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp MALLOC_ARENA_MAX=2
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}
ROOT=/disk/scratch/$USER; STAGE=$($PY -m mrv.wan_scratch path $J)
O=runs/stage_rehearsal_$J; mkdir -p $O
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
sha256sum mrv/wan_scratch.py mrv/wan_stage.py slurm/stage_rehearsal.sh $MANIFEST | tee $O/sha256.txt
echo "start $(date -u) on $(hostname) stage rehearsal stage=$STAGE (off-ledger)"
$PY -m mrv.wan_stage memcheck --manifest $MANIFEST || { echo "memory request too small for the production stage-in"; exit 9; }
$PY -m mrv.wan_scratch sweep
[ -e "$STAGE" ] && { echo "$STAGE exists: refusing"; exit 2; }
$PY -m mrv.wan_scratch free --min_gb 150 | tee $O/free_before.txt; [ ${PIPESTATUS[0]} -eq 0 ] || exit 2
sib() { for d in $ROOT/*; do case "$(basename "$d")" in mrv_stage_*|mrv_probe_*) ;; *) stat -c '%n %i %s %Y' "$d" ;; esac; done; }
sib > $O/siblings_before.txt
$PY -m mrv.wan_stage sample --out $O/mem_sample.json & MEMS=$!
trap 'kill $MEMS 2>/dev/null; $PY -m mrv.wan_scratch rm "$STAGE"' EXIT
for n in 1 2; do
  echo "== $(date -u +%H:%M:%S) process $n"
  $PY -m mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --out $O/p$n.json || { echo "STAGE_REHEARSAL process $n failed"; exit 4; }
  $PY -m mrv.wan_scratch report "$STAGE"
done
df -h /disk/scratch | tee $O/df_after.txt
# verdict: mrv.wan_scratch rehearsal_verdict lines through scripts/wan_stage_verdict.py: the 55 MB/s line is informational (a slow
# stage-in is a cost, recorded with its band; Fable 19:30 (a4))
$PY scripts/wan_stage_verdict.py --p1 $O/p1.json --p2 $O/p2.json --sample $O/mem_sample.json --out $O/verdict.json; RC=$?
kill $MEMS 2>/dev/null; $PY -m mrv.wan_scratch rm "$STAGE"; trap - EXIT
sib > $O/siblings_after.txt
cmp -s $O/siblings_before.txt $O/siblings_after.txt || { echo "STAGE_REHEARSAL FAIL: a sibling of the stage folder changed (see $O/siblings_*.txt)"; RC=1; }
echo "STAGE_REHEARSAL done $(date -u) rc=$RC (record $O/verdict.json)"
exit $RC
