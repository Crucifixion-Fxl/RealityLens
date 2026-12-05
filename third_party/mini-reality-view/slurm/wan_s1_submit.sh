#!/bin/bash
# Production S1 submit chain on node-local /disk/scratch (council/shm-r1-fable.md; this account's /dev/shm on saxa is wiped every
# few minutes). slurm/wan_teacher.sh is FROZEN and hard-codes STAGE=/dev/shm/mrv_$J, but it forwards the sbatch script arguments
# ("$@") AFTER its own --stage_dir to the frozen trainer, whose argparse keeps the LAST value: so `slurm/wan_teacher.sh --stage_dir X`
# stages to X. Read in scripts/train_wan_teacher.py: STAGE = a.stage_dir (:255) is the only use of the option; the receipt is
# X/STAGED.json (:256); memcheck (the shell's and the trainer's, :266-271) depends on staged bytes, not on the path; the recipe /
# gate key (:449, mrv/wan_plan.py GATE_RECIPE_KEYS) have no stage path; --keep_stage 1 stops the trainer removing X; the frozen
# script's EXIT trap removes only /dev/shm/mrv_<job> (never created). So X must be removed by a job of our own:
#   for each of N jobs (wan-s1, wan-s1b, ...):  <name>-prep (CPU, saxa: sweep, receipt-less folder removed, >= 150 GB free) ->
#   <name> (afterok prep, --kill-on-invalid-dep=yes: no space -> cancelled unbilled; MODE=train, --mem from `need` = 170G, C4;
#   --no-requeue: a node failure must not requeue into an unsigned restart) + <name>-audit (CPU, off-ledger, -d after:<train>:
#   scripts/wan_stage_audit.py waits for the train job's first 32-update block (its update-100 log record; the trainer logs
#   updates 1, 100, 200, ...), re-hashes every staged file on /disk/scratch against the manifest, scancels the train job on a
#   mismatch), and after the last one: wan-s1-clean (afterany train + audit) removing exactly /disk/scratch/$USER/mrv_stage_s1.
# Fable resume-r2 (3): ONE train job by default (--jobs 1). A second job restarts from a checkpoint (the restart path): it is
# submitted only with --jobs 2 AND Astra's signed artefact council/astra-countersign-resume.md: its LAST line must be exactly
#   COUNTERSIGNED (resume adjudication): yes
# and its sha256 must be pinned in council/FREEZE-s1.md (Neon checks it with the pins); any other file, a file merely containing the
# word "countersign" (e.g. council/resume-r2-fable.md), an edited or unpinned copy -> refused (Fable 19:30 (a5)). Any stop of job 1
# before the countersign = no resubmission.
# Memory (Fable resume-r2 (3)(iii), the strict reading): the 85 % rule is read LITERALLY on the WHOLE-JOB peak (the job cgroup's
# memory.peak incl. cached file pages of the /disk/scratch stage, the shell, heartbeat, sampler and trainer), as measured by the
# C7 stage rehearsal (slurm/stage_rehearsal.sh, runs/stage_rehearsal_<job>/verdict.json "peak") and by the frozen job sampler
# (MRV_MEM_SAMPLE, mrv.wan_stage sample) of each train job; never on the trainer's RSS alone and never "page cache can be
# reclaimed". --mem stays 170G.
# Fixed folder name mrv_stage_s1 (per the brief). NOTE: the frozen stage_reuse binds reuse to the receipt's job id (mrv/wan_stage.py
# :242), so wan-s1b re-hashes nothing and RE-COPIES every file (cold, ~23 min, each copy hashed) over the old ones; correct, not
# faster. Nothing here is run by this script except sbatch; --dry prints the lines with fake ids.
# --time (Fable 23:30 B / 00:30 PLAN (2)): each train job's Slurm limit, default 12:00:00 (the old fixed value). Refused (exit 2,
# nothing submitted) unless readable, <= the default partition's limit (sinfo) and <= S1_TRAIN_BUDGET_H - the S1 ledger, the budget
# read from the signed, pinned council/S1-caps.md (absent: 24 = the frozen trainer's --budget_hours; present but unsigned /
# unpinned: refused): scripts/wan_s1_guards.py submit. Checked per job (the frozen trainer also stops itself on the ledger).
# Scoped resume PASS (Fable 23:30 option B): the 'job 1 only' line (scripts/wan_resume_adjudicate2.py --scope job1) is NEVER a full
# G1-G6 PASS: --jobs > 1 also needs a resume_test PASS for the gate key WITHOUT a scope (scripts/wan_s1_guards.py scope), on top of
# the countersign below.
#   MICRO=<selected> GRAD_CKPT=<selected> slurm/wan_s1_submit.sh [--time 12:00:00] [--dry]        # wan-s1 only (default)
#   MICRO=<selected> GRAD_CKPT=<selected> slurm/wan_s1_submit.sh --jobs 2     # only with the pinned council/astra-countersign-resume.md
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; NJ=1; DRY=0; TL=12:00:00
CSF=council/astra-countersign-resume.md; CSL="COUNTERSIGNED (resume adjudication): yes"; FREEZE=council/FREEZE-s1.md
while [ $# -gt 0 ]; do
  case $1 in --jobs) NJ=${2:-}; shift 2 || shift ;; --time) TL=${2:-}; shift 2 || shift ;; --dry) DRY=1; shift ;; *) echo "unknown argument $1"; exit 2 ;; esac
done
case $NJ in ''|*[!0-9]*|0) echo "--jobs must be a positive integer"; exit 2 ;; esac
case $TL in ''|*[!0-9:-]*) echo "S1_SUBMIT refused: --time '$TL' is not a Slurm time"; exit 2 ;; esac
if [ "$NJ" -gt 1 ]; then  # the continuation is a restart: only on Astra's countersign (Fable resume-r2 (3)(i))
  [ -f "$CSF" ] && [ ! -L "$CSF" ] || { echo "S1_SUBMIT refused: --jobs $NJ starts a restart; $CSF (Astra's countersign) is missing"; exit 2; }
  [ "$(tail -n 1 "$CSF")" = "$CSL" ] || { echo "S1_SUBMIT refused: the last line of $CSF is not exactly '$CSL'"; exit 2; }
  CSH=$( (sha256sum "$CSF" 2>/dev/null || shasum -a 256 "$CSF") | cut -d' ' -f1)
  grep -qxF "$CSH  $CSF" "$FREEZE" || { echo "S1_SUBMIT refused: $CSF (sha256 $CSH) is not pinned in $FREEZE (Neon verifies it)"; exit 2; }
  echo "S1_SUBMIT countersign verified: $CSF $CSH"
fi
# caps file (signed + pinned, or absent), --time vs the partition limit and the S1 budget left, and the resume PASS scope
$PY scripts/wan_s1_guards.py submit --time "$TL" --jobs $NJ || { echo "S1_SUBMIT refused: --time $TL (see S1_GUARD submit above)"; exit 2; }
$PY scripts/wan_s1_guards.py scope --jobs $NJ || { echo "S1_SUBMIT refused: --jobs $NJ needs a full (unscoped) resume_test PASS (see S1_GUARD scope above)"; exit 2; }
[ -n "${MICRO:-}" ] && [ -n "${GRAD_CKPT:-}" ] || { echo "MICRO=<n> GRAD_CKPT=<0|1> must be set (the re-time's selected setting)"; exit 2; }
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}
M=${MEM:-$($PY -m mrv.wan_stage need --manifest $MANIFEST)} || { echo "cannot compute --mem"; exit 2; }
STAGE=/disk/scratch/${SCRATCH_USER:-$USER}/mrv_stage_s1
sb() {  # sb LABEL ARGS... -> prints the job id (dry: the sbatch line on stderr and the fake id DRY_<label>)
  local lab=$1; shift
  if [ $DRY = 1 ]; then echo "sbatch $*" >&2; echo "DRY_$lab"; else sbatch --parsable "$@" | cut -d';' -f1; fi
}
prev=
for i in $(seq 1 $NJ); do
  case $i in 1) name=wan-s1 ;; 2) name=wan-s1b ;; *) name=wan-s1-$i ;; esac
  P=$(sb $name-prep -w saxa --cpus-per-task=1 --mem=2G --time=0:15:00 -J $name-prep -o logs2/%x-%j.out ${prev:+-d afterany:$prev} \
         --export=ALL,ACTION=prep,STAGE=$STAGE slurm/wan_scratch_job.sh) || exit 3
  T=$(sb $name -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=$TL -J $name -o logs2/%x-%j.out --no-requeue \
         -d afterok:$P --kill-on-invalid-dep=yes --export=ALL,MODE=train,MICRO=$MICRO,GRAD_CKPT=$GRAD_CKPT,MANIFEST=$MANIFEST \
         slurm/wan_teacher.sh --stage_dir $STAGE) || exit 3
  A=$(sb $name-audit -w saxa --cpus-per-task=8 --mem=16G --time=2:00:00 -J $name-audit -o logs2/%x-%j.out -d after:$T --kill-on-invalid-dep=yes \
         --export=ALL,TRAIN_JOB=$T,STAGE=$STAGE,MANIFEST=$MANIFEST slurm/wan_stage_audit.sh) || exit 3
  echo "S1_SUBMIT $name prep=$P train=$T audit=$A stage=$STAGE mem=$M time=$TL"
  prev=$T; deps="$T:$A"
done
C=$(sb clean -w saxa --cpus-per-task=1 --mem=2G --time=0:15:00 -J wan-s1-clean -o logs2/%x-%j.out -d afterany:$deps \
       --export=ALL,ACTION=clean,STAGE=$STAGE slurm/wan_scratch_job.sh) || exit 3
echo "S1_SUBMIT cleanup=$C (afterany $deps) removes exactly $STAGE"
