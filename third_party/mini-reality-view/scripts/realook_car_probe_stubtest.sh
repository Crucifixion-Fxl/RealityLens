#!/bin/bash
# Stub test for slurm/realook_car_probe.sh (no cluster, no GPU): runs the launcher in a scratch tree where
# .venv/bin/python records its argv and parses it with the probe's real argparse (stages replaced by a recorder),
# and squeue/sbatch/flock/conda are stubs that log any call.
# Checks: (1) --bev-extractor in MRV_PROBE_ARGS (also abbreviated / with =) is refused before any python, conda or
# sbatch call, for prep and for submit; (2) with clean MRV_PROBE_ARGS every probe call ends with the resolved
# MRV_BEV_EXTRACTOR and argparse sees exactly that path; (3) pedestrians are in the redraw labels by default and
# --no-pedestrians turns them off; (4) the 16-job cap counts only mrv-* jobs (array tasks expanded) on the shared
# account: 17 foreign jobs + 0 mrv is admitted, 13 mrv + foreign is admitted, 14 or 15 mrv is refused before any
# sbatch, and every submitted job is named mrv-*.
# Usage (repo root; bash >= 4.4 and GNU realpath, as on mlp):  bash scripts/realook_car_probe_stubtest.sh [python]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
py="${1:-python3}"
py="$(command -v "$py")" || { echo "no python: ${1:-python3}" >&2; exit 2; }
t="$(mktemp -d)"
trap 'rm -rf "$t"' EXIT
mkdir -p "$t/slurm" "$t/scripts_carprobe" "$t/.venv/bin" "$t/stubbin" "$t/runs"
cp "$repo/slurm/realook_car_probe.sh" "$t/slurm/"
ln -s "$repo/scripts/realook_car_probe.py" "$repo/scripts/path3_mesh_control.py" "$t/scripts_carprobe/"
cat > "$t/harness.py" <<'PY'
import importlib.util, sys
log, script, args = sys.argv[0] + ".parsed", sys.argv[1], sys.argv[2:]
spec = importlib.util.spec_from_file_location("realook_car_probe", script)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
def record(a=None):
    a = a or record.args
    with open(log, "a") as f:
        f.write(f"{a.stage}\t{a.bev_extractor}\t{probe.redraw_labels(a)}\n")
for name in dir(probe):
    if name.startswith("stage_"):
        setattr(probe, name, record)
real_parse = probe.argparse.ArgumentParser.parse_args
def parse(self, *x, **k):
    record.args = real_parse(self, *x, **k)
    return record.args
probe.argparse.ArgumentParser.parse_args = parse
probe.self_test = record
sys.argv = [script, *args]
probe.main()
PY
cat > "$t/.venv/bin/python" <<SH
#!/bin/bash
printf '%s\n' "\$*" >> "$t/calls.log"
shift  # -u
exec "$py" "$t/harness.py" "\$@"
SH
for tool in squeue sbatch flock scancel conda; do
  printf '#!/bin/bash\necho "%s $*" >> "%s/forbidden.log"\nexit 1\n' "$tool" "$t" > "$t/stubbin/$tool"
done
# Queue stubs for the cap checks: squeue prints $t/queue.txt, sbatch logs its argv and hands out ids, flock passes.
mkdir -p "$t/queuebin"
cat > "$t/queuebin/squeue" <<SH
#!/bin/bash
echo "squeue \$*" >> "$t/squeue.log"
cat "$t/queue.txt"
SH
cat > "$t/queuebin/sbatch" <<SH
#!/bin/bash
printf '%s\n' "\$*" >> "$t/sbatch.log"
echo \$((900000 + \$(grep -c . "$t/sbatch.log")))
SH
printf '#!/bin/bash\nexit 0\n' > "$t/queuebin/flock"
for tool in scancel conda; do
  printf '#!/bin/bash\necho "%s $*" >> "%s/forbidden.log"\nexit 1\n' "$tool" "$t" > "$t/queuebin/$tool"
done
chmod +x "$t/.venv/bin/python" "$t/stubbin/"* "$t/queuebin/"*
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
run() {  # STAGE PROBE-ARGS EXTRACTOR [STUB-DIR] -> sets rc, err
  rm -f "$t/calls.log" "$t/harness.py.parsed" "$t/forbidden.log" "$t/sbatch.log" "$t/squeue.log"
  rm -f "$t/runs/realook/car_probe/submitted_jobs.tsv"
  set +e
  err=$(cd "$t" && env -u SLURM_JOB_ID PATH="${4:-$t/stubbin}:$PATH" SLURM_SUBMIT_DIR="$t" MRV_SUBMIT_LOCK="$t/submit.lock" \
        MRV_PROBE_ARGS="$2" MRV_BEV_EXTRACTOR="$3" "$BASH" slurm/realook_car_probe.sh "$1" 2>&1 > /dev/null)
  rc=$?
  set -e
}
a="$t/extractors/A.py"
want="$(realpath -m "$a")"
bads=("--bev-extractor $t/B.py" "--box-dilate-px 6 --bev-extractor=$t/B.py" "--bev-ext $t/B.py" "--bev-e=$t/B.py")
for bad in "${bads[@]}"; do
  for stage in prep submit report; do
    run "$stage" "$bad" "$a"
    check "refuse '$bad' ($stage): exit 2" '[[ $rc == 2 ]]'
    check "refuse '$bad' ($stage): says why" '[[ $err == *"must not set --bev-extractor"* ]]'
    check "refuse '$bad' ($stage): no python / sbatch / conda ran" '[[ ! -e $t/calls.log && ! -e $t/forbidden.log ]]'
  done
done
run prep "--box-dilate-px 6" "$a"
check "clean prep: exit 0 ($err)" '[[ $rc == 0 ]]'
check "clean prep: 4 probe calls" '[[ $(grep -c . "$t/calls.log") == 4 ]]'
check "clean prep: every call ends with the resolved extractor" \
  '! grep -v -- "--box-dilate-px 6 --bev-extractor $want\$" "$t/calls.log" | grep -q .'
check "clean prep: argparse sees only the resolved extractor" \
  '[[ $(cut -f2 "$t/harness.py.parsed" | sort -u) == "$want" ]]'
check "clean prep: pedestrians redrawn by default" \
  '[[ $(cut -f3 "$t/harness.py.parsed" | sort -u) == *"pedestrian"* && $(grep -c . "$t/harness.py.parsed") == 4 ]]'
run report "" "$a"
check "empty MRV_PROBE_ARGS report: exit 0 ($err)" '[[ $rc == 0 ]]'
check "empty MRV_PROBE_ARGS report: resolved extractor, pedestrians on" \
  '[[ $(cut -f2 "$t/harness.py.parsed") == "$want" && $(cut -f3 "$t/harness.py.parsed") == *"pedestrian"* ]]'
run prep "--no-pedestrians" ""
check "--no-pedestrians prep: exit 0 ($err)" '[[ $rc == 0 ]]'
check "--no-pedestrians prep: vehicles only" \
  '[[ $(grep -c . "$t/harness.py.parsed") == 4 ]] \
     && ! cut -f3 "$t/harness.py.parsed" | grep -q pedestrian'
check "default extractor resolves to scripts/bev_extract.py" \
  '[[ $(cut -f2 "$t/harness.py.parsed" | sort -u) == "$(realpath -m "$t/scripts/bev_extract.py")" ]]'
queue() {  # N-FOREIGN N-MRV-PLAIN N-MRV-ARRAY-TASKS -> $t/queue.txt in `squeue -r -h -o "%i %j"` form
  : > "$t/queue.txt"
  local i p=(dd-train halo-saxa srm-eval)
  for ((i = 0; i < $1; i++)); do echo "$((100 + i)) ${p[i % 3]}-$i" >> "$t/queue.txt"; done
  for ((i = 0; i < $2; i++)); do echo "$((200 + i)) mrv-other-$i" >> "$t/queue.txt"; done
  for ((i = 0; i < $3; i++)); do echo "300_$i mrv-sweep" >> "$t/queue.txt"; done
}
ledger="$t/runs/realook/car_probe/submitted_jobs.tsv"
queue 17 0 0
run submit "" "$a" "$t/queuebin"
check "cap: 17 foreign + 0 mrv jobs is admitted: exit 0 ($err)" '[[ $rc == 0 ]]'
check "cap: squeue asked for this user's jobs with array tasks expanded" \
  '[[ $(cat "$t/squeue.log") == "squeue -u $USER -r -h -o %i %j" ]]'
check "cap: three jobs submitted and ledgered" \
  '[[ $(grep -c . "$t/sbatch.log") == 3 && $(grep -c . "$ledger") == 3 ]]'
check "cap: every submitted job is named mrv-*" \
  '[[ $(grep -c -- " -J mrv-realook-carprobe-" "$t/sbatch.log") == 3 && $(cut -f3 "$ledger" | grep -vc "^mrv-") == 0 ]]'
check "cap: no scancel / conda" '[[ ! -e $t/forbidden.log ]]'
queue 17 10 3
run submit "" "$a" "$t/queuebin"
check "cap: 13 mrv (3 array tasks) + 17 foreign is admitted (13 + 3 = 16): exit 0 ($err)" \
  '[[ $rc == 0 && $(grep -c . "$t/sbatch.log") == 3 ]]'
for mix in "0 15 0" "17 15 0" "0 10 5" "17 11 3"; do
  queue $mix
  run submit "" "$a" "$t/queuebin"
  check "cap: foreign/mrv/mrv-array-tasks $mix is refused: exit 3" '[[ $rc == 3 ]]'
  check "cap: $mix refusal names the MRV cap" '[[ $err == *"16-job MRV cap"* ]]'
  check "cap: $mix refused before any sbatch or ledger line" '[[ ! -e $t/sbatch.log && ! -s $ledger ]]'
done
(( fail == 0 )) && echo "STUB_TEST_OK realook_car_probe.sh" || { echo "STUB_TEST_FAILED" >&2; exit 1; }
