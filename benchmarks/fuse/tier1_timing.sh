#!/bin/bash
# Pair cold/warm folds in alternating order on one card with fresh compile caches.
# Preserve node/link evidence and distinguish time limits from OOM. See README.md.
set -uo pipefail
N=${1:-} REPEATS=${2:-}
[[ "$N" =~ ^[0-9]+$ && "$REPEATS" =~ ^[1-9][0-9]*$ && $# -ge 3 ]] || {
  echo "usage: tier1_timing.sh N REPEATS ID[@INPUT][=N] [ID[@INPUT][=N] ...]"; exit 2; }
shift 2
[[ -n "${TIMING_ROOT:-}" ]] || { echo "FAIL: set TIMING_ROOT"; exit 2; }
DRY="${TIMING_DRY_RUN:-0}"
[[ -n "${SLURM_JOB_ID:-}" || "$DRY" == 1 ]] || { echo "FAIL: submit with sbatch"; exit 1; }
CODE_REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
CLUSTER="${TIMING_CLUSTER:-}"
if [[ -z "$CLUSTER" ]]; then
  if [[ -d /mnt/fuse4_data/tae ]]; then CLUSTER=fuse; else CLUSTER=ja; fi
fi
case "$CLUSTER" in
  fuse) GATE="$CODE_REPO/benchmarks/fuse/ceiling_gate_fuse.sh"
        INPUTS="${TIMING_INPUTS:-/mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002}" ;;
  ja)   GATE="$CODE_REPO/benchmarks/fuse/ceiling_gate_ja.sh"
        INPUTS="${TIMING_INPUTS:-/home/tae/sf_data/tier1_inputs}" ;;
  *)    echo "FAIL: TIMING_CLUSTER is fuse or ja, not $CLUSTER"; exit 2 ;;
esac
GATE="${TIMING_GATE:-$GATE}"
NATIVE_IDS=" $(tr ',+' '  ' <<<"${TIMING_NATIVE_IDS:-}") "   # the IDs that run through the native launcher
NATIVE_GATE="$CODE_REPO/benchmarks/tier2/ceiling.sh"
REAL_PORTS='^(Boltz2|OF3p2|OpenDDE)-S(-recompute)?(-offload-pair(-trunk)?-diffusion(-confidence)?)?$'   # ceiling_probe.py REAL_INPUT_ARMS
REAL_INPUTS="${TIMING_REAL_INPUTS:-/mnt/fuse4_data/tae/inputs/real/port_real_inputs}"
RUNS="${TIMING_RUNS:-both}"
[[ "$RUNS" =~ ^(both|cold)$ ]] || { echo "FAIL: TIMING_RUNS is both or cold, not $RUNS"; exit 2; }
[[ -z "${TIMING_SF_RUNS:-}" ]] || { echo "FAIL: TIMING_SF_RUNS is gone; set TIMING_RUNS=both or cold"; exit 2; }
FIRST="${TIMING_FIRST_REPEAT:-1}"
EXACT="${TIMING_EXACT_BUCKET:-0}"
[[ "$EXACT" =~ ^[01]$ ]] || { echo "FAIL: TIMING_EXACT_BUCKET is 0 or 1"; exit 2; }
ALTERNATE="${TIMING_ALTERNATE:-1}"
[[ "$FIRST" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: TIMING_FIRST_REPEAT must be a positive integer"; exit 2; }
# TIMING_STOP_AFTER_ALLOCATION=S (B2 of benchmark v2 gate part 8) makes every official run memory-only: it ends S s
# after its plan is in use (ceiling_probe.py --stop-after-allocation), with a record that reads allocated. Cold only.
# TIMING_REQUIRE_ALLOCATED names official IDs whose runs must hold their plan: they run with --require-allocated, and
# the job ends with exit 7 when one of them does not read allocated with the plan in use (gate part 8's smoke line).
STOP_ALLOC="${TIMING_STOP_AFTER_ALLOCATION:-}"
[[ -z "$STOP_ALLOC" || ( "$STOP_ALLOC" =~ ^[1-9][0-9]*$ && "$RUNS" == cold ) ]] || {
  echo "FAIL: TIMING_STOP_AFTER_ALLOCATION is a whole number of seconds above 0, with TIMING_RUNS=cold"; exit 2; }
[[ "$ALTERNATE" =~ ^[01]$ ]] || { echo "FAIL: TIMING_ALTERNATE is 0 or 1"; exit 2; }
SAMPLES="${TIMING_SAMPLES:-5}" RECYCLES="${TIMING_RECYCLES:-10}" STEPS="${TIMING_STEPS:-200}"
for v in "$SAMPLES" "$RECYCLES" "$STEPS"; do
  [[ "$v" =~ ^[0-9]+$ ]] || { echo "FAIL: TIMING_SAMPLES, TIMING_RECYCLES and TIMING_STEPS are whole numbers"; exit 2; }
done
SETTINGS=(--samples "$SAMPLES" --recycles "$RECYCLES" --steps "$STEPS")
for tok in "$@"; do
  [[ "$tok" != *:* ]] || {
    echo "FAIL: $tok names phases of the whole-run offload's flags; the ID of its offload list names them"; exit 2; }
  [[ "$tok" =~ ^[A-Za-z0-9-]+(@[A-Za-z0-9][A-Za-z0-9_.-]*)?(=[1-9][0-9]*)?$ ]] || {
    echo "FAIL: $tok is not ID[@INPUT][=N]"; exit 2; }
done
REQUIRE=" $(tr ',' ' ' <<<"${TIMING_REQUIRE_FIT:-}") "
for id in $REQUIRE; do
  [[ "$id" =~ ^[A-Za-z0-9-]+$ ]] || { echo "FAIL: TIMING_REQUIRE_FIT holds $id, not an ID"; exit 2; }
done
HOLD=" $(tr ',' ' ' <<<"${TIMING_REQUIRE_ALLOCATED:-}") "
for id in $HOLD; do
  [[ "$id" =~ ^[A-Za-z0-9-]+$ && "$id" != S* && -n "$STOP_ALLOC" && "$REQUIRE" != *" $id "* ]] || {
    echo "FAIL: TIMING_REQUIRE_ALLOCATED holds $id: an official ID, with TIMING_STOP_AFTER_ALLOCATION and not in" \
      "TIMING_REQUIRE_FIT"; exit 2; }
done
if [[ -n "${NATIVE_IDS// /}" ]]; then
  [[ "${TIMING_NATIVE:-0}" != 1 ]] || {
    echo "FAIL: TIMING_NATIVE=1 runs every ID through the native launcher; leave out TIMING_NATIVE_IDS"; exit 2; }
  [[ -n "${TIMING_NATIVE_INPUTS:-}" ]] || { echo "FAIL: set TIMING_NATIVE_INPUTS for TIMING_NATIVE_IDS"; exit 2; }
  for id in $NATIVE_IDS; do
    [[ "$id" =~ ^[A-Za-z0-9-]+$ && " $* " == *" $id "* ]] || {
      echo "FAIL: TIMING_NATIVE_IDS names $id, which is no run of this job"; exit 2; }
  done
fi
ORDER=()   # the runs of the job: "repeat|ID|kind" in the order they run
for (( r = FIRST; r < FIRST + REPEATS; r++ )); do
  ids=("$@")
  if [[ "$ALTERNATE" == 1 ]] && (( r % 2 == 0 )); then
    ids=()
    for (( i = $#; i >= 1; i-- )); do ids+=("${!i}"); done
  fi
  for id in "${ids[@]}"; do ORDER+=("$r|$id|$RUNS"); done
done
split_run() {   # ID[@INPUT][=N] -> RUN_ID, RUN_PHASES (always empty, the column of the records from before the list),
                # RUN_INPUT and RUN_N (the job's N without "=N")
  local tok=$1
  RUN_INPUT=synthetic RUN_PHASES= RUN_N=$N
  [[ "$tok" == *=* ]] && RUN_N=${tok##*=}
  tok=${tok%%=*}
  [[ "$tok" == *@* ]] && RUN_INPUT=${tok#*@}
  RUN_ID=${tok%%@*}
  return 0
}
gate_args() {   # repeat|ID[@INPUT][=N]|kind -> the gate script, in RUN_GATE, and its arguments, in GARGS
  local tok id input kind inputs=$INPUTS
  IFS='|' read -r _ tok kind <<<"$1"
  split_run "$tok"
  id=$RUN_ID input=$RUN_INPUT
  GARGS=("$id" --lengths "$RUN_N" --no-confirm)
  RUN_GATE=$GATE
  if [[ "$NATIVE_IDS" == *" $id "* ]]; then RUN_GATE=$NATIVE_GATE inputs=${TIMING_NATIVE_INPUTS:-}; fi
  if [[ "${TIMING_NATIVE:-0}" == 1 || "$NATIVE_IDS" == *" $id "* ]]; then
      [[ "$CLUSTER" == fuse ]] || { echo "FAIL: Tier 2 lite times converted synthetic inputs on fuse"; exit 2; }
      if [[ "$input" == synthetic ]]; then GARGS+=(--inputs-dir "$inputs")
      elif [[ "$id" =~ $REAL_PORTS ]]; then GARGS+=(--real-input "$REAL_INPUTS" --input-name "$input")
      else echo "FAIL: $id@$input: only the ports fold a real input; the natives wait for decision 504"; exit 2; fi
  else
      if [[ "$input" == synthetic ]]; then
        GARGS+=(--feature-profile official --inputs-dir "$INPUTS")
      else
        GARGS+=(--batch-file "$INPUTS/complexes/$input/${input}_seed-1_batch.pkl.zst" --input-name "$input")
      fi
      GARGS+=("${SETTINGS[@]}")
  fi
  case "$id" in
    S*) GARGS+=(--allocator expandable)
        [[ "$EXACT" == 1 ]] && GARGS+=(--exact-bucket) ;;
    *)  GARGS+=(--no-xla-dump ${STOP_ALLOC:+--stop-after-allocation "$STOP_ALLOC"}) ;;
  esac
  [[ "$kind" == both ]] && GARGS+=(--warmup)
  GARGS+=(--fresh-caches --no-prepare)
  [[ "$REQUIRE" == *" $id "* ]] && GARGS+=(--require-fit)
  [[ "$HOLD" == *" $id "* ]] && GARGS+=(--require-allocated)
  return 0
}
if [[ "$DRY" == 1 ]]; then
  for spec in "${ORDER[@]}"; do
    gate_args "$spec"
    printf 'run %s %s' "${spec%%|*}" "$RUN_GATE"; printf ' %q' "${GARGS[@]}"; printf '\n'
  done
  exit 0
fi
# The card guard (SF_REQUIRE_PCI_BUS) runs in this job's own shell, before the first run. The gate
# script of each run checks the card again. The guard ends the job itself when it refuses the card. This
# script runs without set -e, so the || stops a job whose checkout has no guard.
. "$CODE_REPO/benchmarks/cluster/card_guard.sh" || { echo "FAIL: no card guard in $CODE_REPO"; exit 1; }
. "$CODE_REPO/benchmarks/cluster/job_monitor.sh" || { echo "FAIL: no job_monitor.sh in $CODE_REPO"; exit 1; }
LINK_STOP="${TIMING_LINK_STOP:-1}"
[[ "$LINK_STOP" =~ ^[01]$ ]] || { echo "FAIL: TIMING_LINK_STOP is 0 or 1"; exit 2; }
NODE=$(hostname -s)
ME=${USER:-$(id -un)}
NATIVE_NOTE=""
[[ -z "${NATIVE_IDS// /}" ]] || NATIVE_NOTE=", native gate $NATIVE_GATE for${NATIVE_IDS% }"
echo "== job $SLURM_JOB_ID on $NODE: N=$N, $REPEATS repeats of $*, gate $GATE$NATIVE_NOTE, GPU ${CEILING_GPU:-H100}"
others() {   # the user's other running jobs on this node, as "ID NAME" lines. Fails when squeue fails.
  local out
  out=$(squeue -a -h -u "$ME" -w "$NODE" -t RUNNING -o "%i %j") || return 1
  awk -v me="$SLURM_JOB_ID" 'NF && $1 != me' <<<"$out"
}
node_load() {  # every user's GPUs and CPUs in use on the node
  scontrol show node -d "$NODE" 2>/dev/null | grep -oE "(GresUsed|CPUAlloc|AllocTRES)=[^ ]*" | tr '\n' ' '
}
tries=0
until OTHERS=$(others); do
  tries=$((tries + 1))
  if (( tries >= 3 )); then
    echo "FAIL: squeue failed $tries times, so the node's other jobs are unknown; no run started"
    exit 4
  fi
  echo "WARN: squeue failed; trying again in ${TIMING_SQUEUE_RETRY_S:-30} s"
  sleep "${TIMING_SQUEUE_RETRY_S:-30}"
done
if [[ -n "$OTHERS" ]]; then
  echo "== other jobs of $ME on $NODE: $(tr '\n' ';' <<<"$OTHERS")"
  [[ "${TIMING_ALLOW_SHARED:-0}" == 1 ]] || {
    echo "FAIL: a timing run needs the node free of $ME's other jobs; set TIMING_ALLOW_SHARED=1 to run anyway"
    exit 3; }
fi
echo "== node load at the start: $(node_load)"; echo "== host memory: $(free -g | awk '/^Mem:/ {print $2 " GiB total, " $7 " GiB available"}'), locked-memory limit $(ulimit -l)"
mkdir -p "$TIMING_ROOT"
sf_monitor_start "${SF_MONITOR_DIR:-$TIMING_ROOT/monitor}"
trap 'sf_monitor_stop' EXIT
RUNLOG="$TIMING_ROOT/runs_${SLURM_JOB_ID}.tsv"
[[ -s "$RUNLOG" ]] || printf 'repeat\tid\tinput\tkind\tN\tstart\tend\texit\tsamples_from\tsamples_to\tlink_ok\tlink\tphases\n' \
  > "$RUNLOG"
run() {   # repeat|ID|kind
  local spec=$1 r=${1%%|*} o
  gate_args "$spec"
  mkdir -p "$TIMING_ROOT/rep$r"
  if ! o=$(others); then
    echo "$(date -Is) job $SLURM_JOB_ID, run ${GARGS[*]}: squeue failed, so the node's other jobs are unknown;" \
      "the job stops before this run" | tee -a "$TIMING_ROOT/rep$r/isolation.log"
    exit 4
  fi
  if [[ -n "$o" ]]; then
    echo "$(date -Is) job $SLURM_JOB_ID, run ${GARGS[*]}: other jobs of $ME on $NODE: $(tr '\n' ';' <<<"$o")" \
      | tee -a "$TIMING_ROOT/rep$r/isolation.log"
  fi
  local start end rc from to link ok lrc tok id input phases kind n
  IFS='|' read -r _ tok kind <<<"$spec"
  split_run "$tok"
  id=$RUN_ID input=$RUN_INPUT phases=$RUN_PHASES n=$RUN_N
  start=$(date -Is)
  from=$(sf_monitor_mark)
  echo "===== $start repeat $r: ${GARGS[*]}   node load: $(node_load)"
  CEILING_RUN_ROOT="$TIMING_ROOT/rep$r" bash "$RUN_GATE" "${GARGS[@]}"
  rc=$?
  end=$(date -Is)
  to=$(sf_monitor_mark)
  if link=$(sf_monitor_link_check "$from" "$to" "${SF_NODE:+${SF_CARD:+${SF_CARD_BUS:-}}}"); then ok=yes lrc=0; else lrc=$? ok=no; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$r" "$id" "$input" "$kind" "$n" "$start" \
    "$end" "$rc" "$from" "$to" "$ok" "$link" "$phases" >> "$RUNLOG"
  echo "===== $end exit $rc; $link"
  if [[ "$REQUIRE" == *" $id "* && "$rc" != 0 ]]; then
    NOT_FIT="$NOT_FIT $id"
  fi
  if [[ "$HOLD" == *" $id "* && "$rc" != 0 ]]; then
    NOT_HELD="$NOT_HELD $id"
  fi
  if [[ "$lrc" != 0 && "$lrc" != 3 && "$LINK_STOP" == 1 ]]; then   # 3, no busy sample, shows no bad link
    echo "FAIL: a busy sample of this run fell below the card's link, and the next one too, so the run is no record; the job stops"
    exit 6
  fi
}
NOT_FIT="" NOT_HELD=""
for spec in "${ORDER[@]}"; do
  run "$spec"
done
echo "== done $(date -Is); rows in $TIMING_ROOT/rep*/ceiling_probes.csv"
if [[ -n "$NOT_FIT" ]]; then
  echo "== exit 7: a run of TIMING_REQUIRE_FIT did not fit:$NOT_FIT"
  exit 7
fi
if [[ -n "$NOT_HELD" ]]; then
  echo "== exit 7: a run of TIMING_REQUIRE_ALLOCATED did not hold its plan in use:$NOT_HELD"
  exit 7
fi
