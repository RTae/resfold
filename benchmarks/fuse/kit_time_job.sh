#!/bin/bash
# Pair kit, StreamFold and official AF3 cold/warm runs on one card.
# Record each process's order and isolation. Commands and options: README.md.
set -uo pipefail
CODE_REPO=${BOLTZ_CP_REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}
[[ -f "$CODE_REPO/benchmarks/cluster/gpu_env.sh" ]] || {
  echo "FAIL: no $CODE_REPO/benchmarks/cluster/gpu_env.sh: export BOLTZ_CP_REPO=<the checkout>, as Slurm runs a copy" \
    "of this script from its spool folder"; exit 1; }
usage() {
  printf '%s\n' 'Usage: kit_time_job.sh N REPEAT PROGRAM [PROGRAM...]' \
    'Programs: S C-docker jax_off jax_exact jax_fast torch_off torch_exact torch_fast' \
    'Details: benchmarks/fuse/README.md' >&2
  exit 2
}
[[ $# -ge 3 ]] || usage
N=$1 REPEAT=$2; shift 2
[[ "$N" =~ ^[1-9][0-9]*$ && "$REPEAT" =~ ^[1-9][0-9]*$ ]] || usage
[[ -n "${TIMING_ROOT:-}" ]] || { echo "FAIL: set TIMING_ROOT"; exit 2; }
seen=" "
for prog in "$@"; do
  [[ "$prog" =~ ^(S|C-docker|jax_off|jax_exact|jax_fast|torch_off|torch_exact|torch_fast)$ ]] || {
    echo "FAIL: $prog is none of S, C-docker, jax_off, jax_exact, jax_fast, torch_off, torch_exact, torch_fast"; exit 2; }
  [[ "$seen" != *" $prog "* ]] || { echo "FAIL: $prog comes twice"; exit 2; }
  seen+="$prog "
done
DRY=${TIMING_DRY_RUN:-0}
JOB=${SLURM_JOB_ID:-nojob}
NODE=$(hostname -s)
ME=${USER:-$(id -un)}
KIT_JOB=$CODE_REPO/benchmarks/fuse/kit_job.sh TIER1=$CODE_REPO/benchmarks/fuse/tier1_timing.sh
# the comparison's settings for store mode and official AF3 (tools/tier2_reference/af3_time.py:57-61)
REF_ENV=(TIMING_ROOT="$TIMING_ROOT" TIMING_FIRST_REPEAT="$REPEAT" TIMING_ALTERNATE=0 TIMING_ALLOW_SHARED=1
         TIMING_RUNS=both TIMING_SAMPLES=5 TIMING_RECYCLES=3 TIMING_STEPS=200)

call_line() {   # PROG: the kit_job.sh call of a kit mode: 2 items, 3 recycles, 200 steps, 5 samples, a fresh cache
  echo "$1 ${1#*_} 1 $N 2 3 200 0 kit=${1%%_*} samples=5 cache=fresh"
}

if [[ "$DRY" == 1 ]]; then
  echo "== dry run of job $JOB: N=$N, repeat $REPEAT, $*"
  k=0 rc=0
  for prog in "$@"; do
    k=$((k + 1))
    echo "== process $k: $prog"
    if [[ "$prog" == S || "$prog" == C-docker ]]; then
      env "${REF_ENV[@]}" TIMING_DRY_RUN=1 bash "$TIER1" "$N" 1 "$prog" || rc=$?
    else
      calls=$(mktemp) || { echo "FAIL: mktemp could not make a file in TMPDIR=${TMPDIR:-}"; exit 2; }
      call_line "$prog" > "$calls"
      env KIT_RUN_ROOT="$TIMING_ROOT" KIT_NODE_FREE=record KIT_DRY_RUN=1 \
        KIT_EXTRA_META="order_in_job=$k repeat=$REPEAT" bash "$KIT_JOB" calls "$calls" || rc=$?
      rm -f "$calls"
    fi
  done
  exit "$rc"
fi

. "$CODE_REPO/benchmarks/cluster/card_guard.sh" || { echo "FAIL: no card guard in $CODE_REPO"; exit 1; }
others() {   # the user's other running jobs on this node, as "ID NAME" lines (tier1_timing.sh:231-235)
  local out
  out=$(squeue -a -h -u "$ME" -w "$NODE" -t RUNNING -o "%i %j") || return 1
  awk -v me="$JOB" 'NF && $1 != me' <<<"$out"
}
echo "== job $JOB on $NODE: kit_time_job.sh N=$N repeat $REPEAT: $*"
echo "== commit $(git -C "$CODE_REPO" rev-parse HEAD)"
tries=0
until OTHERS=$(others); do
  tries=$((tries + 1))
  (( tries >= 3 )) && { echo "FAIL: squeue failed $tries times, so the node's other jobs are unknown; no run started"; exit 4; }
  sleep "${TIMING_SQUEUE_RETRY_S:-30}"
done
if [[ -n "$OTHERS" ]]; then
  echo "FAIL: a time job needs the node free of $ME's other jobs: $(tr '\n' ';' <<<"$OTHERS")"; exit 3
fi
mkdir -p "$TIMING_ROOT"
ORDER=$TIMING_ROOT/order_$JOB.tsv
[[ -s "$ORDER" ]] || printf 'position\tprogram\tstart\tend\texit\n' > "$ORDER"
k=0 status=0
for prog in "$@"; do
  k=$((k + 1))
  if ! o=$(others); then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $JOB, process $k ($prog): squeue failed, so the node's other jobs are unknown" |
      tee -a "$TIMING_ROOT/isolation.log"
  elif [[ -n "$o" ]]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $JOB, process $k ($prog): other jobs of $ME on $NODE: $(tr '\n' ';' <<<"$o")" |
      tee -a "$TIMING_ROOT/isolation.log"
  fi
  start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "===== $start process $k: $prog"
  if [[ "$prog" == S || "$prog" == C-docker ]]; then
    env "${REF_ENV[@]}" bash "$TIER1" "$N" 1 "$prog"; rc=$?
  else
    calls=$TIMING_ROOT/calls_${JOB}_$prog.tsv
    call_line "$prog" > "$calls"
    env KIT_RUN_ROOT="$TIMING_ROOT" KIT_NODE_FREE=record KIT_EXTRA_META="order_in_job=$k repeat=$REPEAT" \
      bash "$KIT_JOB" calls "$calls"; rc=$?
  fi
  end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '%s\t%s\t%s\t%s\t%s\n' "$k" "$prog" "$start" "$end" "$rc" >> "$ORDER"
  echo "===== $end process $k ($prog) exit $rc"
  case "$rc" in
    4|6|69) echo "FAIL: process $k ($prog) exited $rc, which stops the job"; status=$rc; break ;;
  esac
done
echo "== done $(date -u +%Y-%m-%dT%H:%M:%SZ): exit $status; the order in $ORDER"
exit "$status"
