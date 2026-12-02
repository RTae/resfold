#!/bin/bash
# Continue a ceiling search and optionally probe above a precision switch.
# Preserve time-limit and memory-failure classes. Options: README.md.
set -uo pipefail
REPO=${BOLTZ_CP_REPO:?set BOLTZ_CP_REPO to the checkout of the search}
NEXT=$REPO/benchmarks/fuse/ceiling_next.sh
if [[ -z ${SWITCH_POINTS:-} || -z ${SWITCH_PROBES:-} ]]; then
  exec bash "$NEXT" "$@"
fi
WINDOW=384   # three steps of 128 tokens below a probe: a failure further down makes the probe a certain failure
(( $# >= 4 )) || exec bash "$NEXT" "$@"   # the follow-on prints its usage
IFS=+ read -ra POINTS <<<"$SWITCH_POINTS"
IFS=+ read -ra PROBES <<<"$SWITCH_PROBES"
for value in "${POINTS[@]}" "${PROBES[@]}"; do
  [[ "$value" =~ ^[0-9]+$ ]] || { echo "usage: SWITCH_POINTS and SWITCH_PROBES are lengths joined by +"; exit 2; }
done
(( ${#POINTS[@]} == ${#PROBES[@]} )) \
  || { echo "usage: SWITCH_POINTS and SWITCH_PROBES name the same number of lengths"; exit 2; }
for (( i = 0; i < ${#POINTS[@]}; i++ )); do
  (( PROBES[i] - WINDOW <= POINTS[i] && POINTS[i] < PROBES[i] )) \
    || { echo "usage: switch point ${POINTS[i]} must lie within $WINDOW tokens below its probe ${PROBES[i]}"; exit 2; }
done
LABEL=$2; ID=$4
OUT=${CEILING_RUN_ROOT:?set CEILING_RUN_ROOT to the run folder of the search}

signalled=0
trap 'signalled=1' TERM
rc=0
bash "$NEXT" "$@" || rc=$?
trap - TERM
if (( signalled )) || (( rc == 69 || rc == 75 )); then
  echo "== switch: the follow-on stopped with exit $rc$( (( signalled )) && echo ' after SIGTERM'), so no probe runs"
  exit "$rc"
fi
if (( rc == 3 )); then
  echo "== switch: the follow-on stopped under a stop rule (exit 3), so no probe runs"
  exit "$rc"
fi
CSV=$OUT/ceiling_probes.csv
FAIL=none
if [[ -f "$CSV" ]]; then
  FAIL=$(python3 - "$CSV" "$LABEL" <<'PY'
import csv, sys
fails = [int(r["N"]) for r in csv.DictReader(open(sys.argv[1])) if r["arm"] == sys.argv[2] and r["status"] == "oom"]
print(min(fails) if fails else "none")
PY
) || { echo "== switch: cannot read $CSV, so no probe runs"; exit "$rc"; }
fi
PROBE=
if [[ "$FAIL" != none ]]; then
  for (( i = 0; i < ${#POINTS[@]}; i++ )); do
    if (( PROBES[i] - WINDOW <= FAIL && FAIL <= POINTS[i] )); then PROBE=${PROBES[i]}; break; fi
  done
fi
if [[ -z "$PROBE" ]]; then
  echo "== switch: smallest memory failure of $LABEL is $FAIL, within no window below the probes $SWITCH_PROBES: no probe"
  exit "$rc"
fi
echo "== switch: smallest memory failure of $LABEL is $FAIL, so one probe at $PROBE in $OUT/switch"
shift 4
probe=0
CEILING_RUN_ROOT=$OUT/switch SF_MONITOR_DIR=$OUT/switch/monitor \
  bash "$REPO/benchmarks/tier2/ceiling.sh" "$ID" --lengths "$PROBE" "$@" --no-confirm || probe=$?
echo "== switch: the probe at $PROBE ended with exit $probe; the job keeps the follow-on's exit $rc"
exit "$rc"
