#!/bin/bash
# Continue or confirm a search from its recorded fit/failure bracket.
# Time limits are not memory failures. Commands and options: README.md.
set -uo pipefail
MODE=${1:-}
[[ "$MODE" == bisect || "$MODE" == confirm ]] && (( $# >= 4 )) \
  || { echo "usage: $0 bisect|confirm LABEL KNOWN_FAIL ID [ceiling_gate_fuse.sh flags...]"; exit 2; }
LABEL=$2; KNOWN_FAIL=$3; shift 3
TIME_LIMIT=${NEXT_TIME_LIMIT:-stop}
[[ "$KNOWN_FAIL" =~ ^([0-9]+|none)$ && "$TIME_LIMIT" =~ ^(stop|go)$ ]] \
  || { echo "usage: KNOWN_FAIL is a length or none, and NEXT_TIME_LIMIT is stop or go"; exit 2; }
REPO=${BOLTZ_CP_REPO:?set BOLTZ_CP_REPO to the checkout of the search}
OUT=${CEILING_RUN_ROOT:?set CEILING_RUN_ROOT to the run folder of the search}
echo "== $MODE chooser, sha256 $({ sha256sum "$0" 2>/dev/null || shasum -a 256 "$0"; } | cut -c1-16), search commit ${CEILING_COMMIT:-unset}"
if [[ -n ${TIER2_SMOKE_ROOT:-} ]]; then   # Tier 2 on the H100: leave out an arm whose smoke, or the control's, did not fit
  smoke=0
  bash "$REPO/benchmarks/tier2/smoke_ok.sh" "$1" || smoke=$?
  case $smoke in 0) ;; 1) exit 0 ;; *) exit "$smoke" ;; esac
fi
. "$REPO/benchmarks/cluster/card_guard.sh"   # the guard runs in the job's own shell, so a requeue keeps its delay
CSV=$OUT/ceiling_probes.csv
[[ -f "$CSV" ]] || { echo "STOP: $CSV does not exist, so the search wrote no row. $MODE does not run."; exit 3; }
read -r FIT FAIL BAD < <(python3 - "$CSV" "$LABEL" "$KNOWN_FAIL" "$TIME_LIMIT" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["arm"] == sys.argv[2]]
fits = [int(r["N"]) for r in rows if r["status"] == "fit"]
fails = [int(r["N"]) for r in rows if r["status"] == "oom"]
time_limit_goes_on = sys.argv[4] == "go"
bad = [r for r in rows if r["status"] in ("error", "refused")
       and not (time_limit_goes_on and r.get("failure class") in ("time_limit", "cancelled"))]
print(max(fits) if fits else 0, min(fails) if fails else sys.argv[3], len(bad))
PY
)
echo "== rows of $LABEL: largest fit $FIT, smallest memory failure $FAIL ($KNOWN_FAIL known), stop-rule rows $BAD"
if (( BAD > 0 || FIT == 0 )); then
  echo "STOP: a stop rule fired in the search, or nothing fit. $MODE does not run."; exit 3
fi
DRIVER=${CEILING_NEXT_DRIVER:-$REPO/benchmarks/fuse/ceiling_gate_fuse.sh}
if [[ "$MODE" == bisect ]]; then
  if [[ "$FAIL" == none ]]; then
    echo "== no length failed in memory and none is known: the search climbs on from $FIT"
    # shellcheck disable=SC2086
    exec bash "$DRIVER" "$@" --known-fit "$FIT" ${NEXT_BISECT_FLAGS---timing-factor 2}
  fi
  if (( FAIL - FIT <= 128 )); then echo "== bracket [$FIT, $FAIL) is 128 tokens wide or less: bisect is not needed"; exit 0; fi
  # shellcheck disable=SC2086
  exec bash "$DRIVER" "$@" --known-fit "$FIT" --known-fail "$FAIL" ${NEXT_BISECT_FLAGS---timing-factor 2}
fi
exec bash "$DRIVER" "$@" --lengths "$FIT" --steps 200
