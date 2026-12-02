#!/usr/bin/env bash
# Gate native arms on the final fitting smoke of each arm in their group.
# Missing/failing smokes skip the arm. Group and root options: README.md.
set -euo pipefail
ARM=${1:-}
CONTROL=Boltz2-cueq
MAIN_ARMS=" Boltz2-cueq LMI4Boltz BioIR-Boltz2 "   # the arms of the queue of Tier 2 on the H100
GROUP=${TIER2_SMOKE_GROUP:-}
[[ -n "$ARM" && -n "${TIER2_SMOKE_ROOT:-}" ]] || { echo 'usage: TIER2_SMOKE_ROOT=DIR smoke_ok.sh ARM' >&2; exit 2; }
[[ -z "$GROUP" || "+$GROUP+" == *"+$ARM+"* ]] || { echo "usage: TIER2_SMOKE_GROUP names $ARM among its arms" >&2; exit 2; }
# A wrong main folder would read as failed smokes and leave every arm of the graph job out without an error
[[ -z "${TIER2_MAIN_SMOKE_ROOT:-}" || -d "$TIER2_MAIN_SMOKE_ROOT" ]] \
  || { echo "FAIL: TIER2_MAIN_SMOKE_ROOT=$TIER2_MAIN_SMOKE_ROOT is not a folder" >&2; exit 2; }
PY=${CEILING_DRIVER_PYTHON:-python3}
root() {   # the smoke folder of the arm $1
  if [[ -n ${TIER2_MAIN_SMOKE_ROOT:-} && "$MAIN_ARMS" == *" $1 "* ]]; then echo "$TIER2_MAIN_SMOKE_ROOT"
  else echo "$TIER2_SMOKE_ROOT"; fi
}
fits() {   # the smoke of the arm $1 fit
  "$PY" - "$(root "$1")/$1/ceiling_probes.csv" "$1-fresh" <<'PY'
import csv, sys
try:
    with open(sys.argv[1], newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("arm") == sys.argv[2] and r.get("N") == "1024"]
except OSError:
    rows = []
sys.exit(0 if rows and rows[-1].get("status") == "fit" else 1)
PY
}
if ! fits "$ARM"; then
  echo "SKIP: the smoke of $ARM did not fit, or left no row in $(root "$ARM")/$ARM/ceiling_probes.csv," \
    "so this job leaves $ARM out"
  exit 1
fi
if [[ -z "$GROUP" ]]; then
  if [[ "$ARM" != "$CONTROL" ]] && ! fits "$CONTROL"; then
    echo "SKIP: the smoke of the control $CONTROL did not fit, or left no row in" \
      "$(root "$CONTROL")/$CONTROL/ceiling_probes.csv, so this job leaves $ARM out: no claim stands without the control"
    exit 1
  fi
  exit 0
fi
for other in ${GROUP//+/ }; do
  [[ "$other" == "$ARM" ]] && continue
  if ! fits "$other"; then
    echo "SKIP: the smoke of $other, of the group $GROUP, did not fit, or left no row in" \
      "$(root "$other")/$other/ceiling_probes.csv, so this job leaves $ARM out: the group's arms run only together"
    exit 1
  fi
done
exit 0
