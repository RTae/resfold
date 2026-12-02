#!/usr/bin/env bash
# Gate port runs on fitting smokes and exact output identity in every array.
# Missing/failing smoke or identity evidence skips the arm. Options: README.md.
set -euo pipefail
ARM=${1:-}
PAIR=${TIER2_PORT_PAIR:-}
GROUP=${TIER2_PORT_GROUP:-}
ROOT=${TIER2_PORT_SMOKE_ROOT:-}
if [[ -n "$GROUP" ]]; then
  [[ -z "$PAIR" ]] || { echo 'usage: TIER2_PORT_GROUP or TIER2_PORT_PAIR, not both' >&2; exit 2; }
  [[ -n "$ARM" && -n "$ROOT" && "$GROUP" =~ ^[A-Za-z0-9.-]+(\+[A-Za-z0-9.-]+)+$ ]] || {
    echo 'usage: TIER2_PORT_SMOKE_ROOT=DIR TIER2_PORT_GROUP=STORE+OTHER[+OTHER...] port_ok.sh CONFIGURATION' >&2; exit 2; }
  [[ "+$GROUP+" == *"+$ARM+"* ]] || { echo "usage: TIER2_PORT_GROUP names $ARM among its configurations" >&2; exit 2; }
  STORE=${GROUP%%+*}
  IFS=+ read -r -a OTHERS <<<"${GROUP#*+}"
  for other in "${OTHERS[@]}"; do
    [[ "$other" == "$STORE"-* ]] || {
      echo "usage: TIER2_PORT_GROUP names store mode first, and each other mode of its port starts with $STORE-," \
        "not $other" >&2; exit 2; }
  done
else
  [[ -n "$ARM" && -n "$ROOT" && "$PAIR" =~ ^[A-Za-z0-9-]+\+[A-Za-z0-9-]+$ ]] \
    || { echo 'usage: TIER2_PORT_SMOKE_ROOT=DIR TIER2_PORT_PAIR=STORE+RECOMPUTE port_ok.sh ARM' >&2; exit 2; }
  [[ "+$PAIR+" == *"+$ARM+"* ]] || { echo "usage: TIER2_PORT_PAIR names $ARM among its two arms" >&2; exit 2; }
  GROUP=$PAIR STORE=${PAIR%%+*} OTHERS=("${PAIR##*+}")
fi
CODE_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
PORT_PY=${TIER2_PORT_PYTHON:-/home/tae/boltz-cp/.venv/bin/python}
command -v "$PORT_PY" >/dev/null || { echo "FAIL: no interpreter $PORT_PY for the comparison of the port's smokes" >&2; exit 2; }
# every smoke fits: the group rule of smoke_ok.sh, which prints its own SKIP line
TIER2_SMOKE_ROOT="$ROOT" TIER2_SMOKE_GROUP="$GROUP" bash "$CODE_REPO/benchmarks/tier2/smoke_ok.sh" "$ARM" || exit $?
same() {   # OTHER...: 0 when the smoke of each OTHER gives store mode's outputs, bit identical in every array
  (( $# )) || return 0
  "$PORT_PY" - "$ROOT" "$CODE_REPO/benchmarks/accuracy/compare_outputs.py" "$STORE" "$@" <<'PY'
import csv, re, subprocess, sys
from pathlib import Path

root, script, store, *others = sys.argv[1:]


def outputs(name):
    """The outputs of the last fit row of N=1024 of the smoke of name, the row that smoke_ok.sh reads."""
    with open(Path(root) / name / "ceiling_probes.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("arm") == f"{name}-fresh" and r.get("N") == "1024"]
    job = rows[-1].get("job") or ""
    folders = sorted((Path(root) / name / f"{name}-fresh").glob(f"{name}-fresh_n1024_s*_j{job}")) if job else []
    if len(folders) != 1:
        raise SystemExit(f"the smoke of {name} has {len(folders)} probe folders of job {job or 'none'}, not one")
    return folders[0] / "output" / "outputs.npz"


try:
    reference = outputs(store)
    pairs = [(other, outputs(other)) for other in others]
except (OSError, IndexError) as error:
    raise SystemExit(f"the smoke outputs cannot be read: {error}")
for other, path in pairs:
    done = subprocess.run([sys.executable, script, f"port-smoke-{other}", str(reference), str(path)],
                          capture_output=True, text=True)
    print(done.stdout, end="")
    summary = re.search(r"^SUMMARY \S+ (\d+)/(\d+) arrays bit identical", done.stdout, re.M)
    if done.returncode != 0 or not summary or summary[1] != summary[2] or summary[2] == "0":
        raise SystemExit(f"the outputs of {store} and {other} are not bit identical in every array "
                         f"(exit {done.returncode}{': ' + done.stderr.strip().splitlines()[-1] if done.stderr.strip() else ''})")
PY
}
if [[ -n "$PAIR" ]]; then
  same "${OTHERS[@]}" && exit 0
  echo "SKIP: the smokes of $PAIR did not give bit-identical outputs in every array, so this job leaves $ARM out" \
    "(the stop rule 10 of part 4)"
  exit 1
fi
MODES=() OFFLOAD=()   # the other modes of the group without and with the whole-run offload
for other in "${OTHERS[@]}"; do
  if [[ "$other" == *-offload-* ]]; then OFFLOAD+=("$other"); else MODES+=("$other"); fi
done
if ! same ${MODES[@]+"${MODES[@]}"}; then
  echo "SKIP: the smokes of $STORE and ${MODES[*]} did not give bit-identical outputs in every array, so this job" \
    "leaves $ARM out: a difference between store and recompute mode takes the port out (gate 11, stop rule 3)"
  exit 1
fi
if [[ "$ARM" == *-offload-* ]] && ! same ${OFFLOAD[@]+"${OFFLOAD[@]}"}; then
  echo "SKIP: the smokes of $STORE and ${OFFLOAD[*]} did not give bit-identical outputs in every array, so this job" \
    "leaves $ARM out: a difference of a mode with the offload leaves out the port's modes with the offload" \
    "(gate 11, stop rule 3)"
  exit 1
fi
exit 0
