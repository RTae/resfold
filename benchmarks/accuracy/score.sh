#!/bin/bash
# Score prepared run folders, keeping per-target results and a provenance log.
# Partial passes never publish a complete score file; existing published files stay untouched.
# Steps, scorer environments and restart rules: benchmarks/accuracy/README.md.
set -uo pipefail

usage() { echo "usage: score.sh tm|rule3|tm_all|all|pre NAME:ROOT:TARGETS.tsv ... ($*)" >&2; exit 2; }
refuse() { echo "REFUSED: $*" >&2; exit 3; }
now() { date -Is 2>/dev/null || date +%Y-%m-%dT%H:%M:%S%z; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
# the targets of a targets file: comments and blank lines skipped, as accuracy_gate.sh reads it
target_lines() { grep -v '^[[:space:]]*\(#\|$\)' "$1"; }
target_ids() { target_lines "$1" | awk '{print $1}'; }

C=$(cd "$(dirname "$0")/../.." && pwd -P)
STEP="${1:-}"
case "$STEP" in tm|rule3|tm_all|all|pre) ;; *) usage "no step" ;; esac
shift
(( $# > 0 )) || usage "no entry"

SCORE_WORKERS="${SCORE_WORKERS:-4}"
[[ "$SCORE_WORKERS" =~ ^[1-9][0-9]*$ ]] || usage "SCORE_WORKERS=$SCORE_WORKERS is no count"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  MAX_WORKERS="${SLURM_CPUS_PER_TASK:-1}"
else
  MAX_WORKERS=8
fi
(( SCORE_WORKERS <= MAX_WORKERS )) || usage "SCORE_WORKERS=$SCORE_WORKERS is more than $MAX_WORKERS here"
SCORE_VENV="${SCORE_VENV:-/mnt/fuse4_data/tae/venvs/boltz-cp-scoring}"
USALIGN="${USALIGN:-/mnt/fuse4_data/tae/tools/USalign/USalign}"   # benchmarks/accuracy/accuracy_gate.sh:25
AF3_REPO="${AF3_REPO:-/home/tae/boltz-cp/benchmarks-models/alphafold3}"   # benchmarks/accuracy/accuracy_gate.sh:19
AF3_PY="${AF3_PY:-$AF3_REPO/.venv/bin/python}"   # benchmarks/accuracy/accuracy_gate.sh:50
TM_SCRIPT="${SCORE_TM_SCRIPT:-$C/benchmarks/accuracy/score_structures.py}"
RULE3_SCRIPT="${SCORE_RULE3_SCRIPT:-$C/benchmarks/accuracy/score_interfaces_ligands.py}"
SCORE_PY="$AF3_PY"; [[ "$STEP" == rule3 ]] && SCORE_PY="$SCORE_VENV/bin/python"

# ROOTS keep the spelling of the entry, which the queue lines' ACC_ROOT and the collector's log keys use
NAMES=(); ROOTS=(); REAL_ROOTS=(); LISTS=()
for entry in "$@"; do
  name="${entry%%:*}"; rest="${entry#*:}"; root="${rest%%:*}"; root="${root%/}"; list="${rest#*:}"
  [[ "$entry" == *:*:* && "$name" =~ ^[A-Za-z0-9_-]+$ ]] || usage "entry '$entry' is not NAME:ROOT:TARGETS.tsv"
  [[ "$root" == /* && "$list" == /* ]] || usage "entry '$entry' needs absolute paths"
  [[ -d "$root" ]] || usage "no run folder $root"
  [[ -f "$list" ]] && target_lines "$list" >/dev/null || usage "no targets in $list"
  for other in "${NAMES[@]+"${NAMES[@]}"}"; do [[ "$other" != "$name" ]] || usage "two entries named $name"; done
  NAMES+=("$name"); ROOTS+=("$root"); REAL_ROOTS+=("$(cd "$root" && pwd -P)"); LISTS+=("$list")
done

[[ "${SCORE_OUT:-}" == /* ]] || usage "SCORE_OUT must be an absolute path"
parent=$(cd "$(dirname "$SCORE_OUT")" 2>/dev/null && pwd -P) || usage "no folder $(dirname "$SCORE_OUT")"
OUT="$parent/$(basename "$SCORE_OUT")"
for root in "${REAL_ROOTS[@]}"; do
  [[ "$OUT/" != "$root/"* ]] || refuse "SCORE_OUT $OUT lies under the run folder $root"
done
if [[ "$STEP" == rule3 || "$STEP" == all ]]; then
  [[ -f "${SCORE_CCD:-}" ]] || usage "rule3 needs SCORE_CCD, the CCD extract"
  [[ -x "$SCORE_VENV/bin/python" ]] || usage "no python in SCORE_VENV=$SCORE_VENV"
fi
if [[ "$STEP" != rule3 ]]; then
  [[ -x "$USALIGN" ]] || usage "no US-align at $USALIGN"
  [[ -x "$AF3_PY" ]] || usage "no python at AF3_PY=$AF3_PY"
fi
if [[ "$STEP" == rule3 ]]; then   # the swap search starts from US-align's map in ROOT/accuracy.csv
  for root in "${ROOTS[@]}"; do
    [[ -f "$root/accuracy.csv" ]] || refuse "rule3 needs $root/accuracy.csv: run tm first"
  done
fi
MODIFIED=$(git -C "$C" status --porcelain --untracked-files=no | wc -l | tr -d ' ')
(( MODIFIED == 0 )) || refuse "$C has $MODIFIED modified tracked files"
for pair in "SCORE_TM_SCRIPT:benchmarks/accuracy/score_structures.py" \
            "SCORE_RULE3_SCRIPT:benchmarks/accuracy/score_interfaces_ligands.py"; do
  seam="${pair%%:*}"
  [[ -n "${!seam:-}" ]] || git -C "$C" ls-files --error-unmatch "${pair#*:}" >/dev/null 2>&1 \
    || refuse "${pair#*:} is not tracked in $C"
done

mkdir -p "$OUT/tmp" "$OUT/mpl" "$OUT/cache"
exec 9>>"$OUT/score.lock"
flock -n 9 || refuse "another score.sh holds $OUT"
LOG="$OUT/score.log"
log() { printf '%s\n' "$*" | tee -a "$LOG"; }

# Keep the harness's CPU thread limits (benchmarks/accuracy/accuracy_gate.sh:116).
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$OUT/tmp" \
  MPLCONFIGDIR="$OUT/mpl" XDG_CACHE_HOME="$OUT/cache"

log "commit $(git -C "$C" rev-parse HEAD) $MODIFIED modified tracked files start $(now)"
log "# step $STEP, workers $SCORE_WORKERS, checkout $C"
log "# tm: $AF3_PY $TM_SCRIPT${SCORE_TM_SCRIPT:+ (seam SCORE_TM_SCRIPT)}"
log "# rule3: $SCORE_VENV/bin/python $RULE3_SCRIPT${SCORE_RULE3_SCRIPT:+ (seam SCORE_RULE3_SCRIPT)}"
if [[ "$STEP" != rule3 ]]; then
  log "# usalign $USALIGN: $("$USALIGN" -h 2>&1 | grep -m1 Version || echo 'no version line')"
fi
if [[ -n "${SCORE_CCD:-}" && -f "${SCORE_CCD:-}" ]]; then log "# ccd $SCORE_CCD sha256 $(sha256 "$SCORE_CCD")"; fi
for i in "${!NAMES[@]}"; do
  log "# entry ${NAMES[$i]} root ${ROOTS[$i]} targets ${LISTS[$i]} ($(target_lines "${LISTS[$i]}" | wc -l | tr -d ' '))"
done

# Require an actual seed row for every requested target, not just a header or mean rows.
has_scores() {
  [[ -f "$1" ]] || return 1
  "$SCORE_PY" -I - "$@" <<'PY'
import csv
import sys

expected = set(sys.argv[2:])
scored, errors = set(), False
with open(sys.argv[1], newline="") as handle:
    for row in csv.DictReader(handle, strict=True):
        errors |= row.get("status") == "error"
        if (row.get("seed") or "").isdigit() and row.get("program") and row.get("status") != "error":
            scored.add(row.get("target"))
sys.exit(0 if expected and expected <= scored and not errors else 1)
PY
}
export -f has_scores
export SCORE_PY

# One target's TM file: <dir>/<id>.csv, written as a temporary file and renamed when the scorer exits 0.
score_one() {
  local dir="$1" root="$2" extra="$3" id="$4" tmp
  has_scores "$dir/$id.csv" "$id" && return 0
  if [[ -e "$dir/$id.csv" || -L "$dir/$id.csv" ]]; then
    echo "$id: retrying cached $dir/$id.csv without scored samples" >&2
  fi
  tmp="$dir/$id.csv.tmp.$$"
  # shellcheck disable=SC2086
  if PYTHONPATH="$AF3_REPO/src" JAX_PLATFORMS=cpu nice -n 10 "$AF3_PY" "$TM_SCRIPT" --root "$root" --targets "$dir/$id.tsv" --usalign "$USALIGN" \
      --csv "$tmp" --residue-match align $extra > "$dir/$id.log" 2>&1 && has_scores "$tmp" "$id"; then
    mv "$tmp" "$dir/$id.csv"
  else
    rm -f "$tmp"
    return 1
  fi
}
export -f score_one
export AF3_REPO AF3_PY TM_SCRIPT USALIGN

# The per-target TM files of one entry. Prints how many targets have their file.
score_targets() {
  local kind="$1" root="$2" list="$3" dir="$4" extra=""
  [[ "$kind" == tm_all ]] && extra="--all-samples"
  mkdir -p "$dir"
  target_lines "$list" | awk -v d="$dir" '{f = d "/" $1 ".tsv"; print > f; close(f)}'
  target_ids "$list" | xargs -P "$SCORE_WORKERS" -I{} bash -c 'score_one "$@"' _ "$dir" "$root" "$extra" {}
  local have=0 id
  for id in $(target_ids "$list"); do has_scores "$dir/$id.csv" "$id" && have=$((have + 1)); done
  printf '%s\n' "$have"
}

# tm or tm_all of one entry: score, merge in TARGETS order, copy to ROOT without overwriting.
step_tm() {
  local kind="$1" name="$2" root="$3" list="$4" file start rc=0 merged missing="" id
  file=accuracy.csv; [[ "$kind" == tm_all ]] && file=accuracy_all_samples.csv
  if [[ -e "$root/$file" || -L "$root/$file" ]]; then
    if has_scores "$root/$file" $(target_ids "$list"); then
      log "$name $kind: output exists, skipped"; return 0
    fi
    log "$name $kind exit 1: incomplete or invalid published $root/$file preserved; inspect it before retrying"
    return 1
  fi
  start=$(date +%s)
  local dir="$OUT/$name/$kind"
  merged="$OUT/$name/$file"
  if [[ -e "$merged" || -L "$merged" ]]; then
    log "$name $kind exit 1: retained $merged already exists; choose a new SCORE_OUT"
    return 1
  fi
  score_targets "$kind" "$root" "$list" "$dir" > /dev/null
  : > "$merged.tmp"
  for id in $(target_ids "$list"); do
    if ! has_scores "$dir/$id.csv" "$id"; then missing="$missing $id"; continue; fi
    if [[ ! -s "$merged.tmp" ]]; then
      head -n 1 "$dir/$id.csv" > "$merged.tmp"
    elif [[ "$(head -n 1 "$dir/$id.csv")" != "$(head -n 1 "$merged.tmp")" ]]; then
      log "$name $kind exit 1 secs $(( $(date +%s) - start )) the header of $dir/$id.csv differs"; return 1
    fi
    tail -n +2 "$dir/$id.csv" >> "$merged.tmp"
  done
  if [[ -n "$missing" ]]; then
    log "$name $kind exit 1 secs $(( $(date +%s) - start )) no merge: the scorer failed on$missing (see $dir)"
    rm -f "$merged.tmp"; return 1
  fi
  mv "$merged.tmp" "$merged"
  cp -n "$merged" "$root/$file"
  cmp -s "$merged" "$root/$file" || rc=1
  log "$name $kind exit $rc secs $(( $(date +%s) - start )) wrote $(( $(wc -l < "$merged") - 1 )) rows to $root/$file"
  return "$rc"
}

step_pre() {
  local name="$1" root="$2" list="$3" start n tm all kept
  start=$(date +%s)
  n=$(target_lines "$list" | wc -l | tr -d ' ')
  tm=$(score_targets tm "$root" "$list" "$OUT/$name/tm")
  all=$(score_targets tm_all "$root" "$list" "$OUT/$name/tm_all")
  kept=$(( tm < all ? tm : all ))
  log "$name pre exit $(( kept == n ? 0 : 1 )) secs $(( $(date +%s) - start )) scored $kept of $n targets"
  (( kept == n ))
}

step_rule3() {
  local name="$1" root="$2" list="$3" start rc
  if [[ -e "$root/interfaces_ligands.csv" || -L "$root/interfaces_ligands.csv" ]]; then
    if has_scores "$root/interfaces_ligands.csv" $(target_ids "$list"); then
      log "$name rule3: output exists, skipped"; return 0
    fi
    log "$name rule3 exit 1: incomplete or invalid published $root/interfaces_ligands.csv preserved; inspect it before retrying"
    return 1
  fi
  if ! has_scores "$root/accuracy.csv" $(target_ids "$list"); then
    log "$name rule3: no complete scores in $root/accuracy.csv, not run"; return 1
  fi
  start=$(date +%s)
  nice -n 10 "$SCORE_VENV/bin/python" "$RULE3_SCRIPT" --root "$root" --targets "$list" --ccd "$SCORE_CCD" \
    --workers "$SCORE_WORKERS" > "$OUT/${name}_rule3.log" 2>&1
  rc=$?
  if (( rc == 0 )) && ! has_scores "$root/interfaces_ligands.csv" $(target_ids "$list"); then
    log "$name rule3: no complete scores in $root/interfaces_ligands.csv"; rc=1
  fi
  log "$name exit $rc secs $(( $(date +%s) - start )) $(tail -n 1 "$OUT/${name}_rule3.log")"
  return "$rc"
}

STATUS=0
case "$STEP" in
  all) STEPS="tm rule3 tm_all" ;;
  *) STEPS="$STEP" ;;
esac
for step in $STEPS; do
  for i in "${!NAMES[@]}"; do
    case "$step" in
      tm|tm_all) step_tm "$step" "${NAMES[$i]}" "${ROOTS[$i]}" "${LISTS[$i]}" || STATUS=1 ;;
      rule3) step_rule3 "${NAMES[$i]}" "${ROOTS[$i]}" "${LISTS[$i]}" || STATUS=1 ;;
      pre) step_pre "${NAMES[$i]}" "${ROOTS[$i]}" "${LISTS[$i]}" || STATUS=1 ;;
    esac
  done
done
log "done $(now)"
exit "$STATUS"
