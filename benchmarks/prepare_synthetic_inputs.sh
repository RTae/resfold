#!/bin/bash
# Extend and verify a prepared synthetic input ladder on the CPU.
set -uo pipefail
usage() { echo "usage: prepare_synthetic_inputs.sh --node NODE [--first N] [--last N] [--step N] [--extra N,N,...]"
  exit 2; }
NODE_WANT="" FIRST=12416 LAST=14848 STEP=128 EXTRA=""
while (( $# )); do
  case $1 in
    --node) NODE_WANT=${2:-}; shift 2 ;;
    --first) FIRST=${2:-}; shift 2 ;;
    --last) LAST=${2:-}; shift 2 ;;
    --step) STEP=${2:-}; shift 2 ;;
    --extra) EXTRA=${2:-}; shift 2 ;;
    *) usage ;;
  esac
done
[[ -n "$NODE_WANT" ]] || usage
for v in "$FIRST" "$LAST" "$STEP"; do [[ "$v" =~ ^[1-9][0-9]*$ ]] || usage; done
[[ -z "$EXTRA" || "$EXTRA" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || usage
(( FIRST > 12288 && FIRST <= LAST )) || { echo "FAIL: the new lengths start above 12288, the last old one"; exit 2; }

MOUNT=/mnt/fuse4_data/tae
OLD=${PREP_OLD:-$MOUNT/inputs/synthetic/ladder-20261002}
OUT=${PREP_OUT:-}
[[ -n "$OUT" ]] || { echo "FAIL: set PREP_OUT to the new folder"; exit 2; }
CODE_REPO=${BOLTZ_CP_REPO:-}
[[ -n "$CODE_REPO" ]] || { echo "FAIL: set BOLTZ_CP_REPO to the checkout"; exit 2; }
AF3_REPO=${AF3_REPO:-/home/tae/boltz-cp/benchmarks-models/alphafold3}   # its environment lives only in /home
AF3_PY=$AF3_REPO/.venv/bin/python
SF_PY=${SF_PY:-/home/tae/boltz-cp/.venv/bin/python}
HARNESS=$CODE_REPO/benchmarks/fuse   # official_af3_memory.py and tier1_manifest_20261002.py
HELPER=$CODE_REPO/benchmarks/synthetic_inputs.py
REV_EXPECT=c0f97eda2f1f482fd94d3a38bece18c7069b4a5c
CCD_SHA=7a56bed853e5308846d87c67e4a5eea8a84851378a5b0b0f7f19fa4170270ea0   # prep_tier1_inputs_20261002.sh:42-43
SETS_SHA=c2caf0e57d098e44c476f0116e20e976018687c3a593e3c50326a25f9bb4f164
CPU_EXPECT=${PREP_CPU:-INTEL(R) XEON(R) GOLD 6530}
DET=${PREP_DET:-12288}
PARALLEL=${PARALLEL:-4}
OLD_LENGTHS=$(seq 1024 128 12288 | tr '\n' ' ')
NEW_LENGTHS=$( { seq "$FIRST" "$STEP" "$LAST"; tr ',' '\n' <<< "$EXTRA"; } | grep . | sort -n -u | tr '\n' ' ')
for n in $NEW_LENGTHS; do
  [[ " $OLD_LENGTHS " != *" $n "* ]] || { echo "FAIL: $n is an old length, which OUT links"; exit 2; }
done
LOGS=$OUT/logs
stamp() { date -Is; }

if [[ "${PREP_DRY_RUN:-0}" == 1 ]]; then
  echo "old $OLD"
  echo "out $OUT"
  echo "link $(wc -w <<< "$OLD_LENGTHS") lengths: $OLD_LENGTHS"
  echo "determinism $DET"
  echo "new $(wc -w <<< "$NEW_LENGTHS") lengths: $NEW_LENGTHS"
  for n in $NEW_LENGTHS; do
    echo "prepare $AF3_PY $HARNESS/official_af3_memory.py prepare --batch-cache" \
      "$OUT/query_only_official_n${n}_${REV_EXPECT:0:12}.pkl.zst --status-json $LOGS/prepare_status_n${n}.json" \
      "--af3-revision $REV_EXPECT --seq-len $n --feature-profile official --seed 1"
  done
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 2; }
mkdir -p "$OUT" "$LOGS"
JOB=$SLURM_JOB_ID
echo "== $(stamp) job $JOB on $(hostname -s)"
fail() { echo "FAIL: $*"; exit 1; }

# ---- 1. Guards ----------------------------------------------------------------------------------
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME=$MOUNT/cache/xdg TMPDIR=$MOUNT/bench_v2/tmp/$JOB
mkdir -p "$TMPDIR"
unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION TF_FORCE_UNIFIED_MEMORY
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$AF3_REPO/src"   # the AF3 environment reads its source here (ceiling_gate_fuse.sh)
NODE=$(hostname -s)
REV=$(git -C "$AF3_REPO" rev-parse HEAD)
COMMIT_FULL=$(git -C "$CODE_REPO" rev-parse HEAD)
MODIFIED=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no | wc -l)
CPU_MODEL=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
AVX512=$(grep -q -w avx512f /proc/cpuinfo && echo yes || echo no)
echo "== code $COMMIT_FULL ($MODIFIED modified tracked files), AF3 $REV"
echo "== CPU: $CPU_MODEL, avx512f=$AVX512, $(nproc) CPUs visible, PARALLEL=$PARALLEL"
[[ "$NODE" == "$NODE_WANT" ]] || fail "node is $NODE, not $NODE_WANT"
[[ -z "${PREP_COMMIT:-}" || "$COMMIT_FULL" == "$PREP_COMMIT"* ]] || fail "checkout is at $COMMIT_FULL, not $PREP_COMMIT"
(( MODIFIED == 0 )) || fail "checkout has $MODIFIED modified tracked files"
[[ "$REV" == "$REV_EXPECT" ]] || fail "AF3 is at $REV, not $REV_EXPECT"
[[ "$CPU_MODEL" == "$CPU_EXPECT" ]] || fail "CPU is '$CPU_MODEL', not '$CPU_EXPECT'"
[[ "$AVX512" == yes ]] || fail "no avx512f"
[[ -s "$OLD/SHA256SUMS" && -s "$OLD/manifest.csv" ]] || fail "no SHA256SUMS and manifest.csv in $OLD"
lscpu > "$LOGS/lscpu_${JOB}.txt"
"$AF3_PY" "$HARNESS/tier1_manifest_20261002.py" ccd --ccd-sha "$CCD_SHA" --sets-sha "$SETS_SHA" \
  || fail "the CCD pickles differ from those of $OLD"

prep_one() {  # N DIR: the command of prep_tier1_inputs_20261002.sh:134-147
  local n=$1 dir=$2
  local cache="$dir/query_only_official_n${n}_${REV:0:12}.pkl.zst"
  if [[ -s "$cache" ]]; then echo "exists $cache"; return 0; fi
  local t0=$SECONDS
  nice -n 10 "$AF3_PY" "$HARNESS/official_af3_memory.py" prepare \
    --batch-cache "$cache" --status-json "$dir/logs/prepare_status_n${n}.json" \
    --af3-revision "$REV" --seq-len "$n" --feature-profile official --seed 1 \
    > "$dir/logs/prepare_n${n}.log" 2>&1
  local rc=$?
  echo "N=$n exit=$rc wall_s=$((SECONDS - t0))"
  return $rc
}
export -f prep_one
export AF3_PY HARNESS REV

# ---- 2. Determinism against OLD ------------------------------------------------------------------
SCRATCH=$TMPDIR/determinism; mkdir -p "$SCRATCH/logs"
echo "== $(stamp) determinism: $DET"
prep_one "$DET" "$SCRATCH" || fail "the rebuild of $DET failed ($SCRATCH/logs/prepare_n${DET}.log)"
"$AF3_PY" "$HARNESS/tier1_manifest_20261002.py" determinism --old "$OLD" --new "$SCRATCH" --revision "$REV" \
  --lengths "$DET" --out-json "$LOGS/determinism_${JOB}.json" || fail "the rebuilt $DET differs from $OLD's batch"
cp -p "$SCRATCH/logs/prepare_n${DET}.log" "$LOGS/determinism_prepare_n${DET}_${JOB}.log"

# ---- 3. Link the old lengths ---------------------------------------------------------------------
echo "== $(stamp) link $(wc -w <<< "$OLD_LENGTHS") lengths of $OLD"
python3 "$HELPER" link --old "$OLD" --out "$OUT" --lengths "$OLD_LENGTHS" \
  || fail "the links of $OLD"

# ---- 4. Prepare the new lengths ------------------------------------------------------------------
echo "== $(stamp) prepare $(wc -w <<< "$NEW_LENGTHS") lengths, $PARALLEL at a time: $NEW_LENGTHS"
printf '%s\n' $NEW_LENGTHS | sort -n -r | xargs -P "$PARALLEL" -I{} bash -c "prep_one {} '$OUT'"
rc_prep=$?
echo "== $(stamp) prepare done, xargs exit $rc_prep"
(( rc_prep == 0 )) || fail "a length did not prepare (xargs exit $rc_prep); see $LOGS/prepare_n*.log"

# ---- 5. Read back in StreamFold and official AF3 -------------------------------------------------
echo "== $(stamp) StreamFold read-back (CPU)"
PYTHONPATH="$CODE_REPO:$CODE_REPO/benchmarks/run" nice -n 10 "$SF_PY" "$HELPER" readback \
  --out "$OUT" --lengths "$NEW_LENGTHS" --jsonl "$LOGS/readback_streamfold_${JOB}.jsonl"
rc_sf=$?
echo "== $(stamp) official AF3 read-back and the rows of the new lengths"
nice -n 10 "$AF3_PY" "$HARNESS/tier1_manifest_20261002.py" manifest --out "$OUT" --old-manifest "$OLD/manifest.csv" \
  --revision "$REV" --commit "${COMMIT_FULL:0:8}" --job "$JOB" --old-job none --old-commit none --node "$NODE" \
  --cpu-model "$CPU_MODEL" --avx512 "$AVX512" --harness-dir "$HARNESS" --lengths $NEW_LENGTHS --old-lengths 0 \
  --sf-readback "$LOGS/readback_streamfold_${JOB}.jsonl" --ccd-sha "$CCD_SHA" --sets-sha "$SETS_SHA"
rc_manifest=$?
mv "$OUT/manifest.csv" "$OUT/manifest_made_${JOB}.csv" || fail "the AF3 read-back wrote no manifest.csv"
mv "$OUT/SHA256SUMS" "$OUT/SHA256SUMS_made_${JOB}" || fail "the AF3 read-back wrote no SHA256SUMS"

# ---- 6. Merge the old and the new rows -----------------------------------------------------------
echo "== $(stamp) manifest.csv and SHA256SUMS"
python3 "$HELPER" merge --out "$OUT" --old-manifest "$OLD/manifest.csv" \
  --new-manifest "$OUT/manifest_made_${JOB}.csv" --linked "$OLD_LENGTHS" --made "$NEW_LENGTHS"
rc_merge=$?
rm -rf "$TMPDIR"
echo "== $(stamp) done: StreamFold read-back $rc_sf, AF3 read-back $rc_manifest, merge $rc_merge"
(( rc_sf == 0 && rc_manifest == 0 && rc_merge == 0 )) || exit 1
