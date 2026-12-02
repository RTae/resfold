#!/bin/bash
# Prepare the checked synthetic ladder and real complexes in a CPU job.
# Reuse the original CCD and verify arrays before writing. Commands: README.md.
set -uo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }

CODE_REPO=${BOLTZ_CP_REPO:?set BOLTZ_CP_REPO to the clone}
EXPECT_COMMIT=${EXPECT_COMMIT:-2560d070f0028523febfdf6bff5e10e6995afddd}
MOUNT=/mnt/fuse4_data/tae
JOBS=$MOUNT/bench_v2/jobs
OLD=$MOUNT/bench_v2/tier1_inputs
OUT=${PREP_OUT:-$MOUNT/inputs/synthetic/ladder-20261002}
SRC=$MOUNT/inputs/real/targets/fold_inputs_msa_v3
LOGS=$OUT/logs
AF3_REPO=/home/tae/boltz-cp/alphafold3
AF3_PY=$AF3_REPO/.venv/bin/python
SF_PY=/home/tae/boltz-cp/.venv/bin/python
REV_EXPECT=c0f97eda2f1f482fd94d3a38bece18c7069b4a5c
CCD_SHA=7a56bed853e5308846d87c67e4a5eea8a84851378a5b0b0f7f19fa4170270ea0
SETS_SHA=c2caf0e57d098e44c476f0116e20e976018687c3a593e3c50326a25f9bb4f164
CPU_EXPECT="INTEL(R) XEON(R) GOLD 6530"
OLD_JOB=11718
OLD_COMMIT=2afeb10
OLD_LENGTHS="1024 2048 3072 4096 4608 5120 5376 5632 5888 6144 6656 7168 7680 8192 8704 9216"
DET_LENGTHS="1024 4096"
COMPLEXES="7suc:2748:3072 9rvy:3708:4096 9lay:4371:4608"
PARALLEL=${PARALLEL:-4}
TRIES=${PREP_TRIES:-48}
DELAY=${PREP_DELAY_MIN:-30}
ME=$(id -un)
mkdir -p "$OUT" "$LOGS"
stamp() { date -Is; }
TRY=$(( ${SLURM_RESTART_COUNT:-0} + 1 ))
echo "== $(stamp) job $SLURM_JOB_ID try $TRY of $TRIES on $(hostname)"

# ---- 0. Wait for the time runs of record -------------------------------------------------------
hold_off() {
  echo "== $(stamp) hold: $1"
  if (( TRY >= TRIES )); then echo "FAIL: still held after $TRY tries; no work done"; exit 69; fi
  trap '' TERM  # Slurm sends SIGTERM at the requeue; the shell must live to set the delay
  local out
  if ! out=$(scontrol requeue "$SLURM_JOB_ID" 2>&1); then
    echo "FAIL: Slurm refused to requeue ($out); no work done"; exit 69
  fi
  if out=$(scontrol update JobId="$SLURM_JOB_ID" StartTime="now+${DELAY}minutes" 2>&1); then
    echo "== requeued; the next try starts in $DELAY minutes or later"
  else
    echo "WARN: requeued, but Slurm refused the delay ($out)"
  fi
  exit 75
}
queue=$(squeue -h -a -u "$ME" -o "%i|%j|%T|%N|%o" 2>&1) || hold_off "squeue failed ($queue), so the node cannot be checked"
blockers=$(printf '%s\n' "$queue" | awk -F'|' -v me="$SLURM_JOB_ID" '
  $1 == me || $1 == "" { next }
  $3 ~ /^(COMPLETED|CANCELLED|FAILED|TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|OUT_OF_MEMORY)$/ { next }
  $2 ~ /^t80-/ { print; next }
  $3 == "RUNNING" && $4 ~ /(^|,)fuse1(,|$)/ && tolower($2 " " $5) ~ /(timing|trace|nsys|t80-|ol-t|spread|sf_benchmark_gate|-time|time-|_time|time_)/ { print }')
[[ -z "$blockers" ]] || hold_off "time runs of record are queued or running: $(printf '%s' "$blockers" | tr '\n' ';')"
echo "== no time run of record is queued or running; tae's jobs: $(printf '%s' "$queue" | cut -d'|' -f1-4 | tr '\n' ' ')"

node_log=$LOGS/node_${SLURM_JOB_ID}.log
( while true; do
    echo "## $(stamp)"
    free -g | sed -n '1,2p'
    squeue -h -a -w "$(hostname -s)" -o "%i %u %j %T %b %C" 2>&1
    sleep 60
  done ) >> "$node_log" 2>&1 &
NODE_LOOP=$!
trap 'kill $NODE_LOOP 2>/dev/null' EXIT

# ---- Identity and guards -----------------------------------------------------------------------
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME=$MOUNT/cache/xdg PIP_CACHE_DIR=$MOUNT/cache/pip UV_CACHE_DIR=$MOUNT/cache/uv
export TRITON_CACHE_DIR=$MOUNT/cache/triton-streamfold HF_HOME=$MOUNT/cache/hf TORCH_HOME=$MOUNT/cache/torch
export MPLCONFIGDIR=$MOUNT/cache/mpl TORCH_EXTENSIONS_DIR=$MOUNT/cache/torch_extensions
export TMPDIR=$MOUNT/bench_v2/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"
unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION TF_FORCE_UNIFIED_MEMORY
export CUDA_VISIBLE_DEVICES=""

fail() { echo "FAIL: $*"; exit 2; }
REV=$(git -C "$AF3_REPO" rev-parse HEAD)
COMMIT_FULL=$(git -C "$CODE_REPO" rev-parse HEAD)
COMMIT=${COMMIT_FULL:0:8}
MODIFIED=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no | wc -l)
CPU_MODEL=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
AVX512=$(grep -q -w avx512f /proc/cpuinfo && echo yes || echo no)
NODE=$(hostname -s)
echo "== code $COMMIT_FULL ($MODIFIED modified tracked files), AF3 $REV"
echo "== CPU: $CPU_MODEL, avx512f=$AVX512, $(nproc) CPUs visible, PARALLEL=$PARALLEL"
[[ "$NODE" == fuse1 ]] || fail "node is $NODE, not fuse1"
[[ "$COMMIT_FULL" == "$EXPECT_COMMIT" ]] || fail "clone is at $COMMIT_FULL, not $EXPECT_COMMIT"
[[ "$MODIFIED" -eq 0 ]] || fail "clone has $MODIFIED modified tracked files"
[[ "$REV" == "$REV_EXPECT" ]] || fail "AF3 is at $REV, not $REV_EXPECT"
[[ "$CPU_MODEL" == "$CPU_EXPECT" ]] || fail "CPU is '$CPU_MODEL', not '$CPU_EXPECT'"
[[ "$AVX512" == yes ]] || fail "no avx512f"
lscpu > "$LOGS/lscpu_${SLURM_JOB_ID}.txt"
grep -o -w 'avx512[a-z_0-9]*' /proc/cpuinfo | sort -u | tr '\n' ' ' > "$LOGS/avx512_flags_${SLURM_JOB_ID}.txt"
mkdir -p "$OUT/jobs"
for f in "$JOBS/prep_tier1_inputs_20261002.sh" "$JOBS/tier1_manifest_20261002.py" "$JOBS/tier1_sf_readback_20261002.py"; do
  cp -p "$f" "$OUT/jobs/$(basename "$f")"
done
( cd "$OUT/jobs" && sha256sum ./*.sh ./*.py > "SHA256SUMS_job${SLURM_JOB_ID}" )
HARNESS=$CODE_REPO/benchmarks/fuse
MANIFEST_PY=$OUT/jobs/tier1_manifest_20261002.py
SF_READBACK_PY=$OUT/jobs/tier1_sf_readback_20261002.py
"$AF3_PY" "$MANIFEST_PY" ccd --ccd-sha "$CCD_SHA" --sets-sha "$SETS_SHA" || fail "CCD pickles differ from job $OLD_JOB's"

prep_one() {  # N DIR: job 11718's command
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

# ---- 1. Determinism against job 11718 ----------------------------------------------------------
DET=$TMPDIR/determinism; mkdir -p "$DET/logs"
echo "== $(stamp) determinism: $DET_LENGTHS"
for n in $DET_LENGTHS; do prep_one "$n" "$DET" || fail "determinism rebuild of $n failed ($DET/logs/prepare_n${n}.log)"; done
"$AF3_PY" "$MANIFEST_PY" determinism --old "$OLD" --new "$DET" --revision "$REV" --lengths $DET_LENGTHS \
  --out-json "$LOGS/determinism_${SLURM_JOB_ID}.json" || fail "the rebuilt batches differ from job $OLD_JOB's"
for n in $DET_LENGTHS; do cp -p "$DET/logs/prepare_n${n}.log" "$LOGS/determinism_prepare_n${n}.log"; done

# ---- 2. Reuse job 11718's 16 batches -----------------------------------------------------------
echo "== $(stamp) reuse job $OLD_JOB's batches"
: > "$LOGS/reuse_${SLURM_JOB_ID}.tsv"
for n in $OLD_LENGTHS; do
  f=query_only_official_n${n}_${REV:0:12}.pkl.zst
  want=$(awk -v f="$f" '$2 == f {print $1}' "$OLD/SHA256SUMS")
  [[ -n "$want" ]] || fail "$f is not in $OLD/SHA256SUMS"
  if [[ -e "$OUT/$f" ]]; then
    have=$(sha256sum "$OUT/$f" | cut -c1-64)
    [[ "$have" == "$want" ]] || fail "$OUT/$f exists with sha256 $have, not job $OLD_JOB's $want; kept as it is"
  else
    cp -p "$OLD/$f" "$OUT/$f.tmp.$$"
    have=$(sha256sum "$OUT/$f.tmp.$$" | cut -c1-64)
    [[ "$have" == "$want" ]] || { rm -f "$OUT/$f.tmp.$$"; fail "copy of $f has sha256 $have, not $want"; }
    mv -n "$OUT/$f.tmp.$$" "$OUT/$f"
  fi
  printf '%s\t%s\t%s\t%s\n' "$n" "$f" "$want" "$OLD/$f" >> "$LOGS/reuse_${SLURM_JOB_ID}.tsv"
done
echo "== reused $(wc -l < "$LOGS/reuse_${SLURM_JOB_ID}.tsv") batches"

# ---- 3. The 73 new synthetic lengths -----------------------------------------------------------
NEW_LENGTHS=$(for n in $(seq 12288 -128 1024); do [[ " $OLD_LENGTHS " == *" $n "* ]] || echo "$n"; done | tr '\n' ' ')
echo "== $(stamp) prepare $(wc -w <<< "$NEW_LENGTHS") lengths, $PARALLEL at a time: $NEW_LENGTHS"
printf '%s\n' $NEW_LENGTHS | xargs -P "$PARALLEL" -I{} bash -c "prep_one {} '$OUT'"
rc_prep=$?
echo "== $(stamp) prepare done, xargs exit $rc_prep"

# ---- 4. The three complexes --------------------------------------------------------------------
complex_one() {  # name:tokens:bucket
  local p=${1%%:*} rest=${1#*:}; local tok=${rest%%:*} bucket=${rest#*:}
  local dir=$OUT/complexes/$p; mkdir -p "$dir"
  local t0=$SECONDS
  nice -n 10 "$AF3_PY" "$HARNESS/prep_target.py" --af3-repo "$AF3_REPO" stage \
    --fold-input "$SRC/$p.json" --seeds 1 2 3 4 5 --out "$dir/$p.json" > "$LOGS/complex_${p}_stage.log" 2>&1 \
    || { echo "$p stage FAIL"; return 1; }
  local k
  for k in 1 2; do
    nice -n 10 "$AF3_PY" "$HARNESS/prep_target.py" --af3-repo "$AF3_REPO" featurise \
      --fold-input "$dir/$p.json" --seeds 1 --out-dir "$dir" > "$LOGS/complex_${p}_featurise${k}.log" 2>&1 \
      || { echo "$p featurise run $k FAIL"; return 1; }
  done
  local line; line=$(grep '^{"seed": 1' "$LOGS/complex_${p}_featurise1.log" | tail -1)
  local got_tok got_bucket
  got_tok=$(sed -n 's/.*"tokens": \([0-9]*\).*/\1/p' <<< "$line")
  got_bucket=$(sed -n 's/.*"bucket": \([0-9]*\).*/\1/p' <<< "$line")
  if [[ "$got_tok" != "$tok" || "$got_bucket" != "$bucket" ]]; then
    echo "$p FAIL: tokens $got_tok bucket $got_bucket, expected $tok and $bucket"; return 1
  fi
  echo "$p ok: tokens $got_tok bucket $got_bucket, featurised twice with equal arrays, wall_s=$((SECONDS - t0))"
}
export -f complex_one
export OUT LOGS SRC AF3_REPO
echo "== $(stamp) complexes: $COMPLEXES"
printf '%s\n' $COMPLEXES | xargs -P 3 -I{} bash -c 'complex_one {}'
rc_complex=$?
echo "== $(stamp) complexes done, xargs exit $rc_complex"

# ---- 5. Read back and write the manifest -------------------------------------------------------
ALL_LENGTHS=$(seq 1024 128 12288 | tr '\n' ' ')
echo "== $(stamp) StreamFold read-back (CPU)"
PYTHONPATH="$CODE_REPO:$CODE_REPO/benchmarks" nice -n 10 "$SF_PY" "$SF_READBACK_PY" --out "$OUT" \
  --revision "$REV" --lengths $ALL_LENGTHS --complexes $COMPLEXES --jsonl "$LOGS/readback_streamfold_${SLURM_JOB_ID}.jsonl"
rc_sf=$?
echo "== $(stamp) official AF3 read-back and manifest"
nice -n 10 "$AF3_PY" "$MANIFEST_PY" manifest --out "$OUT" --old-manifest "$OLD/manifest.csv" \
  --revision "$REV" --commit "$COMMIT" --job "$SLURM_JOB_ID" --old-job "$OLD_JOB" --old-commit "$OLD_COMMIT" \
  --node "$NODE" --cpu-model "$CPU_MODEL" --avx512 "$AVX512" --harness-dir "$HARNESS" \
  --lengths $ALL_LENGTHS --old-lengths $OLD_LENGTHS --complexes $COMPLEXES \
  --sf-readback "$LOGS/readback_streamfold_${SLURM_JOB_ID}.jsonl" --ccd-sha "$CCD_SHA" --sets-sha "$SETS_SHA"
rc_manifest=$?
rm -rf "$TMPDIR"
echo "== $(stamp) done: prepare $rc_prep, complexes $rc_complex, StreamFold read-back $rc_sf, manifest $rc_manifest"
(( rc_prep == 0 && rc_complex == 0 && rc_sf == 0 && rc_manifest == 0 )) || exit 1
