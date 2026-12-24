#!/usr/bin/env bash
# Slurm wrapper for Gate 101: Band + Low-Rank TriMul/Z (101A) and Homomer Symmetry (101B) Audit.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G101_STAGE="${G101_STAGE:-audit}"
case "$G101_STAGE" in
  check|audit) ;;
  *) echo "ERROR: invalid G101_STAGE='$G101_STAGE'" >&2; exit 2 ;;
esac

export BACKEND="${G101_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate101}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G101_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G101_OUT_DIR:-$SF_DATA/measure/runs/gate101_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G101_CASES="${G101_CASES:-4k_10fd,8k_8vb4}"
G101_MODELS="${G101_MODELS:-af3,boltz2}"
G101_SEED="${G101_SEED:-1}"
G101_SKIP_101A="${G101_SKIP_101A:-0}"
G101_PREPARED_DIR="${G101_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"

echo "=== Gate 101 stage=$G101_STAGE cases=$G101_CASES models=$G101_MODELS skip_101a=$G101_SKIP_101A commit=$(git rev-parse --short HEAD) host=$(hostname) out=$OUT_DIR ==="

if [[ "$G101_STAGE" == "check" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate101_lowrank_and_symmetry_probe.py" --stage check
  exit 0
fi

EXTRA_FLAGS=()
if [[ "$G101_SKIP_101A" == "1" ]]; then
  EXTRA_FLAGS+=(--skip-101a)
fi

"$PY" "$REPO/benchmarks/accuracy/gate101_lowrank_and_symmetry_probe.py" \
  --stage audit \
  --out "$OUT_DIR" \
  --prepared-dir "$G101_PREPARED_DIR" \
  --cases "$G101_CASES" \
  --models "$G101_MODELS" \
  --seed "$G101_SEED" \
  --backend "${G101_BACKEND:-cute}" \
  ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}

echo "=== Gate 101 DONE out=$OUT_DIR ==="
