#!/usr/bin/env bash
# Slurm wrapper for Gate 98: Recycle-Folded Head-Adaptive Sparse + Low-Bit + Host Co-Design Audit.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G98_STAGE="${G98_STAGE:-audit}"
case "$G98_STAGE" in
  check|audit) ;;
  *) echo "ERROR: invalid G98_STAGE='$G98_STAGE'" >&2; exit 2 ;;
esac

export BACKEND="${G98_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate98}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G98_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G98_OUT_DIR:-$SF_DATA/measure/runs/gate98_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G98_MODELS="${G98_MODELS:-af3,boltz2}"
G98_CASE="${G98_CASE:-4k_10fd}"
G98_SEED="${G98_SEED:-1}"
G98_SAMPLES="${G98_SAMPLES:-1}"
G98_STEPS="${G98_STEPS:-200}"
G98_PREPARED_DIR="${G98_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"

echo "=== Gate 98 stage=$G98_STAGE commit=$(git rev-parse --short HEAD) host=$(hostname) out=$OUT_DIR ==="

if [[ "$G98_STAGE" == "check" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate98_sparse_codesign_audit.py" --stage check
  exit 0
fi

"$PY" "$REPO/benchmarks/accuracy/gate98_sparse_codesign_audit.py" \
  --stage audit \
  --out "$OUT_DIR" \
  --prepared-dir "$G98_PREPARED_DIR" \
  --models "$G98_MODELS" \
  --case "$G98_CASE" \
  --seed "$G98_SEED" \
  --samples "$G98_SAMPLES" \
  --steps "$G98_STEPS" \
  --backend "${G98_BACKEND:-cute}"

echo "=== Gate 98 DONE out=$OUT_DIR ==="
