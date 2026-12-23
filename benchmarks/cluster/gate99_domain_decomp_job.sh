#!/usr/bin/env bash
# Slurm wrapper for Gate 99: Concept 1 (#1A) Domain / Chain-Decomposed O(N^3) Co-Folding L2 Proof.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G99_STAGE="${G99_STAGE:-audit}"
case "$G99_STAGE" in
  check|audit) ;;
  *) echo "ERROR: invalid G99_STAGE='$G99_STAGE'" >&2; exit 2 ;;
esac

export BACKEND="${G99_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate99}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G99_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G99_OUT_DIR:-$SF_DATA/measure/runs/gate99_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G99_MODELS="${G99_MODELS:-af3,boltz2}"
G99_CASES="${G99_CASES:-4k_10fd,8k_8vb4}"
G99_SEED="${G99_SEED:-1}"
G99_AF3_RECYCLES="${G99_AF3_RECYCLES:-10}"
G99_BOLTZ2_RECYCLES="${G99_BOLTZ2_RECYCLES:-3}"
G99_PREPARED_DIR="${G99_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"

echo "=== Gate 99 stage=$G99_STAGE commit=$(git rev-parse --short HEAD) host=$(hostname) out=$OUT_DIR ==="

if [[ "$G99_STAGE" == "check" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate99_domain_decomp_probe.py" --stage check
  exit 0
fi

"$PY" "$REPO/benchmarks/accuracy/gate99_domain_decomp_probe.py" \
  --stage audit \
  --out "$OUT_DIR" \
  --prepared-dir "$G99_PREPARED_DIR" \
  --models "$G99_MODELS" \
  --cases "$G99_CASES" \
  --seed "$G99_SEED" \
  --af3-recycles "$G99_AF3_RECYCLES" \
  --boltz2-recycles "$G99_BOLTZ2_RECYCLES" \
  --backend "${G99_BACKEND:-cute}"

echo "=== Gate 99 DONE out=$OUT_DIR ==="
