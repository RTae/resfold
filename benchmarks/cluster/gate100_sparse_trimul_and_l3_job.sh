#!/usr/bin/env bash
# Slurm wrapper for Gate 100: Concept 2 TriMul GLU/Output-Gate L2 Audit + Anchor-Seeded Online-Skip L3 Gate.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G100_STAGE="${G100_STAGE:-all}"
case "$G100_STAGE" in
  check|audit_gates|audit_trimul_per_channel|fold_l3|score_l3|fold_and_score|l3_and_per_channel|all) ;;
  *) echo "ERROR: invalid G100_STAGE='$G100_STAGE'" >&2; exit 2 ;;
esac

export BACKEND="${G100_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate100}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G100_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G100_OUT_DIR:-$SF_DATA/measure/runs/gate100_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G100_MODELS="${G100_MODELS:-af3,boltz2}"
G100_ARMS="${G100_ARMS:-online_skip_tau8,online_skip_tau7}"
G100_CASE="${G100_CASE:-4k_10fd}"
G100_SEED="${G100_SEED:-1}"
G100_SAMPLES="${G100_SAMPLES:-5}"
G100_STEPS="${G100_STEPS:-200}"
G100_PREPARED_DIR="${G100_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
G100_CTRL_FOLDS_DIR="${G100_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate97_4k_ab_pro6000/l3_folds}"
G100_USALIGN="${G100_USALIGN:-$SF_DATA/tools/USalign/USalign}"
G100_MONLIB="${G100_MONLIB:-$SF_DATA/data/ccp4_monlib}"
G100_SCORE_PY="${G100_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"

echo "=== Gate 100 stage=$G100_STAGE commit=$(git rev-parse --short HEAD) host=$(hostname) out=$OUT_DIR ==="

if [[ "$G100_STAGE" == "check" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate100_sparse_trimul_and_l3.py" --stage check
  exit 0
fi

if [[ "$G100_STAGE" == "audit_gates" || "$G100_STAGE" == "all" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate100_sparse_trimul_and_l3.py" \
    --stage audit_gates \
    --out "$OUT_DIR" \
    --prepared-dir "$G100_PREPARED_DIR" \
    --models "$G100_MODELS" \
    --case "$G100_CASE" \
    --seed "$G100_SEED" \
    --backend "${G100_BACKEND:-cute}"
fi

if [[ "$G100_STAGE" == "audit_trimul_per_channel" || "$G100_STAGE" == "l3_and_per_channel" || "$G100_STAGE" == "all" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate100_sparse_trimul_and_l3.py" \
    --stage audit_trimul_per_channel \
    --out "$OUT_DIR" \
    --prepared-dir "$G100_PREPARED_DIR" \
    --models "$G100_MODELS" \
    --case "$G100_CASE" \
    --seed "$G100_SEED" \
    --backend "${G100_BACKEND:-cute}"
fi

if [[ "$G100_STAGE" == "fold_l3" || "$G100_STAGE" == "fold_and_score" || "$G100_STAGE" == "l3_and_per_channel" || "$G100_STAGE" == "all" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate100_sparse_trimul_and_l3.py" \
    --stage fold_l3 \
    --out "$OUT_DIR" \
    --prepared-dir "$G100_PREPARED_DIR" \
    --models "$G100_MODELS" \
    --arms "$G100_ARMS" \
    --case "$G100_CASE" \
    --seed "$G100_SEED" \
    --samples "$G100_SAMPLES" \
    --steps "$G100_STEPS" \
    --backend "${G100_BACKEND:-cute}" \
    --resume
fi

if [[ "$G100_STAGE" == "score_l3" || "$G100_STAGE" == "fold_and_score" || "$G100_STAGE" == "l3_and_per_channel" || "$G100_STAGE" == "all" ]]; then
  SCORE_BIN="$PY"
  if [[ -x "$G100_SCORE_PY" ]]; then
    SCORE_BIN="$G100_SCORE_PY"
  fi
  "$SCORE_BIN" "$REPO/benchmarks/accuracy/gate100_sparse_trimul_and_l3.py" \
    --stage score_l3 \
    --out "$OUT_DIR" \
    --ctrl-folds-dir "$G100_CTRL_FOLDS_DIR" \
    --prepared-dir "$G100_PREPARED_DIR" \
    --models "$G100_MODELS" \
    --arms "$G100_ARMS" \
    --case "$G100_CASE" \
    --seed "$G100_SEED" \
    --usalign "$G100_USALIGN" \
    --monlib "$G100_MONLIB"
fi

echo "=== Gate 100 DONE out=$OUT_DIR ==="
