#!/usr/bin/env bash
# Slurm wrapper for Gate 102: Symmetry-Factored Pairformer Runtime Level-3 E2E Fold & Scoring Gate.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G102_STAGE="${G102_STAGE:-fold_and_score}"
case "$G102_STAGE" in
  check|fold_l3|score_l3|fold_and_score) ;;
  *) echo "ERROR: invalid G102_STAGE='$G102_STAGE'" >&2; exit 2 ;;
esac

export BACKEND="${G102_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate102}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G102_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G102_OUT_DIR:-$SF_DATA/measure/runs/gate102_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G102_CASES="${G102_CASES:-4k_10fd,8k_8vb4}"
G102_MODELS="${G102_MODELS:-af3,boltz2}"
G102_ARMS="${G102_ARMS:-orbit_avg,orbit_cyclic_relsym}"
G102_SEED="${G102_SEED:-1}"
G102_SAMPLES="${G102_SAMPLES:-5}"
G102_STEPS="${G102_STEPS:-200}"
G102_PREPARED_DIR="${G102_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
G102_CTRL_FOLDS_DIR="${G102_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate97_4k_ab_pro6000/l3_folds}"
G102_USALIGN="${G102_USALIGN:-$SF_DATA/tools/USalign/USalign}"
G102_MONLIB="${G102_MONLIB:-$SF_DATA/data/ccp4_monlib}"
G102_SCORE_PY="${G102_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"

echo "=== Gate 102 stage=$G102_STAGE cases=$G102_CASES models=$G102_MODELS arms=$G102_ARMS commit=$(git rev-parse --short HEAD) host=$(hostname) out=$OUT_DIR ==="

if [[ "$G102_STAGE" == "check" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate102_symmetry_factored_l3_gate.py" --stage check
  exit 0
fi

if [[ "$G102_STAGE" == "fold_l3" || "$G102_STAGE" == "fold_and_score" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate102_symmetry_factored_l3_gate.py" \
    --stage fold_l3 \
    --out "$OUT_DIR" \
    --prepared-dir "$G102_PREPARED_DIR" \
    --cases "$G102_CASES" \
    --models "$G102_MODELS" \
    --arms "$G102_ARMS" \
    --seed "$G102_SEED" \
    --samples "$G102_SAMPLES" \
    --steps "$G102_STEPS" \
    --backend "${G102_BACKEND:-cute}" \
    --resume
fi

if [[ "$G102_STAGE" == "score_l3" || "$G102_STAGE" == "fold_and_score" ]]; then
  SCORE_BIN="$PY"
  if [[ -x "$G102_SCORE_PY" ]]; then
    SCORE_BIN="$G102_SCORE_PY"
  fi
  "$SCORE_BIN" "$REPO/benchmarks/accuracy/gate102_symmetry_factored_l3_gate.py" \
    --stage score_l3 \
    --out "$OUT_DIR" \
    --ctrl-folds-dir "$G102_CTRL_FOLDS_DIR" \
    --prepared-dir "$G102_PREPARED_DIR" \
    --cases "$G102_CASES" \
    --models "$G102_MODELS" \
    --arms "$G102_ARMS" \
    --seed "$G102_SEED" \
    --usalign "$G102_USALIGN" \
    --monlib "$G102_MONLIB"
fi

echo "=== Gate 102 DONE out=$OUT_DIR ==="
