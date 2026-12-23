#!/usr/bin/env bash
# Slurm wrapper for Gate 97: Executable Split-Precision Falsification Probe (97A + 97B).
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G97_STAGE="${G97_STAGE:-all}"
case "$G97_STAGE" in
  check|probe_97a|fold_97b|score_97b|fold_and_score_97b|all) ;;
  *) echo "ERROR: invalid G97_STAGE='$G97_STAGE'" >&2; exit 2 ;;
esac

if [[ "$G97_STAGE" == "score_97b" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G97_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G97_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate97}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G97_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G97_OUT_DIR:-$SF_DATA/measure/runs/gate97_${RUN_TAG}}"
FOLDS_DIR="${G97_FOLDS_DIR:-$OUT_DIR/l3_folds}"
mkdir -p "$OUT_DIR" "$FOLDS_DIR"

G97_MODELS="${G97_MODELS:-af3,boltz2}"
G97_ARMS="${G97_ARMS:-r8_mxfp8_read_bf16_op,r8_mxfp8_read_fp8_all}"
G97_CASE="${G97_CASE:-4k_10fd}"
G97_SEED="${G97_SEED:-1}"
G97_SAMPLES="${G97_SAMPLES:-5}"
G97_STEPS="${G97_STEPS:-200}"
G97_PREPARED_DIR="${G97_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
G97_SCORE_PY="${G97_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
G97_USALIGN="${G97_USALIGN:-$SF_DATA/tools/USalign}"
G97_MONLIB="${G97_MONLIB:-$SF_DATA/monlib}"

echo "=== Gate 97 stage=$G97_STAGE commit=$(git rev-parse --short HEAD) host=$(hostname) out=$OUT_DIR ==="

if [[ "$G97_STAGE" == "check" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate97_compute_on_split_probe.py" --stage check
  exit 0
fi

if [[ "$G97_STAGE" == "probe_97a" || "$G97_STAGE" == "all" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate97_compute_on_split_probe.py" \
    --stage probe_97a \
    --out "$OUT_DIR" \
    --folds-dir "$FOLDS_DIR" \
    --prepared-dir "$G97_PREPARED_DIR" \
    --models "$G97_MODELS" \
    --case "$G97_CASE" \
    --seed "$G97_SEED" \
    --samples "$G97_SAMPLES" \
    --steps "$G97_STEPS" \
    --backend "${G97_BACKEND:-cute}"
fi

if [[ "$G97_STAGE" == "fold_97b" || "$G97_STAGE" == "fold_and_score_97b" || "$G97_STAGE" == "all" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate97_compute_on_split_probe.py" \
    --stage fold_97b \
    --out "$OUT_DIR" \
    --folds-dir "$FOLDS_DIR" \
    --prepared-dir "$G97_PREPARED_DIR" \
    --models "$G97_MODELS" \
    --arms "$G97_ARMS" \
    --case "$G97_CASE" \
    --seed "$G97_SEED" \
    --samples "$G97_SAMPLES" \
    --steps "$G97_STEPS" \
    --backend "${G97_BACKEND:-cute}"
fi

if [[ "$G97_STAGE" == "score_97b" || "$G97_STAGE" == "fold_and_score_97b" || "$G97_STAGE" == "all" ]]; then
  CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$G97_SCORE_PY" "$REPO/benchmarks/accuracy/gate97_compute_on_split_probe.py" \
    --stage score_97b \
    --out "$OUT_DIR" \
    --folds-dir "$FOLDS_DIR" \
    --prepared-dir "$G97_PREPARED_DIR" \
    --models "$G97_MODELS" \
    --arms "$G97_ARMS" \
    --case "$G97_CASE" \
    --seed "$G97_SEED" \
    --usalign "$G97_USALIGN" \
    --monlib "$G97_MONLIB"
fi

echo "=== Gate 97 DONE out=$OUT_DIR ==="
