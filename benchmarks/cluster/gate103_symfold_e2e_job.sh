#!/usr/bin/env bash
# Slurm wrapper for Gate 103: Level-4 Paired E2E Speed, Peak VRAM, and Accuracy Benchmark.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G103_STAGE="${G103_STAGE:-bench_and_score}"
case "$G103_STAGE" in
  check|bench_l4|score_l3|bench_and_score) ;;
  *) echo "ERROR: invalid G103_STAGE='$G103_STAGE' (expected check, bench_l4, score_l3, or bench_and_score)" >&2; exit 2 ;;
esac

if [[ "$G103_STAGE" == "score_l3" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G103_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  if [[ ! -x "$PY" ]]; then
    export PY="${SF_DATA}/venvs/streamfold-cute020-py312-20261028/bin/python"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G103_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate103}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G103_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G103_OUT_DIR:-$SF_DATA/measure/runs/gate103_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

# Comma-free defaults (use '+' to join multiple values for safe sbatch --export).
G103_CASES="${G103_CASES:-4k_10fd}"
G103_MODELS="${G103_MODELS:-af3+boltz2}"
G103_ARMS="${G103_ARMS:-ctrl_bf16+pillar2_orbit_bf16}"
G103_SEED="${G103_SEED:-1}"
G103_SAMPLES="${G103_SAMPLES:-5}"
G103_STEPS="${G103_STEPS:-200}"
G103_BMM_DTYPE="${G103_BMM_DTYPE:-bf16}"
G103_P1_TRUNK_FMT="${G103_P1_TRUNK_FMT:-}"
G103_P1_DIFF_CACHE="${G103_P1_DIFF_CACHE:-}"
G103_PREPARED_DIR="${G103_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
G103_CTRL_FOLDS_DIR="${G103_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate97_4k_ab_pro6000/l3_folds}"
G103_USALIGN="${G103_USALIGN:-$SF_DATA/tools/USalign/USalign}"
G103_MONLIB="${G103_MONLIB:-$SF_DATA/data/ccp4_monlib}"
G103_SCORE_PY="${G103_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
G103_RESUME="${G103_RESUME:-1}"

CASES_CSV="${G103_CASES//+/,}"
MODELS_CSV="${G103_MODELS//+/,}"
ARMS_CSV="${G103_ARMS//+/,}"

echo "=== Gate 103 stage=$G103_STAGE cases=$CASES_CSV models=$MODELS_CSV arms=$ARMS_CSV bmm=$G103_BMM_DTYPE commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) host=$(hostname) job=${SLURM_JOB_ID:-local} out=$OUT_DIR ==="
if [[ "$G103_STAGE" != "score_l3" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

if [[ "$G103_STAGE" == "check" ]]; then
  "$PY" -u "$REPO/benchmarks/accuracy/gate103_symfold_e2e_bench.py" --stage check
  exit 0
fi

if [[ "$G103_STAGE" == "bench_l4" || "$G103_STAGE" == "bench_and_score" ]]; then
  BENCH_CMD=(
    "$PY" -u "$REPO/benchmarks/accuracy/gate103_symfold_e2e_bench.py"
    --stage bench_l4
    --out "$OUT_DIR"
    --prepared-dir "$G103_PREPARED_DIR"
    --cases "$CASES_CSV"
    --models "$MODELS_CSV"
    --arms "$ARMS_CSV"
    --seed "$G103_SEED"
    --samples "$G103_SAMPLES"
    --steps "$G103_STEPS"
    --backend "${G103_BACKEND:-cute}"
    --bmm-dtype "$G103_BMM_DTYPE"
  )
  if [[ -n "$G103_P1_TRUNK_FMT" ]]; then
    BENCH_CMD+=(--p1-trunk-fmt "$G103_P1_TRUNK_FMT")
  fi
  if [[ -n "$G103_P1_DIFF_CACHE" ]]; then
    BENCH_CMD+=(--p1-diff-cache "$G103_P1_DIFF_CACHE")
  fi
  if [[ "$G103_RESUME" == "1" ]]; then
    BENCH_CMD+=(--resume)
  fi
  "${BENCH_CMD[@]}"
fi

if [[ "$G103_STAGE" == "score_l3" || "$G103_STAGE" == "bench_and_score" ]]; then
  SCORE_BIN="$PY"
  if [[ -x "$G103_SCORE_PY" ]]; then
    SCORE_BIN="$G103_SCORE_PY"
  fi
  "$SCORE_BIN" -u "$REPO/benchmarks/accuracy/gate103_symfold_e2e_bench.py" \
    --stage score_l3 \
    --out "$OUT_DIR" \
    --ctrl-folds-dir "$G103_CTRL_FOLDS_DIR" \
    --prepared-dir "$G103_PREPARED_DIR" \
    --cases "$CASES_CSV" \
    --models "$MODELS_CSV" \
    --arms "$ARMS_CSV" \
    --seed "$G103_SEED" \
    --samples "$G103_SAMPLES" \
    --steps "$G103_STEPS" \
    --usalign "$G103_USALIGN" \
    --monlib "$G103_MONLIB"
fi

echo "=== Gate 103 DONE out=$OUT_DIR ==="
