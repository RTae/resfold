#!/usr/bin/env bash
# Slurm wrapper for Gate 105: Whole-Trunk Symmetry Factoring on Z_phys.
# Follows benchmarks/cluster/README.md: sources gpu_env.sh (which invokes card_guard.sh / node_cards.py),
# uses '+'-joined comma-free G105_* env vars safe for sbatch --export, and keeps caches/logs under $SF_DATA.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G105_STAGE="${G105_STAGE:-bench_and_score}"
case "$G105_STAGE" in
  check|bench_l4|score_l3|bench_and_score) ;;
  *)
    echo "ERROR: invalid G105_STAGE='$G105_STAGE' (expected check, bench_l4, score_l3, or bench_and_score)" >&2
    exit 2
    ;;
esac

if [[ "$G105_STAGE" == "score_l3" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G105_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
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
  export BACKEND="${G105_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate105}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G105_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G105_OUT_DIR:-$SF_DATA/measure/runs/gate105_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

# Comma-free defaults (use '+' to join multiple values for safe sbatch --export).
G105_CASES="${G105_CASES:-8k_8vb4}"
G105_MODELS="${G105_MODELS:-af3+boltz2}"
G105_ARMS="${G105_ARMS:-stage2_whole_trunk_cyclic}"
G105_SEED="${G105_SEED:-1}"
G105_SAMPLES="${G105_SAMPLES:-5}"
G105_STEPS="${G105_STEPS:-200}"
G105_RECYCLES="${G105_RECYCLES:-}"
G105_BACKEND="${G105_BACKEND:-cute}"
G105_L_ORB_BACKEND="${G105_L_ORB_BACKEND:-cute}"
G105_BMM_DTYPE="${G105_BMM_DTYPE:-bf16}"
G105_AF3_L_ORB_DTYPE="${G105_AF3_L_ORB_DTYPE:-fp32}"
G105_BOLTZ2_L_ORB_DTYPE="${G105_BOLTZ2_L_ORB_DTYPE:-fp32}"
G105_OPM_MODE="${G105_OPM_MODE:-auto}"
G105_ATOM_LAYOUT="${G105_ATOM_LAYOUT:-padded}"
G105_STREAM_CONF_THRESHOLD="${G105_STREAM_CONF_THRESHOLD:-6000}"
G105_FORCE_STREAM_CONF="${G105_FORCE_STREAM_CONF:-0}"
G105_PREPARED_DIR="${G105_PREPARED_DIR:-$SF_DATA/protein-sequence-input-data}"
if [[ ! -d "$G105_PREPARED_DIR" && -d "/home/tae/protein-sequence-input-data" ]]; then
  G105_PREPARED_DIR="/home/tae/protein-sequence-input-data"
fi
G105_CTRL_FOLDS_DIR="${G105_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate97_4k_ab_pro6000/l3_folds}"
G105_USALIGN="${G105_USALIGN:-$SF_DATA/tools/USalign/USalign}"
G105_MONLIB="${G105_MONLIB:-$SF_DATA/data/ccp4_monlib}"
G105_SCORE_PY="${G105_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
G105_SCORE_WORKERS="${G105_SCORE_WORKERS:-1}"
G105_RESUME="${G105_RESUME:-1}"

CASES_CSV="${G105_CASES//+/,}"
MODELS_CSV="${G105_MODELS//+/,}"
ARMS_CSV="${G105_ARMS//+/,}"

echo "=== Gate 105 stage=$G105_STAGE cases=$CASES_CSV models=$MODELS_CSV arms=$ARMS_CSV backend=$G105_BACKEND l_orb_backend=$G105_L_ORB_BACKEND opm_mode=$G105_OPM_MODE atom_layout=$G105_ATOM_LAYOUT af3_l_orb=$G105_AF3_L_ORB_DTYPE b2_l_orb=$G105_BOLTZ2_L_ORB_DTYPE score_workers=$G105_SCORE_WORKERS commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) host=$(hostname) job=${SLURM_JOB_ID:-local} out=$OUT_DIR ==="
if [[ "$G105_STAGE" != "score_l3" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

if [[ "$G105_STAGE" == "check" ]]; then
  "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py" --stage check --device cuda:0 --backend "$G105_BACKEND"
  echo "=== Gate 105 check DONE ==="
  exit 0
fi

if [[ "$G105_STAGE" == "bench_l4" || "$G105_STAGE" == "bench_and_score" ]]; then
  BENCH_CMD=(
    "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py"
    --stage bench_l4
    --out "$OUT_DIR"
    --prepared-dir "$G105_PREPARED_DIR"
    --cases "$CASES_CSV"
    --models "$MODELS_CSV"
    --arms "$ARMS_CSV"
    --seed "$G105_SEED"
    --samples "$G105_SAMPLES"
    --steps "$G105_STEPS"
    --backend "$G105_BACKEND"
    --l-orb-backend "$G105_L_ORB_BACKEND"
    --bmm-dtype "$G105_BMM_DTYPE"
    --af3-l-orb-dtype "$G105_AF3_L_ORB_DTYPE"
    --boltz2-l-orb-dtype "$G105_BOLTZ2_L_ORB_DTYPE"
    --opm-mode "$G105_OPM_MODE"
    --atom-layout "$G105_ATOM_LAYOUT"
    --stream-confidence-threshold "$G105_STREAM_CONF_THRESHOLD"
  )
  if [[ -n "$G105_RECYCLES" ]]; then
    BENCH_CMD+=(--recycles "$G105_RECYCLES")
  fi
  if [[ "$G105_FORCE_STREAM_CONF" == "1" ]]; then
    BENCH_CMD+=(--force-streamed-confidence)
  fi
  if [[ "$G105_RESUME" == "1" ]]; then
    BENCH_CMD+=(--resume)
  fi
  "${BENCH_CMD[@]}"
fi

if [[ "$G105_STAGE" == "score_l3" || "$G105_STAGE" == "bench_and_score" ]]; then
  SCORE_BIN="$PY"
  if [[ -x "$G105_SCORE_PY" ]]; then
    SCORE_BIN="$G105_SCORE_PY"
  fi
  "$SCORE_BIN" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py" \
    --stage score_l3 \
    --out "$OUT_DIR" \
    --ctrl-folds-dir "$G105_CTRL_FOLDS_DIR" \
    --prepared-dir "$G105_PREPARED_DIR" \
    --cases "$CASES_CSV" \
    --models "$MODELS_CSV" \
    --arms "$ARMS_CSV" \
    --seed "$G105_SEED" \
    --samples "$G105_SAMPLES" \
    --steps "$G105_STEPS" \
    --usalign "$G105_USALIGN" \
    --monlib "$G105_MONLIB" \
    --score-workers "$G105_SCORE_WORKERS"
fi

echo "=== Gate 105 DONE out=$OUT_DIR ==="
