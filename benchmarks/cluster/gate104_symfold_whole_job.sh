#!/usr/bin/env bash
# Slurm wrapper for Gate 104: Whole-Pipeline Symmetry-Factored Co-Folding (Stage 0 + Stage 1A + Stage 1B).
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G104_STAGE="${G104_STAGE:-bench_and_score}"
case "$G104_STAGE" in
  profile_s0|trial_1a|check|bench_l4|score_l3|bench_and_score) ;;
  *)
    echo "ERROR: invalid G104_STAGE='$G104_STAGE' (expected profile_s0, trial_1a, check, bench_l4, score_l3, or bench_and_score)" >&2
    exit 2
    ;;
esac

if [[ "$G104_STAGE" == "score_l3" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G104_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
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
  export BACKEND="${G104_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate104}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G104_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G104_OUT_DIR:-$SF_DATA/measure/runs/gate104_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

# Comma-free defaults (use '+' to join multiple values for safe sbatch --export).
G104_CASES="${G104_CASES:-8k_8vb4}"
G104_SCAN_CASES="${G104_SCAN_CASES:-4k_10fd+8k_8vb4+12k_9r9h+16k_8wht+n1596_8uxt+n2624_9h1g+n4592_8fef}"
G104_MODELS="${G104_MODELS:-af3+boltz2}"
G104_ARMS="${G104_ARMS:-ctrl_bf16_offload+stage1_symdiff_cyclic}"
G104_SEED="${G104_SEED:-1}"
G104_SAMPLES="${G104_SAMPLES:-5}"
G104_STEPS="${G104_STEPS:-200}"
G104_BMM_DTYPE="${G104_BMM_DTYPE:-bf16}"
G104_AF3_L_ORB_DTYPE="${G104_AF3_L_ORB_DTYPE:-fp32}"
G104_BOLTZ2_L_ORB_DTYPE="${G104_BOLTZ2_L_ORB_DTYPE:-fp32}"
G104_L_ORB_BACKEND="${G104_L_ORB_BACKEND:-cute}"
G104_DENSE_BACKEND="${G104_DENSE_BACKEND:-cute}"
G104_TRIAL_REPEATS="${G104_TRIAL_REPEATS:-15}"
G104_TRIAL_WARMUP="${G104_TRIAL_WARMUP:-3}"
G104_TRIAL_SYNTHETIC="${G104_TRIAL_SYNTHETIC:-0}"
G104_PROFILE_RECYCLES="${G104_PROFILE_RECYCLES:-0}"
G104_PROFILE_SAMPLES="${G104_PROFILE_SAMPLES:-1}"
G104_PROFILE_STEPS="${G104_PROFILE_STEPS:-2}"
G104_SKIP_GPU_PROFILE="${G104_SKIP_GPU_PROFILE:-0}"
G104_PREPARED_DIR="${G104_PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
G104_CTRL_FOLDS_DIR="${G104_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate97_4k_ab_pro6000/l3_folds}"
G104_USALIGN="${G104_USALIGN:-$SF_DATA/tools/USalign/USalign}"
G104_MONLIB="${G104_MONLIB:-$SF_DATA/data/ccp4_monlib}"
G104_SCORE_PY="${G104_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
G104_SCORE_WORKERS="${G104_SCORE_WORKERS:-1}"
G104_RESUME="${G104_RESUME:-1}"

CASES_CSV="${G104_CASES//+/,}"
SCAN_CASES_CSV="${G104_SCAN_CASES//+/,}"
MODELS_CSV="${G104_MODELS//+/,}"
ARMS_CSV="${G104_ARMS//+/,}"

echo "=== Gate 104 stage=$G104_STAGE cases=$CASES_CSV models=$MODELS_CSV arms=$ARMS_CSV l_orb_backend=$G104_L_ORB_BACKEND af3_l_orb=$G104_AF3_L_ORB_DTYPE b2_l_orb=$G104_BOLTZ2_L_ORB_DTYPE score_workers=$G104_SCORE_WORKERS commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) host=$(hostname) job=${SLURM_JOB_ID:-local} out=$OUT_DIR ==="
if [[ "$G104_STAGE" != "score_l3" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

if [[ "$G104_STAGE" == "check" ]]; then
  "$PY" -u "$REPO/benchmarks/kernels/gate104_offset_l_orb_trial.py" --stage check
  "$PY" -u "$REPO/benchmarks/accuracy/gate104_symfold_whole_bench.py" --stage check
  exit 0
fi

if [[ "$G104_STAGE" == "profile_s0" ]]; then
  PROF_CMD=(
    "$PY" -u "$REPO/benchmarks/accuracy/gate104_symfold_whole_bench.py"
    --stage profile_s0
    --out "$OUT_DIR"
    --prepared-dir "$G104_PREPARED_DIR"
    --cases "$CASES_CSV"
    --scan-cases "$SCAN_CASES_CSV"
    --models "$MODELS_CSV"
    --seed "$G104_SEED"
    --backend "${G104_BACKEND:-cute}"
    --profile-recycles "$G104_PROFILE_RECYCLES"
    --profile-samples "$G104_PROFILE_SAMPLES"
    --profile-steps "$G104_PROFILE_STEPS"
  )
  if [[ "$G104_SKIP_GPU_PROFILE" == "1" ]]; then
    PROF_CMD+=(--skip-gpu-profile)
  fi
  "${PROF_CMD[@]}"
  echo "=== Gate 104 profile_s0 DONE out=$OUT_DIR ==="
  exit 0
fi

if [[ "$G104_STAGE" == "trial_1a" ]]; then
  TRIAL_CMD=(
    "$PY" -u "$REPO/benchmarks/kernels/gate104_offset_l_orb_trial.py"
    --stage trial
    --out "$OUT_DIR"
    --prepared-dir "$G104_PREPARED_DIR"
    --cases "$CASES_CSV"
    --models "$MODELS_CSV"
    --seed "$G104_SEED"
    --l-orb-backend "$G104_L_ORB_BACKEND"
    --dense-backend "$G104_DENSE_BACKEND"
    --warmup "$G104_TRIAL_WARMUP"
    --repeats "$G104_TRIAL_REPEATS"
  )
  if [[ "$G104_TRIAL_SYNTHETIC" == "1" ]]; then
    TRIAL_CMD+=(--synthetic)
  fi
  "${TRIAL_CMD[@]}"
  echo "=== Gate 104 trial_1a DONE out=$OUT_DIR ==="
  exit 0
fi

if [[ "$G104_STAGE" == "bench_l4" || "$G104_STAGE" == "bench_and_score" ]]; then
  BENCH_CMD=(
    "$PY" -u "$REPO/benchmarks/accuracy/gate104_symfold_whole_bench.py"
    --stage bench_l4
    --out "$OUT_DIR"
    --prepared-dir "$G104_PREPARED_DIR"
    --cases "$CASES_CSV"
    --models "$MODELS_CSV"
    --arms "$ARMS_CSV"
    --seed "$G104_SEED"
    --samples "$G104_SAMPLES"
    --steps "$G104_STEPS"
    --backend "${G104_BACKEND:-cute}"
    --bmm-dtype "$G104_BMM_DTYPE"
    --af3-l-orb-dtype "$G104_AF3_L_ORB_DTYPE"
    --boltz2-l-orb-dtype "$G104_BOLTZ2_L_ORB_DTYPE"
  )
  if [[ "$G104_RESUME" == "1" ]]; then
    BENCH_CMD+=(--resume)
  fi
  "${BENCH_CMD[@]}"
fi

if [[ "$G104_STAGE" == "score_l3" || "$G104_STAGE" == "bench_and_score" ]]; then
  SCORE_BIN="$PY"
  if [[ -x "$G104_SCORE_PY" ]]; then
    SCORE_BIN="$G104_SCORE_PY"
  fi
  "$SCORE_BIN" -u "$REPO/benchmarks/accuracy/gate104_symfold_whole_bench.py" \
    --stage score_l3 \
    --out "$OUT_DIR" \
    --ctrl-folds-dir "$G104_CTRL_FOLDS_DIR" \
    --prepared-dir "$G104_PREPARED_DIR" \
    --cases "$CASES_CSV" \
    --models "$MODELS_CSV" \
    --arms "$ARMS_CSV" \
    --seed "$G104_SEED" \
    --samples "$G104_SAMPLES" \
    --steps "$G104_STEPS" \
    --usalign "$G104_USALIGN" \
    --monlib "$G104_MONLIB" \
    --score-workers "$G104_SCORE_WORKERS"
fi

echo "=== Gate 104 DONE out=$OUT_DIR ==="
