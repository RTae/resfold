#!/usr/bin/env bash
# Slurm wrapper for Gate 95: Fast Fused Bias-LSE Multipole Attention, MXFP8 Z_hi (P3) & Hybrid Diffusion.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G95_STAGE="${G95_STAGE:-check}"
case "$G95_STAGE" in
  check|microbench|fold|score) ;;
  *) echo "ERROR: invalid G95_STAGE='$G95_STAGE' (expected check, microbench, fold, or score)" >&2; exit 2 ;;
esac

USE_GPU=1
if [[ "$G95_STAGE" == "score" ]] || [[ "$G95_STAGE" == "check" && "${G95_DEVICE:-cpu}" == "cpu" ]]; then
  USE_GPU=0
fi

if [[ "$USE_GPU" == "0" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G95_STAGE" == "score" ]]; then
    export PY="${G95_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G95_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G95_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate95}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate95}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G95_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G95_OUT_DIR:-$SF_DATA/measure/runs/gate95_${G95_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G95_MODELS="${G95_MODELS:-af3+boltz2}"
G95_CASES="${G95_CASES:-4k_10fd}"
G95_ARMS="${G95_ARMS:-drop_triattn_lse10+multipole_triattn_lse10_mxfp8+multipole_triattn_lse15_mxfp8+drop_diff_lse12_3d+multipole_diff_lse12_3d_u2+multipole_e2e_unified_15}"
G95_SEEDS="${G95_SEEDS:-1}"
G95_SEED="${G95_SEED:-1}"
G95_CTRL_DIR="${G95_CTRL_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G95_BACKEND="${G95_BACKEND:-cute}"
G95_MB_LENGTHS="${G95_MB_LENGTHS:-2048+4096}"

DEVICE_ARG="${G95_DEVICE:-cuda:0}"
if [[ "$USE_GPU" == "0" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 95 Fast Fused Bias-LSE Multipole ($G95_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G95_STAGE  Backend: $G95_BACKEND  Models: ${G95_MODELS//+/,}  Cases: ${G95_CASES//+/,}  Arms: ${G95_ARMS//+/,}  Seeds: ${G95_SEEDS//+/,}  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate95_fast_multipole_gate.py"
  --stage "$G95_STAGE"
  --prepared-dir "${G95_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G95_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G95_MODELS//+/,}"
  --cases "${G95_CASES//+/,}"
  --arms "${G95_ARMS//+/,}"
  --seeds "${G95_SEEDS//+/,}"
  --seed "$G95_SEED"
  --band-rows "${G95_BAND_ROWS:-64}"
  --trimul-band "${G95_TRIMUL_BAND:-256}"
  --backend "$G95_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G95_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G95_SCORE_WORKERS:-1}"
  --microbench-lengths "${G95_MB_LENGTHS//+/,}"
  --out-dir "$OUT_DIR"
)

if [[ "${G95_NO_RESUME:-0}" != "1" ]]; then
  CMD+=(--resume)
fi
if [[ -n "${G95_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G95_FOLDS_DIR")
fi
if [[ -n "$G95_CTRL_DIR" ]] && [[ "$G95_STAGE" == "fold" || "$G95_STAGE" == "score" ]]; then
  CMD+=(--ctrl-dir "$G95_CTRL_DIR")
fi

"${CMD[@]}"
