#!/usr/bin/env bash
# Slurm wrapper for Gate 96: True Unified Level-4 P1+P2+P3 Paired E2E Benchmark.
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G96_STAGE="${G96_STAGE:-check}"
case "$G96_STAGE" in
  check|microbench|l4_pair|l3_unified|score) ;;
  *) echo "ERROR: invalid G96_STAGE='$G96_STAGE' (expected check, microbench, l4_pair, l3_unified, or score)" >&2; exit 2 ;;
esac

if [[ "$G96_STAGE" == "score" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G96_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G96_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate96}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate96}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G96_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G96_OUT_DIR:-$SF_DATA/measure/runs/gate96_${G96_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G96_PRESET="${G96_PRESET:-unified_20_20_bf16}"
G96_PRESETS="${G96_PRESETS:-}"
G96_MODELS="${G96_MODELS:-af3+boltz2}"
G96_CASES="${G96_CASES:-2k_30gd+4k_10fd}"
G96_SEED="${G96_SEED:-1}"
G96_SEEDS="${G96_SEEDS:-}"
G96_CTRL_DIR="${G96_CTRL_DIR:-}"
G96_EXTRA_FOLDS="${G96_EXTRA_FOLDS:-}"
G96_MB_LENGTHS="${G96_MB_LENGTHS:-2048+4096}"
DEVICE_ARG="${G96_DEVICE:-cuda:0}"
if [[ "$G96_STAGE" == "score" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 96 True Unified P1+P2+P3 ($G96_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G96_STAGE" != "score" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G96_STAGE  Preset(s): ${G96_PRESETS:-$G96_PRESET}  Models: ${G96_MODELS//+/,}  Cases: ${G96_CASES//+/,}  Seeds: ${G96_SEEDS:-$G96_SEED}  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate96_unified_l4_e2e.py"
  --stage "$G96_STAGE"
  --preset "$G96_PRESET"
  --presets "${G96_PRESETS//+/,}"
  --models "${G96_MODELS//+/,}"
  --cases "${G96_CASES//+/,}"
  --seed "$G96_SEED"
  --seeds "${G96_SEEDS//+/,}"
  --ctrl-dir "$G96_CTRL_DIR"
  --extra-folds-dirs "${G96_EXTRA_FOLDS//+/,}"
  --prepared-dir "${G96_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G96_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --backend "${G96_BACKEND:-cute}"
  --band-rows "${G96_BAND_ROWS:-64}"
  --trimul-band "${G96_TRIMUL_BAND:-256}"
  --device "$DEVICE_ARG"
  --microbench-lengths "${G96_MB_LENGTHS//+/,}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G96_SCORE_WORKERS:-1}"
  --out-dir "$OUT_DIR"
)
if [[ "${G96_RESUME:-1}" == "1" ]]; then
  CMD+=(--resume)
fi
"${CMD[@]}"
