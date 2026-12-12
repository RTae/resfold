#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 72 Stage 0b (Blackwell sm_120 NVFP4 DiagExcised TriMul + 4b+4b Pair Trial).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 00:30:00 -J rf-g72-0b -o /mnt/fuse4_data/tae/measure/logs/rf-g72-0b-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G72_STAGE=all,G72_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate72_stage0b /home/tae/resfold/benchmarks/cluster/gate72_stage0_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G72_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate72_stage0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate72}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G72_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G72_OUT_DIR:-$SF_DATA/measure/runs/gate72_stage0b_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G72_STAGE="${G72_STAGE:-all}"
G72_CASES="${G72_CASES:-2k_30gd+4k_10fd+8k_8vb4}"
G72_BAND_ROWS="${G72_BAND_ROWS:-256+512+1024+2048}"
G72_PAIR_LENGTHS="${G72_PAIR_LENGTHS:-4096+8256}"
G72_PAIR_BAND_ROWS="${G72_PAIR_BAND_ROWS:-256}"
G72_WARMUP="${G72_WARMUP:-3}"
G72_REPEATS="${G72_REPEATS:-11}"

echo "=== ResFold Gate 72 Stage 0b NVFP4 TriMul + 4b+4b Pair Trial ($G72_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Cases: ${G72_CASES//+/,}  Bands: ${G72_BAND_ROWS//+/,}  PairLens: ${G72_PAIR_LENGTHS//+/,}  Out: $OUT_DIR"

EXTRA_ARGS=()
if [[ "${G72_SYNTHETIC:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--synthetic)
fi

"$PY" -u "$REPO/benchmarks/kernels/gate72_nvfp4_trimul_trial.py" \
  --stage "$G72_STAGE" \
  --cases "${G72_CASES//+/,}" \
  --band-rows "${G72_BAND_ROWS//+/,}" \
  --pair-lengths "${G72_PAIR_LENGTHS//+/,}" \
  --pair-band-rows "$G72_PAIR_BAND_ROWS" \
  --prepared-dir "${G72_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
  --warmup "$G72_WARMUP" \
  --repeats "$G72_REPEATS" \
  --ext-build-dir "$TORCH_EXTENSIONS_DIR/cublaslt_ext" \
  --device cuda \
  --out "$OUT_DIR/gate72_stage0b_${G72_STAGE}.json" \
  "${EXTRA_ARGS[@]}"

echo "=== Completed Gate 72 Stage 0b ($OUT_DIR/gate72_stage0b_${G72_STAGE}.json) ==="
