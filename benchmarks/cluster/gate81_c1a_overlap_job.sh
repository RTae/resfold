#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 81A: Fused c1a de0->NVFP4 TriMul + Async Host Carry Overlap.
#
# Usage (use '+' instead of ',' inside --export because Slurm splits commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 00:30:00 -J rf-g81a-c1a-ovl -o /mnt/fuse4_data/tae/measure/logs/rf-g81a-c1a-ovl-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G81A_STAGE=all,G81A_CASES=4k_10fd+8k_8vb4,G81A_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate81a_c1a_overlap /home/tae/resfold/benchmarks/cluster/gate81_c1a_overlap_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G81A_STAGE="${G81A_STAGE:-all}"
case "$G81A_STAGE" in
  check|all) ;;
  *) echo "ERROR: invalid G81A_STAGE='$G81A_STAGE' (expected check or all)" >&2; exit 2 ;;
esac

export BACKEND="${G81A_BACKEND:-triton}"
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
  export SF_CARD="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
fi
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

JOB_TAG="${SLURM_JOB_ID:-local}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/g81a_c1a_overlap_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate72}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G81A_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${G81A_OUT_DIR:-$SF_DATA/measure/runs/gate81a_c1a_overlap_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

DATA_DIR="${G81A_DATA_DIR:-/home/tae/protein-sequence-input-data}"
WEIGHTS_ARG="${G81A_WEIGHTS:-${STREAMFOLD_AF3_WEIGHTS:-}}"
G81A_CASES="${G81A_CASES:-4k_10fd+8k_8vb4}"
OUT_JSON="$OUT_DIR/gate81a_c1a_overlap_${G81A_STAGE}_${RUN_TAG}.json"

echo "=== ResFold Gate 81A Fused c1a NVFP4 TriMul + Async Carry Overlap ($G81A_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: $JOB_TAG"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Py: $PY  DataDir: $DATA_DIR  Cases: ${G81A_CASES//+/,}  OutJSON: $OUT_JSON"

CMD=(
  "$PY" -u "$REPO/benchmarks/kernels/gate81_c1a_fused_nvfp4_overlap_trial.py"
  --stage "$G81A_STAGE"
  --cases "${G81A_CASES//+/,}"
  --band-rows "${G81A_BAND_ROWS:-256}"
  --warmup "${G81A_WARMUP:-2}"
  --repeats "${G81A_REPEATS:-5}"
  --prepared-dir "$DATA_DIR"
  --ext-build-dir "$TORCH_EXTENSIONS_DIR"
  --device cuda:0
  --out "$OUT_JSON"
)
if [[ -n "$WEIGHTS_ARG" ]]; then
  CMD+=(--weights "$WEIGHTS_ARG")
fi
if [[ "${G81A_SYNTHETIC:-0}" == "1" ]]; then
  CMD+=(--synthetic)
fi

"${CMD[@]}"
echo "=== Completed Gate 81A ($G81A_STAGE / $OUT_JSON) ==="
