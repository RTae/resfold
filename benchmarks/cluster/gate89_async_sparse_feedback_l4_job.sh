#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 89: Level-4 Real Async CPU-GPU Sparse Feedback Overlap Benchmark.
#
# Per AGENTS.md, keep fuse3 isolated (no other job of ours on fuse3) for final host-copy/PCIe-offload timings.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G -t 00:30:00 -J rf-g89-l4-ovl -o /mnt/fuse4_data/tae/measure/logs/rf-g89-l4-ovl-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G89_STAGE=all,G89_CASES=4k_10fd+8k_8vb4,G89_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate89_l4_overlap /home/tae/resfold/benchmarks/cluster/gate89_async_sparse_feedback_l4_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G89_STAGE="${G89_STAGE:-check}"
case "$G89_STAGE" in
  check|all) ;;
  *) echo "ERROR: invalid G89_STAGE='$G89_STAGE' (expected check or all)" >&2; exit 2 ;;
esac

export BACKEND="${G89_BACKEND:-triton}"
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
  export SF_CARD="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
fi
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

# Give OpenMP CPU feedback worker the full Slurm CPU allocation (default 16-32 cores on fuse3).
export OMP_NUM_THREADS="${G89_OMP_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
export OMP_PLACES="${OMP_PLACES:-cores}"

JOB_TAG="${SLURM_JOB_ID:-local}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/g89_l4_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate89}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G89_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${G89_OUT_DIR:-$SF_DATA/measure/runs/gate89_l4_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

DATA_DIR="${G89_DATA_DIR:-/home/tae/protein-sequence-input-data}"
WEIGHTS_ARG="${G89_WEIGHTS:-${STREAMFOLD_AF3_WEIGHTS:-}}"
G89_CASES="${G89_CASES:-4k_10fd+8k_8vb4}"
G89_ARMS="${G89_ARMS:-bf16_resident+nvfp4_bf16_state+g89_d1_p100_i8d2h+g89_d1_p20_i8d2h+g89_d1_p20_i4d2h+g89_d1_p20_p25d2h+g89_d2_p20_i4d2h+g89_d2_p20_p25d2h}"
OUT_JSON="$OUT_DIR/gate89_l4_${G89_STAGE}_${RUN_TAG}.json"

echo "=== ResFold Gate 89 Level-4 Async Sparse CPU-Feedback Overlap ($G89_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: $JOB_TAG  OMP: $OMP_NUM_THREADS"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Py: $PY  Cases: ${G89_CASES//+/,}  Arms: ${G89_ARMS//+/,}  OutJSON: $OUT_JSON"

CMD=(
  "$PY" -u "$REPO/benchmarks/kernels/gate89_async_sparse_feedback_l4_bench.py"
  --stage "$G89_STAGE"
  --cases "${G89_CASES//+/,}"
  --arms "${G89_ARMS//+/,}"
  --sublayers "${G89_SUBLAYERS:-4}"
  --band-rows "${G89_BAND_ROWS:-256}"
  --warmup "${G89_WARMUP:-2}"
  --repeats "${G89_REPEATS:-5}"
  --prepared-dir "$DATA_DIR"
  --ext-build-dir "$TORCH_EXTENSIONS_DIR"
  --device cuda:0
  --out "$OUT_JSON"
)
if [[ -n "$WEIGHTS_ARG" ]]; then
  CMD+=(--weights "$WEIGHTS_ARG")
fi
if [[ "${G89_SYNTHETIC:-0}" == "1" ]]; then
  CMD+=(--synthetic)
fi

"${CMD[@]}"
echo "=== Completed Gate 89 ($G89_STAGE / $OUT_JSON) ==="
