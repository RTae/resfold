#!/bin/bash
# Guarded Slurm runner for the Combined Whole-Model E2E Split-Mantissa Accuracy Benchmark on AF3 L1
# (Trunk Z split-mantissa + production Diffusion L split-mantissa together, zero edits to src/).
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${E2E_SPLIT_OUT_DIR:-/mnt/fuse4_data/tae/run/e2e_split_mantissa}"
TARGET="${E2E_SPLIT_TARGET:-L1}"
ARMS="${E2E_SPLIT_ARMS:-control_bf16:e2e_mxfp8_i4ef__diff_int4:e2e_mxfp8_i4ef__diff_u2max3d:e2e_i4_i8res__diff_u2max3d}"
SEED="${E2E_SPLIT_SEED:-1}"
MATMUL_PRECISION="${E2E_SPLIT_MATMUL_PRECISION:-high}"
JOB_ID="${SLURM_JOB_ID:-local}"

mkdir -p "$OUT_DIR" "$OUT_DIR/.scratch/tmp" "$OUT_DIR/.scratch/xdg" "$OUT_DIR/.scratch/cuda" "$OUT_DIR/.scratch/inductor" "$OUT_DIR/.scratch/triton"
export TMPDIR="$OUT_DIR/.scratch/tmp"
export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
export CUDA_CACHE_PATH="$OUT_DIR/.scratch/cuda"
export TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/.scratch/inductor"
export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "$REPO"
export SF_SPACK_CUDA="${SF_SPACK_CUDA:-cuda@12.9.0}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

COMMIT="$(git -C "$REPO" rev-parse --short=9 HEAD)"
echo "=== e2e_split_mantissa job=$JOB_ID target=$TARGET seed=$SEED arms=$ARMS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/accuracy/e2e_split_mantissa_L1.py" \
  --mode run \
  --target "$TARGET" \
  --arms "$ARMS" \
  --seed "$SEED" \
  --matmul-precision "$MATMUL_PRECISION" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/e2e_split_mantissa_${TARGET}_${JOB_ID}.json"

echo "=== e2e_split_mantissa DONE job=$JOB_ID ==="
