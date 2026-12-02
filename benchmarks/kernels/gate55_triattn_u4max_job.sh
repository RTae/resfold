#!/bin/bash
# Guarded Slurm runner for Gate 55 (Trunk Fused Triton u4_max Triangle Attention Kernel).
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE55_OUT_DIR:-/mnt/fuse4_data/tae/run/gate55_triattn_u4max}"
SIZES="${GATE55_SIZES:-2048,4096,8064}"
REPEATS="${GATE55_REPEATS:-7}"
JOB_ID="${SLURM_JOB_ID:-local}"

mkdir -p "$OUT_DIR" "$OUT_DIR/.scratch/tmp" "$OUT_DIR/.scratch/xdg" "$OUT_DIR/.scratch/inductor" "$OUT_DIR/.scratch/triton"
export TMPDIR="$OUT_DIR/.scratch/tmp"
export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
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
echo "=== gate55 job=$JOB_ID sizes=$SIZES repeats=$REPEATS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/kernels/gate55_triattn_u4max_kernel.py" \
  --mode bench \
  --sizes "$SIZES" \
  --repeats "$REPEATS" \
  --out-json "$OUT_DIR/gate55_triattn_u4max_${JOB_ID}.json"

echo "=== gate55 DONE job=$JOB_ID ==="
