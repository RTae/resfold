#!/bin/bash
# Guarded Slurm runner for Gate 47 (Real-GPU PairState Kernel Speedup & VRAM PoC on Blackwell RTX PRO 6000).
# Submit via node_cards.py:
#   eval "$(python3 benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000-one --mem 160G)" \
#     --job-name=gate47-gpu-poc --time=00:25:00 \
#     --output=/mnt/fuse4_data/tae/run/gate47_poc/slurm-%j.out \
#     benchmarks/kernels/gate47_pairstate_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE47_OUT_DIR:-/mnt/fuse4_data/tae/run/gate47_poc}"
JOB_ID="${SLURM_JOB_ID:-local}"

mkdir -p "$OUT_DIR" "$OUT_DIR/.scratch/tmp" "$OUT_DIR/.scratch/xdg" "$OUT_DIR/.scratch/inductor" "$OUT_DIR/.scratch/triton"
export TMPDIR="$OUT_DIR/.scratch/tmp"
export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
export TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/.scratch/inductor"
export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "$REPO"
export SF_SPACK_CUDA="${SF_SPACK_CUDA:-cuda@12.9.0}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

COMMIT="$(git -C "$REPO" rev-parse --short=9 HEAD)"
echo "=== gate47 job=$JOB_ID commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/kernels/gate47_pairstate_real_gpu_poc.py" \
  --out-json "$OUT_DIR/gate47_real_gpu_poc_${JOB_ID}.json"

echo "=== gate47 DONE job=$JOB_ID ==="
