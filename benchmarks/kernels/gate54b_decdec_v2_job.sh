#!/bin/bash
# Guarded Slurm runner for Gate 54b (v2 Vectorized + R=3 Shared-Bias + Pipelined DecDEC Diffusion Kernel).
# Submit via node_cards.py (e.g., fuse1 rtx4090 or fuse3 pro6000-one):
#   sbatch -p Star --nodelist=fuse1 --gres=gpu:4090:1 --cpus-per-task=32 --mem=96G --open-mode=append \
#     --export=ALL,SF_NODE=fuse1,SF_CARD=rtx4090 \
#     --job-name=gate54b-v2-4090 --time=00:20:00 \
#     --output=/mnt/fuse4_data/tae/run/gate54b_v2_kern/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/kernels/gate54b_decdec_v2_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE54B_OUT_DIR:-/mnt/fuse4_data/tae/run/gate54b_v2_kern}"
SIZES="${GATE54B_SIZES:-2048,4096,8192}"
REPEATS="${GATE54B_REPEATS:-9}"
PIPE_BLOCKS="${GATE54B_PIPE_BLOCKS:-8}"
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
echo "=== gate54b job=$JOB_ID sizes=$SIZES repeats=$REPEATS pipe_blocks=$PIPE_BLOCKS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/kernels/gate54b_decdec_v2_kernel.py" \
  --mode bench \
  --sizes "$SIZES" \
  --repeats "$REPEATS" \
  --pipe-blocks "$PIPE_BLOCKS" \
  --out-json "$OUT_DIR/gate54b_v2_kern_${JOB_ID}.json"

echo "=== gate54b DONE job=$JOB_ID ==="
