#!/bin/bash
# Guarded Slurm runner for Gate 54 (Fused Triton u2_max / INT4 + Sparse 3D-Contact Residual Diffusion Attention).
# Submit via node_cards.py (e.g., fuse1 rtx4090 or fuse3 pro6000-one):
#   sbatch -p Star --nodelist=fuse1 --gres=gpu:4090:1 --cpus-per-task=32 --mem=96G --open-mode=append \
#     --export=ALL,SF_NODE=fuse1,SF_CARD=rtx4090 \
#     --job-name=gate54-diff-kern --time=00:20:00 \
#     --output=/mnt/fuse4_data/tae/run/gate54_diff_kern/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/kernels/gate54_decdec_diff_attn_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE54_OUT_DIR:-/mnt/fuse4_data/tae/run/gate54_diff_kern}"
SIZES="${GATE54_SIZES:-2048,4096,8192}"
REPEATS="${GATE54_REPEATS:-9}"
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
echo "=== gate54 job=$JOB_ID sizes=$SIZES repeats=$REPEATS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/kernels/gate54_decdec_diff_attn.py" \
  --mode bench \
  --sizes "$SIZES" \
  --repeats "$REPEATS" \
  --out-json "$OUT_DIR/gate54_diff_kern_${JOB_ID}.json"

echo "=== gate54 DONE job=$JOB_ID ==="
