#!/bin/bash
# Guarded Slurm runner for Gate 53 (Real CPU + PCIe + GPU Co-Execution Hardware Micro-Probe).
# Submit via node_cards.py (recommended: fuse3 pro6000-one for PCIe Gen5 + 256-core CPU,
# or fuse1 rtx4090 / h100 for immediate comparison):
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#     --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one \
#     --job-name=gate53-coexec-hw --time=00:15:00 \
#     --output=/mnt/fuse4_data/tae/run/gate53_coexec/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/kernels/gate53_cpu_gpu_coexec_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE53_OUT_DIR:-/mnt/fuse4_data/tae/run/gate53_coexec}"
SIZES="${GATE53_SIZES:-2048,4096,8192}"
REPEATS="${GATE53_REPEATS:-7}"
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
echo "=== gate53 job=$JOB_ID sizes=$SIZES repeats=$REPEATS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/kernels/gate53_cpu_gpu_coexec_probe.py" \
  --mode run \
  --sizes "$SIZES" \
  --repeats "$REPEATS" \
  --out-json "$OUT_DIR/gate53_coexec_${JOB_ID}.json"

echo "=== gate53 DONE job=$JOB_ID ==="
