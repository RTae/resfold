#!/bin/bash
# Guarded Slurm runner for Gate 52 (Part A: Trunk Split-Mantissa Z Error-Feedback + 4-bit Bias;
# Part B: Diffusion INT2/INT3 + tighter 3D vs 1D separation).
# Submit via node_cards.py (e.g., fuse1 rtx4090 or fuse3 pro6000-one):
#   Part A (Trunk, 9 arms x 7NU0,L1):
#     sbatch -p Star --nodelist=fuse1 --gres=gpu:4090:1 --mem=96G --open-mode=append \
#       --export=ALL,SF_NODE=fuse1,SF_CARD=rtx4090,GATE52_PART=a \
#       --job-name=gate52a-trunk-ef --time=01:30:00 \
#       --output=/mnt/fuse4_data/tae/run/gate52_split_mantissa/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate52_split_mantissa_job.sh
#   Part B (Diffusion, 9 arms x 7NU0,L1, cached trunk):
#     sbatch -p Star --nodelist=fuse1 --gres=gpu:4090:1 --mem=96G --open-mode=append \
#       --export=ALL,SF_NODE=fuse1,SF_CARD=rtx4090,GATE52_PART=b \
#       --job-name=gate52b-diff-int2 --time=01:00:00 \
#       --output=/mnt/fuse4_data/tae/run/gate52_split_mantissa/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate52_split_mantissa_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE52_OUT_DIR:-/mnt/fuse4_data/tae/run/gate52_split_mantissa}"
PART="${GATE52_PART:-all}"
TARGETS="${GATE52_TARGETS:-7NU0,L1}"
ARMS_A="${GATE52_ARMS_A:-}"
ARMS_B="${GATE52_ARMS_B:-}"
SEED="${GATE52_SEED:-1}"
JOB_ID="${SLURM_JOB_ID:-local}"

mkdir -p "$OUT_DIR" "$OUT_DIR/.scratch/tmp" "$OUT_DIR/.scratch/xdg" "$OUT_DIR/.scratch/inductor" "$OUT_DIR/.scratch/triton" "$OUT_DIR/work_${JOB_ID}"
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
echo "=== gate52 job=$JOB_ID part=$PART targets=$TARGETS seed=$SEED commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

EXTRA_ARGS=()
if [ -n "$ARMS_A" ]; then
  EXTRA_ARGS+=(--arms-a "$ARMS_A")
fi
if [ -n "$ARMS_B" ]; then
  EXTRA_ARGS+=(--arms-b "$ARMS_B")
fi

"$PY" -B "$REPO/benchmarks/accuracy/gate52_split_mantissa_probe.py" \
  --part "$PART" \
  --targets "$TARGETS" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/gate52_${PART}_${JOB_ID}.json"

echo "=== gate52 DONE job=$JOB_ID part=$PART ==="
