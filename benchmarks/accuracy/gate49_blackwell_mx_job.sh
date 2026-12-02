#!/bin/bash
# Guarded Slurm runner for Gate 49 (Blackwell MX Trunk + Diffusion Level-3 Accuracy Gate on RTX PRO 6000).
# Submit via node_cards.py:
#   Part A (Trunk MX, 5 arms):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE49_PART=a \
#       --job-name=gate49-mx-trunk --time=01:15:00 \
#       --output=/mnt/fuse4_data/tae/run/gate49_blackwell_mx/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate49_blackwell_mx_job.sh
#   Part B (Diffusion MX, 5 arms):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE49_PART=b \
#       --job-name=gate49-mx-diff --time=01:00:00 \
#       --output=/mnt/fuse4_data/tae/run/gate49_blackwell_mx/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate49_blackwell_mx_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE49_OUT_DIR:-/mnt/fuse4_data/tae/run/gate49_blackwell_mx}"
PART="${GATE49_PART:-a}"
TARGETS="${GATE49_TARGETS:-7NU0,L1}"
ARMS="${GATE49_ARMS:-}"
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
echo "=== gate49 job=$JOB_ID part=$PART targets=$TARGETS commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

EXTRA_ARGS=()
if [ -n "$ARMS" ]; then
  EXTRA_ARGS+=(--arms "$ARMS")
fi

"$PY" -B "$REPO/benchmarks/accuracy/gate49_blackwell_mx_probe.py" \
  --part "$PART" \
  --targets "$TARGETS" \
  "${EXTRA_ARGS[@]}" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/gate49_blackwell_mx_${PART}_${JOB_ID}.json"

echo "=== gate49 DONE job=$JOB_ID part=$PART ==="
