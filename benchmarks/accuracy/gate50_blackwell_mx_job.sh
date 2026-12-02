#!/bin/bash
# Guarded Slurm runner for Gate 50 (Part A: Native SM120 MXFP8 TriAttn Kernel; Part B: 4-Target Full Blackwell MX).
# Submit via node_cards.py:
#   Part A (SM120 MXFP8 TriAttn PTX + Level-1 + Paired Timing, 15 min):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE50_PART=a \
#       --job-name=gate50a-sm120-mx --time=00:20:00 \
#       --output=/mnt/fuse4_data/tae/run/gate50_blackwell_mx/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate50_blackwell_mx_job.sh
#   Part B (4-Target Full Blackwell MX Level-3 Folds, 60 min, afterok Part A):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE50_PART=b \
#       --dependency=afterok:<JOB_A_ID> \
#       --job-name=gate50b-full-mx --time=01:00:00 \
#       --output=/mnt/fuse4_data/tae/run/gate50_blackwell_mx/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate50_blackwell_mx_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE50_OUT_DIR:-/mnt/fuse4_data/tae/run/gate50_blackwell_mx}"
PART="${GATE50_PART:-a}"
TARGETS="${GATE50_TARGETS:-7NU0,R2,L1,L2}"
ARMS="${GATE50_ARMS:-}"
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
echo "=== gate50 job=$JOB_ID part=$PART targets=$TARGETS commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

if [ "$PART" = "a" ]; then
  "$PY" -B "$REPO/benchmarks/kernels/gate50_sm120_mx_triattn.py" \
    --mode bench \
    --out-json "$OUT_DIR/gate50a_sm120_mx_triattn_${JOB_ID}.json"
elif [ "$PART" = "b" ]; then
  EXTRA_ARGS=()
  if [ -n "$ARMS" ]; then
    EXTRA_ARGS+=(--arms "$ARMS")
  fi
  "$PY" -B "$REPO/benchmarks/accuracy/gate50_full_blackwell_mx_probe.py" \
    --mode run \
    --targets "$TARGETS" \
    "${EXTRA_ARGS[@]}" \
    --out-dir "$OUT_DIR/work_${JOB_ID}" \
    --out-json "$OUT_DIR/gate50b_full_blackwell_mx_${JOB_ID}.json"
else
  echo "ERROR: unknown GATE50_PART=$PART (expected a or b)" >&2
  exit 2
fi

echo "=== gate50 DONE job=$JOB_ID part=$PART ==="
