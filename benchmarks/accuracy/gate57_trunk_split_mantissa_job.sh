#!/bin/bash
# Guarded Slurm runner for Gate 57-A (Unified GPU+CPU Split-Mantissa Trunk Probe, zero pass-9 heuristic).
# Submit on fuse3 RTX PRO 6000 (pro6000-one):
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#     --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one \
#     --job-name=gate57a-trunk --time=01:15:00 \
#     --output=/mnt/fuse4_data/tae/run/gate57_trunk_split/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/accuracy/gate57_trunk_split_mantissa_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE57_OUT_DIR:-/mnt/fuse4_data/tae/run/gate57_trunk_split}"
TARGETS="${GATE57_TARGETS:-7NU0,L1}"
ARMS="${GATE57_ARMS:-}"
SEED="${GATE57_SEED:-1}"
JOB_ID="${SLURM_JOB_ID:-local}"

mkdir -p "$OUT_DIR" "$OUT_DIR/.scratch/tmp" "$OUT_DIR/.scratch/xdg" "$OUT_DIR/.scratch/inductor" "$OUT_DIR/.scratch/triton" "$OUT_DIR/work_${JOB_ID}"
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
echo "=== gate57a job=$JOB_ID targets=$TARGETS seed=$SEED commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

EXTRA_ARGS=()
if [ -n "$ARMS" ]; then
  EXTRA_ARGS+=(--arms "$ARMS")
fi

"$PY" -B "$REPO/benchmarks/accuracy/gate57_trunk_split_mantissa_probe.py" \
  --mode run \
  --targets "$TARGETS" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/gate57a_trunk_${JOB_ID}.json"

echo "=== gate57a DONE job=$JOB_ID ==="
