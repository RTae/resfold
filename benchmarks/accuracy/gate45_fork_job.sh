#!/bin/bash
# Guarded Slurm runner for Gate 45 (Track B1 vs B2 Fork Gate: Level-3 AF3 folds + fixed Diffusion L_anti + Boltz-2).
# Submit via node_cards.py, e.g.:
#   eval "$(python3 benchmarks/cluster/node_cards.py head fuse1 h100)" \
#     --job-name=gate45-fork --time=00:55:00 \
#     --output=/mnt/fuse4_data/tae/run/gate45_fork/slurm-%j.out \
#     --export=ALL,SF_NODE=fuse1,SF_CARD=h100,GATE45_MODE=all \
#     benchmarks/accuracy/gate45_fork_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
MODE="${GATE45_MODE:-all}"
OUT_DIR="${GATE45_OUT_DIR:-/mnt/fuse4_data/tae/run/gate45_fork}"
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
echo "=== gate45 job=$JOB_ID mode=$MODE commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

if [[ "$MODE" == "all" || "$MODE" == "partB" ]]; then
  echo "--- Gate 45 Part B: Boltz-2 64-block cross-model law + fixed AF3 Diffusion L_anti ---"
  "$PY" -B "$REPO/benchmarks/accuracy/gate45_boltz2_and_diff_probe.py" \
    --out-json "$OUT_DIR/gate45_partB_boltz2_diff_${JOB_ID}.json"
fi

if [[ "$MODE" == "all" || "$MODE" == "partA" ]]; then
  echo "--- Gate 45 Part A: Level-3 paired full-model AF3 folds (7NU0 + L1) ---"
  EXTRA_ARGS=()
  if [[ -n "${GATE45_ARMS_7NU0:-}" ]]; then
    EXTRA_ARGS+=(--arms-7nu0 "$GATE45_ARMS_7NU0")
  fi
  if [[ -n "${GATE45_ARMS_L1:-}" ]]; then
    EXTRA_ARGS+=(--arms-l1 "$GATE45_ARMS_L1")
  fi
  "$PY" -B "$REPO/benchmarks/accuracy/gate45_level3_folds.py" \
    --out-dir "$OUT_DIR/folds_${JOB_ID}" \
    --out-json "$OUT_DIR/gate45_partA_level3_${JOB_ID}.json" \
    --targets "${GATE45_TARGETS:-7NU0,L1}" \
    "${EXTRA_ARGS[@]}"
fi

echo "=== gate45 DONE job=$JOB_ID ==="
