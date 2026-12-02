#!/bin/bash
# Guarded Slurm runner for Gate 46 (PairState Space-Time Proof-of-Concept on Blackwell RTX PRO 6000).
# Submit via node_cards.py, e.g.:
#   eval "$(python3 benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000-one --mem 160G)" \
#     --job-name=gate46-poc --time=01:00:00 \
#     --output=/mnt/fuse4_data/tae/run/gate46_poc/slurm-%j.out \
#     benchmarks/accuracy/gate46_poc_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
MODE="${GATE46_MODE:-all}"
OUT_DIR="${GATE46_OUT_DIR:-/mnt/fuse4_data/tae/run/gate46_poc}"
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
echo "=== gate46 job=$JOB_ID mode=$MODE commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/accuracy/gate46_poc_probe.py" \
  --mode "$MODE" \
  --out-dir "$OUT_DIR/folds_${JOB_ID}" \
  --out-json "$OUT_DIR/gate46_poc_${MODE}_${JOB_ID}.json" \
  --targets "${GATE46_TARGETS:-7NU0,L1}" \
  --arms "${GATE46_ARMS:-control_bf16,combined_nvfp4_symtile_pol2,combined_nvfp4_symtile_pol3}"

echo "=== gate46 DONE job=$JOB_ID ==="
