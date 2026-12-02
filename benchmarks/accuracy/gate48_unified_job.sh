#!/bin/bash
# Guarded Slurm runner for Gate 48 (GeoRefine Unified Whole-Pipeline PoC on Blackwell RTX PRO 6000).
# Submit via node_cards.py:
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=160G --open-mode=append \
#     --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one \
#     --job-name=gate48-georefine --time=01:15:00 \
#     --output=/mnt/fuse4_data/tae/run/gate48_georefine/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/accuracy/gate48_unified_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE48_OUT_DIR:-/mnt/fuse4_data/tae/run/gate48_georefine}"
MODE="${GATE48_MODE:-all}"
TARGETS="${GATE48_TARGETS:-7NU0,L1}"
ARMS="${GATE48_ARMS:-control_bf16,u1_diff_nvfp4_full,u1_diff_nvfp4_pol40,u2_trunk_symtile_prune50,u2_trunk_symtile_prune65,georefine_full_pipeline,georefine_full_plus_diffprune50}"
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
echo "=== gate48 job=$JOB_ID mode=$MODE targets=$TARGETS commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/accuracy/gate48_unified_georefine_probe.py" \
  --mode "$MODE" \
  --targets "$TARGETS" \
  --arms "$ARMS" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/gate48_georefine_${MODE}_${JOB_ID}.json"

echo "=== gate48 DONE job=$JOB_ID ==="
