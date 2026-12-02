#!/bin/bash
# Guarded Slurm runner for Gate 56 (Real End-to-End 200-Step DecDEC Diffusion PoC + Trunk p1..p8 MXFP8 Check).
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE56_OUT_DIR:-/mnt/fuse4_data/tae/run/gate56_e2e_decdec}"
TARGET="${GATE56_TARGET:-L1}"
ARMS="${GATE56_ARMS:-control_bf16_resident:real_v2_int4_tf32:real_v2_u2max_3d_tf32:real_v2_int4_bf16qkv:real_v2_u2max_3d_bf16qkv}"
WITH_TRUNK="${GATE56_WITH_TRUNK:-1}"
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
echo "=== gate56 job=$JOB_ID target=$TARGET arms=$ARMS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

EXTRA_ARGS=()
if [ "$WITH_TRUNK" = "1" ]; then
  EXTRA_ARGS+=(--with-trunk-p1-8-no-ef)
fi

"$PY" -B "$REPO/benchmarks/accuracy/gate56_e2e_decdec_diffusion_poc.py" \
  --mode run \
  --target "$TARGET" \
  --arms "$ARMS" \
  "${EXTRA_ARGS[@]}" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/gate56_e2e_${TARGET}_${JOB_ID}.json"

echo "=== gate56 DONE job=$JOB_ID ==="
