#!/bin/bash
# Guarded Slurm runner for Gate 51 (3D-Geometry & Noise-Scale MX-DecDEC Diffusion L Level-3 Probe).
# Submit via node_cards.py on fuse3 RTX PRO 6000:
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=160G --open-mode=append \
#     --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one \
#     --job-name=gate51-mx-decdec --time=00:50:00 \
#     --output=/mnt/fuse4_data/tae/run/gate51_mx_decdec/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/accuracy/gate51_mx_decdec_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE51_OUT_DIR:-/mnt/fuse4_data/tae/run/gate51_mx_decdec}"
TARGETS="${GATE51_TARGETS:-7NU0,R2,L1}"
ARMS="${GATE51_ARMS:-}"
SEED="${GATE51_SEED:-1}"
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
echo "=== gate51 job=$JOB_ID targets=$TARGETS seed=$SEED commit=$COMMIT host=$(hostname -s) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.sm,power.draw --format=csv,noheader

EXTRA_ARGS=()
if [ -n "$ARMS" ]; then
  EXTRA_ARGS+=(--arms "$ARMS")
fi

"$PY" -B "$REPO/benchmarks/accuracy/gate51_mx_decdec_diff_probe.py" \
  --mode run \
  --targets "$TARGETS" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/gate51_mx_decdec_${JOB_ID}.json"

echo "=== gate51 DONE job=$JOB_ID ==="
