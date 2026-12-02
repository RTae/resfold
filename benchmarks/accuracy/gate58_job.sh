#!/bin/bash
# Guarded Slurm runner for Gate 58 (Empirical Motivation & Trajectory-Adaptive Precision Streaming).
# Dispatches GATE58_PART in {58c, 58a2b3, 58a1, 58b1, 58b2}.
#
# All 5 jobs run on fuse3 RTX PRO 6000 (pro6000-one, bus 38:00.0, 96 GB VRAM, 32 CPUs) for single-GPU consistency:
#   Job 1 (58-C Boltz-2, ~8 min, --time=00:25:00):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE58_PART=58c \
#       --job-name=gate58c-boltz2 --time=00:25:00 \
#       --output=/mnt/fuse4_data/tae/run/gate58_motivation/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate58_job.sh
#   Job 2 (58-A2 + 58-B3 Diffusion, ~25 min, --time=00:45:00, afterany Job 1):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --dependency=afterany:<JOB1> \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE58_PART=58a2b3 \
#       --job-name=gate58a2b3-diff --time=00:45:00 \
#       --output=/mnt/fuse4_data/tae/run/gate58_motivation/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate58_job.sh
#   Job 3 (58-A1 Trunk curves + O(1/N), ~39 min, --time=01:05:00, afterany Job 2):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=180G --open-mode=append \
#       --dependency=afterany:<JOB2> \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE58_PART=58a1 \
#       --job-name=gate58a1-trunk --time=01:05:00 \
#       --output=/mnt/fuse4_data/tae/run/gate58_motivation/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate58_job.sh
#   Job 4 (58-B1 Trunk Temporal SNR, ~50 min, --time=01:30:00, afterany Job 3):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --dependency=afterany:<JOB3> \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE58_PART=58b1 \
#       --job-name=gate58b1-temp --time=01:30:00 \
#       --output=/mnt/fuse4_data/tae/run/gate58_motivation/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate58_job.sh
#   Job 5 (58-B2 Trunk Spatial Distogram+Residual, ~55-75 min, --time=01:45:00, afterany Job 4):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --dependency=afterany:<JOB4> \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE58_PART=58b2,GATE58_B1_JSON=/mnt/fuse4_data/tae/run/gate58_motivation/gate58b1_trunk_<JOB4>.json \
#       --job-name=gate58b2-spat --time=01:45:00 \
#       --output=/mnt/fuse4_data/tae/run/gate58_motivation/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate58_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE58_OUT_DIR:-/mnt/fuse4_data/tae/run/gate58_motivation}"
PART="${GATE58_PART:-}"
SEED="${GATE58_SEED:-1}"
TARGETS="${GATE58_TARGETS:-}"
A2_TARGETS="${GATE58_A2_TARGETS:-}"
B3_TARGETS="${GATE58_B3_TARGETS:-}"
ARMS="${GATE58_ARMS:-}"
B1_JSON="${GATE58_B1_JSON:-}"
INCLUDE_9LAY="${GATE58_INCLUDE_9LAY:-0}"
DRY="${DRY_RUN:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"

if [[ -z "$PART" ]]; then
  echo "FAIL: GATE58_PART must be set to one of: 58c, 58a2b3, 58a1, 58b1, 58b2" >&2
  exit 2
fi

case "$PART" in
  58c|58a2b3|58a1|58b1|58b2) ;;
  *)
    echo "FAIL: unknown GATE58_PART=$PART (expected 58c|58a2b3|58a1|58b1|58b2)" >&2
    exit 2
    ;;
esac

if [[ "$DRY" == "1" ]]; then
  echo "=== gate58 DRY_RUN=1 part=$PART seed=$SEED out_dir=$OUT_DIR ==="
  case "$PART" in
    58c)
      echo "CMD: python benchmarks/accuracy/gate58_boltz2_probe.py --mode run --seed $SEED --out-json $OUT_DIR/gate58c_boltz2_${JOB_ID}.json"
      ;;
    58a2b3)
      echo "CMD: python benchmarks/accuracy/gate58_diffusion_probe.py --part all --mode run --seed $SEED --out-dir $OUT_DIR/work_${JOB_ID} --out-json $OUT_DIR/gate58a2b3_diff_${JOB_ID}.json"
      ;;
    58a1)
      echo "CMD: python benchmarks/accuracy/gate58_trunk_probe.py --part a1 --mode run --seed $SEED --out-dir $OUT_DIR/work_${JOB_ID} --out-json $OUT_DIR/gate58a1_trunk_${JOB_ID}.json"
      ;;
    58b1)
      echo "CMD: python benchmarks/accuracy/gate58_trunk_probe.py --part b1 --mode run --seed $SEED --out-dir $OUT_DIR/work_${JOB_ID} --out-json $OUT_DIR/gate58b1_trunk_${JOB_ID}.json"
      ;;
    58b2)
      echo "CMD: python benchmarks/accuracy/gate58_trunk_probe.py --part b2 --mode run --seed $SEED --out-dir $OUT_DIR/work_${JOB_ID} --out-json $OUT_DIR/gate58b2_trunk_${JOB_ID}.json"
      ;;
  esac
  exit 0
fi

mkdir -p "$OUT_DIR" "$OUT_DIR/.scratch/tmp" "$OUT_DIR/.scratch/xdg" "$OUT_DIR/.scratch/inductor" "$OUT_DIR/.scratch/triton" "$OUT_DIR/work_${JOB_ID}"
export TMPDIR="$OUT_DIR/.scratch/tmp"
export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
export TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/.scratch/inductor"
export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

HOST_SHORT="$(hostname -s)"
if [[ "$HOST_SHORT" == "fuse2" ]]; then
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
fi

cd "$REPO"
export SF_SPACK_CUDA="${SF_SPACK_CUDA:-cuda@12.9.0}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${SF_CARD_BUS:-}" ]]; then
  SF_CARD_BUS="$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
  export SF_CARD_BUS
fi

COMMIT="$(git -C "$REPO" rev-parse --short=9 HEAD)"
echo "=== gate58 part=$PART job=$JOB_ID seed=$SEED commit=$COMMIT host=$HOST_SHORT cpus=${SLURM_CPUS_PER_TASK:-unset} omp=${OMP_NUM_THREADS:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,pcie.link.gen.current,clocks.sm,power.draw --format=csv,noheader

case "$PART" in
  58c)
    C_ARGS=()
    if [[ -n "$TARGETS" ]]; then
      C_ARGS+=(--targets "$TARGETS")
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate58_boltz2_probe.py" \
      --mode run \
      --seed "$SEED" \
      "${C_ARGS[@]}" \
      --out-json "$OUT_DIR/gate58c_boltz2_${JOB_ID}.json"
    ;;
  58a2b3)
    DIFF_EXTRA=()
    if [[ -n "$A2_TARGETS" ]]; then
      DIFF_EXTRA+=(--a2-targets "$A2_TARGETS")
    elif [[ -n "$TARGETS" ]]; then
      DIFF_EXTRA+=(--a2-targets "$TARGETS")
    fi
    if [[ -n "$B3_TARGETS" ]]; then
      DIFF_EXTRA+=(--b3-targets "$B3_TARGETS")
    elif [[ -n "$TARGETS" ]]; then
      DIFF_EXTRA+=(--b3-targets "$TARGETS")
    fi
    if [[ -n "$ARMS" ]]; then
      DIFF_EXTRA+=(--b3-arms "$ARMS")
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate58_diffusion_probe.py" \
      --part all \
      --mode run \
      --seed "$SEED" \
      "${DIFF_EXTRA[@]}" \
      --out-dir "$OUT_DIR/work_${JOB_ID}" \
      --out-json "$OUT_DIR/gate58a2b3_diff_${JOB_ID}.json"
    ;;
  58a1)
    A1_ARGS=()
    if [[ -n "$TARGETS" ]]; then
      A1_ARGS+=(--targets "$TARGETS")
    fi
    if [[ "$INCLUDE_9LAY" == "1" ]]; then
      A1_ARGS+=(--include-9lay)
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate58_trunk_probe.py" \
      --part a1 \
      --mode run \
      --seed "$SEED" \
      "${A1_ARGS[@]}" \
      --out-dir "$OUT_DIR/work_${JOB_ID}" \
      --out-json "$OUT_DIR/gate58a1_trunk_${JOB_ID}.json"
    ;;
  58b1)
    B1_ARGS=()
    if [[ -n "$TARGETS" ]]; then
      B1_ARGS+=(--targets "$TARGETS")
    fi
    if [[ -n "$ARMS" ]]; then
      B1_ARGS+=(--arms "$ARMS")
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate58_trunk_probe.py" \
      --part b1 \
      --mode run \
      --seed "$SEED" \
      "${B1_ARGS[@]}" \
      --out-dir "$OUT_DIR/work_${JOB_ID}" \
      --out-json "$OUT_DIR/gate58b1_trunk_${JOB_ID}.json"
    ;;
  58b2)
    B2_ARGS=()
    if [[ -n "$TARGETS" ]]; then
      B2_ARGS+=(--targets "$TARGETS")
    fi
    if [[ -n "$ARMS" ]]; then
      B2_ARGS+=(--arms "$ARMS")
    fi
    if [[ -n "$B1_JSON" ]]; then
      B2_ARGS+=(--b1-json "$B1_JSON")
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate58_trunk_probe.py" \
      --part b2 \
      --mode run \
      --seed "$SEED" \
      "${B2_ARGS[@]}" \
      --out-dir "$OUT_DIR/work_${JOB_ID}" \
      --out-json "$OUT_DIR/gate58b2_trunk_${JOB_ID}.json"
    ;;
esac

echo "=== gate58 DONE part=$PART job=$JOB_ID ==="
