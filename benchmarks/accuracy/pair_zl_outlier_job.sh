#!/bin/bash
# Guarded Slurm runner for the standard ML-quantization outlier diagnostic & LLM-baseline probe
# on AF3's persistent 2D pair tables: Trunk Z [N, N, 128] and Diffusion pair logits L [24, 16, N, N].
#
# Hardware & card-guard policy (explicit-bus fuse3 PRO 6000, 96 GB VRAM, 32 CPUs, 160G, ~68-75 min):
#   Measured fuse3 PRO 6000 timings (gate58a1_trunk_28838.json): Stage 1 Part A/B.2 on 7NU0+R2+L1 (~4 min,
#   checkpointed first) + Stage 2 Part B.1 10 trunk arms on 7NU0 (~14 min) and L1 (~55 min) -> ~68-75 min
#   total; wall-clock guard set to --time=02:00:00 (1.25x + safety margin).
#   SF_NODE and SF_CARD MUST be unset in explicit-bus mode; pass space-separated buses inside quoted --export!
#   pair_zl_outlier_job.sh pins CUDA_VISIBLE_DEVICES and SF_CARD_BUS strictly to the Slurm-allocated
#   16:00.0 or 38:00.0 bus, ignoring unmanaged 49:00.0 / 5A:00.0.
#
#   Full mode (~68-75 min, --time=02:00:00):
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#     --export=ALL,SF_REQUIRE_PCI_BUS="16:00.0 38:00.0 49:00.0 5A:00.0" \
#     --job-name=pair-zl-outlier --time=02:00:00 \
#     --output=/mnt/fuse4_data/tae/run/gate59_outlier/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/accuracy/pair_zl_outlier_job.sh
#
#   Fast surfaces-only mode (~3-4 min on 7NU0+L1, override wall time with --time=00:20:00):
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#     --export=ALL,SF_REQUIRE_PCI_BUS="16:00.0 38:00.0 49:00.0 5A:00.0",PAIR_ZL_MODE=surfaces \
#     --job-name=pair-zl-surfaces --time=00:20:00 \
#     --output=/mnt/fuse4_data/tae/run/gate59_outlier/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/accuracy/pair_zl_outlier_job.sh
set -euo pipefail

is_allocated_fuse3_bus() {
  local b_up
  b_up="$(printf '%s' "${1:-}" | tr -d '[:space:]' | tr '[:lower:]' '[:upper:]')"
  case "$b_up" in
    16:00.0|*:16:00.0|38:00.0|*:38:00.0) return 0 ;;
    *) return 1 ;;
  esac
}

# Pure-bash explicit-bus CUDA pinning for fuse3 (where unmanaged 49:00.0 and 5A:00.0 remain visible).
# Selects ONLY the single Slurm-allocated PRO 6000 bus matching (16|38):00.0, refusing 0 or >1 matches with exit 2.
pin_fuse3_allocated_bus() {
  local raw_gpus=""
  if [[ -n "${PAIR_ZL_MOCK_NVIDIA_SMI+set}" ]]; then
    raw_gpus="$PAIR_ZL_MOCK_NVIDIA_SMI"
  else
    raw_gpus="$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader)" || {
      echo "FAIL: pin_fuse3_allocated_bus: nvidia-smi failed" >&2
      return 2
    }
  fi

  local match_count=0
  local match_idx=""
  local match_bus=""
  local line idx bus
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    idx="$(printf '%s' "${line%%,*}" | tr -d '[:space:]')"
    bus="$(printf '%s' "${line#*,}" | tr -d '[:space:]')"
    if is_allocated_fuse3_bus "$bus"; then
      case "$idx" in
        ''|*[!0-9]*)
          echo "FAIL: pin_fuse3_allocated_bus: non-numeric GPU index '$idx' for bus '$bus'" >&2
          return 2
          ;;
      esac
      match_idx="$idx"
      match_bus="$bus"
      match_count=$((match_count + 1))
    fi
  done <<< "$raw_gpus"

  if [[ "$match_count" -ne 1 ]]; then
    echo "FAIL: pin_fuse3_allocated_bus: expected exactly 1 Slurm-allocated fuse3 bus matching (16|38):00.0, found $match_count (visible: $(printf '%s' "$raw_gpus" | tr '\n' '; '))" >&2
    return 2
  fi

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="$match_idx"
  export SF_CARD_BUS="$match_bus"
  echo "== pair_zl explicit-bus pin: CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SF_CARD_BUS=$SF_CARD_BUS =="
  return 0
}

# CPU self-test hook for pin_fuse3_allocated_bus (unit-tested with PAIR_ZL_MOCK_NVIDIA_SMI).
if [[ "${PAIR_ZL_SELFTEST_PIN:-0}" == "1" ]]; then
  pin_fuse3_allocated_bus || exit $?
  printf 'CUDA_DEVICE_ORDER=%s\nCUDA_VISIBLE_DEVICES=%s\nSF_CARD_BUS=%s\n' \
    "$CUDA_DEVICE_ORDER" "$CUDA_VISIBLE_DEVICES" "$SF_CARD_BUS"
  exit 0
fi

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${PAIR_ZL_OUT_DIR:-/mnt/fuse4_data/tae/run/gate59_outlier}"
RUN_MODE="${PAIR_ZL_MODE:-full}"
SEED="${PAIR_ZL_SEED:-1}"
DATA_DIR="${PAIR_ZL_DATA:-/mnt/fuse4_data/tae}"
WEIGHTS="${PAIR_ZL_WEIGHTS:-$DATA_DIR/alphafold3-weights/af3.bin.zst}"
DRY="${DRY_RUN:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"

case "$RUN_MODE" in
  full)
    TARGETS="${PAIR_ZL_TARGETS:-7NU0,R2,L1}"
    DRIFT_TARGETS="${PAIR_ZL_DRIFT_TARGETS:-7NU0,L1}"
    OUT_JSON="$OUT_DIR/pair_zl_outlier_${JOB_ID}.json"
    PROBE_ARGS=(
      --mode run
      --targets "$TARGETS"
      --drift-targets "$DRIFT_TARGETS"
      --seed "$SEED"
      --data "$DATA_DIR"
      --weights "$WEIGHTS"
      --out-json "$OUT_JSON"
    )
    ;;
  surfaces)
    TARGETS="${PAIR_ZL_TARGETS:-7NU0,L1}"
    DRIFT_TARGETS=""
    OUT_JSON="$OUT_DIR/pair_zl_surfaces_${JOB_ID}.json"
    PROBE_ARGS=(
      --mode run
      --surfaces-only
      --targets "$TARGETS"
      --seed "$SEED"
      --data "$DATA_DIR"
      --weights "$WEIGHTS"
      --out-json "$OUT_JSON"
    )
    ;;
  *)
    echo "FAIL: unknown PAIR_ZL_MODE=$RUN_MODE (expected full|surfaces)" >&2
    exit 2
    ;;
esac

if [[ "$DRY" == "1" ]]; then
  echo "=== pair_zl_outlier DRY_RUN=1 mode=$RUN_MODE targets=$TARGETS drift_targets=${DRIFT_TARGETS:-none} seed=$SEED out_dir=$OUT_DIR scratch=$OUT_DIR/.scratch ==="
  echo "ENV: OPENBLAS_NUM_THREADS=1 TMPDIR=$OUT_DIR/.scratch/tmp XDG_CACHE_HOME=$OUT_DIR/.scratch/xdg TORCHINDUCTOR_CACHE_DIR=$OUT_DIR/.scratch/inductor TRITON_CACHE_DIR=$OUT_DIR/.scratch/triton"
  echo "CMD: python -B $REPO/benchmarks/accuracy/pair_zl_outlier_probe.py ${PROBE_ARGS[*]}"
  exit 0
fi

# All scratch, temp, and compiler caches live under /mnt/fuse4_data/tae/run/gate59_outlier/.scratch (never /home).
mkdir -p \
  "$OUT_DIR" \
  "$OUT_DIR/.scratch/tmp" \
  "$OUT_DIR/.scratch/xdg" \
  "$OUT_DIR/.scratch/inductor" \
  "$OUT_DIR/.scratch/triton"

export_pair_zl_caches() {
  export TMPDIR="$OUT_DIR/.scratch/tmp"
  export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
  export TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/.scratch/inductor"
  export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"
  export OPENBLAS_NUM_THREADS=1
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONNOUSERSITE=1
  export PYTHONUNBUFFERED=1
}

export_pair_zl_caches

cd "$REPO"
export SF_SPACK_CUDA="${SF_SPACK_CUDA:-cuda@12.9.0}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

# Re-assert scratch/cache env after gpu_env.sh (gpu_env.sh sets TRITON_CACHE_DIR).
export_pair_zl_caches

# In explicit-bus mode (SF_NODE and SF_CARD unset), card_guard.sh does NOT export CUDA_DEVICE_ORDER,
# CUDA_VISIBLE_DEVICES, or SF_CARD_BUS. Always pin CUDA unconditionally to the single Slurm-allocated
# fuse3 PRO 6000 bus (16:00.0 or 38:00.0), ignoring unmanaged 49:00.0/5A:00.0 and any inherited env.
if [[ -z "${SF_NODE:-}" && -z "${SF_CARD:-}" ]]; then
  pin_fuse3_allocated_bus || exit $?
fi

if [[ -z "${SF_CARD_BUS:-}" ]]; then
  echo "FAIL: pair_zl_outlier_job.sh: SF_CARD_BUS is unset after card guard and explicit-bus pinning" >&2
  exit 2
fi

HOST_SHORT="$(hostname -s)"
COMMIT="$(git -C "$REPO" rev-parse --short=9 HEAD)"
echo "=== pair_zl_outlier mode=$RUN_MODE job=$JOB_ID seed=$SEED commit=$COMMIT host=$HOST_SHORT cpus=${SLURM_CPUS_PER_TASK:-unset} cuda_vis=${CUDA_VISIBLE_DEVICES:-unset} bus=${SF_CARD_BUS} ==="
nvidia-smi --id="$SF_CARD_BUS" --query-gpu=pci.bus_id,name,compute_cap,pcie.link.gen.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/accuracy/pair_zl_outlier_probe.py" "${PROBE_ARGS[@]}"

echo "=== pair_zl_outlier DONE mode=$RUN_MODE job=$JOB_ID out_json=$OUT_JSON ==="
