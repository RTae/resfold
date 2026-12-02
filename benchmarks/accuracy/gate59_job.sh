#!/bin/bash
# Guarded Slurm runner for Gate 59 (Finer-Granularity PoC: Diffusion 384-Head Tiering & Trunk Z_lo Gating).
# Dispatches GATE59_PART in {59a2, 59a1, 59b} per gate59-plan.md (D1a, D2a, D4a, D5a).
#
# Hardware & card-guard policy (D1a — fuse3 RTX PRO 6000, 96 GB VRAM, 32 CPUs, 160G):
#   Job 1 (59-A2 Level-4 tiered kernel PoC, timed ALONE on card-of-record 38:00.0, ~7-9 min, --time=00:20:00):
#     # Primary (1 card, when another user holds 16:00.0):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,GATE59_PART=59a2 \
#       --job-name=gate59a2-kern --time=00:20:00 \
#       --output=/mnt/fuse4_data/tae/run/gate59_poc/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate59_job.sh
#     # Optional 2-card row (when both fuse3 PRO 6000 cards are idle to avoid 16:00.0 bounces; guard_tries=1):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,GATE59_PART=59a2 \
#       --job-name=gate59a2-kern --time=00:20:00 \
#       --output=/mnt/fuse4_data/tae/run/gate59_poc/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate59_job.sh
#
#   Job 2a (59-A1 Diffusion 384-head tiering + 58-B3 L1 completion, ~46 min, --time=01:20:00, afterany Job 1):
#     # Explicit-bus mode: SF_NODE and SF_CARD MUST be unset; space-separated buses inside quoted --export!
#     # gate59_job.sh pins CUDA_VISIBLE_DEVICES and SF_CARD_BUS strictly to the Slurm-allocated 16:00.0 or 38:00.0.
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --dependency=afterany:<JOB1> \
#       --export=ALL,SF_REQUIRE_PCI_BUS="16:00.0 38:00.0 49:00.0 5A:00.0",GATE59_PART=59a1 \
#       --job-name=gate59a1-diff --time=01:20:00 \
#       --output=/mnt/fuse4_data/tae/run/gate59_poc/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate59_job.sh
#
#   Job 2b (59-B Hardware-faithful Trunk 48-block x 5-sublayer Z_lo gating, ~73 min, --time=01:50:00, afterany Job 1):
#     # Explicit-bus mode (parallel with Job 2a when both fuse3 PRO 6000 cards are available):
#     sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=32 --mem=160G --open-mode=append \
#       --dependency=afterany:<JOB1> \
#       --export=ALL,SF_REQUIRE_PCI_BUS="16:00.0 38:00.0 49:00.0 5A:00.0",GATE59_PART=59b \
#       --job-name=gate59b-trunk --time=01:50:00 \
#       --output=/mnt/fuse4_data/tae/run/gate59_poc/slurm-%j.out \
#       /home/tae/boltz-cp/benchmarks/accuracy/gate59_job.sh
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
  if [[ -n "${GATE59_MOCK_NVIDIA_SMI+set}" ]]; then
    raw_gpus="$GATE59_MOCK_NVIDIA_SMI"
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
  echo "== gate59 explicit-bus pin: CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SF_CARD_BUS=$SF_CARD_BUS =="
  return 0
}

# CPU self-test hook for pin_fuse3_allocated_bus (unit-tested with GATE59_MOCK_NVIDIA_SMI).
if [[ "${GATE59_SELFTEST_PIN:-0}" == "1" ]]; then
  pin_fuse3_allocated_bus || exit $?
  printf 'CUDA_DEVICE_ORDER=%s\nCUDA_VISIBLE_DEVICES=%s\nSF_CARD_BUS=%s\n' \
    "$CUDA_DEVICE_ORDER" "$CUDA_VISIBLE_DEVICES" "$SF_CARD_BUS"
  exit 0
fi

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${GATE59_OUT_DIR:-/mnt/fuse4_data/tae/run/gate59_poc}"
PART="${GATE59_PART:-}"
SEED="${GATE59_SEED:-1}"
TARGETS="${GATE59_TARGETS:-}"
ARMS="${GATE59_ARMS:-}"
CAL_JSON="${GATE59_CAL_JSON:-/mnt/fuse4_data/tae/run/gate58_motivation/gate58a2b3_diff_28837.json}"
INCLUDE_DENSE_REF="${GATE59_INCLUDE_DENSE_REF:-0}"
LENGTHS="${GATE59_LENGTHS:-2048,4096,8192}"
REPEATS="${GATE59_REPEATS:-}"
REAL_L1="${GATE59_REAL_L1:-1}"
DRY="${DRY_RUN:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"

if [[ -z "$PART" ]]; then
  echo "FAIL: GATE59_PART must be set to one of: 59a2, 59a1, 59b" >&2
  exit 2
fi

case "$PART" in
  59a2|59a1|59b) ;;
  *)
    echo "FAIL: unknown GATE59_PART=$PART (expected 59a2|59a1|59b)" >&2
    exit 2
    ;;
esac

WORK_DIR="$OUT_DIR/work_${PART}_${JOB_ID}"

if [[ "$DRY" == "1" ]]; then
  echo "=== gate59 DRY_RUN=1 part=$PART seed=$SEED out_dir=$OUT_DIR work_dir=$WORK_DIR scratch=$OUT_DIR/.scratch ==="
  case "$PART" in
    59a2)
      OMP_DRY="${OMP_NUM_THREADS:-16}"
      EXTRA_DRY=""
      [[ -n "$REPEATS" ]] && EXTRA_DRY="$EXTRA_DRY --repeats $REPEATS"
      [[ "$REAL_L1" == "0" ]] && EXTRA_DRY="$EXTRA_DRY --no-real-l1"
      echo "ENV: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$OMP_DRY TMPDIR=$OUT_DIR/.scratch/tmp XDG_CACHE_HOME=$OUT_DIR/.scratch/xdg TORCHINDUCTOR_CACHE_DIR=$OUT_DIR/.scratch/inductor TRITON_CACHE_DIR=$OUT_DIR/.scratch/triton"
      echo "PRE/POST: squeue -a -h -w fuse3 -> $WORK_DIR/squeue_fuse3_{start,end}.txt"
      echo "CMD: python -B $REPO/benchmarks/kernels/gate59_tiered_diff_attn_poc.py --mode run --seed $SEED --cal-json $CAL_JSON --lengths $LENGTHS --threads $OMP_DRY${EXTRA_DRY} --out-json $OUT_DIR/gate59a2_kern_${JOB_ID}.json"
      ;;
    59a1)
      EXTRA_DRY=""
      [[ -n "$TARGETS" ]] && EXTRA_DRY="$EXTRA_DRY --targets $TARGETS"
      [[ -n "$ARMS" ]] && EXTRA_DRY="$EXTRA_DRY --arms $ARMS"
      echo "ENV: OPENBLAS_NUM_THREADS=1 TMPDIR=$OUT_DIR/.scratch/tmp XDG_CACHE_HOME=$OUT_DIR/.scratch/xdg TORCHINDUCTOR_CACHE_DIR=$OUT_DIR/.scratch/inductor TRITON_CACHE_DIR=$OUT_DIR/.scratch/triton"
      echo "CMD: python -B $REPO/benchmarks/accuracy/gate59_diff_heads_probe.py --mode run --seed $SEED --cal-json $CAL_JSON${EXTRA_DRY} --out-dir $WORK_DIR --out-json $OUT_DIR/gate59a1_diff_${JOB_ID}.json"
      ;;
    59b)
      EXTRA_DRY=""
      [[ -n "$TARGETS" ]] && EXTRA_DRY="$EXTRA_DRY --targets $TARGETS"
      [[ -n "$ARMS" ]] && EXTRA_DRY="$EXTRA_DRY --arms $ARMS"
      [[ "$INCLUDE_DENSE_REF" == "1" ]] && EXTRA_DRY="$EXTRA_DRY --include-dense-ref"
      echo "ENV: OPENBLAS_NUM_THREADS=1 TMPDIR=$OUT_DIR/.scratch/tmp XDG_CACHE_HOME=$OUT_DIR/.scratch/xdg TORCHINDUCTOR_CACHE_DIR=$OUT_DIR/.scratch/inductor TRITON_CACHE_DIR=$OUT_DIR/.scratch/triton"
      echo "CMD: python -B $REPO/benchmarks/accuracy/gate59_trunk_gating_probe.py --mode run --seed $SEED${EXTRA_DRY} --out-dir $WORK_DIR --out-json $OUT_DIR/gate59b_trunk_${JOB_ID}.json"
      ;;
  esac
  exit 0
fi

# All scratch, temp, and compiler caches live under /mnt/fuse4_data/tae/run/gate59_poc/.scratch (never /home).
mkdir -p \
  "$OUT_DIR" \
  "$OUT_DIR/.scratch/tmp" \
  "$OUT_DIR/.scratch/xdg" \
  "$OUT_DIR/.scratch/inductor" \
  "$OUT_DIR/.scratch/triton" \
  "$WORK_DIR"

export_gate59_caches() {
  export TMPDIR="$OUT_DIR/.scratch/tmp"
  export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
  export TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/.scratch/inductor"
  export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"
  export OPENBLAS_NUM_THREADS=1
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONNOUSERSITE=1
  export PYTHONUNBUFFERED=1
}

export_gate59_caches
if [[ "$PART" == "59a2" ]]; then
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
fi

cd "$REPO"
export SF_SPACK_CUDA="${SF_SPACK_CUDA:-cuda@12.9.0}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

# Re-assert Gate 59 scratch/cache env after gpu_env.sh (gpu_env.sh sets TRITON_CACHE_DIR).
export_gate59_caches

# In explicit-bus mode (SF_NODE and SF_CARD unset), card_guard.sh does NOT export CUDA_DEVICE_ORDER,
# CUDA_VISIBLE_DEVICES, or SF_CARD_BUS. Always pin CUDA unconditionally to the single Slurm-allocated
# fuse3 PRO 6000 bus (16:00.0 or 38:00.0), ignoring unmanaged 49:00.0/5A:00.0 and any inherited env.
if [[ -z "${SF_NODE:-}" && -z "${SF_CARD:-}" ]]; then
  pin_fuse3_allocated_bus || exit $?
fi

if [[ -z "${SF_CARD_BUS:-}" ]]; then
  echo "FAIL: gate59_job.sh: SF_CARD_BUS is unset after card guard and explicit-bus pinning" >&2
  exit 2
fi

HOST_SHORT="$(hostname -s)"
COMMIT="$(git -C "$REPO" rev-parse --short=9 HEAD)"
echo "=== gate59 part=$PART job=$JOB_ID seed=$SEED commit=$COMMIT host=$HOST_SHORT cpus=${SLURM_CPUS_PER_TASK:-unset} omp=${OMP_NUM_THREADS:-unset} cuda_vis=${CUDA_VISIBLE_DEVICES:-unset} bus=${SF_CARD_BUS} ==="
nvidia-smi --id="$SF_CARD_BUS" --query-gpu=pci.bus_id,name,compute_cap,pcie.link.gen.current,clocks.sm,power.draw --format=csv,noheader

snapshot_fuse3_queue() {
  local label="$1"
  local dest="$2"
  local out=""
  if command -v squeue >/dev/null 2>&1; then
    out="$(squeue -a -h -w fuse3 2>&1 || true)"
  else
    out="(squeue unavailable)"
  fi
  printf '%s\n' "$out" > "$dest"
  echo "=== gate59 59a2 squeue -a -h -w fuse3 [$label] ==="
  if [[ -n "$out" ]]; then
    printf '%s\n' "$out"
  else
    echo "(empty)"
  fi
}

case "$PART" in
  59a2)
    SQUEUE_START_FILE="$WORK_DIR/squeue_fuse3_start.txt"
    SQUEUE_END_FILE="$WORK_DIR/squeue_fuse3_end.txt"
    export GATE59_SQUEUE_START_FILE="$SQUEUE_START_FILE"
    export GATE59_SQUEUE_END_FILE="$SQUEUE_END_FILE"
    snapshot_fuse3_queue "START" "$SQUEUE_START_FILE"

    A2_ARGS=(--mode run --seed "$SEED" --cal-json "$CAL_JSON" --lengths "$LENGTHS" --threads "$OMP_NUM_THREADS")
    if [[ -n "$REPEATS" ]]; then
      A2_ARGS+=(--repeats "$REPEATS")
    fi
    if [[ "$REAL_L1" == "0" ]]; then
      A2_ARGS+=(--no-real-l1)
    fi
    rc=0
    "$PY" -B "$REPO/benchmarks/kernels/gate59_tiered_diff_attn_poc.py" \
      "${A2_ARGS[@]}" \
      --out-json "$OUT_DIR/gate59a2_kern_${JOB_ID}.json" || rc=$?

    snapshot_fuse3_queue "END" "$SQUEUE_END_FILE"
    if [[ "$rc" -ne 0 ]]; then
      exit "$rc"
    fi
    ;;
  59a1)
    A1_ARGS=(--mode run --seed "$SEED" --cal-json "$CAL_JSON")
    if [[ -n "$TARGETS" ]]; then
      A1_ARGS+=(--targets "$TARGETS")
    fi
    if [[ -n "$ARMS" ]]; then
      A1_ARGS+=(--arms "$ARMS")
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate59_diff_heads_probe.py" \
      "${A1_ARGS[@]}" \
      --out-dir "$WORK_DIR" \
      --out-json "$OUT_DIR/gate59a1_diff_${JOB_ID}.json"
    ;;
  59b)
    B_ARGS=(--mode run --seed "$SEED")
    if [[ -n "$TARGETS" ]]; then
      B_ARGS+=(--targets "$TARGETS")
    fi
    if [[ -n "$ARMS" ]]; then
      B_ARGS+=(--arms "$ARMS")
    fi
    if [[ "$INCLUDE_DENSE_REF" == "1" ]]; then
      B_ARGS+=(--include-dense-ref)
    fi
    "$PY" -B "$REPO/benchmarks/accuracy/gate59_trunk_gating_probe.py" \
      "${B_ARGS[@]}" \
      --out-dir "$WORK_DIR" \
      --out-json "$OUT_DIR/gate59b_trunk_${JOB_ID}.json"
    ;;
esac

echo "=== gate59 DONE part=$PART job=$JOB_ID ==="
