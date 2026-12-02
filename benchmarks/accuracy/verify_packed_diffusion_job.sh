#!/bin/bash
# Slurm verification runner for Phase 1 + Phase 2 packed diffusion caches in src/.
# Runs: (1) all new CUDA/Triton tests + existing bit-identity diffusion offload/cache tests
#       (failing if any CUDA test skips or fails), and
#       (2) real end-to-end L1 paired fold through Model.sample_diffusion.
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${VERIFY_OUT_DIR:-/mnt/fuse4_data/tae/run/verify_packed_diffusion}"
TARGET="${VERIFY_TARGET:-L1}"
MODE="${VERIFY_MODE:-run}"
ARMS="${VERIFY_ARMS:-control_bf16_eager:control_bf16_graphed:src_int4_graphed:src_u2max_3d_eager}"
DRY="${VERIFY_DRY_RUN:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"

PYTEST_FILES=(
  tests/core/kernels/test_packed_bias_attention.py
  tests/core/runtime/test_packed_logits.py
  tests/core/models/af3/test_packed_diffusion_cache.py
  tests/core/models/af3/test_host_logits.py
  tests/core/models/af3/test_diffusion_bf16_cache.py
  tests/core/models/af3/test_diffusion_offload.py
)

if [[ "$DRY" == "1" ]]; then
  echo "== dry-run pytest: pytest -v -rs -p no:cacheprovider -m cuda ${PYTEST_FILES[*]}"
  echo "== dry-run e2e: verify_packed_diffusion_L1.py --mode dry-run --target $TARGET --arms $ARMS"
  exit 0
fi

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
echo "=== verify_packed_diffusion job=$JOB_ID target=$TARGET arms=$ARMS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

if [[ "$MODE" == "diag" ]]; then
  echo "=== Diagnostic mode: paired kernel + PackedLogitSession breakdown ==="
  "$PY" -B "$REPO/benchmarks/accuracy/verify_packed_diffusion_L1.py" \
    --mode diag \
    --target "$TARGET" \
    --out-dir "$OUT_DIR/work_${JOB_ID}" \
    --out-json "$OUT_DIR/verify_packed_diffusion_diag_${JOB_ID}.json"
  echo "=== verify_packed_diffusion DIAG DONE job=$JOB_ID ==="
  exit 0
fi

PYTEST_LOG="$OUT_DIR/pytest_cuda_${JOB_ID}.log"
echo "=== Step 1: CUDA/Triton pytest + bit-identity checks ==="
set +e
"$PY" -m pytest -v -rs -p no:cacheprovider -m cuda "${PYTEST_FILES[@]}" 2>&1 | tee "$PYTEST_LOG"
rc=${PIPESTATUS[0]}
set -e
echo "=== pytest exit=$rc summary=$(tail -n 1 "$PYTEST_LOG") ==="
if [[ "$rc" -ne 0 ]]; then
  echo "FAIL: CUDA pytest failed with rc=$rc"
  exit "$rc"
fi
if ! tail -n 1 "$PYTEST_LOG" | grep -Eq '[0-9]+ passed' || tail -n 1 "$PYTEST_LOG" | grep -q 'skipped'; then
  echo "FAIL: expected all CUDA tests to pass with 0 skipped: $(tail -n 1 "$PYTEST_LOG")"
  exit 1
fi

echo "=== Step 2: Real AF3 L1 paired fold ==="
"$PY" -B "$REPO/benchmarks/accuracy/verify_packed_diffusion_L1.py" \
  --mode run \
  --target "$TARGET" \
  --arms "$ARMS" \
  --out-dir "$OUT_DIR/work_${JOB_ID}" \
  --out-json "$OUT_DIR/verify_packed_diffusion_${TARGET}_${JOB_ID}.json"

echo "=== verify_packed_diffusion DONE job=$JOB_ID ==="
