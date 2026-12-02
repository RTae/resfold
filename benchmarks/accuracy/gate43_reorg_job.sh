#!/bin/bash
# Guarded Slurm runner for Gate 43 pair-grid data reorganization & mixed-precision discovery probes.
# Usage: gate43_reorg_job.sh [all|probe1|probe2]
set -euo pipefail
export PYTHONUNBUFFERED=1

MODE=${1:-all}
shift || true

REPO=${SF_REPO:-/home/tae/boltz-cp}
DATA=${SF_DATA:-/mnt/fuse4_data/tae}
OUT=${GATE43_OUT:-$DATA/run/gate43_pair_reorg}
PY=${SF_PY:-$REPO/.venv/bin/python}
CACHE_DIR=${GATE43_CACHE_DIR:-$DATA/run/sm90_mp_capture_cache}
DRY=${GATE43_DRY_RUN:-0}
PROBE2_TARGETS=${GATE43_PROBE2_TARGETS:-}

case "$MODE" in
  all|probe1|probe2) ;;
  *) echo "FAIL: mode must be 'all', 'probe1', or 'probe2', not '$MODE'"; exit 2 ;;
esac
case "$OUT/" in
  /home/*|*/../*|*/./*) echo "FAIL: keep GATE43_OUT off /home"; exit 2 ;;
esac

PROBE1_OUT="$OUT/gate43_probe1_reorg_${SLURM_JOB_ID:-local}.json"
PROBE2_OUT="$OUT/gate43_probe2_recycle_${SLURM_JOB_ID:-local}.json"
WEIGHTS="${STREAMFOLD_AF3_WEIGHTS:-$DATA/alphafold3-weights/af3.bin.zst}"

if [[ "$DRY" == 1 ]]; then
  echo "dry-run mode=$MODE repo=$REPO out=$OUT py=$PY cache=$CACHE_DIR"
  if [[ "$MODE" == all || "$MODE" == probe1 ]]; then
    echo "cmd1: $PY -B $REPO/benchmarks/accuracy/pair_reorg_probe.py --cache-dir $CACHE_DIR --weights $WEIGHTS --device cuda --out $PROBE1_OUT"
  fi
  if [[ "$MODE" == all || "$MODE" == probe2 ]]; then
    echo "cmd2: $PY -B $REPO/benchmarks/accuracy/recycle_delta_probe.py --weights $WEIGHTS --device cuda --out $PROBE2_OUT ${PROBE2_TARGETS}"
  fi
  exit 0
fi

mkdir -p "$OUT/.scratch"/{home,tmp,triton,cuda,xdg}
export SF_REPO="$REPO"
export SF_DATA="$DATA"
export SF_NODE_CARDS="$REPO/benchmarks/cluster/README.md"

if [[ -n "${SF_NODE:-}" && -n "${SF_CARD:-}" ]] || [[ -n "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  source "$REPO/benchmarks/cluster/card_guard.sh"
fi
if [[ -f /home/spack/spack/share/spack/setup-env.sh ]]; then
  source /home/spack/spack/share/spack/setup-env.sh >/dev/null 2>&1 || true
  spack load cuda@12.9.0 >/dev/null 2>&1 || true
fi

export STREAMFOLD_AF3_WEIGHTS="$WEIGHTS"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_TF32_OVERRIDE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HOME="$OUT/.scratch/home"
export TMPDIR="$OUT/.scratch/tmp"
export TRITON_CACHE_DIR="$OUT/.scratch/triton"
export CUDA_CACHE_PATH="$OUT/.scratch/cuda"
export XDG_CACHE_HOME="$OUT/.scratch/xdg"

cd "$REPO"
echo "=== gate43 job=${SLURM_JOB_ID:-local} mode=$MODE commit=$(git rev-parse --short HEAD) host=$(hostname) bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.current.sm,power.draw --format=csv,noheader || true

if [[ "$MODE" == all || "$MODE" == probe1 ]]; then
  "$PY" -B "$REPO/benchmarks/accuracy/pair_reorg_probe.py" \
    --cache-dir "$CACHE_DIR" --weights "$WEIGHTS" --device cuda --out "$PROBE1_OUT" "$@"
fi

if [[ "$MODE" == all || "$MODE" == probe2 ]]; then
  read -r -a T_ARGS <<< "$PROBE2_TARGETS"
  "$PY" -B "$REPO/benchmarks/accuracy/recycle_delta_probe.py" \
    --weights "$WEIGHTS" --device cuda --out "$PROBE2_OUT" ${T_ARGS[@]+"${T_ARGS[@]}"} "$@"
fi

echo "=== done gate43 mode=$MODE ==="
