#!/bin/bash
# Guarded Slurm runner for Gate 42 / 42b / 42c (blackwell_mx_probe + pair_outlier + pair_scaling + trimul_precision).
# Usage: pair_outlier_job.sh [gpu|gpu-a|gpu-42b|gpu-42c|cpu] [extra probe args...]
set -euo pipefail
export PYTHONUNBUFFERED=1

MODE=${1:-gpu}
shift || true

REPO=${SF_REPO:-/home/tae/boltz-cp}
DATA=${SF_DATA:-/mnt/fuse4_data/tae}
OUT=${GATE42_OUT:-$DATA/run/gate42_pair_outlier}
PY=${SF_PY:-$REPO/.venv/bin/python}
CACHE_DIR=${GATE42_CACHE_DIR:-$DATA/run/sm90_mp_capture_cache}
DRY=${GATE42_DRY_RUN:-0}

case "$MODE" in
  gpu|gpu-a|gpu-42b|gpu-42c) PROBE_DEVICE=cuda ;;
  cpu) PROBE_DEVICE=cpu ;;
  *) echo "FAIL: mode must be 'gpu', 'gpu-a', 'gpu-42b', 'gpu-42c', or 'cpu', not '$MODE'"; exit 2 ;;
esac
case "$OUT/" in
  /home/*|*/../*|*/./*) echo "FAIL: keep GATE42_OUT off /home"; exit 2 ;;
esac

if [[ "$DRY" == 1 ]]; then
  echo "dry-run mode=$MODE device=$PROBE_DEVICE repo=$REPO out=$OUT py=$PY cache=$CACHE_DIR"
  if [[ "$MODE" == gpu ]]; then
    echo "cmd1: $PY $REPO/benchmarks/kernels/blackwell_mx_probe.py --out $OUT/gate42_gateB_rates.json"
  fi
  if [[ "$MODE" == gpu-42b ]]; then
    echo "cmd2: $PY $REPO/benchmarks/accuracy/pair_scaling_probe.py --cache-dir $CACHE_DIR --device $PROBE_DEVICE --out $OUT/gate42b_scaling.json $*"
  elif [[ "$MODE" == gpu-42c ]]; then
    echo "cmd2: $PY $REPO/benchmarks/accuracy/trimul_precision_probe.py --cache-dir $CACHE_DIR --device $PROBE_DEVICE --out $OUT/gate42c_trimul.json $*"
  else
    echo "cmd2: $PY $REPO/benchmarks/accuracy/pair_outlier_precision_probe.py --cache-dir $CACHE_DIR --device $PROBE_DEVICE --out $OUT/gate42_gateA_outliers.json $*"
  fi
  exit 0
fi

mkdir -p "$OUT/.scratch"/{home,tmp,triton,cuda,xdg}
export SF_REPO="$REPO"
export SF_DATA="$DATA"
export SF_NODE_CARDS="$REPO/benchmarks/cluster/README.md"

if [[ "$PROBE_DEVICE" == cuda ]]; then
  if [[ -n "${SF_NODE:-}" && -n "${SF_CARD:-}" ]] || [[ -n "${SF_REQUIRE_PCI_BUS:-}" ]]; then
    source "$REPO/benchmarks/cluster/card_guard.sh"
  fi
  if [[ -f /home/spack/spack/share/spack/setup-env.sh ]]; then
    source /home/spack/spack/share/spack/setup-env.sh >/dev/null 2>&1 || true
    spack load cuda@12.9.0 >/dev/null 2>&1 || true
  fi
fi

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
echo "=== gate42 job=${SLURM_JOB_ID:-local} mode=$MODE commit=$(git rev-parse --short HEAD) host=$(hostname) bus=${SF_CARD_BUS:-unset} ==="
if [[ "$PROBE_DEVICE" == cuda ]]; then
  nvidia-smi --query-gpu=pci.bus_id,name,compute_cap,clocks.current.sm,power.draw --format=csv,noheader || true
fi
if [[ "$MODE" == gpu ]]; then
  "$PY" -B "$REPO/benchmarks/kernels/blackwell_mx_probe.py" --out "$OUT/gate42_gateB_rates_${SLURM_JOB_ID:-local}.json"
fi

if [[ "$MODE" == gpu-42b ]]; then
  "$PY" -B "$REPO/benchmarks/accuracy/pair_scaling_probe.py" \
    --cache-dir "$CACHE_DIR" --device "$PROBE_DEVICE" \
    --out "$OUT/gate42b_scaling_${SLURM_JOB_ID:-local}.json" "$@"
elif [[ "$MODE" == gpu-42c ]]; then
  export STREAMFOLD_AF3_WEIGHTS="${STREAMFOLD_AF3_WEIGHTS:-$DATA/alphafold3-weights/af3.bin.zst}"
  "$PY" -B "$REPO/benchmarks/accuracy/trimul_precision_probe.py" \
    --cache-dir "$CACHE_DIR" --device "$PROBE_DEVICE" \
    --out "$OUT/gate42c_trimul_${SLURM_JOB_ID:-local}.json" "$@"
else
  "$PY" -B "$REPO/benchmarks/accuracy/pair_outlier_precision_probe.py" \
    --cache-dir "$CACHE_DIR" --device "$PROBE_DEVICE" \
    --out "$OUT/gate42_gateA_outliers_${SLURM_JOB_ID:-local}.json" "$@"
fi

echo "=== done gate42 mode=$MODE ==="
