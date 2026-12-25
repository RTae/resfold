#!/usr/bin/env bash
# Slurm wrapper for Gate 105 Gate A: Unified Quotient-Block Partial Symmetry GPU Verification (J1).
#
# Recommended submission (fuse3 pro6000-any per benchmarks/cluster/README.md; zero commas inside values):
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G \
#     --time=00:45:00 --open-mode=append \
#     -o /mnt/fuse4_data/tae/measure/logs/gate105_gate_a_%j.out \
#     -e /mnt/fuse4_data/tae/measure/logs/gate105_gate_a_%j.err \
#     --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G105_STAGE=all \
#     /home/tae/resfold/benchmarks/cluster/gate105_quotient_gate_a_job.sh
set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G105_STAGE="${G105_STAGE:-all}"
case "$G105_STAGE" in
  check|gate_a_gpu|all) ;;
  *)
    echo "ERROR: invalid G105_STAGE='$G105_STAGE' (expected check, gate_a_gpu, or all)" >&2
    exit 2
    ;;
esac

if [[ "$G105_STAGE" == "check" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${PY:-/home/tae/boltz-cp/.venv/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  cd "$SF_REPO"
else
  export BACKEND="${G105_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate105}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$TMPDIR/pytest_cache" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G105_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G105_OUT_DIR:-$SF_DATA/measure/runs/gate105_gate_a_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

# Comma-free defaults (join lists with '+' so sbatch --export never splits on commas).
G105_M_LIST="${G105_M_LIST:-2+4+6+12}"
G105_LB_LIST="${G105_LB_LIST:-0+16+64+256}"
G105_ALPHA_LIST="${G105_ALPHA_LIST:-0.1+0.5+1.0}"
G105_LA_FP32="${G105_LA_FP32:-64}"
G105_LA_BF16="${G105_LA_BF16:-256}"
G105_A2_QUICK="${G105_A2_QUICK:-0}"
G105_KERNEL_REPEATS="${G105_KERNEL_REPEATS:-30}"
G105_SEED="${G105_SEED:-105}"

M_LIST_CSV="${G105_M_LIST//+/,}"
LB_LIST_CSV="${G105_LB_LIST//+/,}"
ALPHA_LIST_CSV="${G105_ALPHA_LIST//+/,}"

echo "=== Gate 105 Gate A stage=$G105_STAGE m=$M_LIST_CSV lb=$LB_LIST_CSV alpha=$ALPHA_LIST_CSV la_fp32=$G105_LA_FP32 la_bf16=$G105_LA_BF16 repeats=$G105_KERNEL_REPEATS commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) host=$(hostname) job=${SLURM_JOB_ID:-local} out=$OUT_DIR ==="
if [[ "$G105_STAGE" != "check" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

if [[ "$G105_STAGE" == "check" || "$G105_STAGE" == "all" ]]; then
  "$PY" -m pytest -o cache_dir="$TMPDIR/pytest_cache" "$REPO/tests/accuracy/test_gate105_quotient_partial_sym.py" -v
  "$PY" -u "$REPO/benchmarks/accuracy/gate105_quotient_partial_sym.py" \
    --stage check \
    --out "$OUT_DIR"
fi

if [[ "$G105_STAGE" == "gate_a_gpu" || "$G105_STAGE" == "all" ]]; then
  EXTRA_ARGS=()
  if [[ "$G105_A2_QUICK" == "1" ]]; then
    EXTRA_ARGS+=(--a2-quick)
  fi
  "$PY" -u "$REPO/benchmarks/accuracy/gate105_quotient_partial_sym.py" \
    --stage gate_a_gpu \
    --device cuda:0 \
    --seed "$G105_SEED" \
    --m-list "$M_LIST_CSV" \
    --lb-list "$LB_LIST_CSV" \
    --alpha-list "$ALPHA_LIST_CSV" \
    --la-fp32 "$G105_LA_FP32" \
    --la-bf16 "$G105_LA_BF16" \
    --kernel-repeats "$G105_KERNEL_REPEATS" \
    "${EXTRA_ARGS[@]}" \
    --out "$OUT_DIR"
fi

echo "=== Gate 105 Gate A DONE out=$OUT_DIR ==="
