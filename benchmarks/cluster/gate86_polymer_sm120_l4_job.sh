#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 86 (Level-4 Blackwell SM120 Polymer NVFP4 TriMul + Probe C TriAttn).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 00:45:00 -J rf-g86-l4 -o /mnt/fuse4_data/tae/measure/logs/rf-g86-l4-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G86_STAGE=run,G86_CASE=4k_10fd,G86_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate86_sm120_l4 /home/tae/resfold/benchmarks/cluster/gate86_polymer_sm120_l4_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G86_STAGE="${G86_STAGE:-check}"
case "$G86_STAGE" in
  check|run) ;;
  *) echo "ERROR: invalid G86_STAGE='$G86_STAGE' (expected check or run)" >&2; exit 2 ;;
esac

export BACKEND="${G86_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"
if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate86}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate86}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G86_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G86_OUT_DIR:-$SF_DATA/measure/runs/gate86_${G86_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G86_OPS="${G86_OPS:-trimul+triattn}"
G86_CASE="${G86_CASE:-4k_10fd}"
G86_TRIMUL_ORIENTS="${G86_TRIMUL_ORIENTS:-outgoing+incoming}"
G86_TRIATTN_ORIENTS="${G86_TRIATTN_ORIENTS:-starting+ending}"

echo "=== ResFold Gate 86 SM120 Level-4 Kernel Benchmark ($G86_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G86_STAGE  Case: $G86_CASE  Ops: ${G86_OPS//+/,}  Py: $PY  Out: $OUT_DIR"

exec "$PY" -u "$REPO/benchmarks/kernels/gate86_polymer_sm120_l4_bench.py" \
  --stage "$G86_STAGE" \
  --ops "${G86_OPS//+/,}" \
  --case "$G86_CASE" \
  --prepared-dir "${G86_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
  --trimul-orientations "${G86_TRIMUL_ORIENTS//+/,}" \
  --triattn-orientations "${G86_TRIATTN_ORIENTS//+/,}" \
  --delta-cut "${G86_DELTA_CUT:-16.0}" \
  --warmup "${G86_WARMUP:-2}" \
  --repeats "${G86_REPEATS:-5}" \
  --device "${G86_DEVICE:-cuda}" \
  --out "$OUT_DIR"
