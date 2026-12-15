#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 81B: Fused LN-QKVG-FP8 & SM120 Tile/Occupancy TriAttn Trial.
#
# Usage (use '+' instead of ',' inside --export because Slurm splits commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-g81b-fp8-ta -o /mnt/fuse4_data/tae/measure/logs/rf-g81b-fp8-ta-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G81B_STAGE=all,G81B_CASES=4k_10fd+8k_8vb4,G81B_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate81b_fp8_triattn /home/tae/resfold/benchmarks/cluster/gate81b_fp8_triattn_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G81B_STAGE="${G81B_STAGE:-all}"
case "$G81B_STAGE" in
  check|all) ;;
  *) echo "ERROR: invalid G81B_STAGE='$G81B_STAGE' (expected check or all)" >&2; exit 2 ;;
esac

export BACKEND="${G81B_BACKEND:-cute}"
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
  export SF_CARD="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
fi
source "$REPO/benchmarks/cluster/gpu_env.sh"

JOB_TAG="${SLURM_JOB_ID:-local}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/g81b_fp8_triattn_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export RESFOLD_CUTE_CACHE_DIR="${RESFOLD_CUTE_CACHE_DIR:-$SF_DATA/cache/cute-resfold}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$RESFOLD_CUTE_CACHE_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G81B_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${G81B_OUT_DIR:-$SF_DATA/measure/runs/gate81b_fp8_triattn_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

NODE_ARG="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
CARD_ARG="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
DATA_DIR="${G81B_DATA_DIR:-/home/tae/protein-sequence-input-data}"
WEIGHTS_ARG="${G81B_WEIGHTS:-${STREAMFOLD_AF3_WEIGHTS:-}}"
G81B_CASES="${G81B_CASES:-4k_10fd+8k_8vb4}"
G81B_ORIENTATIONS="${G81B_ORIENTATIONS:-starting+ending}"
OUT_JSON="$OUT_DIR/gate81b_fp8_triattn_${G81B_STAGE}_${RUN_TAG}.json"

echo "=== ResFold Gate 81B Fused LN-QKVG-FP8 & SM120 Tile/Occupancy TriAttn ($G81B_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-$NODE_ARG}  Job: $JOB_TAG"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Py: $PY  DataDir: $DATA_DIR  OutJSON: $OUT_JSON"

CMD=(
  "$PY" -u "$REPO/benchmarks/kernels/gate81b_fp8_triattn_fused_trial.py"
  --stage "$G81B_STAGE"
  --node "$NODE_ARG"
  --card "$CARD_ARG"
  --cases "${G81B_CASES//+/,}"
  --orientations "${G81B_ORIENTATIONS//+/,}"
  --band-rows "${G81B_BAND_ROWS:-64}"
  --warmup "${G81B_WARMUP:-2}"
  --repeats "${G81B_REPEATS:-5}"
  --prepared-dir "$DATA_DIR"
  --device cuda:0
  --out "$OUT_JSON"
)
if [[ -n "$WEIGHTS_ARG" ]]; then
  CMD+=(--weights "$WEIGHTS_ARG")
fi
if [[ "${G81B_SYNTHETIC:-0}" == "1" ]]; then
  CMD+=(--synthetic)
fi

"${CMD[@]}"
echo "=== Completed Gate 81B ($G81B_STAGE / $OUT_JSON) ==="
