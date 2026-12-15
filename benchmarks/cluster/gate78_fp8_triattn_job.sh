#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 78 (Decision 10a): Pure-Bulk CuTe DSL FP8 TriAttn Trial.
#
# Submit ONLY after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Full paired trial (check + kernel + fullop on real AF3 4k_10fd + 8k_8vb4, starting + ending, ~8-15 min, -t 00:30:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-g78-fp8-ta -o /mnt/fuse4_data/tae/measure/logs/rf-g78-fp8-ta-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G78_STAGE=all,G78_CASES=4k_10fd+8k_8vb4,G78_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate78_fp8_triattn /home/tae/resfold/benchmarks/cluster/gate78_fp8_triattn_job.sh'
#
# 2) Quick kernel-only precheck + A/B timing (~2-4 min, -t 00:15:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:15:00 -J rf-g78-fp8-kern -o /mnt/fuse4_data/tae/measure/logs/rf-g78-fp8-kern-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G78_STAGE=kernel,G78_CASES=4k_10fd+8k_8vb4,G78_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate78_fp8_triattn /home/tae/resfold/benchmarks/cluster/gate78_fp8_triattn_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G78_STAGE="${G78_STAGE:-all}"
case "$G78_STAGE" in
  check|kernel|fullop|all) ;;
  *) echo "ERROR: invalid G78_STAGE='$G78_STAGE' (expected check, kernel, fullop, or all)" >&2; exit 2 ;;
esac

export BACKEND="${G78_BACKEND:-cute}"
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
  export SF_CARD="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
fi
source "$REPO/benchmarks/cluster/gpu_env.sh"

JOB_TAG="${SLURM_JOB_ID:-local}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/g78_fp8_triattn_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export RESFOLD_CUTE_CACHE_DIR="${RESFOLD_CUTE_CACHE_DIR:-$SF_DATA/cache/cute-resfold}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$RESFOLD_CUTE_CACHE_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G78_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${G78_OUT_DIR:-$SF_DATA/measure/runs/gate78_fp8_triattn_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

NODE_ARG="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
CARD_ARG="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
DATA_DIR="${G78_DATA_DIR:-/home/tae/protein-sequence-input-data}"
WEIGHTS_ARG="${G78_WEIGHTS:-${STREAMFOLD_AF3_WEIGHTS:-}}"
G78_CASES="${G78_CASES:-4k_10fd+8k_8vb4}"
G78_ORIENTATIONS="${G78_ORIENTATIONS:-starting+ending}"
OUT_JSON="$OUT_DIR/gate78_fp8_cute_triattn_${G78_STAGE}_${RUN_TAG}.json"

echo "=== ResFold Gate 78 (Decision 10a) Pure-Bulk CuTe FP8 TriAttn ($G78_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-$NODE_ARG}  Job: $JOB_TAG"
echo "Commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown) ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "Backend: $BACKEND  CardRole: $CARD_ARG  CardBus: ${SF_CARD_BUS:-unset}  TMPDIR: $TMPDIR"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Py: $PY  DataDir: $DATA_DIR  Weights: ${WEIGHTS_ARG:-auto}  OutJSON: $OUT_JSON"

SCRIPT="$REPO/benchmarks/kernels/gate78_fp8_cute_triattn_trial.py"
CMD=(
  "$PY" -u "$SCRIPT"
  --stage "$G78_STAGE"
  --node "$NODE_ARG"
  --card "$CARD_ARG"
  --cases "${G78_CASES//+/,}"
  --orientations "${G78_ORIENTATIONS//+/,}"
  --band-rows "${G78_BAND_ROWS:-64}"
  --warmup "${G78_WARMUP:-3}"
  --repeats "${G78_REPEATS:-9}"
  --prepared-dir "$DATA_DIR"
  --device cuda:0
  --out "$OUT_JSON"
)
if [[ -n "$WEIGHTS_ARG" ]]; then
  CMD+=(--weights "$WEIGHTS_ARG")
fi
if [[ "${G78_SYNTHETIC:-0}" == "1" ]]; then
  CMD+=(--synthetic)
fi

"${CMD[@]}"
echo "=== Completed Gate 78 FP8 CuTe TriAttn ($G78_STAGE / $OUT_JSON) ==="
