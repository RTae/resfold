#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 91: Standalone SM120 Blackwell TriAttn Breakout Micro-Trial.
#
# Submit ONLY after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-g91-triattn -o /mnt/fuse4_data/tae/measure/logs/rf-g91-triattn-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G91_STAGE=all,G91_CASES=4k_10fd+8k_8vb4,G91_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate91_sm120_triattn /home/tae/resfold/benchmarks/cluster/gate91_sm120_triattn_breakout_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G91_STAGE="${G91_STAGE:-all}"
case "$G91_STAGE" in
  check|kernel|fullop|all) ;;
  *) echo "ERROR: invalid G91_STAGE='$G91_STAGE' (expected check, kernel, fullop, or all)" >&2; exit 2 ;;
esac

export BACKEND="${G91_BACKEND:-cute}"
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
  export SF_CARD="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
fi
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

JOB_TAG="${SLURM_JOB_ID:-local}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/g91_sm120_triattn_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate91}"
export RESFOLD_CUTE_CACHE_DIR="${RESFOLD_CUTE_CACHE_DIR:-$SF_DATA/cache/cute-resfold}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$RESFOLD_CUTE_CACHE_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G91_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${G91_OUT_DIR:-$SF_DATA/measure/runs/gate91_sm120_triattn_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

NODE_ARG="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
CARD_ARG="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
DATA_DIR="${G91_DATA_DIR:-/home/tae/protein-sequence-input-data}"
WEIGHTS_ARG="${G91_WEIGHTS:-${STREAMFOLD_AF3_WEIGHTS:-}}"
G91_CASES="${G91_CASES:-4k_10fd+8k_8vb4}"
G91_ORIENTATIONS="${G91_ORIENTATIONS:-starting+ending}"
G91_ARMS="${G91_ARMS:-}"
G91_PRECHECK_TIMEOUT="${G91_PRECHECK_TIMEOUT:-120}"
OUT_JSON="$OUT_DIR/gate91_sm120_triattn_${G91_STAGE}_${RUN_TAG}.json"

echo "=== ResFold Gate 91 SM120 Blackwell TriAttn Breakout ($G91_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-$NODE_ARG}  Job: $JOB_TAG"
echo "Commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown) ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "CardRole: $CARD_ARG  CardBus: ${SF_CARD_BUS:-unset}  CUDA_HOME: ${CUDA_HOME:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Py: $PY  DataDir: $DATA_DIR  Weights: ${WEIGHTS_ARG:-auto}  OutJSON: $OUT_JSON"

CMD=(
  "$PY" -u "$REPO/benchmarks/kernels/gate91_sm120_triattn_breakout_trial.py"
  --stage "$G91_STAGE"
  --node "$NODE_ARG"
  --card "$CARD_ARG"
  --cases "${G91_CASES//+/,}"
  --orientations "${G91_ORIENTATIONS//+/,}"
  --band-rows "${G91_BAND_ROWS:-64}"
  --warmup "${G91_WARMUP:-2}"
  --repeats "${G91_REPEATS:-5}"
  --stretch-sec "${G91_STRETCH_SEC:-6.0}"
  --precheck-timeout "$G91_PRECHECK_TIMEOUT"
  --prepared-dir "$DATA_DIR"
  --device cuda:0
  --out "$OUT_JSON"
)
if [[ -n "$G91_ARMS" ]]; then
  CMD+=(--arms "${G91_ARMS//+/,}")
fi
if [[ -n "$WEIGHTS_ARG" ]]; then
  CMD+=(--weights "$WEIGHTS_ARG")
fi
if [[ "${G91_SYNTHETIC:-0}" == "1" ]]; then
  CMD+=(--synthetic)
fi

"${CMD[@]}"
echo "=== Completed Gate 91 ($G91_STAGE / $OUT_JSON) ==="
