#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 106: Covalent-Graph + Bias-LSE Attention Probe & L3 Gate.
#
# Submit ONLY after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) GPU l2_probe / l3_fold / check on fuse2 H100 (default; override SF_NODE/SF_CARD to fuse3/pro6000-any or fuse2/5090):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 02:00:00 -J rf-g106-l2 -o /mnt/fuse4_data/tae/measure/logs/rf-g106-l2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=l2_probe,MODELS=af3+boltz2,CASE=4k_10fd,SEEDS=1,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate106_l2_probe /home/tae/resfold/benchmarks/cluster/gate106_covgraph_biaslse_job.sh'
#
# 2) GPU l3_fold on fuse3 PRO6000 (override):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=180G -t 03:00:00 -J rf-g106-l3 -o /mnt/fuse4_data/tae/measure/logs/rf-g106-l3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,STAGE=l3_fold,MODELS=af3+boltz2,CASE=4k_10fd,SEEDS=1,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate106_l3_fold /home/tae/resfold/benchmarks/cluster/gate106_covgraph_biaslse_job.sh'
#
# 3) 0-GPU CPU BioIR/USalign/CCP4 MonLib scoring (skips card_guard.sh):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g106-score -o /mnt/fuse4_data/tae/measure/logs/rf-g106-score-%j.log --open-mode=append --export=ALL,STAGE=score,MODELS=af3+boltz2,CASE=4k_10fd,SEEDS=1,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate106_l3_fold /home/tae/resfold/benchmarks/cluster/gate106_covgraph_biaslse_job.sh'

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO="${SF_REPO:-/home/tae/resfold}"
STAGE="${STAGE:-${G106_STAGE:-check}}"
case "$STAGE" in
  check|l2_probe|l3_fold|score) ;;
  *)
    echo "ERROR: invalid STAGE='$STAGE' (expected check, l2_probe, l3_fold, or score)" >&2
    exit 2
    ;;
esac

USE_GPU=1
if [[ "$STAGE" == "score" ]] || [[ "$STAGE" == "check" && "${DEVICE:-cuda}" == "cpu" ]]; then
  USE_GPU=0
fi

if [[ "$USE_GPU" == "0" ]]; then
  # 0-GPU CPU scoring or CPU check: skip card_guard.sh and bind to bioir/cute python cleanly.
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$STAGE" == "score" ]]; then
    export PY="${SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${BACKEND:-cute}"
  if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
    export SF_NODE="${SF_NODE:-fuse2}"
    export SF_CARD="${SF_CARD:-h100}"
  fi
  # Source card_guard.sh explicitly before gpu_env.sh (re-sourcing is idempotent per card_guard.sh:124).
  source "$REPO/benchmarks/cluster/card_guard.sh"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

JOB_TAG="${SLURM_JOB_ID:-local}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${OUT_DIR:-$SF_DATA/measure/runs/gate106_${STAGE}_${RUN_TAG}}"

# Keep all caches, logs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate106_${JOB_TAG}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SF_DATA/cache/triton-resfold}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate106}"
export RESFOLD_CUTE_CACHE_DIR="${RESFOLD_CUTE_CACHE_DIR:-$SF_DATA/cache/cute-resfold}"
mkdir -p \
  "$TMPDIR" \
  "$TRITON_CACHE_DIR" \
  "$CUDA_CACHE_PATH" \
  "$MPLCONFIGDIR" \
  "$XDG_CACHE_HOME" \
  "$TORCH_HOME" \
  "$HF_HOME" \
  "$TORCH_EXTENSIONS_DIR" \
  "$RESFOLD_CUTE_CACHE_DIR" \
  "$SF_DATA/measure/logs" \
  "$OUT_DIR"

MODELS="${MODELS:-af3,boltz2}"
CASE="${CASE:-4k_10fd}"
SEEDS="${SEEDS:-1}"
CTRL_DIR="${CTRL_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
LSE_DTYPE="${LSE_DTYPE:-bf16}"
FINE_FRAC="${FINE_FRAC:-0.20}"
MIN_FINE_BLOCKS="${MIN_FINE_BLOCKS:-24}"
PER_LAYER_K_JSON="${PER_LAYER_K_JSON:-}"
DIFF_3D_UNION="${DIFF_3D_UNION:-0}"

MODELS_CSV="${MODELS//+/,}"
SEEDS_CSV="${SEEDS//+/,}"
GIT_HEAD="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"

echo "=== ResFold Gate 106 CovGraph + Bias-LSE ($STAGE / $RUN_TAG) ==="
echo "Commit: $GIT_HEAD"
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  SLURM_JOB_ID: $JOB_TAG"
echo "SF_NODE: ${SF_NODE:-unset}  SF_CARD: ${SF_CARD:-unset}  SF_CARD_BUS: ${SF_CARD_BUS:-unset}  STAGE: $STAGE"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi ${SF_CARD_BUS:+--id="$SF_CARD_BUS"} --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $MODELS_CSV  Case: $CASE  Seeds: $SEEDS_CSV  LSE_DTYPE: $LSE_DTYPE  FINE_FRAC: $FINE_FRAC  MIN_FINE_BLOCKS: $MIN_FINE_BLOCKS"
echo "Py: $PY  Out: $OUT_DIR  CtrlDir: $CTRL_DIR"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python executable not found or not executable: $PY" >&2
  exit 2
fi

# Preflight: require cached 4k_10fd control folds before starting GPU compute or scoring.
if [[ ( "$STAGE" == "l3_fold" || "$STAGE" == "score" ) && "$CASE" == "4k_10fd" ]]; then
  if [[ ! -d "$CTRL_DIR" ]]; then
    echo "ERROR: preflight failed: CTRL_DIR='$CTRL_DIR' does not exist for STAGE=$STAGE CASE=$CASE" >&2
    exit 2
  fi
fi

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate106_covgraph_biaslse_probe.py"
  --stage "$STAGE"
  --models "$MODELS_CSV"
  --case "$CASE"
  --seeds "$SEEDS_CSV"
  --out-dir "$OUT_DIR"
  --ctrl-dir "$CTRL_DIR"
  --lse-dtype "$LSE_DTYPE"
  --fine-frac "$FINE_FRAC"
  --min-fine-blocks "$MIN_FINE_BLOCKS"
)

if [[ -n "$PER_LAYER_K_JSON" ]]; then
  CMD+=(--per-layer-k-json "$PER_LAYER_K_JSON")
fi
if [[ "$DIFF_3D_UNION" == "1" ]]; then
  CMD+=(--diff-3d-union)
fi
if (( $# > 0 )); then
  CMD+=("$@")
fi

"${CMD[@]}"
echo "=== Completed Gate 106 ($STAGE / $OUT_DIR) ==="
