#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 80 (2D Outlier Anatomy & Multi-Seed L3 Aggregator).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Quick CPU/GPU self-check (--stage check or dry):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:15:00 -J rf-gate80-chk -o /mnt/fuse4_data/tae/measure/logs/rf-gate80-chk-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G80_STAGE=check,G80_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate80_outlier_anatomy /home/tae/resfold/benchmarks/cluster/gate80_outlier_anatomy_job.sh'
#
# 2) ~5-min real-weight 2D outlier anatomy (--stage anatomy on fuse3; optional G80_RECYCLES_MAP=af3:0+boltz2:3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-gate80-anat -o /mnt/fuse4_data/tae/measure/logs/rf-gate80-anat-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G80_STAGE=anatomy,G80_MODELS=af3+boltz2,G80_CASES=2k_30gd+n2624_9h1g,G80_RECYCLES_MAP=af3:0+boltz2:3,G80_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate80_outlier_anatomy /home/tae/resfold/benchmarks/cluster/gate80_outlier_anatomy_job.sh'
#
# 3) 0-GPU multi-seed L3 scoring & aggregation (--stage multiseed-score on fuse1 under bioir-0.2.2):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-gate80-ms -o /mnt/fuse4_data/tae/measure/logs/rf-gate80-ms-%j.log --open-mode=append --export=ALL,G80_STAGE=multiseed-score,G80_MODELS=af3+boltz2,G80_CASES=2k_30gd+n2624_9h1g,G80_ARMS=ctrl_bf16+c1a_kahan_sublayer,G80_SEEDS=1+2+3,G80_FOLDS_DIR=/mnt/fuse4_data/tae/measure/runs/gate79_sg_pairformer/l3_folds,G80_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate80_multiseed_score /home/tae/resfold/benchmarks/cluster/gate80_outlier_anatomy_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G80_STAGE="${G80_STAGE:-anatomy}"
case "$G80_STAGE" in
  check|dry|anatomy|multiseed-score) ;;
  *) echo "ERROR: invalid G80_STAGE='$G80_STAGE' (expected check, dry, anatomy, or multiseed-score)" >&2; exit 2 ;;
esac

if [[ "$G80_STAGE" == "multiseed-score" || "$G80_STAGE" == "dry" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G80_STAGE" == "multiseed-score" ]]; then
    export PY="${G80_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G80_PY:-/home/tae/boltz-cp/.venv/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G80_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate80}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate80}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G80_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G80_OUT_DIR:-$SF_DATA/measure/runs/gate80_${G80_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G80_MODELS="${G80_MODELS:-af3+boltz2}"
G80_CASES="${G80_CASES:-2k_30gd+n2624_9h1g}"
G80_ARMS="${G80_ARMS:-ctrl_bf16+c1a_kahan_sublayer}"
G80_SEEDS="${G80_SEEDS:-1+2+3}"
G80_SEED="${G80_SEED:-1}"
G80_FOLDS_DIR="${G80_FOLDS_DIR:-$SF_DATA/measure/runs/gate79_sg_pairformer/l3_folds}"

DEVICE_ARG="${G80_DEVICE:-cuda}"
if [[ "$G80_STAGE" == "multiseed-score" || "$G80_STAGE" == "dry" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 80 2D Outlier Anatomy & Multi-Seed L3 Aggregator ($G80_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G80_STAGE" != "multiseed-score" && "$G80_STAGE" != "dry" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G80_STAGE  Models: ${G80_MODELS//+/,}  Cases: ${G80_CASES//+/,}  Arms: ${G80_ARMS//+/,}  Seeds: ${G80_SEEDS//+/,}  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate80_2d_outlier_anatomy.py"
  --stage "$G80_STAGE"
  --prepared-dir "${G80_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G80_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G80_MODELS//+/,}"
  --cases "${G80_CASES//+/,}"
  --arms "${G80_ARMS//+/,}"
  --seeds "${G80_SEEDS//+/,}"
  --folds-dir "$G80_FOLDS_DIR"
  --seed "$G80_SEED"
  --recycles "${G80_RECYCLES:-0}"
  --band-rows "${G80_BAND_ROWS:-64}"
  --trimul-band "${G80_TRIMUL_BAND:-256}"
  --chunk-rows "${G80_CHUNK_ROWS:-256}"
  --backend "${G80_BACKEND:-triton}"
  --device "$DEVICE_ARG"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G80_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G80_RECYCLES_MAP:-}" ]]; then
  CMD+=(--recycles-map "${G80_RECYCLES_MAP//+/,}")
fi

DOCKQ_BIN="${G80_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G80_STAGE" == "multiseed-score" && "${G80_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G80_DOCKQ_N_CPU:-1}")
elif [[ "$G80_STAGE" == "multiseed-score" ]]; then
  echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
fi

"${CMD[@]}"

echo "=== Completed Gate 80 ($G80_STAGE / $OUT_DIR) ==="
