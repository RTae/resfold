#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 93:
# Block Drop vs. Bias-LSE Multipole Attention L2 Falsification Probe (AF3 & Boltz-2).
#
# Defaults to G93_BACKEND=cute, G93_MODELS=af3+boltz2, G93_CASES=4k_10fd, G93_SEED=1, G93_SAMPLES=1,
# G93_SAMPLE_ROWS=32 (~10-minute run on fuse3 RTX PRO 6000).
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
#
# 1) Full L2 Probe (AF3 + Boltz-2 on 4k_10fd, seed=1, samples=1) on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 00:30:00 -J rf-g93-l2 -o /mnt/fuse4_data/tae/measure/logs/rf-g93-l2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G93_STAGE=probe,G93_MODELS=af3+boltz2,G93_CASES=4k_10fd,G93_SEED=1,G93_SAMPLES=1,G93_SAMPLE_ROWS=32,G93_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate93_multipole_l2 /home/tae/resfold/benchmarks/cluster/gate93_multipole_attention_l2_job.sh'
#
# 2) Optional CPU/GPU self-check:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=8 --mem=64G -t 00:10:00 -J rf-g93-check -o /mnt/fuse4_data/tae/measure/logs/rf-g93-check-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G93_STAGE=check,G93_DEVICE=cuda:0,G93_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate93_multipole_l2 /home/tae/resfold/benchmarks/cluster/gate93_multipole_attention_l2_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G93_STAGE="${G93_STAGE:-probe}"
case "$G93_STAGE" in
  check|probe) ;;
  *) echo "ERROR: invalid G93_STAGE='$G93_STAGE' (expected check or probe)" >&2; exit 2 ;;
esac

USE_GPU=1
if [[ "$G93_STAGE" == "check" && "${G93_DEVICE:-cpu}" == "cpu" ]]; then
  USE_GPU=0
fi

if [[ "$USE_GPU" == "0" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G93_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G93_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate93}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate93}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G93_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G93_OUT_DIR:-$SF_DATA/measure/runs/gate93_${G93_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G93_MODELS="${G93_MODELS:-af3+boltz2}"
G93_CASES="${G93_CASES:-4k_10fd}"
G93_SEED="${G93_SEED:-1}"
G93_SAMPLES="${G93_SAMPLES:-1}"
G93_SAMPLE_ROWS="${G93_SAMPLE_ROWS:-32}"
G93_SAMPLE_QUERIES="${G93_SAMPLE_QUERIES:-256}"
G93_ANCHOR_W="${G93_ANCHOR_W:-16}"
G93_BLOCK_SIZES="${G93_BLOCK_SIZES:-16+32+64}"
G93_FINE_FRACS="${G93_FINE_FRACS:-0.10+0.20+0.30}"
G93_BACKEND="${G93_BACKEND:-cute}"

DEVICE_ARG="${G93_DEVICE:-cuda:0}"
if [[ "$USE_GPU" == "0" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 93 Block Drop vs. Bias-LSE Multipole Attention L2 Probe ($G93_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G93_STAGE  Backend: $G93_BACKEND  Models: ${G93_MODELS//+/,}  Cases: ${G93_CASES//+/,}  Seed: $G93_SEED  Samples: $G93_SAMPLES  SampleRows: $G93_SAMPLE_ROWS  SampleQueries: $G93_SAMPLE_QUERIES  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate93_multipole_attention_l2_probe.py"
  --stage "$G93_STAGE"
  --prepared-dir "${G93_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G93_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G93_MODELS//+/,}"
  --cases "${G93_CASES//+/,}"
  --seed "$G93_SEED"
  --samples "$G93_SAMPLES"
  --sample-rows "$G93_SAMPLE_ROWS"
  --sample-queries "$G93_SAMPLE_QUERIES"
  --anchor-w "$G93_ANCHOR_W"
  --block-sizes "${G93_BLOCK_SIZES//+/,}"
  --fine-fracs "${G93_FINE_FRACS//+/,}"
  --band-rows "${G93_BAND_ROWS:-64}"
  --trimul-band "${G93_TRIMUL_BAND:-256}"
  --backend "$G93_BACKEND"
  --device "$DEVICE_ARG"
  --out-dir "$OUT_DIR"
)

if [[ "${G93_NO_RESUME:-0}" != "1" ]]; then
  CMD+=(--resume)
fi
if [[ -n "${G93_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G93_RECYCLES")
fi
if [[ -n "${G93_STEPS:-}" ]]; then
  CMD+=(--steps "$G93_STEPS")
fi

exec "${CMD[@]}"
