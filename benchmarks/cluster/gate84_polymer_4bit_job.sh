#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 84 (Probe A: Zero-SVD Polymer L+B+Q4(R) + 4/6 + Spatial RHT-16).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 01:00:00 -J rf-g84-probe -o /mnt/fuse4_data/tae/measure/logs/rf-g84-probe-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G84_STAGE=op-probe,G84_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate84_polymer_probe /home/tae/resfold/benchmarks/cluster/gate84_polymer_4bit_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G84_STAGE="${G84_STAGE:-op-probe}"
case "$G84_STAGE" in
  check|op-probe) ;;
  *) echo "ERROR: invalid G84_STAGE='$G84_STAGE' (expected check or op-probe)" >&2; exit 2 ;;
esac

if [[ "$G84_STAGE" == "check" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G84_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  cd "$SF_REPO"
else
  export BACKEND="${G84_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate84}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G84_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G84_OUT_DIR:-$SF_DATA/measure/runs/gate84_${G84_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G84_MODELS="${G84_MODELS:-af3+boltz2}"
G84_CASES="${G84_CASES:-2k_30gd+4k_10fd}"
G84_RECYCLES_MAP="${G84_RECYCLES_MAP:-af3:3+boltz2:3}"
G84_BACKEND="${G84_BACKEND:-cute}"
DEVICE_ARG="${G84_DEVICE:-cuda}"
if [[ "$G84_STAGE" == "check" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 84 Polymer-Physics 4-Bit Probe ($G84_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G84_STAGE" == "op-probe" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G84_STAGE  Backend: $G84_BACKEND  Models: ${G84_MODELS//+/,}  Cases: ${G84_CASES//+/,}  Recycles: ${G84_RECYCLES_MAP//+/,}  Out: $OUT_DIR"

exec "$PY" -u "$REPO/benchmarks/accuracy/gate84_polymer_4bit_probe.py" \
  --stage "$G84_STAGE" \
  --prepared-dir "${G84_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
  --extra-prepared-dirs "${G84_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}" \
  --models "${G84_MODELS//+/,}" \
  --cases "${G84_CASES//+/,}" \
  --recycles "${G84_RECYCLES:-3}" \
  --recycles-map "${G84_RECYCLES_MAP//+/,}" \
  --probe-blocks "${G84_PROBE_BLOCKS:-5}" \
  --c-chunk "${G84_C_CHUNK:-8}" \
  --band-rows "${G84_BAND_ROWS:-64}" \
  --trimul-band "${G84_TRIMUL_BAND:-256}" \
  --seed "${G84_SEED:-1}" \
  --backend "$G84_BACKEND" \
  --device "$DEVICE_ARG" \
  --out "$OUT_DIR"
