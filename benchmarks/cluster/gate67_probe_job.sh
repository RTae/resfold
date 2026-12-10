#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 67 (GeoDEC: Geometric Residual Compensation discovery probe).
#
# Submit only after explicit owner approval (pass G67_MODELS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G67_MODELS=af3,boltz2 sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --cpus-per-task=16 --mem=128G -t 01:30:00 -J rf-gate67-geodec -o /mnt/fuse4_data/tae/measure/logs/rf-gate67-geodec-%j.log --open-mode=append --export=ALL,SF_NODE=fuse1,SF_CARD=h100,G67_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate67_geodec,G67_RUN_4K=1 /home/tae/resfold/benchmarks/cluster/gate67_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G67_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate67}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G67_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G67_OUT_DIR:-$SF_DATA/measure/runs/gate67_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G67_MODELS="${G67_MODELS:-af3,boltz2}"
G67_CASE_DIR="${G67_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G67_CASE_4K_DIR="${G67_CASE_4K_DIR:-/home/tae/protein-sequence-input-data/4k_10fd}"
G67_SEED="${G67_SEED:-1}"
G67_PROBE_RECYCLE="${G67_PROBE_RECYCLE:-1}"
G67_SAMPLE_ROWS="${G67_SAMPLE_ROWS:-32}"
G67_TRIMUL_ROWS="${G67_TRIMUL_ROWS:-48}"
G67_TRIATTN_ROWS="${G67_TRIATTN_ROWS:-24}"
G67_RUN_4K="${G67_RUN_4K:-0}"

echo "=== ResFold Gate 67 GeoDEC Discovery Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G67_MODELS  Case: $G67_CASE_DIR  Run4K: $G67_RUN_4K  Backend: $BACKEND  Out: $OUT_DIR"

EXTRA_ARGS=()
if [[ "${G67_SKIP_Q3:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-q3)
fi
if [[ -n "${G67_NUM_RECYCLES:-}" ]]; then
  EXTRA_ARGS+=(--num-recycles "$G67_NUM_RECYCLES")
fi

"$PY" "$REPO/benchmarks/accuracy/gate67_geodec_discovery_probe.py" \
  --models "$G67_MODELS" \
  --case-dir "$G67_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --out-dir "$OUT_DIR" \
  --seed "$G67_SEED" \
  --probe-recycle "$G67_PROBE_RECYCLE" \
  --sample-rows "$G67_SAMPLE_ROWS" \
  --trimul-rows "$G67_TRIMUL_ROWS" \
  --triattn-rows "$G67_TRIATTN_ROWS" \
  "${EXTRA_ARGS[@]}"

if [[ "$G67_RUN_4K" == "1" ]]; then
  echo "=== Running Gate 67 4k follow-up ($G67_CASE_4K_DIR, af3) ==="
  "$PY" "$REPO/benchmarks/accuracy/gate67_geodec_discovery_probe.py" \
    --models af3 \
    --case-dir "$G67_CASE_4K_DIR" \
    --backend "$BACKEND" \
    --device cuda \
    --out-dir "$OUT_DIR" \
    --seed "$G67_SEED" \
    --probe-recycle "$G67_PROBE_RECYCLE" \
    --sample-rows "$G67_SAMPLE_ROWS" \
    --trimul-rows "$G67_TRIMUL_ROWS" \
    --triattn-rows "$G67_TRIATTN_ROWS" \
    "${EXTRA_ARGS[@]}"
fi

echo "=== Completed Gate 67 GeoDEC Probe ($OUT_DIR) ==="
