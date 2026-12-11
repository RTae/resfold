#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 68 (Diagonal-Excised O(N^3) Compute & Closed-Loop Chain-Block Probe).
#
# Submit only after explicit owner approval (pass G68_MODELS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 01:30:00 -J rf-gate68-diag-chain -o /mnt/fuse4_data/tae/measure/logs/rf-gate68-diag-chain-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G68_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate68_diag_chain,G68_RUN_4K=1 /home/tae/resfold/benchmarks/cluster/gate68_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G68_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate68}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G68_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G68_OUT_DIR:-$SF_DATA/measure/runs/gate68_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G68_MODELS="${G68_MODELS:-af3,boltz2}"
G68_CASE_DIR="${G68_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G68_CASE_4K_DIR="${G68_CASE_4K_DIR:-/home/tae/protein-sequence-input-data/4k_10fd}"
G68_SEED="${G68_SEED:-1}"
G68_PROBE_RECYCLE="${G68_PROBE_RECYCLE:-1}"
G68_TRIMUL_ROWS="${G68_TRIMUL_ROWS:-48}"
G68_TRIATTN_ROWS="${G68_TRIATTN_ROWS:-24}"
G68_RUN_4K="${G68_RUN_4K:-0}"

echo "=== ResFold Gate 68 Diag-Compute & Chain Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G68_MODELS  Case: $G68_CASE_DIR  Run4K: $G68_RUN_4K  Backend: $BACKEND  Out: $OUT_DIR"

EXTRA_ARGS=()
if [[ "${G68_SKIP_B2:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-b2)
fi
if [[ -n "${G68_NUM_RECYCLES:-}" ]]; then
  EXTRA_ARGS+=(--num-recycles "$G68_NUM_RECYCLES")
fi

"$PY" -u "$REPO/benchmarks/accuracy/gate68_diag_compute_and_chain_probe.py" \
  --models "$G68_MODELS" \
  --case-dir "$G68_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --out-dir "$OUT_DIR" \
  --seed "$G68_SEED" \
  --probe-recycle "$G68_PROBE_RECYCLE" \
  --trimul-rows "$G68_TRIMUL_ROWS" \
  --triattn-rows "$G68_TRIATTN_ROWS" \
  "${EXTRA_ARGS[@]}"

if [[ "$G68_RUN_4K" == "1" ]]; then
  echo "=== Running Gate 68 4k follow-up ($G68_CASE_4K_DIR, af3) ==="
  "$PY" -u "$REPO/benchmarks/accuracy/gate68_diag_compute_and_chain_probe.py" \
    --models af3 \
    --case-dir "$G68_CASE_4K_DIR" \
    --backend "$BACKEND" \
    --device cuda \
    --out-dir "$OUT_DIR" \
    --seed "$G68_SEED" \
    --probe-recycle "$G68_PROBE_RECYCLE" \
    --trimul-rows "$G68_TRIMUL_ROWS" \
    --triattn-rows "$G68_TRIATTN_ROWS" \
    "${EXTRA_ARGS[@]}"
fi

echo "=== Completed Gate 68 Probe ($OUT_DIR) ==="
