#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 69 (SM120 rate probe, 4k TriAttn FP8 rescue, and fixed closed-loop control).
#
# Submit only after explicit owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 02:00:00 -J rf-gate69-sm120-cl -o /mnt/fuse4_data/tae/measure/logs/rf-gate69-sm120-cl-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G69_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate69_sm120_cl,G69_RUN_4K=1 /home/tae/resfold/benchmarks/cluster/gate69_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G69_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate69}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G69_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G69_OUT_DIR:-$SF_DATA/measure/runs/gate69_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G69_MODELS="${G69_MODELS:-af3,boltz2}"
G69_CASE_DIR="${G69_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G69_CASE_4K_DIR="${G69_CASE_4K_DIR:-/home/tae/protein-sequence-input-data/4k_10fd}"
G69_SEED="${G69_SEED:-1}"
G69_PROBE_RECYCLE="${G69_PROBE_RECYCLE:-1}"
G69_TRIATTN_ROWS="${G69_TRIATTN_ROWS:-24}"
G69_RUN_4K="${G69_RUN_4K:-0}"
G69_SKIP_RATE="${G69_SKIP_RATE:-0}"
G69_SKIP_2K="${G69_SKIP_2K:-0}"
G69_SKIP_REFUTED_FREEZE="${G69_SKIP_REFUTED_FREEZE:-0}"

EXTRA_ARGS=()
if [[ "$G69_SKIP_REFUTED_FREEZE" == "1" ]]; then
  EXTRA_ARGS+=(--skip-refuted-freeze)
fi

echo "=== ResFold Gate 69 SM120 Rate + TriAttn FP8 + Fixed Closed-Loop Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G69_MODELS  Case: $G69_CASE_DIR  Run4K: $G69_RUN_4K  SkipRate: $G69_SKIP_RATE  Skip2K: $G69_SKIP_2K  SkipFreeze: $G69_SKIP_REFUTED_FREEZE  Backend: $BACKEND  Out: $OUT_DIR"

if [[ "$G69_SKIP_RATE" != "1" ]]; then
  echo "=== Part 1: Hardware Precision Rate Probe (cuBLAS + Triton + CuTe audit) ==="
  "$PY" -u "$REPO/benchmarks/accuracy/gate69_sm120_rate_and_closed_loop_probe.py" \
    --part rate \
    --device cuda \
    --out-dir "$OUT_DIR"
fi

if [[ "$G69_SKIP_2K" != "1" ]]; then
  echo "=== Part 2 + 3: 2k_30gd ($G69_MODELS) ==="
  "$PY" -u "$REPO/benchmarks/accuracy/gate69_sm120_rate_and_closed_loop_probe.py" \
    --part model \
    --models "$G69_MODELS" \
    --case-dir "$G69_CASE_DIR" \
    --backend "$BACKEND" \
    --device cuda \
    --out-dir "$OUT_DIR" \
    --seed "$G69_SEED" \
    --probe-recycle "$G69_PROBE_RECYCLE" \
    --triattn-rows "$G69_TRIATTN_ROWS" \
    "${EXTRA_ARGS[@]}"
fi

if [[ "$G69_RUN_4K" == "1" ]]; then
  echo "=== Part 2 + 3: 4k_10fd follow-up ($G69_CASE_4K_DIR, af3) ==="
  "$PY" -u "$REPO/benchmarks/accuracy/gate69_sm120_rate_and_closed_loop_probe.py" \
    --part model \
    --models af3 \
    --case-dir "$G69_CASE_4K_DIR" \
    --backend "$BACKEND" \
    --device cuda \
    --out-dir "$OUT_DIR" \
    --seed "$G69_SEED" \
    --probe-recycle "$G69_PROBE_RECYCLE" \
    --triattn-rows "$G69_TRIATTN_ROWS" \
    "${EXTRA_ARGS[@]}"
fi

echo "=== Completed Gate 69 Probe ($OUT_DIR) ==="
