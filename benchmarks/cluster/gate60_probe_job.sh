#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 60 (Selective Mantissa-Split NVFP4 TriMul + Bias Key Compaction TriAttn).
#
# Submit after owner approval (pass G60_MODELS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G60_MODELS=af3,boltz2 sbatch -p Star --nodelist=fuse1 --gres=gpu:4090:1 --cpus-per-task=16 --mem=48G -t 00:45:00 -J rf-gate60-probe -o /mnt/fuse4_data/tae/measure/logs/rf-gate60-probe-%j.log --export=ALL,SF_NODE=fuse1,SF_CARD=rtx4090 /home/tae/resfold/benchmarks/cluster/gate60_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G60_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate60}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G60_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G60_OUT_DIR:-$SF_DATA/measure/runs/gate60_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G60_MODELS="${G60_MODELS:-af3,boltz2}"
G60_CASE_DIR="${G60_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G60_TRIMUL_ROWS="${G60_TRIMUL_ROWS:-64}"
G60_TRIATTN_ROWS="${G60_TRIATTN_ROWS:-32}"
G60_C_CHUNK="${G60_C_CHUNK:-32}"
G60_SEED="${G60_SEED:-1}"
G60_SCRIPT="${G60_SCRIPT:-benchmarks/accuracy/gate60_trunk_mantissa_compaction_probe.py}"

echo "=== ResFold Gate 60 Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
echo "Models: $G60_MODELS  Case: $G60_CASE_DIR  Backend: $BACKEND  Script: $G60_SCRIPT  Out: $OUT_DIR"

"$PY" "$REPO/$G60_SCRIPT" \
  --models "$G60_MODELS" \
  --case-dir "$G60_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --trimul-rows "$G60_TRIMUL_ROWS" \
  --triattn-rows "$G60_TRIATTN_ROWS" \
  --c-chunk "$G60_C_CHUNK" \
  --seed "$G60_SEED" \
  --out "$OUT_DIR/gate60_results.json"

echo "=== Completed Gate 60 Probe ($OUT_DIR/gate60_results.json) ==="
