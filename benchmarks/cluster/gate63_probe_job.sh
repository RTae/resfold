#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 63 (Offline/Gram Channel-Basis Low-Rank + Residual on Diffusion Bias).
#
# Submit after owner approval (pass G63_MODELS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G63_MODELS=af3,boltz2 sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:30:00 -J rf-gate63-probe -o /mnt/fuse4_data/tae/measure/logs/rf-gate63-probe-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G63_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate63_2k_30gd /home/tae/resfold/benchmarks/cluster/gate63_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G63_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate63}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G63_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G63_OUT_DIR:-$SF_DATA/measure/runs/gate63_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G63_MODELS="${G63_MODELS:-af3,boltz2}"
G63_CASE_DIR="${G63_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G63_SEED="${G63_SEED:-1}"

echo "=== ResFold Gate 63 Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G63_MODELS  Case: $G63_CASE_DIR  Backend: $BACKEND  Out: $OUT_DIR"

"$PY" "$REPO/benchmarks/accuracy/gate63_channel_basis_bias_probe.py" \
  --models "$G63_MODELS" \
  --case-dir "$G63_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --out-dir "$OUT_DIR" \
  --seed "$G63_SEED"

echo "=== Completed Gate 63 Probe ($OUT_DIR/gate63_results.json) ==="
