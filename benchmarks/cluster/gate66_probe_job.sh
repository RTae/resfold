#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 66 (Channel-Axis Orthogonal Rotation on Trunk Pair State Z).
#
# Submit only after explicit owner approval (pass G66_MODELS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G66_MODELS=af3,boltz2 sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:45:00 -J rf-gate66-probe -o /mnt/fuse4_data/tae/measure/logs/rf-gate66-probe-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G66_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate66_2k_30gd /home/tae/resfold/benchmarks/cluster/gate66_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G66_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate66}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G66_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G66_OUT_DIR:-$SF_DATA/measure/runs/gate66_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G66_MODELS="${G66_MODELS:-af3,boltz2}"
G66_CASE_DIR="${G66_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G66_SEED="${G66_SEED:-1}"
G66_SAMPLE_ROWS="${G66_SAMPLE_ROWS:-32}"

echo "=== ResFold Gate 66 Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G66_MODELS  Case: $G66_CASE_DIR  Backend: $BACKEND  Out: $OUT_DIR"

EXTRA_ARGS=()
if [[ "${G66_SKIP_Q3:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-q3)
fi

"$PY" "$REPO/benchmarks/accuracy/gate66_channel_rotation_z_probe.py" \
  --models "$G66_MODELS" \
  --case-dir "$G66_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --out-dir "$OUT_DIR" \
  --seed "$G66_SEED" \
  --sample-rows "$G66_SAMPLE_ROWS" \
  "${EXTRA_ARGS[@]}"

echo "=== Completed Gate 66 Probe ($OUT_DIR/gate66_results.json) ==="
