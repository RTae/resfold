#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 65 (3D-Locality Token Reordering + O(N) Trajectory Working-Set Reuse).
#
# Submit after owner approval (pass G65_MODELS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G65_MODELS=af3,boltz2 SF_REQUIRE_PCI_BUS="27:00.0 38:00.0" sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --cpus-per-task=16 --mem=64G -t 00:30:00 -J rf-gate65-probe -o /mnt/fuse4_data/tae/measure/logs/rf-gate65-probe-%j.log --export=ALL,G65_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate65_2k_30gd /home/tae/resfold/benchmarks/cluster/gate65_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${G65_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate65}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G65_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G65_OUT_DIR:-$SF_DATA/measure/runs/gate65_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G65_MODELS="${G65_MODELS:-af3,boltz2}"
G65_CASE_DIR="${G65_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
G65_SEED="${G65_SEED:-1}"

echo "=== ResFold Gate 65 Probe ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G65_MODELS  Case: $G65_CASE_DIR  Backend: $BACKEND  Out: $OUT_DIR"

"$PY" "$REPO/benchmarks/accuracy/gate65_3d_reordering_and_trajectory_reuse_probe.py" \
  --models "$G65_MODELS" \
  --case-dir "$G65_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --out-dir "$OUT_DIR" \
  --seed "$G65_SEED"

echo "=== Completed Gate 65 Probe ($OUT_DIR/gate65_results.json) ==="
