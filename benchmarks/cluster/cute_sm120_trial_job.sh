#!/usr/bin/env bash
# Ready-to-submit Slurm SM120/SM90 CuTe DSL kernel trial job (compile audit + 1-card paired trial).
#
# Generate sbatch prefix locally (never run python on login node fuse0):
#   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 64G
# Submit after owner approval with that prefix, e.g.:
#   ssh fuse 'sbatch <node_cards prefix> -J cute-sm120-trial -t 00:30:00 -o /mnt/fuse4_data/tae/measure/logs/cute-sm120-trial-%j.log /home/tae/resfold/benchmarks/cluster/cute_sm120_trial_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp}"
mkdir -p "$CUDA_CACHE_PATH" "$TMPDIR"

RUN_TAG="${CUTE_TRIAL_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${CUTE_TRIAL_OUT_DIR:-$SF_DATA/measure/runs/cute-sm120-trial-$RUN_TAG}"
mkdir -p "$OUT_DIR"

echo "=== [1/2] Compile & SMEM Budget Audit ($PY) ==="
"$PY" benchmarks/kernels/cute_sm120_trial.py \
  --stage compile \
  --require-cutlass \
  --out "$OUT_DIR/compile_report.json"

echo "=== [2/2] Paired 1-GPU CuTe vs Triton Operation Trial ==="
"$PY" benchmarks/kernels/cute_sm120_trial.py \
  --stage trial \
  --warmup "${CUTE_TRIAL_WARMUP:-5}" \
  --repeats "${CUTE_TRIAL_REPEATS:-25}" \
  --out "$OUT_DIR/trial_report.json"

echo "=== Finished CuTe Trial ($OUT_DIR) ==="
