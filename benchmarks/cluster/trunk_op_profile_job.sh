#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for SM120 AF3 + Boltz-2 trunk stage & op-level profiling.
#
# Submit after owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 00:30:00 -J rf-trunk-prof -o /mnt/fuse4_data/tae/measure/logs/rf-trunk-prof-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any /home/tae/resfold/benchmarks/cluster/trunk_op_profile_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${PROF_BACKEND:-cute}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/trunk-prof}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${PROF_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${PROF_OUT_DIR:-$SF_DATA/measure/runs/trunk_op_profile_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

PROF_MODELS="${PROF_MODELS:-af3,boltz2}"
PROF_ARMS="${PROF_ARMS:-resfold_mxfp8_int4,resfold_int4_int4}"
PROF_CASE_DIR="${PROF_CASE_DIR:-/home/tae/protein-sequence-input-data/4k_10fd}"
PROF_BAND_ROWS="${PROF_BAND_ROWS:-64}"
PROF_TRIMUL_BAND="${PROF_TRIMUL_BAND:-256}"
PROF_SEED="${PROF_SEED:-1}"
PROF_RUN_PARITY_TESTS="${PROF_RUN_PARITY_TESTS:-0}"
PROF_PARITY_ONLY="${PROF_PARITY_ONLY:-0}"
PROF_PARITY_TESTS="${PROF_PARITY_TESTS:-$REPO/tests/core/kernels/test_cute_dispatch.py}"

echo "=== ResFold Trunk Op Profile ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
echo "Models: $PROF_MODELS  Arms: $PROF_ARMS  Case: $PROF_CASE_DIR  Backend: $BACKEND  Out: $OUT_DIR"

if [[ "$PROF_RUN_PARITY_TESTS" == "1" ]]; then
  echo "=== Running CuTe CUDA Parity Tests ==="
  read -r -a PARITY_TARGETS <<< "$PROF_PARITY_TESTS"
  "$PY" -m pytest -o cache_dir="$TMPDIR/pytest_cache" -v -m cuda "${PARITY_TARGETS[@]}"
  if [[ "$PROF_PARITY_ONLY" == "1" ]]; then
    echo "=== Completed Parity-Only Check ==="
    exit 0
  fi
fi

"$PY" "$REPO/benchmarks/kernels/trunk_op_profile.py" \
  --stage profile \
  --models "$PROF_MODELS" \
  --arms "$PROF_ARMS" \
  --case-dir "$PROF_CASE_DIR" \
  --backend "$BACKEND" \
  --device cuda \
  --band-rows "$PROF_BAND_ROWS" \
  --trimul-band "$PROF_TRIMUL_BAND" \
  --seed "$PROF_SEED" \
  --out "$OUT_DIR/trunk_op_profile.json"

echo "=== Completed Trunk Op Profile ($OUT_DIR/trunk_op_profile.json) ==="
