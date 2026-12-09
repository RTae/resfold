#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 66b (R_32 4b+4b Q3 stack replay and Level-3 E2E verification).
#
# Submit only after explicit owner approval (pass comma-separated G66B_MODELS / G66B_ARMS before sbatch):
# 1) GPU Q3 + Level-3 E2E fold on fuse3 PRO 6000:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G66B_MODELS=af3,boltz2 G66B_ARMS=control_bf16,int4_i8lo_full,r32_int4_i4lo,raw_int4_i4lo sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 01:30:00 -J rf-gate66b-fold -o /mnt/fuse4_data/tae/measure/logs/rf-gate66b-fold-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G66B_MODE=q3_and_fold,G66B_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate66b_2k_30gd /home/tae/resfold/benchmarks/cluster/gate66b_e2e_job.sh'
#
# 2) 0-GPU CPU score + verdict on fuse1 (bioir-0.2.2 + ccp4_monlib, chained afterok:<FOLD_JOB_ID>):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'G66B_MODELS=af3,boltz2 G66B_ARMS=control_bf16,int4_i8lo_full,r32_int4_i4lo,raw_int4_i4lo sbatch -p Star --nodelist=fuse1 --cpus-per-task=16 --mem=48G --dependency=afterok:FOLD_JOB_ID -t 00:30:00 -J rf-gate66b-score -o /mnt/fuse4_data/tae/measure/logs/rf-gate66b-score-%j.log --export=ALL,G66B_MODE=score,G66B_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate66b_2k_30gd /home/tae/resfold/benchmarks/cluster/gate66b_e2e_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G66B_MODE="${G66B_MODE:-q3_and_fold}"
case "$G66B_MODE" in
  q3|fold|q3_and_fold|score) ;;
  *) echo "ERROR: invalid G66B_MODE='$G66B_MODE' (expected q3, fold, q3_and_fold, or score)" >&2; exit 2 ;;
esac

if [[ "$G66B_MODE" != "score" ]]; then
  export BACKEND="${G66B_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
else
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${PY:-/mnt/fuse4_data/tae/venvs/bench_v2/bioir-0.2.2/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  cd "$SF_REPO"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate66b}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G66B_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G66B_OUT_DIR:-$SF_DATA/measure/runs/gate66b_${G66B_MODE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G66B_CASES="${G66B_CASES:-2k_30gd}"
G66B_MODELS="${G66B_MODELS:-af3,boltz2}"
G66B_ARMS="${G66B_ARMS:-control_bf16,int4_i8lo_full,r32_int4_i4lo,raw_int4_i4lo}"

echo "=== ResFold Gate 66b ($G66B_MODE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G66B_MODE" != "score" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: $G66B_MODELS  Cases: $G66B_CASES  Arms: $G66B_ARMS  Out: $OUT_DIR"

if [[ "$G66B_MODE" != "score" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/gate66b_r32_4b4b_e2e_verify.py" \
    --prepared-dir "${G66B_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
    --cases "${G66B_CASES//+/,}" \
    --models "${G66B_MODELS//+/,}" \
    --arms "${G66B_ARMS//+/,}" \
    --stage "$G66B_MODE" \
    --seed "${G66B_SEED:-1}" \
    --band-rows "${G66B_BAND_ROWS:-64}" \
    --trimul-band "${G66B_TRIMUL_BAND:-256}" \
    --chunk-rows "${G66B_CHUNK_ROWS:-128}" \
    --backend "${G66B_BACKEND:-triton}" \
    --cell-timeout-s "${G66B_CELL_TIMEOUT_S:-7200}" \
    --resume \
    --device cuda \
    --out "$OUT_DIR"
else
  "$PY" "$REPO/benchmarks/accuracy/gate66b_r32_4b4b_e2e_verify.py" \
    --prepared-dir "${G66B_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
    --cases "${G66B_CASES//+/,}" \
    --models "${G66B_MODELS//+/,}" \
    --arms "${G66B_ARMS//+/,}" \
    --stage score \
    --seed "${G66B_SEED:-1}" \
    --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}" \
    --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}" \
    --device cpu \
    --out "$OUT_DIR"
fi

echo "=== Completed Gate 66b ($G66B_MODE / $OUT_DIR) ==="
