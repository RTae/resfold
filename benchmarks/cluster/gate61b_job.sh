#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 61b (L4 fused GPU kernels and L3 whole-model E2E fold/score).
#
# Submit after owner approval (pass comma-separated G61B_MODELS / G61B_ARMS before sbatch because --export splits commas):
#   sbatch -p Star --nodelist=fuse1 --gres=gpu:A10:1 --cpus-per-task=16 --mem=48G -t 00:30:00 -J rf-gate61b-l4 \
#     -o /mnt/fuse4_data/tae/measure/logs/rf-gate61b-l4-%j.log \
#     --export=ALL,SF_NODE=,SF_CARD=,SF_REQUIRE_PCI_BUS=,G61B_MODE=l4,G61B_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate61b_l4 \
#     /home/tae/resfold/benchmarks/cluster/gate61b_job.sh

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G61B_MODE="${G61B_MODE:-l4}"
case "$G61B_MODE" in
  l4|l3_fold|l3_score) ;;
  *) echo "ERROR: invalid G61B_MODE='$G61B_MODE' (expected l4, l3_fold, or l3_score)" >&2; exit 2 ;;
esac

if [[ "$G61B_MODE" == "l4" || "$G61B_MODE" == "l3_fold" ]]; then
  export BACKEND="${G61B_BACKEND:-triton}"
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

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate61b}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G61B_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G61B_OUT_DIR:-$SF_DATA/measure/runs/gate61b_${G61B_MODE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

echo "=== ResFold Gate 61b ($G61B_MODE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
echo "Out: $OUT_DIR"

if [[ "$G61B_MODE" == "l4" ]]; then
  "$PY" "$REPO/benchmarks/kernels/gate61b_fused_int8_trunk_kernels.py" \
    --device cuda \
    --repeats "${G61B_REPEATS:-25}" \
    --warmup "${G61B_WARMUP:-5}" \
    --seed "${G61B_SEED:-1}" \
    --out "$OUT_DIR/gate61b_l4_results.json"
elif [[ "$G61B_MODE" == "l3_fold" ]]; then
  G61B_CASES="${G61B_CASES:-2k_30gd}"
  G61B_MODELS="${G61B_MODELS:-boltz2,af3}"
  G61B_ARMS="${G61B_ARMS:-control_bf16,trimul_r64_int8_1x64,trimul_r64_int8_1x128,trunk_r64_i8_64_triattn_qk_i8_r32}"
  "$PY" "$REPO/benchmarks/accuracy/gate61b_l3_e2e_int8_trunk_verify.py" \
    --prepared-dir "${G61B_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
    --cases "${G61B_CASES//+/,}" \
    --models "${G61B_MODELS//+/,}" \
    --arms "${G61B_ARMS//+/,}" \
    --stage fold \
    --seed "${G61B_SEED:-1}" \
    --band-rows "${G61B_BAND_ROWS:-64}" \
    --trimul-band "${G61B_TRIMUL_BAND:-256}" \
    --backend "${G61B_BACKEND:-triton}" \
    --cell-timeout-s "${G61B_CELL_TIMEOUT_S:-7200}" \
    --resume \
    --device cuda \
    --out "$OUT_DIR"
else
  G61B_CASES="${G61B_CASES:-2k_30gd}"
  G61B_MODELS="${G61B_MODELS:-boltz2,af3}"
  G61B_ARMS="${G61B_ARMS:-control_bf16,trimul_r64_int8_1x64,trimul_r64_int8_1x128,trunk_r64_i8_64_triattn_qk_i8_r32}"
  "$PY" "$REPO/benchmarks/accuracy/gate61b_l3_e2e_int8_trunk_verify.py" \
    --prepared-dir "${G61B_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
    --cases "${G61B_CASES//+/,}" \
    --models "${G61B_MODELS//+/,}" \
    --arms "${G61B_ARMS//+/,}" \
    --stage score \
    --seed "${G61B_SEED:-1}" \
    --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}" \
    --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}" \
    --device cpu \
    --out "$OUT_DIR"
fi

echo "=== Completed Gate 61b ($G61B_MODE / $OUT_DIR) ==="
