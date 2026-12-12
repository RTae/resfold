#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 71 (Blackwell sm_120 block-scaled FP4/FP6 rate probe + Level-3 NVFP4/MXFP4 co-design gate).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Part A — Blackwell sm_120 block-scaled NVFP4/MXFP4/MXFP6 hardware rate probe (single GPU on fuse3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:30:00 -J rf-gate71-rate -o /mnt/fuse4_data/tae/measure/logs/rf-gate71-rate-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G71_MODE=rate,G71_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate71_l3 /home/tae/resfold/benchmarks/cluster/gate71_job.sh'
#
# 2) Part B — GPU Level-3 E2E fold (2k_30gd af3+boltz2, or 4k_10fd af3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=96G -t 02:00:00 -J rf-gate71-2k -o /mnt/fuse4_data/tae/measure/logs/rf-gate71-2k-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G71_MODE=fold,G71_CASES=2k_30gd,G71_MODELS=af3+boltz2,G71_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate71_l3 /home/tae/resfold/benchmarks/cluster/gate71_job.sh'
#
# 3) Part B — 0-GPU CPU score + DockQ + CCP4 MonLib + verdict (chained afterok:<FOLD_JOB_ID>):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G --dependency=afterok:FOLD_JOB_ID -t 00:45:00 -J rf-gate71-score -o /mnt/fuse4_data/tae/measure/logs/rf-gate71-score-%j.log --open-mode=append --export=ALL,G71_MODE=score,G71_CASES=2k_30gd,G71_MODELS=af3+boltz2,G71_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate71_l3 /home/tae/resfold/benchmarks/cluster/gate71_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G71_MODE="${G71_MODE:-fold}"
case "$G71_MODE" in
  rate|fold|score) ;;
  *) echo "ERROR: invalid G71_MODE='$G71_MODE' (expected rate, fold, or score)" >&2; exit 2 ;;
esac

if [[ "$G71_MODE" == "rate" || "$G71_MODE" == "fold" ]]; then
  export BACKEND="${G71_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
  export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate71}"
  mkdir -p "$TORCH_EXTENSIONS_DIR"
else
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${PY:-/mnt/fuse4_data/tae/venvs/bench_v2/bioir-0.2.2/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate71}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G71_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G71_OUT_DIR:-$SF_DATA/measure/runs/gate71_${G71_MODE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G71_CASES="${G71_CASES:-2k_30gd}"
G71_MODELS="${G71_MODELS:-af3+boltz2}"
G71_ARMS="${G71_ARMS:-control_bf16+z_nvfp4_4b4b_bf16+diag_compute_nvfp4+diag_compute_nvfp4_2limb+z_nvfp4_4b4b_diag_nvfp4+z_nvfp4_4b8b_diag_nvfp4+z_de4b4b_diag_fp8_pass_cl+pos_ctrl_z_4b0b_sublayer}"
G71_RATE_SHAPES="${G71_RATE_SHAPES:-8192x8192x8192+4096x4096x4096+256x4096x4096}"

echo "=== ResFold Gate 71 Blackwell NVFP4/MXFP4 Co-Design ($G71_MODE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G71_MODE" == "rate" || "$G71_MODE" == "fold" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: ${G71_MODELS//+/,}  Cases: ${G71_CASES//+/,}  Arms: ${G71_ARMS//+/,}  Out: $OUT_DIR"

if [[ "$G71_MODE" == "rate" ]]; then
  "$PY" -u "$REPO/benchmarks/accuracy/gate71_blackwell_nvfp4_co_design.py" \
    --stage rate \
    --rate-shapes "${G71_RATE_SHAPES//+/,}" \
    --rate-warmup "${G71_RATE_WARMUP:-5}" \
    --rate-repeats "${G71_RATE_REPEATS:-15}" \
    --device cuda \
    --out "$OUT_DIR"
elif [[ "$G71_MODE" == "fold" ]]; then
  "$PY" -u "$REPO/benchmarks/accuracy/gate71_blackwell_nvfp4_co_design.py" \
    --prepared-dir "${G71_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
    --cases "${G71_CASES//+/,}" \
    --models "${G71_MODELS//+/,}" \
    --arms "${G71_ARMS//+/,}" \
    --stage fold \
    --seed "${G71_SEED:-1}" \
    --band-rows "${G71_BAND_ROWS:-64}" \
    --trimul-band "${G71_TRIMUL_BAND:-256}" \
    --chunk-rows "${G71_CHUNK_ROWS:-128}" \
    --early-stop-j50-all "${G71_ES_J50_ALL:-0.990}" \
    --early-stop-j50-inter "${G71_ES_J50_INTER:-0.960}" \
    --early-stop-active-delta "${G71_ES_ACT_DELTA:-0.070}" \
    --early-stop-consec "${G71_ES_CONSEC:-2}" \
    --backend "${G71_BACKEND:-triton}" \
    --cell-timeout-s "${G71_CELL_TIMEOUT_S:-7200}" \
    --resume \
    --device cuda \
    --out "$OUT_DIR"
else
  SCORE_ARGS=(
    --prepared-dir "${G71_DATA_DIR:-/home/tae/protein-sequence-input-data}"
    --cases "${G71_CASES//+/,}"
    --models "${G71_MODELS//+/,}"
    --arms "${G71_ARMS//+/,}"
    --stage score
    --seed "${G71_SEED:-1}"
    --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
    --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
    --score-workers "${G71_SCORE_WORKERS:-1}"
    --device cpu
    --out "$OUT_DIR"
  )
  DOCKQ_BIN="${G71_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
  if [[ "${G71_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
    SCORE_ARGS+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G71_DOCKQ_N_CPU:-1}")
  else
    echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
  fi
  "$PY" -u "$REPO/benchmarks/accuracy/gate71_blackwell_nvfp4_co_design.py" "${SCORE_ARGS[@]}"
fi

echo "=== Completed Gate 71 ($G71_MODE / $OUT_DIR) ==="
