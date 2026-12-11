#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 70 (Level-3 E2E structure & CCP4 geometry gate for DiagExcised trunk compute + closed-loop control).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) GPU Level-3 E2E fold (2k_30gd af3+boltz2, or 4k_10fd af3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=96G -t 01:30:00 -J rf-gate70-2k -o /mnt/fuse4_data/tae/measure/logs/rf-gate70-2k-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G70_MODE=fold,G70_CASES=2k_30gd,G70_MODELS=af3+boltz2,G70_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate70_l3 /home/tae/resfold/benchmarks/cluster/gate70_l3_job.sh'
#
# 2) 0-GPU CPU score + DockQ + CCP4 MonLib + verdict (chained afterok:<FOLD_JOB_ID>):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=16 --mem=48G --dependency=afterok:FOLD_JOB_ID -t 00:45:00 -J rf-gate70-score -o /mnt/fuse4_data/tae/measure/logs/rf-gate70-score-%j.log --open-mode=append --export=ALL,G70_MODE=score,G70_CASES=2k_30gd,G70_MODELS=af3+boltz2,G70_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate70_l3 /home/tae/resfold/benchmarks/cluster/gate70_l3_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G70_MODE="${G70_MODE:-fold}"
case "$G70_MODE" in
  fold|score) ;;
  *) echo "ERROR: invalid G70_MODE='$G70_MODE' (expected fold or score)" >&2; exit 2 ;;
esac

if [[ "$G70_MODE" == "fold" ]]; then
  export BACKEND="${G70_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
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

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate70}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${G70_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G70_OUT_DIR:-$SF_DATA/measure/runs/gate70_${G70_MODE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G70_CASES="${G70_CASES:-2k_30gd}"
G70_MODELS="${G70_MODELS:-af3+boltz2}"
G70_ARMS="${G70_ARMS:-control_bf16+diag_compute_fp8+diag_compute_int8+closed_loop_ctrl+full_gate70_combo+pos_ctrl_nvfp4_no_diag}"

echo "=== ResFold Gate 70 Level-3 E2E ($G70_MODE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G70_MODE" == "fold" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Models: ${G70_MODELS//+/,}  Cases: ${G70_CASES//+/,}  Arms: ${G70_ARMS//+/,}  Out: $OUT_DIR"

if [[ "$G70_MODE" == "fold" ]]; then
  "$PY" -u "$REPO/benchmarks/accuracy/gate70_diag_excised_l3_e2e_gate.py" \
    --prepared-dir "${G70_DATA_DIR:-/home/tae/protein-sequence-input-data}" \
    --cases "${G70_CASES//+/,}" \
    --models "${G70_MODELS//+/,}" \
    --arms "${G70_ARMS//+/,}" \
    --stage fold \
    --seed "${G70_SEED:-1}" \
    --band-rows "${G70_BAND_ROWS:-64}" \
    --trimul-band "${G70_TRIMUL_BAND:-256}" \
    --chunk-rows "${G70_CHUNK_ROWS:-128}" \
    --early-stop-j50-all "${G70_ES_J50_ALL:-0.990}" \
    --early-stop-j50-inter "${G70_ES_J50_INTER:-0.960}" \
    --early-stop-active-delta "${G70_ES_ACT_DELTA:-0.070}" \
    --early-stop-consec "${G70_ES_CONSEC:-2}" \
    --backend "${G70_BACKEND:-triton}" \
    --cell-timeout-s "${G70_CELL_TIMEOUT_S:-7200}" \
    --resume \
    --device cuda \
    --out "$OUT_DIR"
else
  SCORE_ARGS=(
    --prepared-dir "${G70_DATA_DIR:-/home/tae/protein-sequence-input-data}"
    --cases "${G70_CASES//+/,}"
    --models "${G70_MODELS//+/,}"
    --arms "${G70_ARMS//+/,}"
    --stage score
    --seed "${G70_SEED:-1}"
    --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
    --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
    --score-workers "${G70_SCORE_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
    --device cpu
    --out "$OUT_DIR"
  )
  DOCKQ_BIN="${G70_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
  if [[ "${G70_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
    SCORE_ARGS+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G70_DOCKQ_N_CPU:-${SLURM_CPUS_PER_TASK:-4}}")
  else
    echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
  fi
  "$PY" -u "$REPO/benchmarks/accuracy/gate70_diag_excised_l3_e2e_gate.py" "${SCORE_ARGS[@]}"
fi

echo "=== Completed Gate 70 ($G70_MODE / $OUT_DIR) ==="
