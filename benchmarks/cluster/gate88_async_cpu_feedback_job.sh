#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 88 (Closed-Loop Async & Sparse CPU-Feedback Folding L3 Gate).
#
# Defaults to G88_BACKEND=cute to match existing 4k_10fd ctrl_bf16 folds on fuse.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export):
# 1) Fold one arm subset on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 02:30:00 -J rf-g88-a -o /mnt/fuse4_data/tae/measure/logs/rf-g88-a-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G88_STAGE=fold,G88_SEEDS=1,G88_ARMS=fb_d1_p100_raw_tm+fb_d1_p20_raw_tm,G88_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate88_async_feedback /home/tae/resfold/benchmarks/cluster/gate88_async_cpu_feedback_job.sh'
#
# 2) 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 scoring (reusing cached 4k_10fd ctrl_bf16 folds):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g88-score -o /mnt/fuse4_data/tae/measure/logs/rf-g88-score-%j.log --open-mode=append --export=ALL,G88_STAGE=score,G88_SEEDS=1,G88_ARMS=fb_d1_p100_raw_tm+fb_d1_p20_raw_tm+fb_d1_p10_raw_tm+fb_d1_ev125_raw_tm,G88_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate88_async_feedback /home/tae/resfold/benchmarks/cluster/gate88_async_cpu_feedback_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G88_STAGE="${G88_STAGE:-check}"
case "$G88_STAGE" in
  check|fold|score) ;;
  *) echo "ERROR: invalid G88_STAGE='$G88_STAGE' (expected check, fold, or score)" >&2; exit 2 ;;
esac

if [[ "$G88_STAGE" == "score" || "$G88_STAGE" == "check" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G88_STAGE" == "score" ]]; then
    export PY="${G88_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G88_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G88_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate88}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate88}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G88_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G88_OUT_DIR:-$SF_DATA/measure/runs/gate88_${G88_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G88_MODELS="${G88_MODELS:-af3+boltz2}"
G88_CASES="${G88_CASES:-4k_10fd}"
G88_ARMS="${G88_ARMS:-fb_d1_p100_raw_tm+fb_d1_p20_raw_tm+fb_d1_p10_raw_tm+fb_d1_ev125_raw_tm}"
G88_SEEDS="${G88_SEEDS:-1}"
G88_CTRL_FOLDS_DIR="${G88_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G88_BACKEND="${G88_BACKEND:-cute}"

DEVICE_ARG="${G88_DEVICE:-cuda}"
if [[ "$G88_STAGE" == "score" || "$G88_STAGE" == "check" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 88 Async & Sparse CPU-Feedback L3 Gate ($G88_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G88_STAGE" == "fold" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G88_STAGE  Backend: $G88_BACKEND  Models: ${G88_MODELS//+/,}  Cases: ${G88_CASES//+/,}  Arms: ${G88_ARMS//+/,}  Seeds: ${G88_SEEDS//+/,}  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate88_async_cpu_feedback_l3_gate.py"
  --stage "$G88_STAGE"
  --prepared-dir "${G88_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G88_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G88_MODELS//+/,}"
  --cases "${G88_CASES//+/,}"
  --arms "${G88_ARMS//+/,}"
  --seeds "${G88_SEEDS//+/,}"
  --band-rows "${G88_BAND_ROWS:-64}"
  --trimul-band "${G88_TRIMUL_BAND:-256}"
  --c-chunk "${G88_C_CHUNK:-16}"
  --backend "$G88_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G88_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G88_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G88_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G88_FOLDS_DIR")
fi
if [[ -n "$G88_CTRL_FOLDS_DIR" && "$G88_STAGE" == "score" ]]; then
  CMD+=(--ctrl-folds-dir "$G88_CTRL_FOLDS_DIR")
fi
if [[ -n "${G88_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G88_RECYCLES")
fi
if [[ -n "${G88_STEPS:-}" ]]; then
  CMD+=(--steps "$G88_STEPS")
fi
if [[ -n "${G88_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G88_SAMPLES")
fi

DOCKQ_BIN="${G88_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G88_STAGE" == "score" && "${G88_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G88_DOCKQ_N_CPU:-1}")
fi

exec "${CMD[@]}"
