#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 90 (Decision 101a):
# Unmodified-BF16 4-Plot Pairformer Characterization + GPU SR & Physical Bin-Crossing L3 Probe.
#
# Defaults to G90_BACKEND=cute to match existing 4k_10fd ctrl_bf16 folds on fuse.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Unmodified-BF16 4-plot characterization on fuse3 (PRO6000, all recycles & blocks):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 01:30:00 -J rf-g90-char -o /mnt/fuse4_data/tae/measure/logs/rf-g90-char-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G90_STAGE=characterize,G90_MODELS=af3+boltz2,G90_CASES=4k_10fd,G90_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate90_bf16_dynamics_sr /home/tae/resfold/benchmarks/cluster/gate90_bf16_dynamics_and_sr_job.sh'
#
# 2) Plot-4 Bias-vs-Variance + Physical Bin-Crossing L3 folds on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:00:00 -J rf-g90-fold -o /mnt/fuse4_data/tae/measure/logs/rf-g90-fold-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G90_STAGE=fold,G90_SEEDS=1,G90_ARMS=gpu_4b_rtn_raw_tm+gpu_4b_sr_raw_tm+fb_d1_binx050_znone_raw_tm+fb_d1_binx050_z16_raw_tm,G90_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate90_bf16_dynamics_sr /home/tae/resfold/benchmarks/cluster/gate90_bf16_dynamics_and_sr_job.sh'
#
# 3) 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 scoring (reusing cached 4k_10fd ctrl_bf16 folds):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g90-score -o /mnt/fuse4_data/tae/measure/logs/rf-g90-score-%j.log --open-mode=append --export=ALL,G90_STAGE=score,G90_SEEDS=1,G90_ARMS=gpu_4b_rtn_raw_tm+gpu_4b_sr_raw_tm+fb_d1_binx050_znone_raw_tm+fb_d1_binx050_z16_raw_tm,G90_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate90_bf16_dynamics_sr /home/tae/resfold/benchmarks/cluster/gate90_bf16_dynamics_and_sr_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G90_STAGE="${G90_STAGE:-check}"
case "$G90_STAGE" in
  check|characterize|fold|score) ;;
  *) echo "ERROR: invalid G90_STAGE='$G90_STAGE' (expected check, characterize, fold, or score)" >&2; exit 2 ;;
esac

USE_GPU=1
if [[ "$G90_STAGE" == "score" ]] || [[ "$G90_STAGE" == "check" && "${G90_DEVICE:-cpu}" == "cpu" ]]; then
  USE_GPU=0
fi

if [[ "$USE_GPU" == "0" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G90_STAGE" == "score" ]]; then
    export PY="${G90_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G90_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G90_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate90}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate90}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G90_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G90_OUT_DIR:-$SF_DATA/measure/runs/gate90_${G90_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G90_MODELS="${G90_MODELS:-af3+boltz2}"
G90_CASES="${G90_CASES:-4k_10fd}"
G90_ARMS="${G90_ARMS:-gpu_4b_rtn_raw_tm+gpu_4b_sr_raw_tm+fb_d1_binx050_znone_raw_tm+fb_d1_binx050_z16_raw_tm}"
G90_SEEDS="${G90_SEEDS:-1}"
G90_SEED="${G90_SEED:-1}"
G90_CTRL_FOLDS_DIR="${G90_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G90_BACKEND="${G90_BACKEND:-cute}"

DEVICE_ARG="${G90_DEVICE:-cuda}"
if [[ "$USE_GPU" == "0" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 90 BF16 4-Plot Dynamics & SR / Bin-Crossing Probe ($G90_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G90_STAGE  Backend: $G90_BACKEND  Models: ${G90_MODELS//+/,}  Cases: ${G90_CASES//+/,}  Arms: ${G90_ARMS//+/,}  Seeds: ${G90_SEEDS//+/,}  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate90_bf16_dynamics_and_sr_probe.py"
  --stage "$G90_STAGE"
  --prepared-dir "${G90_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G90_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G90_MODELS//+/,}"
  --cases "${G90_CASES//+/,}"
  --arms "${G90_ARMS//+/,}"
  --seeds "${G90_SEEDS//+/,}"
  --seed "$G90_SEED"
  --band-rows "${G90_BAND_ROWS:-64}"
  --trimul-band "${G90_TRIMUL_BAND:-256}"
  --c-chunk "${G90_C_CHUNK:-16}"
  --row-chunk "${G90_ROW_CHUNK:-512}"
  --backend "$G90_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G90_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G90_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G90_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G90_FOLDS_DIR")
fi
if [[ -n "$G90_CTRL_FOLDS_DIR" && "$G90_STAGE" == "score" ]]; then
  CMD+=(--ctrl-folds-dir "$G90_CTRL_FOLDS_DIR")
fi
if [[ -n "${G90_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G90_RECYCLES")
fi
if [[ -n "${G90_RECYCLES_MAP:-}" ]]; then
  CMD+=(--recycles-map "${G90_RECYCLES_MAP//+/,}")
fi
if [[ -n "${G90_STEPS:-}" ]]; then
  CMD+=(--steps "$G90_STEPS")
fi
if [[ -n "${G90_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G90_SAMPLES")
fi

DOCKQ_BIN="${G90_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G90_STAGE" == "score" && "${G90_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G90_DOCKQ_N_CPU:-1}")
fi

exec "${CMD[@]}"
