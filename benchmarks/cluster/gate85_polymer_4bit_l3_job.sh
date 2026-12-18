#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 85 (Polymer 4-Bit L+B(W=16)+4/6 NVFP4 Level-3 E2E Gate).
#
# Defaults to G85_BACKEND=cute to match existing 4k_10fd ctrl_bf16 folds.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export):
# 1) Fold one seed (2 arms x AF3+Boltz-2 x 4k_10fd = 4 folds on fuse3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 02:30:00 -J rf-g85-s2 -o /mnt/fuse4_data/tae/measure/logs/rf-g85-s2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G85_STAGE=fold,G85_SEEDS=2,G85_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate85_polymer_l3 /home/tae/resfold/benchmarks/cluster/gate85_polymer_4bit_l3_job.sh'
#
# 2) 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 scoring (reusing existing 4k_10fd ctrl_bf16 folds):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g85-score -o /mnt/fuse4_data/tae/measure/logs/rf-g85-score-%j.log --open-mode=append --export=ALL,G85_STAGE=score,G85_SEEDS=2,G85_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate85_polymer_l3 /home/tae/resfold/benchmarks/cluster/gate85_polymer_4bit_l3_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G85_STAGE="${G85_STAGE:-check}"
case "$G85_STAGE" in
  check|fold|score) ;;
  *) echo "ERROR: invalid G85_STAGE='$G85_STAGE' (expected check, fold, or score)" >&2; exit 2 ;;
esac

if [[ "$G85_STAGE" == "score" || "$G85_STAGE" == "check" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G85_STAGE" == "score" ]]; then
    export PY="${G85_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G85_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G85_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate85}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate85}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G85_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G85_OUT_DIR:-$SF_DATA/measure/runs/gate85_${G85_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G85_MODELS="${G85_MODELS:-af3+boltz2}"
G85_CASES="${G85_CASES:-4k_10fd}"
G85_ARMS="${G85_ARMS:-polymer_4b_gpu_only_w16+polymer_4b_epilogue_w16}"
G85_SEEDS="${G85_SEEDS:-1+2+3}"
G85_CTRL_FOLDS_DIR="${G85_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G85_BACKEND="${G85_BACKEND:-cute}"

DEVICE_ARG="${G85_DEVICE:-cuda}"
if [[ "$G85_STAGE" == "score" || "$G85_STAGE" == "check" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 85 Polymer 4-Bit L3 Gate ($G85_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G85_STAGE" == "fold" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G85_STAGE  Backend: $G85_BACKEND  Models: ${G85_MODELS//+/,}  Cases: ${G85_CASES//+/,}  Arms: ${G85_ARMS//+/,}  Seeds: ${G85_SEEDS//+/,}  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate85_polymer_4bit_l3_gate.py"
  --stage "$G85_STAGE"
  --prepared-dir "${G85_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G85_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G85_MODELS//+/,}"
  --cases "${G85_CASES//+/,}"
  --arms "${G85_ARMS//+/,}"
  --seeds "${G85_SEEDS//+/,}"
  --band-rows "${G85_BAND_ROWS:-64}"
  --trimul-band "${G85_TRIMUL_BAND:-256}"
  --c-chunk "${G85_C_CHUNK:-16}"
  --backend "$G85_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G85_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G85_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G85_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G85_FOLDS_DIR")
fi
if [[ -n "$G85_CTRL_FOLDS_DIR" && "$G85_STAGE" == "score" ]]; then
  CMD+=(--ctrl-folds-dir "$G85_CTRL_FOLDS_DIR")
fi
if [[ -n "${G85_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G85_RECYCLES")
fi
if [[ -n "${G85_STEPS:-}" ]]; then
  CMD+=(--steps "$G85_STEPS")
fi
if [[ -n "${G85_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G85_SAMPLES")
fi

DOCKQ_BIN="${G85_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G85_STAGE" == "score" && "${G85_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G85_DOCKQ_N_CPU:-1}")
fi

exec "${CMD[@]}"
