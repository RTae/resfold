#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 83 (8b/12b Read vs. NVFP4 TriMul / FP8 TriAttn Isolation).
#
# Defaults to G83_BACKEND=cute to match existing 4k_10fd ctrl_bf16 folds.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export):
# 1) Fold one seed (e.g., 4 arms x AF3+Boltz-2 x 4k_10fd on fuse3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 04:00:00 -J rf-g83-s1 -o /mnt/fuse4_data/tae/measure/logs/rf-g83-s1-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G83_STAGE=fold,G83_SEEDS=1,G83_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate83_isolation /home/tae/resfold/benchmarks/cluster/gate83_isolation_job.sh'
#
# 2) 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 scoring (reusing existing 4k_10fd ctrl_bf16 folds):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g83-score -o /mnt/fuse4_data/tae/measure/logs/rf-g83-score-%j.log --open-mode=append --export=ALL,G83_STAGE=score,G83_SEEDS=1+2+3,G83_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate83_isolation /home/tae/resfold/benchmarks/cluster/gate83_isolation_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G83_STAGE="${G83_STAGE:-check}"
case "$G83_STAGE" in
  check|fold|score) ;;
  *) echo "ERROR: invalid G83_STAGE='$G83_STAGE' (expected check, fold, or score)" >&2; exit 2 ;;
esac

if [[ "$G83_STAGE" == "score" || "$G83_STAGE" == "check" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G83_STAGE" == "score" ]]; then
    export PY="${G83_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G83_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G83_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate83}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate83}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G83_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G83_OUT_DIR:-$SF_DATA/measure/runs/gate83_${G83_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G83_MODELS="${G83_MODELS:-af3+boltz2}"
G83_CASES="${G83_CASES:-4k_10fd}"
G83_ARMS="${G83_ARMS:-r12_int4_i8lo_nvfp4_fp8+r8_mxfp8_direct_nvfp4_fp8+bf16_nvfp4_fp8+bf16_bf16trimul_fp8triattn}"
G83_SEEDS="${G83_SEEDS:-1+2+3}"
G83_CTRL_FOLDS_DIR="${G83_CTRL_FOLDS_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G83_BACKEND="${G83_BACKEND:-cute}"

DEVICE_ARG="${G83_DEVICE:-cuda}"
if [[ "$G83_STAGE" == "score" || "$G83_STAGE" == "check" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 83 8b/12b Read vs. Compute Isolation ($G83_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G83_STAGE" == "fold" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G83_STAGE  Backend: $G83_BACKEND  Models: ${G83_MODELS//+/,}  Cases: ${G83_CASES//+/,}  Arms: ${G83_ARMS//+/,}  Seeds: ${G83_SEEDS//+/,}  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate83_8b_read_compute_isolation.py"
  --stage "$G83_STAGE"
  --prepared-dir "${G83_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G83_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G83_MODELS//+/,}"
  --cases "${G83_CASES//+/,}"
  --arms "${G83_ARMS//+/,}"
  --seeds "${G83_SEEDS//+/,}"
  --band-rows "${G83_BAND_ROWS:-64}"
  --trimul-band "${G83_TRIMUL_BAND:-256}"
  --chunk-rows "${G83_CHUNK_ROWS:-256}"
  --backend "$G83_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G83_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G83_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G83_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G83_FOLDS_DIR")
fi
if [[ -n "$G83_CTRL_FOLDS_DIR" && "$G83_STAGE" == "score" ]]; then
  CMD+=(--ctrl-folds-dir "$G83_CTRL_FOLDS_DIR")
fi
if [[ -n "${G83_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G83_RECYCLES")
fi
if [[ -n "${G83_STEPS:-}" ]]; then
  CMD+=(--steps "$G83_STEPS")
fi
if [[ -n "${G83_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G83_SAMPLES")
fi

DOCKQ_BIN="${G83_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G83_STAGE" == "score" && "${G83_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G83_DOCKQ_N_CPU:-1}")
elif [[ "$G83_STAGE" == "score" ]]; then
  echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
fi

"${CMD[@]}"

echo "=== Completed Gate 83 ($G83_STAGE / $OUT_DIR) ==="
