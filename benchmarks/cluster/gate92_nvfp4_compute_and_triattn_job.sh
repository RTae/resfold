#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 92:
# Whole-Pipeline NVFP4 Compute & Algorithmic TriAttn Sparsity Diagnostic (AF3 & Boltz-2).
#
# Defaults to G92_BACKEND=cute to match existing 4k_10fd ctrl_bf16 folds on fuse.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Stage A — Unmodified-BF16 E2E Sub-Op Map + TriAttn Sparsity on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 00:45:00 -J rf-g92-stagea -o /mnt/fuse4_data/tae/measure/logs/rf-g92-stagea-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G92_STAGE=profile_triattn,G92_MODELS=af3+boltz2,G92_CASES=4k_10fd,G92_SAMPLE_ROWS=64,G92_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate92_nvfp4_triattn /home/tae/resfold/benchmarks/cluster/gate92_nvfp4_compute_and_triattn_job.sh'
#
# 2) Stage B — Whole-Pipeline NVFP4 GEMM Accuracy Sweep (Clean BF16 State Z) on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:00:00 -J rf-g92-fold -o /mnt/fuse4_data/tae/measure/logs/rf-g92-fold-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G92_STAGE=nvfp4_fold,G92_MODELS=af3+boltz2,G92_CASES=4k_10fd,G92_SEEDS=1,G92_ARMS=trunk_all_gemms_nvfp4+trunk_depth80_nvfp4+diff_all_gemms_nvfp4+diff_noise16_nvfp4,G92_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate92_nvfp4_triattn /home/tae/resfold/benchmarks/cluster/gate92_nvfp4_compute_and_triattn_job.sh'
#
# 3) Stage B Scoring — 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 on fuse2 (reusing cached 4k_10fd ctrl_bf16 folds):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g92-score -o /mnt/fuse4_data/tae/measure/logs/rf-g92-score-%j.log --open-mode=append --export=ALL,G92_STAGE=score,G92_MODELS=af3+boltz2,G92_CASES=4k_10fd,G92_SEEDS=1,G92_ARMS=trunk_all_gemms_nvfp4+trunk_depth80_nvfp4+diff_all_gemms_nvfp4+diff_noise16_nvfp4,G92_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate92_nvfp4_triattn /home/tae/resfold/benchmarks/cluster/gate92_nvfp4_compute_and_triattn_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G92_STAGE="${G92_STAGE:-check}"
case "$G92_STAGE" in
  check|profile_triattn|nvfp4_fold|score) ;;
  *) echo "ERROR: invalid G92_STAGE='$G92_STAGE' (expected check, profile_triattn, nvfp4_fold, or score)" >&2; exit 2 ;;
esac

USE_GPU=1
if [[ "$G92_STAGE" == "score" ]] || [[ "$G92_STAGE" == "check" && "${G92_DEVICE:-cpu}" == "cpu" ]]; then
  USE_GPU=0
fi

if [[ "$USE_GPU" == "0" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G92_STAGE" == "score" ]]; then
    export PY="${G92_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G92_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G92_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate92}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate92}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G92_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G92_OUT_DIR:-$SF_DATA/measure/runs/gate92_${G92_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G92_MODELS="${G92_MODELS:-af3+boltz2}"
G92_CASES="${G92_CASES:-4k_10fd}"
G92_ARMS="${G92_ARMS:-trunk_all_gemms_nvfp4+trunk_depth80_nvfp4+diff_all_gemms_nvfp4+diff_noise16_nvfp4}"
G92_SEEDS="${G92_SEEDS:-1}"
G92_SEED="${G92_SEED:-1}"
G92_CTRL_DIR="${G92_CTRL_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G92_SAMPLE_ROWS="${G92_SAMPLE_ROWS:-64}"
G92_BACKEND="${G92_BACKEND:-cute}"

DEVICE_ARG="${G92_DEVICE:-cuda:0}"
if [[ "$USE_GPU" == "0" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 92 Whole-Pipeline NVFP4 Compute & TriAttn Sparsity ($G92_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G92_STAGE  Backend: $G92_BACKEND  Models: ${G92_MODELS//+/,}  Cases: ${G92_CASES//+/,}  Arms: ${G92_ARMS//+/,}  Seeds: ${G92_SEEDS//+/,}  SampleRows: $G92_SAMPLE_ROWS  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate92_nvfp4_compute_and_triattn_probe.py"
  --stage "$G92_STAGE"
  --prepared-dir "${G92_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G92_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G92_MODELS//+/,}"
  --cases "${G92_CASES//+/,}"
  --arms "${G92_ARMS//+/,}"
  --seeds "${G92_SEEDS//+/,}"
  --seed "$G92_SEED"
  --sample-rows "$G92_SAMPLE_ROWS"
  --band-rows "${G92_BAND_ROWS:-64}"
  --trimul-band "${G92_TRIMUL_BAND:-256}"
  --backend "$G92_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G92_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G92_SCORE_WORKERS:-1}"
  --resume
  --out-dir "$OUT_DIR"
)

if [[ -n "${G92_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G92_FOLDS_DIR")
fi
if [[ -n "$G92_CTRL_DIR" ]] && [[ "$G92_STAGE" == "nvfp4_fold" || "$G92_STAGE" == "score" ]]; then
  CMD+=(--ctrl-dir "$G92_CTRL_DIR")
fi
if [[ -n "${G92_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G92_RECYCLES")
fi
if [[ -n "${G92_STEPS:-}" ]]; then
  CMD+=(--steps "$G92_STEPS")
fi
if [[ -n "${G92_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G92_SAMPLES")
fi

DOCKQ_BIN="${G92_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G92_STAGE" == "score" && "${G92_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G92_DOCKQ_N_CPU:-1}")
fi

exec "${CMD[@]}"
