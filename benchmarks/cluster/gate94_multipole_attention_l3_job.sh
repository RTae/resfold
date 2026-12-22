#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 94:
# Level-3 Full-Fold Head-to-Head Gate — Block Drop vs. Bias-LSE Multipole Attention (AF3 & Boltz-2).
#
# Pure BF16/native compute (ZERO NVFP4); defaults to G94_BACKEND=cute to match cached 4k_10fd ctrl_bf16.
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
#
# 1) GPU Self-Check & Triton vs. FP32 Parity Suite on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=8 --mem=64G -t 00:15:00 -J rf-g94-check -o /mnt/fuse4_data/tae/measure/logs/rf-g94-check-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G94_STAGE=check,G94_DEVICE=cuda:0,G94_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate94_multipole_l3 /home/tae/resfold/benchmarks/cluster/gate94_multipole_attention_l3_job.sh'
#
# 2) Full 4-Arm L3 Fold Sweep (AF3 + Boltz-2 on 4k_10fd, seed=1) on fuse3 (PRO6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 02:00:00 -J rf-g94-fold -o /mnt/fuse4_data/tae/measure/logs/rf-g94-fold-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G94_STAGE=fold,G94_MODELS=af3+boltz2,G94_CASES=4k_10fd,G94_SEEDS=1,G94_ARMS=drop_triattn_bc32_20+multipole_triattn_bc32_20+multipole_diff_3d_u2+multipole_e2e_both,G94_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate94_multipole_l3 /home/tae/resfold/benchmarks/cluster/gate94_multipole_attention_l3_job.sh'
#
# 3) 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 Scoring on fuse2 (reusing cached 4k_10fd ctrl_bf16 folds):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g94-score -o /mnt/fuse4_data/tae/measure/logs/rf-g94-score-%j.log --open-mode=append --export=ALL,G94_STAGE=score,G94_MODELS=af3+boltz2,G94_CASES=4k_10fd,G94_SEEDS=1,G94_ARMS=drop_triattn_bc32_20+multipole_triattn_bc32_20+multipole_diff_3d_u2+multipole_e2e_both,G94_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate94_multipole_l3 /home/tae/resfold/benchmarks/cluster/gate94_multipole_attention_l3_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G94_STAGE="${G94_STAGE:-check}"
case "$G94_STAGE" in
  check|fold|score) ;;
  *) echo "ERROR: invalid G94_STAGE='$G94_STAGE' (expected check, fold, or score)" >&2; exit 2 ;;
esac

USE_GPU=1
if [[ "$G94_STAGE" == "score" ]] || [[ "$G94_STAGE" == "check" && "${G94_DEVICE:-cpu}" == "cpu" ]]; then
  USE_GPU=0
fi

if [[ "$USE_GPU" == "0" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G94_STAGE" == "score" ]]; then
    export PY="${G94_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G94_PY:-$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G94_BACKEND:-cute}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate94}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate94}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G94_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G94_OUT_DIR:-$SF_DATA/measure/runs/gate94_${G94_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G94_MODELS="${G94_MODELS:-af3+boltz2}"
G94_CASES="${G94_CASES:-4k_10fd}"
G94_ARMS="${G94_ARMS:-drop_triattn_bc32_20+multipole_triattn_bc32_20+multipole_diff_3d_u2+multipole_e2e_both}"
G94_SEEDS="${G94_SEEDS:-1}"
G94_SEED="${G94_SEED:-1}"
G94_CTRL_DIR="${G94_CTRL_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
G94_BACKEND="${G94_BACKEND:-cute}"

DEVICE_ARG="${G94_DEVICE:-cuda:0}"
if [[ "$USE_GPU" == "0" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 94 Block Drop vs. Bias-LSE Multipole Attention L3 Gate ($G94_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G94_STAGE  Backend: $G94_BACKEND  Models: ${G94_MODELS//+/,}  Cases: ${G94_CASES//+/,}  Arms: ${G94_ARMS//+/,}  Seeds: ${G94_SEEDS//+/,}  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate94_multipole_attention_l3_gate.py"
  --stage "$G94_STAGE"
  --prepared-dir "${G94_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G94_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G94_MODELS//+/,}"
  --cases "${G94_CASES//+/,}"
  --arms "${G94_ARMS//+/,}"
  --seeds "${G94_SEEDS//+/,}"
  --seed "$G94_SEED"
  --band-rows "${G94_BAND_ROWS:-64}"
  --trimul-band "${G94_TRIMUL_BAND:-256}"
  --backend "$G94_BACKEND"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G94_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G94_SCORE_WORKERS:-1}"
  --out-dir "$OUT_DIR"
)

if [[ "${G94_NO_RESUME:-0}" != "1" ]]; then
  CMD+=(--resume)
fi
if [[ -n "${G94_FOLDS_DIR:-}" ]]; then
  CMD+=(--folds-dir "$G94_FOLDS_DIR")
fi
if [[ -n "$G94_CTRL_DIR" ]] && [[ "$G94_STAGE" == "fold" || "$G94_STAGE" == "score" ]]; then
  CMD+=(--ctrl-dir "$G94_CTRL_DIR")
fi
if [[ -n "${G94_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G94_RECYCLES")
fi
if [[ -n "${G94_STEPS:-}" ]]; then
  CMD+=(--steps "$G94_STEPS")
fi
if [[ -n "${G94_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G94_SAMPLES")
fi

DOCKQ_BIN="${G94_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G94_STAGE" == "score" && "${G94_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G94_DOCKQ_N_CPU:-1}")
fi

exec "${CMD[@]}"
