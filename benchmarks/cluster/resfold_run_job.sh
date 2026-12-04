#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper to fold a single arbitrary input and generate overview plots + 3D HTML viewer.
#
# Submit after owner approval (example folding 2k_30gd on fuse3 RTX PRO 6000):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=180G -t 02:00:00 -J resfold-run -o /mnt/fuse4_data/tae/measure/logs/resfold-run-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,RUN_INPUT=/home/tae/protein-sequence-input-data/2k_30gd,RUN_MODEL=af3,RUN_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-run-2k_30gd /home/tae/resfold/benchmarks/cluster/resfold_run_job.sh'
#
# Example folding a prepared input or multi-seed job on a single PRO 6000 card (pass comma-separated RUN_SEEDS before sbatch):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'RUN_SEEDS=1,2 sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=180G -t 02:00:00 -J resfold-run -o /mnt/fuse4_data/tae/measure/logs/resfold-run-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,RUN_INPUT=/mnt/fuse4_data/tae/inputs/target_prep,RUN_MODEL=af3,RUN_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-run-example /home/tae/resfold/benchmarks/cluster/resfold_run_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
RUN_BACKEND="${RUN_BACKEND:-triton}"
export BACKEND="$RUN_BACKEND"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/resfold-run}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/cuda}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SF_DATA/cache/inductor}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SF_DATA/cache/uv}"
export COLABFOLD_CACHE_DIR="${COLABFOLD_CACHE_DIR:-$SF_DATA/cache/colabfold}"
mkdir -p \
  "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" \
  "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR" "$UV_CACHE_DIR" "$COLABFOLD_CACHE_DIR" \
  "$SF_DATA/measure/logs"

RUN_INPUT="${RUN_INPUT:-}"
RUN_SEQUENCE="${RUN_SEQUENCE:-}"
RUN_PDB_ID="${RUN_PDB_ID:-}"
if [[ -z "$RUN_INPUT" && -z "$RUN_SEQUENCE" && -z "$RUN_PDB_ID" ]]; then
  RUN_INPUT="/home/tae/protein-sequence-input-data/2k_30gd"
fi

RUN_MODEL="${RUN_MODEL:-af3}"
RUN_ARM="${RUN_ARM:-resfold_mxfp8_head_mixed}"
RUN_SEEDS="${RUN_SEEDS:-1}"
RUN_MSA_MODE="${RUN_MSA_MODE:-query-only}"
RUN_BACKEND="${RUN_BACKEND:-triton}"
RUN_BAND_ROWS="${RUN_BAND_ROWS:-64}"
RUN_TRIMUL_BAND="${RUN_TRIMUL_BAND:-256}"
RUN_VIZ="${RUN_VIZ:-1}"
RUN_PREP_ONLY="${RUN_PREP_ONLY:-0}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${RUN_OUT_DIR:-$SF_DATA/measure/runs/resfold-run-$RUN_TAG}"
mkdir -p "$OUT_DIR"

echo "=== ResFold Run ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$SF_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Model: $RUN_MODEL  Arm: $RUN_ARM  MSA: $RUN_MSA_MODE  Seeds: $RUN_SEEDS"
echo "Out: $OUT_DIR"

ARGS=()
if [[ -n "$RUN_SEQUENCE" ]]; then
  ARGS+=(--sequence "$RUN_SEQUENCE")
elif [[ -n "$RUN_PDB_ID" ]]; then
  ARGS+=(--pdb-id "$RUN_PDB_ID")
else
  ARGS+=(--input "$RUN_INPUT")
fi

ARGS+=(
  --model "$RUN_MODEL"
  --arm "$RUN_ARM"
  --seeds "$RUN_SEEDS"
  --msa-mode "$RUN_MSA_MODE"
  --colabfold-cache "$COLABFOLD_CACHE_DIR"
  --band-rows "$RUN_BAND_ROWS"
  --trimul-band "$RUN_TRIMUL_BAND"
  --device cuda
  --backend "$RUN_BACKEND"
  --out "$OUT_DIR"
)
[[ -z "${RUN_NAME:-}" ]] || ARGS+=(--name "$RUN_NAME")
[[ -z "${RUN_RECYCLES:-}" ]] || ARGS+=(--recycles "$RUN_RECYCLES")
[[ -z "${RUN_STEPS:-}" ]] || ARGS+=(--steps "$RUN_STEPS")
[[ -z "${RUN_SAMPLES:-}" ]] || ARGS+=(--samples "$RUN_SAMPLES")
[[ -z "${RUN_REFERENCE:-}" ]] || ARGS+=(--reference "$RUN_REFERENCE")
[[ -z "${RUN_WEIGHTS:-}" ]] || ARGS+=(--weights "$RUN_WEIGHTS")
[[ -z "${RUN_FEATURIZER_PYTHON:-}" ]] || ARGS+=(--featurizer-python "$RUN_FEATURIZER_PYTHON")
[[ "$RUN_PREP_ONLY" != "1" ]] || ARGS+=(--prep-only)
if [[ "$RUN_VIZ" == "1" && "$RUN_PREP_ONLY" != "1" ]]; then
  if "$PY" -c "import matplotlib" 2>/dev/null; then
    ARGS+=(--viz)
  else
    echo "Skipping --viz: matplotlib unavailable in $PY"
  fi
fi

"$PY" "$SF_REPO/benchmarks/run/resfold_run.py" "${ARGS[@]}"
echo "=== Completed ResFold Run ($OUT_DIR) ==="
