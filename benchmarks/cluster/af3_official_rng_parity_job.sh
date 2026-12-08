#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for AF3 official-vs-ResFold exact-RNG parity on 2k_30gd.
#
# Submit after owner approval (pass PARITY_ARMS before sbatch because --export splits on commas):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'PARITY_ARMS=fp32_fast,control_bf16,resfold_mxfp8_int4,resfold_int4_int4,resfold_int4_u2_only sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 01:00:00 -J rf-af3-rng-parity -o /mnt/fuse4_data/tae/measure/logs/rf-af3-rng-parity-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,PARITY_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/af3_rng_parity_2k_30gd /home/tae/resfold/benchmarks/cluster/af3_official_rng_parity_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${PARITY_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

# Keep all temporary files and framework caches off /home on fuse.
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/af3_rng_parity}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

AF3_REPO="${AF3_REPO:-$REPO/benchmarks-models/alphafold3}"
AF3_PY="${AF3_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/alphafold3/bin/python}"
AF3_MODEL_DIR="${AF3_MODEL_DIR:-/mnt/fuse4_data/tae/alphafold3-weights}"

PARITY_CASE_DIR="${PARITY_CASE_DIR:-/home/tae/protein-sequence-input-data/2k_30gd}"
PARITY_FOLD_INPUT="${PARITY_FOLD_INPUT:-$PARITY_CASE_DIR/af3_input.json}"
PARITY_EXAMPLE_PKLZST="${PARITY_EXAMPLE_PKLZST:-$PARITY_CASE_DIR/af3_features/30gd_seed-1_example.pkl.zst}"
PARITY_REFERENCE_CIF="${PARITY_REFERENCE_CIF:-$PARITY_CASE_DIR/30gd-assembly1.cif}"
PARITY_USALIGN="${PARITY_USALIGN:-$SF_DATA/tools/USalign/USalign}"
PARITY_ARMS="${PARITY_ARMS:-fp32_fast,control_bf16,resfold_mxfp8_int4,resfold_int4_int4,resfold_int4_u2_only}"
PARITY_OFFICIAL_PRECISION="${PARITY_OFFICIAL_PRECISION:-official}"
PARITY_FLASH_ATTN="${PARITY_FLASH_ATTN:-triton}"
PARITY_SEED="${PARITY_SEED:-1}"
PARITY_RECYCLES="${PARITY_RECYCLES:-10}"
PARITY_STEPS="${PARITY_STEPS:-200}"
PARITY_SAMPLES="${PARITY_SAMPLES:-5}"
PARITY_BAND_ROWS="${PARITY_BAND_ROWS:-64}"
PARITY_TRIMUL_BAND="${PARITY_TRIMUL_BAND:-256}"
PARITY_FORCE_EXTRACT="${PARITY_FORCE_EXTRACT:-0}"

RUN_TAG="${PARITY_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${PARITY_OUT_DIR:-$SF_DATA/measure/runs/af3_rng_parity_${RUN_TAG}}"
RNG_NPZ="${PARITY_RNG_NPZ:-$OUT_DIR/official_rng_bundle.npz}"
STRUCT_DIR="$OUT_DIR/structures"
mkdir -p "$OUT_DIR" "$STRUCT_DIR"

echo "=== ResFold AF3 Official Exact-RNG Parity ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Case: $PARITY_CASE_DIR  FoldInput: $PARITY_FOLD_INPUT"
echo "Arms: $PARITY_ARMS  Backend: $BACKEND  Out: $OUT_DIR"

if [[ "$PARITY_FORCE_EXTRACT" == "1" || ! -f "$RNG_NPZ" ]]; then
  EXTRACT_ARGS=(
    "$REPO/benchmarks/accuracy/af3_official_rng_parity.py"
    extract-rng
    --fold-input "$PARITY_FOLD_INPUT"
    --model-dir "$AF3_MODEL_DIR"
    --af3-repo "$AF3_REPO"
    --precision "$PARITY_OFFICIAL_PRECISION"
    --flash-attention "$PARITY_FLASH_ATTN"
    --device cuda
    --seed "$PARITY_SEED"
    --recycles "$PARITY_RECYCLES"
    --steps "$PARITY_STEPS"
    --samples "$PARITY_SAMPLES"
    --structures-dir "$STRUCT_DIR"
    --out-npz "$RNG_NPZ"
  )
  [[ -z "$PARITY_EXAMPLE_PKLZST" ]] || EXTRACT_ARGS+=(--example-pklzst "$PARITY_EXAMPLE_PKLZST")
  echo "--- Stage 1: official AF3 extract-rng ---"
  "$AF3_PY" "${EXTRACT_ARGS[@]}"
else
  echo "--- Stage 1 skipped: reusing existing $RNG_NPZ ---"
fi

REPLAY_ARGS=(
  "$REPO/benchmarks/accuracy/af3_official_rng_parity.py"
  replay
  --rng-npz "$RNG_NPZ"
  --case-dir "$PARITY_CASE_DIR"
  --arms "$PARITY_ARMS"
  --backend "$BACKEND"
  --device cuda
  --recycles "$PARITY_RECYCLES"
  --band-rows "$PARITY_BAND_ROWS"
  --trimul-band "$PARITY_TRIMUL_BAND"
  --seed "$PARITY_SEED"
  --structures-dir "$STRUCT_DIR"
  --usalign "$PARITY_USALIGN"
  --out "$OUT_DIR/parity_results.json"
)
[[ -z "$PARITY_FOLD_INPUT" ]] || REPLAY_ARGS+=(--fold-input "$PARITY_FOLD_INPUT")
[[ -z "$PARITY_REFERENCE_CIF" ]] || REPLAY_ARGS+=(--reference-cif "$PARITY_REFERENCE_CIF")

echo "--- Stage 2: ResFold exact-RNG replay ---"
"$PY" "${REPLAY_ARGS[@]}"
echo "=== Completed AF3 Exact-RNG Parity ($OUT_DIR/parity_results.json) ==="
