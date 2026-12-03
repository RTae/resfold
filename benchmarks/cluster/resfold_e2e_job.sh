#!/usr/bin/env bash
# Ready-to-submit Slurm verification & E2E benchmark job for ResFold on fuse3 RTX PRO 6000 (or fuse1 H100).
#
# Generate sbatch prefix locally (never run python on login node fuse0):
#   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 240G
# Submit after owner approval with:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
#
# Optional environment overrides:
#   RESFOLD_MODEL=af3|boltz2|openfold3|all   (default: all)
#   RESFOLD_ARMS=control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered
#   RESFOLD_SYNTHETIC=0|1                   (default: 0 for N=1024 real inputs when present)
#   RESFOLD_TOKENS=1024                     (synthetic or selected N for AF3 synthetic pkl.zst)
#   RESFOLD_RECYCLES=1                      (default: 1)
#   RESFOLD_STEPS=20                        (default: 20)
#   RESFOLD_SAMPLES=1                       (default: 1)
#   RESFOLD_WARMUP=1                        (default: 1)
#   RESFOLD_REPEATS=1                       (default: 1)
#   RESFOLD_RUN_TESTS=1                     (also run CUDA Triton kernel + runtime tests first)
#   RESFOLD_AF3_INPUT=...                   (explicit .pkl.zst path)
#   RESFOLD_BOLTZ2_INPUT=...                (explicit .npz path)
#   RESFOLD_OF3_INPUT=...                   (explicit .npz path)

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
# Sources card_guard.sh (enforces PCI bus / requeues wrong cards), loads cuda@12.9.0,
# sets SF_DATA=/mnt/fuse4_data/tae, TRITON_CACHE_DIR, SF_REPO=/home/tae/resfold, PY, PYTHONPATH.
source "$REPO/benchmarks/cluster/gpu_env.sh"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp}"
mkdir -p "$TMPDIR"

RUN_TAG="${RESFOLD_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${RESFOLD_OUT_DIR:-$SF_DATA/measure/runs/resfold-e2e-$RUN_TAG}"
mkdir -p "$OUT_DIR"

RESFOLD_MODEL="${RESFOLD_MODEL:-all}"
RESFOLD_ARMS="${RESFOLD_ARMS:-control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered}"
RESFOLD_TOKENS="${RESFOLD_TOKENS:-1024}"
RESFOLD_RECYCLES="${RESFOLD_RECYCLES:-1}"
RESFOLD_STEPS="${RESFOLD_STEPS:-20}"
RESFOLD_SAMPLES="${RESFOLD_SAMPLES:-1}"
RESFOLD_WARMUP="${RESFOLD_WARMUP:-1}"
RESFOLD_REPEATS="${RESFOLD_REPEATS:-1}"
RESFOLD_BAND_ROWS="${RESFOLD_BAND_ROWS:-64}"
RESFOLD_TRIMUL_BAND="${RESFOLD_TRIMUL_BAND:-256}"

echo "=== ResFold E2E Verification ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$SF_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Card bus: ${SF_CARD_BUS:-unset}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Output dir: $OUT_DIR"
if [[ -n "${SF_CARD_BUS:-}" ]]; then
  nvidia-smi -i "$SF_CARD_BUS" --query-gpu=name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.total,driver_version --format=csv,noheader || true
else
  nvidia-smi --query-gpu=name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.total,driver_version --format=csv,noheader || true
fi
"$PY" -m src.cli doctor

if [[ "${RESFOLD_RUN_TESTS:-1}" == "1" ]]; then
  echo "=== Running GPU Triton kernel + runtime tests ==="
  PYTEST_CACHE="$SF_DATA/cache/pytest-resfold"
  mkdir -p "$PYTEST_CACHE"
  "$PY" -m pytest -o cache_dir="$PYTEST_CACHE" \
    tests/core/kernels/test_residual_pair.py \
    tests/core/kernels/test_packed_bias_attention.py \
    tests/core/kernels/test_packed_bias_tiered.py \
    tests/core/runtime/test_residual_pair_stream.py \
    tests/core/runtime/test_packed_logits.py \
    tests/core/runtime/test_packed_logits_tiered.py
fi

run_one_model() {
  local model="$1"
  local input_path="$2"
  local out_json="$OUT_DIR/${model}_e2e.json"
  local -a cmd=(
    "$PY" benchmarks/run/resfold_e2e.py
    --model "$model"
    --arms "$RESFOLD_ARMS"
    --recycles "$RESFOLD_RECYCLES"
    --steps "$RESFOLD_STEPS"
    --samples "$RESFOLD_SAMPLES"
    --band-rows "$RESFOLD_BAND_ROWS"
    --trimul-band "$RESFOLD_TRIMUL_BAND"
    --warmup "$RESFOLD_WARMUP"
    --repeats "$RESFOLD_REPEATS"
    --device cuda
    --backend triton
    --out "$out_json"
  )
  if [[ -n "$input_path" && -e "$input_path" ]]; then
    cmd+=(--input "$input_path")
  else
    cmd+=(--synthetic --tokens "$RESFOLD_TOKENS")
  fi
  echo "=== Running model=$model -> $out_json ==="
  "${cmd[@]}"
}

DEFAULT_AF3_INPUT=""
DEFAULT_BOLTZ2_INPUT=""
DEFAULT_OF3_INPUT=""
if [[ "${RESFOLD_SYNTHETIC:-0}" != "1" ]]; then
  if [[ "$RESFOLD_TOKENS" == "1024" ]]; then
    DEFAULT_AF3_INPUT="$SF_DATA/bench_v2/tier1_inputs_20261002/query_only_official_n1024_c0f97eda2f1f.pkl.zst"
    DEFAULT_BOLTZ2_INPUT="$SF_DATA/streamfold-reference-boltz2/batch/smoke_n1024.npz"
    DEFAULT_OF3_INPUT="$SF_DATA/streamfold-reference-openfold3-p2/batch/smoke_n1024.npz"
  elif [[ -e "$SF_DATA/bench_v2/tier1_inputs_20261002/query_only_official_n${RESFOLD_TOKENS}_c0f97eda2f1f.pkl.zst" ]]; then
    DEFAULT_AF3_INPUT="$SF_DATA/bench_v2/tier1_inputs_20261002/query_only_official_n${RESFOLD_TOKENS}_c0f97eda2f1f.pkl.zst"
  fi
fi

if [[ "$RESFOLD_MODEL" == "af3" || "$RESFOLD_MODEL" == "all" ]]; then
  run_one_model af3 "${RESFOLD_AF3_INPUT:-$DEFAULT_AF3_INPUT}"
fi
if [[ "$RESFOLD_MODEL" == "boltz2" || "$RESFOLD_MODEL" == "all" ]]; then
  run_one_model boltz2 "${RESFOLD_BOLTZ2_INPUT:-$DEFAULT_BOLTZ2_INPUT}"
fi
if [[ "$RESFOLD_MODEL" == "openfold3" || "$RESFOLD_MODEL" == "all" ]]; then
  run_one_model openfold3 "${RESFOLD_OF3_INPUT:-$DEFAULT_OF3_INPUT}"
fi

echo "=== Completed ResFold E2E Verification ($OUT_DIR) ==="
