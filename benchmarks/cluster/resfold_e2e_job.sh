#!/usr/bin/env bash
# Ready-to-submit Slurm E2E verification job for ResFold (2k, 4k, 8k) on fuse3 RTX PRO 6000 (or fuse1 H100).
#
# Generate sbatch prefix locally (never run python on login node fuse0):
#   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000-any --mem 240G
# Submit after owner approval with:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
#
# Optional environment overrides:
#   RESFOLD_MODEL=af3|boltz2|openfold3|all   (default: all)
#   RESFOLD_BACKEND=triton|cute|torch        (default: triton)
#   RESFOLD_ARMS=control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed
#   RESFOLD_SYNTHETIC=0|1                   (default: 0; uses real prepared batches when present)
#   RESFOLD_DATA_DIR=...                    (default: /home/tae/protein-sequence-input-data)
#   RESFOLD_CASES=2k_30gd:4k_10fd:8k_8vb4   (colon-separated real whole-PDB case dirs under RESFOLD_DATA_DIR)
#   RESFOLD_INPUT_TEMPLATE=...              (optional override containing {tokens})
#   RESFOLD_TOKENS=2048,4096,8192           (comma-separated token lengths for template/synthetic fallback)
#   RESFOLD_RECYCLES=0                      (default: 0 => 1 trunk pass)
#   RESFOLD_STEPS=3                         (default: 3 diffusion steps for E2E functional check)
#   RESFOLD_SAMPLES=1                       (default: 1)
#   RESFOLD_RUN_TESTS=1                     (also run CUDA Triton kernel + runtime tests first)
#   RESFOLD_AF3_INPUT=...                   (explicit single .pkl.zst path)
#   RESFOLD_BOLTZ2_INPUT=...                (explicit single .npz path)
#   RESFOLD_OF3_INPUT=...                   (explicit single .npz path)

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export RESFOLD_BACKEND="${RESFOLD_BACKEND:-triton}"
# Sources card_guard.sh (enforces PCI bus / requeues wrong cards), loads cuda@12.9.0,
# sets SF_DATA=/mnt/fuse4_data/tae, TRITON_CACHE_DIR, SF_REPO=/home/tae/resfold, PY, PYTHONPATH.
source "$REPO/benchmarks/cluster/gpu_env.sh"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp}"
mkdir -p "$TMPDIR"

RUN_TAG="${RESFOLD_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${RESFOLD_OUT_DIR:-$SF_DATA/measure/runs/resfold-e2e-$RUN_TAG}"
mkdir -p "$OUT_DIR"

RESFOLD_MODEL="${RESFOLD_MODEL:-all}"
RESFOLD_ARMS="${RESFOLD_ARMS:-control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed}"
RESFOLD_DATA_DIR="${RESFOLD_DATA_DIR:-/home/tae/protein-sequence-input-data}"
RESFOLD_CASES="${RESFOLD_CASES:-2k_30gd:4k_10fd:8k_8vb4}"
RESFOLD_INPUT_TEMPLATE="${RESFOLD_INPUT_TEMPLATE:-}"
RESFOLD_TOKENS="${RESFOLD_TOKENS:-2048,4096,8192}"
RESFOLD_RECYCLES="${RESFOLD_RECYCLES:-0}"
RESFOLD_STEPS="${RESFOLD_STEPS:-3}"
RESFOLD_SAMPLES="${RESFOLD_SAMPLES:-1}"
RESFOLD_BAND_ROWS="${RESFOLD_BAND_ROWS:-64}"
RESFOLD_TRIMUL_BAND="${RESFOLD_TRIMUL_BAND:-256}"

echo "=== ResFold E2E Verification ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$SF_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Card bus: ${SF_CARD_BUS:-unset}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Cases: $RESFOLD_CASES  Tokens: $RESFOLD_TOKENS  Output dir: $OUT_DIR"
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

template_inputs_exist() {
  local tmpl="$1" tokens="$2"
  local -a lens=()
  [[ -n $tmpl ]] || return 1
  IFS=, read -r -a lens <<< "$tokens"
  for n in "${lens[@]}"; do
    local p="${tmpl//\{tokens\}/$n}"
    [[ -e "$p" ]] || return 1
  done
  return 0
}

default_template_for_model() {
  local model="$1"
  local primary=""
  case "$model" in
    af3)
      primary="$RESFOLD_DATA_DIR/n{tokens}/af3_batch.pkl.zst"
      if template_inputs_exist "$primary" "$RESFOLD_TOKENS"; then
        printf '%s\n' "$primary"
      else
        printf '%s\n' "$SF_DATA/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst"
      fi
      ;;
    boltz2)
      printf '%s\n' "$RESFOLD_DATA_DIR/n{tokens}/boltz2/batch.npz"
      ;;
    openfold3)
      printf '%s\n' "$RESFOLD_DATA_DIR/n{tokens}/openfold3/batch.npz"
      ;;
  esac
}

resolve_case_inputs() {
  local model="$1" rel="" item="" p=""
  local -a raw=() paths=()
  [[ -n "${RESFOLD_CASES:-}" ]] || return 1
  case "$model" in
    af3) rel="af3_batch.pkl.zst" ;;
    boltz2) rel="boltz2/batch.npz" ;;
    openfold3) rel="openfold3/batch.npz" ;;
    *) return 1 ;;
  esac
  IFS=:, read -r -a raw <<< "$RESFOLD_CASES"
  for item in "${raw[@]}"; do
    item=${item//[[:space:]]/}
    [[ -n "$item" ]] || continue
    p="$RESFOLD_DATA_DIR/$item/$rel"
    [[ -e "$p" ]] || return 1
    paths+=("$p")
  done
  ((${#paths[@]} > 0)) || return 1
  local IFS=,
  printf '%s\n' "${paths[*]}"
}

run_one_model() {
  local model="$1"
  local explicit_input="$2"
  local out_json="$OUT_DIR/${model}_e2e.json"
  local case_paths="" tmpl="$RESFOLD_INPUT_TEMPLATE"
  local -a cmd=(
    "$PY" benchmarks/run/resfold_e2e.py
    --model "$model"
    --arms "$RESFOLD_ARMS"
    --recycles "$RESFOLD_RECYCLES"
    --steps "$RESFOLD_STEPS"
    --samples "$RESFOLD_SAMPLES"
    --band-rows "$RESFOLD_BAND_ROWS"
    --trimul-band "$RESFOLD_TRIMUL_BAND"
    --device cuda
    --backend "$RESFOLD_BACKEND"
    --out "$out_json"
  )
  if [[ -n "$explicit_input" && -e "$explicit_input" ]]; then
    cmd+=(--input "$explicit_input")
  elif [[ "${RESFOLD_SYNTHETIC:-0}" != "1" ]] && [[ -n "$tmpl" ]] && template_inputs_exist "$tmpl" "$RESFOLD_TOKENS"; then
    cmd+=(--input-template "$tmpl" --tokens "$RESFOLD_TOKENS")
  elif [[ "${RESFOLD_SYNTHETIC:-0}" != "1" ]] && case_paths=$(resolve_case_inputs "$model"); then
    cmd+=(--inputs "$case_paths")
  else
    if [[ -z $tmpl ]]; then
      tmpl=$(default_template_for_model "$model")
    fi
    if [[ "${RESFOLD_SYNTHETIC:-0}" != "1" ]] && template_inputs_exist "$tmpl" "$RESFOLD_TOKENS"; then
      cmd+=(--input-template "$tmpl" --tokens "$RESFOLD_TOKENS")
    else
      cmd+=(--synthetic --tokens "$RESFOLD_TOKENS")
    fi
  fi
  echo "=== Verifying model=$model cases=$RESFOLD_CASES tokens=$RESFOLD_TOKENS -> $out_json ==="
  "${cmd[@]}"
}

if [[ "$RESFOLD_MODEL" == "af3" || "$RESFOLD_MODEL" == "all" ]]; then
  run_one_model af3 "${RESFOLD_AF3_INPUT:-}"
fi
if [[ "$RESFOLD_MODEL" == "boltz2" || "$RESFOLD_MODEL" == "all" ]]; then
  run_one_model boltz2 "${RESFOLD_BOLTZ2_INPUT:-}"
fi
if [[ "$RESFOLD_MODEL" == "openfold3" || "$RESFOLD_MODEL" == "all" ]]; then
  run_one_model openfold3 "${RESFOLD_OF3_INPUT:-}"
fi

echo "=== Completed ResFold E2E Verification ($OUT_DIR) ==="
