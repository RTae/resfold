#!/usr/bin/env bash
# Ready-to-submit Slurm job for paired CuTe vs Triton profiling & real AF3 E2E check on fuse3 (or fuse1).
#
# Generate sbatch prefix locally (never run python on login node fuse0):
#   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 180G
# Submit after owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --mem=180G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 -J cute-profile-ab -t 00:45:00 -o /mnt/fuse4_data/tae/measure/logs/cute-profile-ab-%j.log /home/tae/resfold/benchmarks/cluster/cute_profile_ab_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
# Force CuTe venv (CUTLASS DSL 4.5.2 + Triton + CUDA 13) so both backends share one environment.
export BACKEND=cute
source "$REPO/benchmarks/cluster/gpu_env.sh"

export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp}"
mkdir -p "$CUDA_CACHE_PATH" "$TMPDIR" "$SF_DATA/measure/logs"

RUN_TAG="${CUTE_PROFILE_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${CUTE_PROFILE_OUT_DIR:-$SF_DATA/measure/runs/cute-profile-ab-$RUN_TAG}"
mkdir -p "$OUT_DIR"

INPUT_BATCH="${CUTE_PROFILE_INPUT:-}"
if [[ -z "$INPUT_BATCH" ]]; then
  if [[ -f /home/tae/protein-sequence-input-data/2k_30gd/af3_batch.pkl.zst ]]; then
    INPUT_BATCH=/home/tae/protein-sequence-input-data/2k_30gd/af3_batch.pkl.zst
  else
    INPUT_BATCH="$SF_DATA/bench_v2/tier1_inputs_20261002/query_only_official_n2048_c0f97eda2f1f.pkl.zst"
  fi
fi

echo "=== Paired CuTe vs Triton Profile + E2E ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$SF_REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Card bus: ${SF_CARD_BUS:-unset}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Input: $INPUT_BATCH  Out: $OUT_DIR"

echo "=== [1/3] 0-GPU Symbol & Helper Check ==="
"$PY" benchmarks/kernels/cute_profile_ab.py --stage check

if [[ "${RUN_TRIAL:-0}" == "1" ]]; then
  echo "=== [Trial] Kernel Parity & Band Bit-Identity Check ==="
  "$PY" benchmarks/kernels/cute_sm120_trial.py --stage trial --out "$OUT_DIR/trial_report.json"
fi

if [[ "${RUN_PARITY:-1}" == "1" ]]; then
  echo "=== [Parity] Real-Weights N=2560 Op / Block-0 / Trunk / Diffusion Parity ==="
  "$PY" benchmarks/kernels/cute_profile_ab.py \
    --stage parity \
    --input "$INPUT_BATCH" \
    --arm "${CUTE_PROFILE_ARM:-resfold_mxfp8_u2_pruned}" \
    --recycles "${CUTE_PROFILE_RECYCLES:-0}" \
    --steps "${CUTE_PROFILE_STEPS:-3}" \
    --samples "${CUTE_PROFILE_SAMPLES:-1}" \
    --band-rows "${CUTE_PROFILE_BAND_ROWS:-64}" \
    --trimul-band "${CUTE_PROFILE_TRIMUL_BAND:-256}" \
    --seed "${CUTE_PROFILE_SEED:-1}" \
    --out "$OUT_DIR/parity_report.json"
fi

echo "=== [2/3] Realistic AF3 N=2048 Ops + CUPTI Host/GPU Breakdown ==="
"$PY" benchmarks/kernels/cute_profile_ab.py \
  --stage ops \
  --warmup "${CUTE_PROFILE_WARMUP:-2}" \
  --repeats "${CUTE_PROFILE_REPEATS:-11}" \
  --prof-iters "${CUTE_PROFILE_PROF_ITERS:-5}" \
  --out "$OUT_DIR/ops_profile.json"

echo "=== [3/3] Real AF3 E2E (Triton vs CuTe) + Block-0 CUPTI Trace ==="
"$PY" benchmarks/kernels/cute_profile_ab.py \
  --stage e2e \
  --input "$INPUT_BATCH" \
  --arm "${CUTE_PROFILE_ARM:-resfold_mxfp8_u2_pruned}" \
  --recycles "${CUTE_PROFILE_RECYCLES:-0}" \
  --steps "${CUTE_PROFILE_STEPS:-3}" \
  --samples "${CUTE_PROFILE_SAMPLES:-1}" \
  --band-rows "${CUTE_PROFILE_BAND_ROWS:-64}" \
  --trimul-band "${CUTE_PROFILE_TRIMUL_BAND:-256}" \
  --seed "${CUTE_PROFILE_SEED:-1}" \
  --out "$OUT_DIR/e2e_profile.json"

echo "=== Finished Paired CuTe vs Triton Profile ($OUT_DIR) ==="
