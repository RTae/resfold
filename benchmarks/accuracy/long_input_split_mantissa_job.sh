#!/bin/bash
# Guarded Slurm runner for the Long-Input Peak Memory & Speed Scaling Benchmark (2k, 4k, 8k, 10k)
# covering Part A (Trunk Z real AF3 Pairformer block) and Part B (Diffusion L real Model.sample_diffusion).
#
# Submit exclusive card-of-record run on fuse3 RTX PRO 6000 (38:00.0 via node_cards.py):
#   sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=32 --mem=260G --open-mode=append \
#     --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 \
#     --job-name=long-split-scale --time=02:30:00 \
#     --output=/mnt/fuse4_data/tae/run/long_input_split_mantissa/slurm-%j.out \
#     /home/tae/boltz-cp/benchmarks/accuracy/long_input_split_mantissa_job.sh
set -euo pipefail

REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
OUT_DIR="${OUT_DIR:-/mnt/fuse4_data/tae/run/long_input_split_mantissa}"
PART="${PART:-all}"
TARGETS="${TARGETS:-2k,4k,8k,10k}"
TRUNK_REPEATS="${TRUNK_REPEATS:-3}"
NUM_RECYCLES="${NUM_RECYCLES:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
NUM_STEPS="${NUM_STEPS:-200}"
JOB_ID="${SLURM_JOB_ID:-local}"

mkdir -p \
  "$OUT_DIR" \
  "$OUT_DIR/.scratch/tmp" \
  "$OUT_DIR/.scratch/xdg" \
  "$OUT_DIR/.scratch/cuda" \
  "$OUT_DIR/.scratch/inductor" \
  "$OUT_DIR/.scratch/triton"

export TMPDIR="$OUT_DIR/.scratch/tmp"
export XDG_CACHE_HOME="$OUT_DIR/.scratch/xdg"
export CUDA_CACHE_PATH="$OUT_DIR/.scratch/cuda"
export TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/.scratch/inductor"
export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "$REPO"
export SF_SPACK_CUDA="${SF_SPACK_CUDA:-cuda@12.9.0}"
source "$REPO/benchmarks/cluster/gpu_env.sh"
# Keep Triton cache under this job's scratch directory off /home.
export TRITON_CACHE_DIR="$OUT_DIR/.scratch/triton"

COMMIT="$(git -C "$REPO" rev-parse --short=9 HEAD)"
echo "=== long_input_split_mantissa job=$JOB_ID part=$PART targets=$TARGETS repeats=$TRUNK_REPEATS recycles=$NUM_RECYCLES samples=$NUM_SAMPLES steps=$NUM_STEPS commit=$COMMIT host=$(hostname -s) cpus=${SLURM_CPUS_PER_TASK:-unset} bus=${SF_CARD_BUS:-unset} ==="
nvidia-smi --query-gpu=pci.bus_id,name,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.sm,power.draw --format=csv,noheader

"$PY" -B "$REPO/benchmarks/accuracy/long_input_split_mantissa_bench.py" \
  --mode run \
  --part "$PART" \
  --targets "$TARGETS" \
  --trunk-repeats "$TRUNK_REPEATS" \
  --num-recycles "$NUM_RECYCLES" \
  --num-samples "$NUM_SAMPLES" \
  --num-steps "$NUM_STEPS" \
  --out-json "$OUT_DIR/long_input_split_mantissa_${JOB_ID}.json"

echo "=== long_input_split_mantissa DONE job=$JOB_ID ==="
