#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for ResFold Host-GPU communication profiling (Trunk Z & Diffusion L).
#
# Submit only after owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=400G -t 01:00:00 -J resfold-comm -o /mnt/fuse4_data/tae/measure/logs/resfold-comm-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any /home/tae/resfold/benchmarks/cluster/resfold_comm_bench_job.sh'
#
# Optional: set COMM_NSYS=1 to capture a short Nsight Systems timeline on N=4096 after the main timing run.

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${COMM_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/resfold-comm}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$SF_DATA/measure/logs"

RUN_TAG="${COMM_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${COMM_OUT_DIR:-$SF_DATA/measure/runs/resfold-comm-$RUN_TAG}"
mkdir -p "$OUT_DIR"

TOKENS="${COMM_TOKENS:-2048 4096 8192 10240}"
PARTS="${COMM_PARTS:-pcie,trunk,diffusion}"
WARMUP="${COMM_WARMUP:-1}"
REPEATS="${COMM_REPEATS:-3}"

echo "commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) card=${SF_CARD_BUS:-unset} tokens=$TOKENS out=$OUT_DIR"

read -r -a TOK_ARR <<< "$TOKENS"
OUT_JSON="$OUT_DIR/resfold_comm_bench.json"
OUT_CSV="$OUT_DIR/resfold_comm_bench.csv"
FIG_DIR="$OUT_DIR/figures"

"$PY" "$REPO/benchmarks/kernels/resfold_comm_bench.py" \
  --tokens "${TOK_ARR[@]}" \
  --parts "$PARTS" \
  --warmup "$WARMUP" \
  --repeats "$REPEATS" \
  --backend "$BACKEND" \
  --out-json "$OUT_JSON" \
  --out-csv "$OUT_CSV"

if "$PY" -c "import matplotlib" >/dev/null 2>&1; then
  "$PY" "$REPO/benchmarks/figures/plot_comm_profile.py" \
    --data "$OUT_JSON" \
    --out-dir "$FIG_DIR"
else
  echo "note: matplotlib not installed in $PY; skipping plot_comm_profile.py (render locally from $OUT_JSON)"
fi

if [[ "${COMM_NSYS:-0}" == "1" ]] && command -v nsys >/dev/null 2>&1; then
  NSYS_OUT="$OUT_DIR/resfold_comm_4096"
  nsys profile -o "$NSYS_OUT" --force-overwrite=true --trace=cuda,nvtx,osrt \
    "$PY" "$REPO/benchmarks/kernels/resfold_comm_bench.py" \
      --tokens 4096 --parts trunk,diffusion \
      --trunk-arms mxfp8_i4lo,bf16_offload \
      --diff-arms u2max_3d,bf16_offload \
      --warmup 1 --repeats 1 --backend "$BACKEND"
fi
