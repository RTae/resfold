#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for ResFold multi-length memory, compute-time, and E2E accuracy benchmarks.
#
# Submit after owner approval (replace LOG/OUT paths or override via BENCH_* env vars; pass BENCH_CASES before sbatch
# because Slurm's --export=ALL,... splits values on commas):
#
# 1) Single RTX PRO 6000 96 GB fold stage (pro6000-any picks whichever Slurm card 38:00.0 or 16:00.0 is free; use pro6000 only for exclusive 2-card reserve; set BENCH_MIN_FREE_RAM_GIB on shared fuse3 before >=8k runs):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'BENCH_CASES=2k_30gd,4k_10fd,8k_8vb4,12k_9r9h sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-bench-fold -o /mnt/fuse4_data/tae/measure/logs/resfold-bench-fold-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,BENCH_STAGE=fold,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_MIN_FREE_RAM_GIB=160,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-bench-af3-pro6000 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
#
# 2) Single RTX PRO 6000 pinned explicitly to 38:00.0 when 16:00.0 is already held (pro6000-one; or pro6000-16 for 16:00.0):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-bench -o /mnt/fuse4_data/tae/measure/logs/resfold-bench-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-bench-af3-pro6000 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
#
# 3) Chained 0-GPU CPU score + plot stage (bioir-0.2.2 + CCP4 monlib on fuse1 after fold completes):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=16 --mem=64G --dependency=afterok:<FOLD_JOB_ID> -t 01:00:00 -J resfold-bench-score -o /mnt/fuse4_data/tae/measure/logs/resfold-bench-score-%j.log --export=ALL,BENCH_STAGE=score,BENCH_SCORE_WORKERS=8,BENCH_PLOT=1,PY=/mnt/fuse4_data/tae/venvs/bench_v2/bioir-0.2.2/bin/python,BENCH_MONLIB=/mnt/fuse4_data/tae/data/ccp4_monlib,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-bench-af3-pro6000 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
BENCH_STAGE="${BENCH_STAGE:-all}"
BENCH_BACKEND="${BENCH_BACKEND:-triton}"
case "$BENCH_STAGE" in
  fold|score|plot|all) ;;
  *) echo "ERROR: invalid BENCH_STAGE='$BENCH_STAGE' (expected fold, score, plot, or all)" >&2; exit 2 ;;
esac

if [[ "$BENCH_STAGE" == fold || "$BENCH_STAGE" == all ]]; then
  export BACKEND="$BENCH_BACKEND"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
else
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ -d /mnt/fuse4_data/tae ]] && [[ "$BENCH_BACKEND" == "cute" || "${RESFOLD_BACKEND:-}" == "cute" ]]; then
    export PY="${PY:-/mnt/fuse4_data/tae/venvs/streamfold-cute020-py312-20261028/bin/python}"
  else
    export PY="${PY:-/home/tae/boltz-cp/.venv/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  cd "$SF_REPO"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/resfold-bench}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$SF_DATA/measure/logs"

RUN_TAG="${BENCH_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${BENCH_OUT_DIR:-$SF_DATA/measure/runs/resfold-bench-$RUN_TAG}"
mkdir -p "$OUT_DIR"

BENCH_MODELS="${BENCH_MODELS:-af3,boltz2,openfold3}"
BENCH_ARMS="${BENCH_ARMS:-control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed}"
BENCH_DATA_DIR="${BENCH_DATA_DIR:-/home/tae/protein-sequence-input-data}"
BENCH_SEEDS="${BENCH_SEEDS:-1}"
BENCH_WARMUP="${BENCH_WARMUP:-0}"
BENCH_REPEATS="${BENCH_REPEATS:-1}"
BENCH_BAND_ROWS="${BENCH_BAND_ROWS:-64}"
BENCH_TRIMUL_BAND="${BENCH_TRIMUL_BAND:-256}"
BENCH_CELL_TIMEOUT_S="${BENCH_CELL_TIMEOUT_S:-7200}"
BENCH_RESUME="${BENCH_RESUME:-1}"
BENCH_USALIGN="${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
BENCH_SCORE_WORKERS="${BENCH_SCORE_WORKERS:-1}"
BENCH_PLOT="${BENCH_PLOT:-1}"
BENCH_MIN_FREE_RAM_GIB="${BENCH_MIN_FREE_RAM_GIB:-0}"

snapshot_node() {
  local tag="$1"
  local out_file="$OUT_DIR/node_snapshot_${tag}.txt"
  {
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "job_id=${SLURM_JOB_ID:-local} node=${SLURM_NODELIST:-$(hostname)} card_bus=${SF_CARD_BUS:-unset}"
    if [[ -r /proc/meminfo ]]; then
      echo "--- meminfo ---"
      grep -E '^(MemTotal|MemFree|MemAvailable):' /proc/meminfo || true
    fi
    if [[ -n "${SLURM_NODELIST:-}" ]] && command -v squeue >/dev/null 2>&1; then
      echo "--- squeue ---"
      squeue -a -h -w "$SLURM_NODELIST" -o "%i %P %j %u %T %M %b %R" || true
      echo "--- scontrol ---"
      scontrol show node "$SLURM_NODELIST" -d | grep -E "State=|Gres=|GresUsed=|AllocTRES=|FreeMem=" || true
    fi
    if [[ "$BENCH_STAGE" == fold || "$BENCH_STAGE" == all ]] && command -v nvidia-smi >/dev/null 2>&1; then
      echo "--- nvidia-smi ---"
      nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
    fi
  } > "$out_file"
}

snapshot_node start
trap 'snapshot_node end' EXIT

if [[ -r /proc/meminfo ]]; then
  HOST_MEM_AVAIL_GIB=$(awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)
  echo "Host MemAvailable: ${HOST_MEM_AVAIL_GIB} GiB"
  if [[ "$BENCH_STAGE" == fold || "$BENCH_STAGE" == all ]] && awk -v req="$BENCH_MIN_FREE_RAM_GIB" -v avail="$HOST_MEM_AVAIL_GIB" 'BEGIN { exit !(req + 0 > 0 && avail + 0 < req + 0) }'; then
    echo "ERROR: Host MemAvailable=${HOST_MEM_AVAIL_GIB} GiB < BENCH_MIN_FREE_RAM_GIB=${BENCH_MIN_FREE_RAM_GIB} GiB on ${SLURM_NODELIST:-$(hostname)}" >&2
    exit 3
  fi
fi

echo "=== ResFold Benchmark ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$SF_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Stage: $BENCH_STAGE  Models: $BENCH_MODELS  Arms: $BENCH_ARMS"
echo "Data: $BENCH_DATA_DIR  Out: $OUT_DIR"

if [[ "$BENCH_STAGE" != "plot" ]]; then
  ARGS=(
    --prepared-dir "$BENCH_DATA_DIR"
    --models "$BENCH_MODELS"
    --arms "$BENCH_ARMS"
    --stage "$BENCH_STAGE"
    --seeds "$BENCH_SEEDS"
    --warmup "$BENCH_WARMUP"
    --repeats "$BENCH_REPEATS"
    --band-rows "$BENCH_BAND_ROWS"
    --trimul-band "$BENCH_TRIMUL_BAND"
    --backend "$BENCH_BACKEND"
    --cell-timeout-s "$BENCH_CELL_TIMEOUT_S"
    --usalign "$BENCH_USALIGN"
    --score-workers "$BENCH_SCORE_WORKERS"
    --out "$OUT_DIR"
  )
  if [[ "$BENCH_STAGE" == score ]]; then
    ARGS+=(--device cpu)
  else
    ARGS+=(--device cuda)
  fi
  [[ -z "${BENCH_CASES:-}" ]] || ARGS+=(--cases "$BENCH_CASES")
  [[ -z "${BENCH_RECYCLES:-}" ]] || ARGS+=(--recycles "$BENCH_RECYCLES")
  [[ -z "${BENCH_STEPS:-}" ]] || ARGS+=(--steps "$BENCH_STEPS")
  [[ -z "${BENCH_SAMPLES:-}" ]] || ARGS+=(--samples "$BENCH_SAMPLES")
  [[ -z "${BENCH_MONLIB:-}" ]] || ARGS+=(--monlib "$BENCH_MONLIB")
  [[ -z "${BENCH_R_CUT:-}" ]] || ARGS+=(--r-cut "$BENCH_R_CUT")
  [[ -z "${BENCH_SIGMA_CUT:-}" ]] || ARGS+=(--sigma-cut "$BENCH_SIGMA_CUT")
  [[ -z "${BENCH_RES_KEEP_FRAC:-}" ]] || ARGS+=(--res-keep-frac "$BENCH_RES_KEEP_FRAC")
  [[ -z "${BENCH_TIER_INT4_FRAC:-}" ]] || ARGS+=(--tier-int4-frac "$BENCH_TIER_INT4_FRAC")
  [[ -z "${BENCH_TIER_U2_3D_FRAC:-}" ]] || ARGS+=(--tier-u2-3d-frac "$BENCH_TIER_U2_3D_FRAC")
  [[ "$BENCH_RESUME" != "1" ]] || ARGS+=(--resume)
  [[ "${BENCH_STOP_AFTER_OOM:-0}" != "1" ]] || ARGS+=(--stop-after-oom)
  [[ "${BENCH_WRITE_STRUCTURES:-1}" != "0" ]] || ARGS+=(--no-write-structures)
  [[ "${BENCH_NO_COMM_EVENTS:-0}" != "1" ]] || ARGS+=(--no-comm-events)
  [[ "${BENCH_NO_SCORE_CACHE:-0}" != "1" ]] || ARGS+=(--no-score-cache)
  [[ "${BENCH_TRACE_TIMELINE:-0}" != "1" ]] || ARGS+=(--trace-timeline)
  [[ -z "${BENCH_TRACE_INTERVAL_S:-}" ]] || ARGS+=(--trace-interval-s "$BENCH_TRACE_INTERVAL_S")

  "$PY" "$SF_REPO/benchmarks/run/resfold_benchmark.py" "${ARGS[@]}"
fi

if [[ "$BENCH_STAGE" == "plot" || ( ( "$BENCH_STAGE" == "all" || "$BENCH_STAGE" == "score" ) && "$BENCH_PLOT" == "1" ) ]]; then
  SUMMARY_JSON="$OUT_DIR/summary/benchmark_summary.json"
  if [[ -f "$SUMMARY_JSON" ]]; then
    if "$PY" -c "import matplotlib" 2>/dev/null; then
      PLOT_ARGS=(--summary "$SUMMARY_JSON" --out-dir "$OUT_DIR/figures")
      [[ -z "${BENCH_OFFICIAL_SUMMARY:-}" ]] || PLOT_ARGS+=(--official-summary "$BENCH_OFFICIAL_SUMMARY")
      [[ -z "${BENCH_VRAM_GIB:-}" ]] || PLOT_ARGS+=(--vram-gib "$BENCH_VRAM_GIB")
      "$PY" "$SF_REPO/benchmarks/figures/plot_resfold_benchmark.py" "${PLOT_ARGS[@]}"
    else
      echo "Skipping plots: matplotlib unavailable in $PY"
    fi
  else
    echo "warning: skipping plot because $SUMMARY_JSON does not exist" >&2
  fi
fi

echo "=== Completed ResFold Benchmark ($OUT_DIR) ==="
