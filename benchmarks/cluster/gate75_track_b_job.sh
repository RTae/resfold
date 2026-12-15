#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 75 Phase 1 Track B (Blackwell sm_120 Operation Trials).
#
# Submit ONLY after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 0) Step-0 SM120a ISA micro-probe (verifies m16n8k64 scale_vec::4X lane map, cvt.e2m1x2, FP8/INT8 m16n8k32, ~2-5 min, -t 00:15:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:15:00 -J rf-g75-probe -o /mnt/fuse4_data/tae/measure/logs/rf-g75-probe-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_TRIAL=probe,G75_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate75_track_b /home/tae/resfold/benchmarks/cluster/gate75_track_b_job.sh'
#
# 1) Trial B3 (de0_i4_t16_c1 4b+4b BandStream offload, isolated fuse3 pro6000-any, ~14-18 min wall, -t 00:30:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-g75-b3 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-b3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_TRIAL=b3,G75_CASES=4k_10fd+8k_8vb4,G75_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate75_track_b /home/tae/resfold/benchmarks/cluster/gate75_track_b_job.sh'
#
# 2) Trial B1 (DiagTile NVFP4/INT8 TriMul, once gate75_diagtile_trimul_trial.py lands, -t 00:45:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:45:00 -J rf-g75-b1 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-b1-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_TRIAL=b1,G75_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate75_track_b /home/tae/resfold/benchmarks/cluster/gate75_track_b_job.sh'
#
# 3) Trial B2 (DiagTile NVFP4/FP8 TriAttn, once gate75_diagtile_triattn_trial.py lands, -t 00:45:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:45:00 -J rf-g75-b2 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-b2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_TRIAL=b2,G75_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate75_track_b /home/tae/resfold/benchmarks/cluster/gate75_track_b_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G75_TRIAL="${G75_TRIAL:-b3}"
case "$G75_TRIAL" in
  probe|b1|b2|b3) ;;
  *) echo "ERROR: invalid G75_TRIAL='$G75_TRIAL' (expected probe, b1, b2, or b3)" >&2; exit 2 ;;
esac

if [[ -z "${G75_BACKEND:-}" ]]; then
  if [[ "$G75_TRIAL" == "b3" ]]; then
    export BACKEND="triton"
  else
    export BACKEND="cute"
  fi
else
  export BACKEND="$G75_BACKEND"
fi
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
  export SF_CARD="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
fi
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

JOB_TAG="${SLURM_JOB_ID:-local}"
export TMPDIR="${TMPDIR:-$SF_DATA/tmp/g75_track_b_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate75}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G75_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${G75_OUT_DIR:-$SF_DATA/measure/runs/gate75_track_b_${G75_TRIAL}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

NODE_ARG="${SF_NODE:-${SLURMD_NODENAME:-fuse3}}"
CARD_ARG="${SF_CARD:-${SF_CARD_ROLE:-pro6000-any}}"
DATA_DIR="${G75_DATA_DIR:-/home/tae/protein-sequence-input-data}"
WEIGHTS_ARG="${G75_WEIGHTS:-${STREAMFOLD_AF3_WEIGHTS:-}}"

echo "=== ResFold Gate 75 Phase 1 Track B ($G75_TRIAL / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-$NODE_ARG}  Job: $JOB_TAG"
echo "Commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown) ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "CardRole: $CARD_ARG  CardBus: ${SF_CARD_BUS:-unset}  TMPDIR: $TMPDIR"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Py: $PY  DataDir: $DATA_DIR  Weights: ${WEIGHTS_ARG:-auto}  Out: $OUT_DIR"

case "$G75_TRIAL" in
  probe)
    SCRIPT="$REPO/benchmarks/kernels/_gate75_sm120a_ext.py"
    OUT_JSON="$OUT_DIR/gate75_sm120a_isa_probe_${RUN_TAG}.json"
    echo "OutJSON: $OUT_JSON"
    "$PY" -u "$SCRIPT" \
      --probe \
      --node "$NODE_ARG" \
      --card "$CARD_ARG" \
      --out "$OUT_JSON"
    ;;
  b3)
    SCRIPT="$REPO/benchmarks/kernels/gate75_de0_pair_offload_trial.py"
    G75_CASES="${G75_CASES:-4k_10fd+8k_8vb4}"
    OUT_JSON="$OUT_DIR/gate75_b3_de0_pair_offload_${RUN_TAG}.json"
    CMD=(
      "$PY" -u "$SCRIPT"
      --node "$NODE_ARG"
      --card "$CARD_ARG"
      --cases "${G75_CASES//+/,}"
      --band-rows "${G75_BAND_ROWS:-256}"
      --stretch-seconds "${G75_STRETCH_SECONDS:-30.0}"
      --warmup "${G75_WARMUP:-3}"
      --min-repeats "${G75_MIN_REPEATS:-11}"
      --precheck-timeout "${G75_PRECHECK_TIMEOUT:-120}"
      --prepared-dir "$DATA_DIR"
      --device cuda
      --out "$OUT_JSON"
    )
    if [[ -n "$WEIGHTS_ARG" ]]; then
      CMD+=(--weights "$WEIGHTS_ARG")
    fi
    if [[ "${G75_SYNTHETIC_CHECK:-0}" == "1" ]]; then
      CMD+=(--synthetic-check)
    fi
    echo "Cases: ${G75_CASES//+/,}  BandRows: ${G75_BAND_ROWS:-256}  StretchS: ${G75_STRETCH_SECONDS:-30.0}  OutJSON: $OUT_JSON"
    "${CMD[@]}"
    ;;
  b1)
    SCRIPT="$REPO/benchmarks/kernels/gate75_diagtile_trimul_trial.py"
    if [[ ! -f "$SCRIPT" ]]; then
      echo "ERROR: Trial B1 script not yet implemented at $SCRIPT" >&2
      exit 2
    fi
    OUT_JSON="$OUT_DIR/gate75_b1_diagtile_trimul_${RUN_TAG}.json"
    CMD=(
      "$PY" -u "$SCRIPT"
      --node "$NODE_ARG"
      --card "$CARD_ARG"
      --prepared-dir "$DATA_DIR"
      --out "$OUT_JSON"
    )
    if [[ -n "${G75_CASES:-}" ]]; then
      CMD+=(--cases "${G75_CASES//+/,}")
    fi
    if [[ -n "${G75_ARMS:-}" ]]; then
      CMD+=(--arms "${G75_ARMS//+/,}")
    fi
    if [[ -n "${G75_ORIENTATIONS:-}" ]]; then
      CMD+=(--orientations "${G75_ORIENTATIONS//+/,}")
    fi
    if [[ -n "${G75_STRETCH_SECONDS:-}" ]]; then
      CMD+=(--stretch-seconds "$G75_STRETCH_SECONDS")
    fi
    if [[ -n "${G75_MIN_REPEATS:-}" ]]; then
      CMD+=(--min-repeats "$G75_MIN_REPEATS")
    fi
    if [[ -n "${G75_WARMUP:-}" ]]; then
      CMD+=(--warmup "$G75_WARMUP")
    fi
    if [[ -n "$WEIGHTS_ARG" ]]; then
      CMD+=(--weights "$WEIGHTS_ARG")
    fi
    echo "OutJSON: $OUT_JSON"
    "${CMD[@]}"
    ;;
  b2)
    SCRIPT="$REPO/benchmarks/kernels/gate75_diagtile_triattn_trial.py"
    if [[ ! -f "$SCRIPT" ]]; then
      echo "ERROR: Trial B2 script not yet implemented at $SCRIPT" >&2
      exit 2
    fi
    OUT_JSON="$OUT_DIR/gate75_b2_diagtile_triattn_${RUN_TAG}.json"
    CMD=(
      "$PY" -u "$SCRIPT"
      --node "$NODE_ARG"
      --card "$CARD_ARG"
      --prepared-dir "$DATA_DIR"
      --out "$OUT_JSON"
    )
    if [[ -n "${G75_CASES:-}" ]]; then
      CMD+=(--cases "${G75_CASES//+/,}")
    fi
    if [[ -n "${G75_ARMS:-}" ]]; then
      CMD+=(--arms "${G75_ARMS//+/,}")
    fi
    if [[ -n "${G75_ORIENTATIONS:-}" ]]; then
      CMD+=(--orientations "${G75_ORIENTATIONS//+/,}")
    fi
    if [[ -n "${G75_STRETCH_SECONDS:-}" ]]; then
      CMD+=(--stretch-seconds "$G75_STRETCH_SECONDS")
    fi
    if [[ -n "${G75_MIN_REPEATS:-}" ]]; then
      CMD+=(--min-repeats "$G75_MIN_REPEATS")
    fi
    if [[ -n "${G75_WARMUP:-}" ]]; then
      CMD+=(--warmup "$G75_WARMUP")
    fi
    if [[ -n "$WEIGHTS_ARG" ]]; then
      CMD+=(--weights "$WEIGHTS_ARG")
    fi
    echo "OutJSON: $OUT_JSON"
    "${CMD[@]}"
    ;;
esac

echo "=== Completed Gate 75 Track B ($G75_TRIAL / $OUT_DIR) ==="
