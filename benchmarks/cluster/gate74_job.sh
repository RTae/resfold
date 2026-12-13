#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 74 (Precision-Grouped NVFP4 Compute & Tiered Storage Gate).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Quick GPU self-check (--stage check):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:15:00 -J rf-gate74-chk -o /mnt/fuse4_data/tae/measure/logs/rf-gate74-chk-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G74_STAGE=check,G74_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate74_nvfp4_unlock /home/tae/resfold/benchmarks/cluster/gate74_job.sh'
#
# 2) Stage A (--stage l2: Tests 1 + 3 across 30 canonical cells, ~10-12 min, 0.20 central GPU-h):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:45:00 -J rf-gate74-l2 -o /mnt/fuse4_data/tae/measure/logs/rf-gate74-l2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G74_STAGE=l2,G74_CASES=2k_30gd+4k_10fd,G74_MODELS=af3+boltz2,G74_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate74_nvfp4_unlock /home/tae/resfold/benchmarks/cluster/gate74_job.sh'
#
# 3) Stage B (--stage l3: Test 2 10 folds + bioir-0.2.2 CPU scoring, ~2.2 h, 2.20 central GPU-h; ONLY after Stage A approval):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 04:00:00 -J rf-gate74-l3 -o /mnt/fuse4_data/tae/measure/logs/rf-gate74-l3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G74_STAGE=l3,G74_CASES=2k_30gd,G74_MODELS=af3+boltz2,G74_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate74_nvfp4_unlock /home/tae/resfold/benchmarks/cluster/gate74_job.sh'
#
# 4) Optional 0-GPU standalone CPU re-scoring under bioir-0.2.2 (--stage score, gemmi/CCP4 MonLib + DockQ + USalign):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 00:45:00 -J rf-gate74-score -o /mnt/fuse4_data/tae/measure/logs/rf-gate74-score-%j.log --open-mode=append --export=ALL,G74_STAGE=score,G74_CASES=2k_30gd,G74_MODELS=af3+boltz2,G74_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate74_nvfp4_unlock /home/tae/resfold/benchmarks/cluster/gate74_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G74_STAGE="${G74_STAGE:-l2}"
case "$G74_STAGE" in
  check|t1|t3|l2|t2|l3|score|all) ;;
  *) echo "ERROR: invalid G74_STAGE='$G74_STAGE' (expected check, t1, t3, l2, t2, l3, score, or all)" >&2; exit 2 ;;
esac

if [[ "$G74_STAGE" == "score" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G74_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G74_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate74}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate74}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G74_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G74_OUT_DIR:-$SF_DATA/measure/runs/gate74_${G74_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G74_CASES="${G74_CASES:-2k_30gd+4k_10fd}"
G74_MODELS="${G74_MODELS:-af3+boltz2}"
G74_SEED="${G74_SEED:-1}"

echo "=== ResFold Gate 74 Precision-Grouped NVFP4 Unlock Gate ($G74_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G74_STAGE" != "score" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
SCORE_PY="${G74_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
echo "Stage: $G74_STAGE  Models: ${G74_MODELS//+/,}  Cases: ${G74_CASES//+/,}  Seed: $G74_SEED  Py: $PY  ScorePy: $SCORE_PY  Out: $OUT_DIR"

DEVICE_ARG="${G74_DEVICE:-cuda}"
if [[ "$G74_STAGE" == "score" ]]; then
  DEVICE_ARG="cpu"
fi

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate74_precision_grouped_nvfp4_gate.py"
  --stage "$G74_STAGE"
  --prepared-dir "${G74_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --cases "${G74_CASES//+/,}"
  --models "${G74_MODELS//+/,}"
  --seed "$G74_SEED"
  --probe-recycle "${G74_PROBE_RECYCLE:-1}"
  --sample-rows "${G74_SAMPLE_ROWS:-24}"
  --band-rows "${G74_BAND_ROWS:-64}"
  --trimul-band "${G74_TRIMUL_BAND:-256}"
  --chunk-rows "${G74_CHUNK_ROWS:-128}"
  --backend "${G74_BACKEND:-triton}"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G74_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G74_SCORE_WORKERS:-1}"
  --tiered-group-h-frac "${G74_TIERED_H_FRAC:-0.10}"
  --resume
  --out "$OUT_DIR"
)

if [[ "$G74_STAGE" == "all" || "$G74_STAGE" == "l3" ]]; then
  if [[ -x "$SCORE_PY" ]]; then
    CMD+=(--score-python "$SCORE_PY")
  else
    echo "WARNING: Score Python not executable at $SCORE_PY; scoring will run inline under $PY" >&2
  fi
fi

if [[ -n "${G74_T2_TRIATTN_ARM:-}" ]]; then
  CMD+=(--t2-triattn-arm "$G74_T2_TRIATTN_ARM")
fi
if [[ "${G74_TIERED_STRICT_CAP:-0}" == "1" ]]; then
  CMD+=(--tiered-strict-cap)
fi

DOCKQ_BIN="${G74_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "${G74_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G74_DOCKQ_N_CPU:-1}")
else
  echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
fi

"${CMD[@]}"

echo "=== Completed Gate 74 ($G74_STAGE / $OUT_DIR) ==="
