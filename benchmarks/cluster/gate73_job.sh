#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 73 (DiagExcised Blackwell NVFP4 Co-Design Overnight Scientific Proof).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Quick GPU self-check (--stage check):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:15:00 -J rf-gate73-chk -o /mnt/fuse4_data/tae/measure/logs/rf-gate73-chk-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G73_STAGE=check,G73_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate73_codesign /home/tae/resfold/benchmarks/cluster/gate73_job.sh'
#
# 2) Full overnight proof (--stage all: P1 -> P2 -> P3-A -> P3-B E2E + bioir-0.2.2 CPU scoring, resumable):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 06:00:00 -J rf-gate73-all -o /mnt/fuse4_data/tae/measure/logs/rf-gate73-all-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G73_STAGE=all,G73_CASES=2k_30gd+4k_10fd,G73_MODELS=af3+boltz2,G73_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate73_codesign /home/tae/resfold/benchmarks/cluster/gate73_job.sh'
#
# 3) Standalone 0-GPU CPU re-scoring under bioir-0.2.2 (--stage score, gemmi/CCP4 MonLib + DockQ + USalign):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 00:45:00 -J rf-gate73-score -o /mnt/fuse4_data/tae/measure/logs/rf-gate73-score-%j.log --open-mode=append --export=ALL,G73_STAGE=score,G73_CASES=2k_30gd,G73_MODELS=af3+boltz2,G73_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate73_codesign /home/tae/resfold/benchmarks/cluster/gate73_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G73_STAGE="${G73_STAGE:-all}"
case "$G73_STAGE" in
  check|p1|p2|p3|score|all) ;;
  *) echo "ERROR: invalid G73_STAGE='$G73_STAGE' (expected check, p1, p2, p3, score, or all)" >&2; exit 2 ;;
esac

if [[ "$G73_STAGE" == "score" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  export PY="${G73_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G73_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate73}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate73}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G73_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G73_OUT_DIR:-$SF_DATA/measure/runs/gate73_${G73_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G73_CASES="${G73_CASES:-2k_30gd+4k_10fd}"
G73_MODELS="${G73_MODELS:-af3+boltz2}"
G73_SEED="${G73_SEED:-1}"

echo "=== ResFold Gate 73 DiagExcised NVFP4 Co-Design Proof ($G73_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G73_STAGE" != "score" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
SCORE_PY="${G73_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
echo "Stage: $G73_STAGE  Models: ${G73_MODELS//+/,}  Cases: ${G73_CASES//+/,}  Seed: $G73_SEED  Py: $PY  ScorePy: $SCORE_PY  Out: $OUT_DIR"

DEVICE_ARG="${G73_DEVICE:-cuda}"
if [[ "$G73_STAGE" == "score" ]]; then
  DEVICE_ARG="cpu"
fi

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate73_nvfp4_codesign_proof.py"
  --stage "$G73_STAGE"
  --prepared-dir "${G73_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --cases "${G73_CASES//+/,}"
  --models "${G73_MODELS//+/,}"
  --seed "$G73_SEED"
  --probe-recycle "${G73_PROBE_RECYCLE:-1}"
  --sample-rows "${G73_SAMPLE_ROWS:-24}"
  --band-rows "${G73_BAND_ROWS:-64}"
  --trimul-band "${G73_TRIMUL_BAND:-256}"
  --chunk-rows "${G73_CHUNK_ROWS:-128}"
  --backend "${G73_BACKEND:-triton}"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G73_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G73_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ "$G73_STAGE" == "all" || "$G73_STAGE" == "p3" ]]; then
  if [[ -x "$SCORE_PY" ]]; then
    CMD+=(--score-python "$SCORE_PY")
  else
    echo "WARNING: Score Python not executable at $SCORE_PY; scoring will run inline under $PY" >&2
  fi
fi

if [[ -n "${G73_P3_POLICY:-}" ]]; then
  CMD+=(--p3-policy "$G73_P3_POLICY")
fi
if [[ -n "${G73_P3_P_STAR:-}" ]]; then
  CMD+=(--p3-p-star "$G73_P3_P_STAR")
fi
if [[ -n "${G73_P3_TRIATTN_MODE:-}" ]]; then
  CMD+=(--p3-triattn-mode "$G73_P3_TRIATTN_MODE")
fi

DOCKQ_BIN="${G73_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "${G73_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G73_DOCKQ_N_CPU:-1}")
else
  echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
fi

"${CMD[@]}"

echo "=== Completed Gate 73 ($G73_STAGE / $OUT_DIR) ==="
