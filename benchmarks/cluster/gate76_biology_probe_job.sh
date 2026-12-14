#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 76 (AF3-Native Biological & Geometric 4-Bit Error Anatomy + Causal Study).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Quick GPU smoke check (--stage check):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=96G -t 00:20:00 -J rf-gate76-chk -o /mnt/fuse4_data/tae/measure/logs/rf-gate76-chk-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G76_STAGE=check,G76_MODELS=af3,G76_CAUSAL_CASES=2k_30gd,G76_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate76_biology_probe /home/tae/resfold/benchmarks/cluster/gate76_biology_probe_job.sh'
#
# 2) Stage 1 + Stage 2a (--stage all: anatomy on 2k_30gd+4k_10fd + 18-arm causal replay on 2k_30gd, ~15-30 min):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 01:30:00 -J rf-gate76-all -o /mnt/fuse4_data/tae/measure/logs/rf-gate76-all-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G76_STAGE=all,G76_MODELS=af3,G76_CASES=2k_30gd+4k_10fd,G76_CAUSAL_CASES=2k_30gd,G76_SCOPES=z_storage+compute_nvfp4,G76_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate76_biology_probe /home/tae/resfold/benchmarks/cluster/gate76_biology_probe_job.sh'
#
# 3) Stage 2b (--stage l3: full 5x200 E2E diffusion + bioir-0.2.2 USalign/DockQ/CCP4 scoring; ONLY after Stage 2a approval):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:00:00 -J rf-gate76-l3 -o /mnt/fuse4_data/tae/measure/logs/rf-gate76-l3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G76_STAGE=l3,G76_MODELS=af3,G76_CAUSAL_CASES=2k_30gd,G76_SCOPES=z_storage,G76_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate76_biology_probe /home/tae/resfold/benchmarks/cluster/gate76_biology_probe_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G76_STAGE="${G76_STAGE:-all}"
case "$G76_STAGE" in
  check|anatomy|causal|all|l3) ;;
  *) echo "ERROR: invalid G76_STAGE='$G76_STAGE' (expected check, anatomy, causal, all, or l3)" >&2; exit 2 ;;
esac

export BACKEND="${G76_BACKEND:-triton}"
source "$REPO/benchmarks/cluster/gpu_env.sh"
if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate76}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate76}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G76_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G76_OUT_DIR:-$SF_DATA/measure/runs/gate76_${G76_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G76_MODELS="${G76_MODELS:-af3}"
G76_CASES="${G76_CASES:-2k_30gd+4k_10fd}"
G76_CAUSAL_CASES="${G76_CAUSAL_CASES:-2k_30gd}"
G76_SCOPES="${G76_SCOPES:-z_storage+compute_nvfp4}"
G76_SEED="${G76_SEED:-1}"
G76_L3_ARMS="${G76_L3_ARMS:-ctrl_bf16+pos_ctrl_nvfp4_all+winner+winner_random}"
SCORE_PY="${G76_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"

echo "=== ResFold Gate 76 Biological & Geometric 4-Bit Anatomy Probe ($G76_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G76_STAGE  Models: ${G76_MODELS//+/,}  Cases: ${G76_CASES//+/,}  CausalCases: ${G76_CAUSAL_CASES//+/,}  Scopes: ${G76_SCOPES//+/,}  Seed: $G76_SEED  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate76_af3_biology_anatomy_probe.py"
  --stage "$G76_STAGE"
  --prepared-dir "${G76_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --models "${G76_MODELS//+/,}"
  --cases "${G76_CASES//+/,}"
  --causal-cases "${G76_CAUSAL_CASES//+/,}"
  --scopes "${G76_SCOPES//+/,}"
  --seed "$G76_SEED"
  --band-rows "${G76_BAND_ROWS:-64}"
  --trimul-band "${G76_TRIMUL_BAND:-256}"
  --chunk-rows "${G76_CHUNK_ROWS:-128}"
  --backend "${G76_BACKEND:-triton}"
  --device "${G76_DEVICE:-cuda}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --l3-arms "${G76_L3_ARMS//+/,}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G76_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G76_RECYCLES")
fi

if [[ "${G76_ALLOW_FALLBACK_L3:-0}" == "1" ]]; then
  CMD+=(--allow-fallback-l3)
fi

if [[ "$G76_STAGE" == "l3" ]]; then
  if [[ -x "$SCORE_PY" ]]; then
    CMD+=(--score-python "$SCORE_PY")
  else
    echo "WARNING: Score Python not executable at $SCORE_PY; scoring will run inline under $PY" >&2
  fi
fi

DOCKQ_BIN="${G76_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "${G76_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G76_DOCKQ_N_CPU:-1}")
else
  echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
fi

"${CMD[@]}"

echo "=== Completed Gate 76 ($G76_STAGE / $OUT_DIR) ==="
