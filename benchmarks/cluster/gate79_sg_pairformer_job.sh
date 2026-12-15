#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 79 (Decision 14a: SG-Pairformer vs. Kahan Split-State).
#
# Submit only after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Quick self-check on fuse3 (--stage check):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=64G -t 00:15:00 -J rf-gate79-chk -o /mnt/fuse4_data/tae/measure/logs/rf-gate79-chk-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G79_STAGE=check,G79_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate79_sg_pairformer /home/tae/resfold/benchmarks/cluster/gate79_sg_pairformer_job.sh'
#
# 2) 5-min spherical geometry & phase-detector telemetry pass (--stage telemetry on fuse3):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-gate79-tel -o /mnt/fuse4_data/tae/measure/logs/rf-gate79-tel-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G79_STAGE=telemetry,G79_MODELS=af3+boltz2,G79_CASES=2k_30gd+n2624_9h1g,G79_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate79_sg_pairformer /home/tae/resfold/benchmarks/cluster/gate79_sg_pairformer_job.sh'
#
# 3) Head-to-head L3 E2E folds (--stage fold on fuse3, 4 arms x AF3+Boltz-2 x 2k_30gd+n2624_9h1g, seed=1):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:00:00 -J rf-gate79-fold -o /mnt/fuse4_data/tae/measure/logs/rf-gate79-fold-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G79_STAGE=fold,G79_MODELS=af3+boltz2,G79_CASES=2k_30gd+n2624_9h1g,G79_ARMS=ctrl_bf16+c4_sg_pairformer_4b4b+c1a_kahan_sublayer+c1b_kahan_block_cpu,G79_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate79_sg_pairformer /home/tae/resfold/benchmarks/cluster/gate79_sg_pairformer_job.sh'
#
# 4) 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 scoring (--stage score on fuse1 under bioir-0.2.2):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 00:45:00 -J rf-gate79-score -o /mnt/fuse4_data/tae/measure/logs/rf-gate79-score-%j.log --open-mode=append --export=ALL,G79_STAGE=score,G79_MODELS=af3+boltz2,G79_CASES=2k_30gd+n2624_9h1g,G79_ARMS=ctrl_bf16+c4_sg_pairformer_4b4b+c1a_kahan_sublayer+c1b_kahan_block_cpu,G79_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate79_sg_pairformer /home/tae/resfold/benchmarks/cluster/gate79_sg_pairformer_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
G79_STAGE="${G79_STAGE:-telemetry}"
case "$G79_STAGE" in
  check|dry|telemetry|fold|score) ;;
  *) echo "ERROR: invalid G79_STAGE='$G79_STAGE' (expected check, dry, telemetry, fold, or score)" >&2; exit 2 ;;
esac

if [[ "$G79_STAGE" == "score" || "$G79_STAGE" == "dry" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  if [[ "$G79_STAGE" == "score" ]]; then
    export PY="${G79_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    export PY="${G79_PY:-/home/tae/boltz-cp/.venv/bin/python}"
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${G79_BACKEND:-triton}"
  source "$REPO/benchmarks/cluster/gpu_env.sh"
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate79}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate79}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"

RUN_TAG="${G79_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G79_OUT_DIR:-$SF_DATA/measure/runs/gate79_${G79_STAGE}_${RUN_TAG}}"
mkdir -p "$OUT_DIR"

G79_MODELS="${G79_MODELS:-af3+boltz2}"
G79_CASES="${G79_CASES:-2k_30gd+n2624_9h1g}"
G79_ARMS="${G79_ARMS:-ctrl_bf16+c4_sg_pairformer_4b4b+c1a_kahan_sublayer+c1b_kahan_block_cpu}"
G79_SEED="${G79_SEED:-1}"

DEVICE_ARG="${G79_DEVICE:-cuda}"
if [[ "$G79_STAGE" == "score" || "$G79_STAGE" == "dry" ]]; then
  DEVICE_ARG="cpu"
fi

echo "=== ResFold Gate 79 SG-Pairformer vs. Kahan Split-State Probe ($G79_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G79_STAGE" != "score" && "$G79_STAGE" != "dry" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G79_STAGE  Models: ${G79_MODELS//+/,}  Cases: ${G79_CASES//+/,}  Arms: ${G79_ARMS//+/,}  Seed: $G79_SEED  Py: $PY  Out: $OUT_DIR"

CMD=(
  "$PY" -u "$REPO/benchmarks/accuracy/gate79_sg_pairformer_probe.py"
  --stage "$G79_STAGE"
  --prepared-dir "${G79_DATA_DIR:-/home/tae/protein-sequence-input-data}"
  --extra-prepared-dirs "${G79_EXTRA_DATA_DIRS:-$SF_DATA/external_bench_inputs}"
  --models "${G79_MODELS//+/,}"
  --cases "${G79_CASES//+/,}"
  --arms "${G79_ARMS//+/,}"
  --seed "$G79_SEED"
  --band-rows "${G79_BAND_ROWS:-64}"
  --trimul-band "${G79_TRIMUL_BAND:-256}"
  --chunk-rows "${G79_CHUNK_ROWS:-256}"
  --backend "${G79_BACKEND:-triton}"
  --device "$DEVICE_ARG"
  --cell-timeout-s "${G79_CELL_TIMEOUT_S:-7200}"
  --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
  --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
  --score-workers "${G79_SCORE_WORKERS:-1}"
  --resume
  --out "$OUT_DIR"
)

if [[ -n "${G79_RECYCLES:-}" ]]; then
  CMD+=(--recycles "$G79_RECYCLES")
fi
if [[ -n "${G79_STEPS:-}" ]]; then
  CMD+=(--steps "$G79_STEPS")
fi
if [[ -n "${G79_SAMPLES:-}" ]]; then
  CMD+=(--samples "$G79_SAMPLES")
fi

DOCKQ_BIN="${G79_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"
if [[ "$G79_STAGE" == "score" && "${G79_SKIP_DOCKQ:-0}" != "1" && -x "$DOCKQ_BIN" ]]; then
  CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G79_DOCKQ_N_CPU:-1}")
elif [[ "$G79_STAGE" == "score" ]]; then
  echo "NOTE: DockQ CLI skipped or unavailable at $DOCKQ_BIN"
fi

"${CMD[@]}"

echo "=== Completed Gate 79 ($G79_STAGE / $OUT_DIR) ==="
