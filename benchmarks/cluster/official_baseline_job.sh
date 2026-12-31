#!/usr/bin/env bash
# Slurm batch wrapper for official unmodified AlphaFold 3, Boltz-2, OpenFold3, and BioNeMo IR (bioir_boltz2, bioir_openfold3) baselines.
#
# Submit after owner approval (logs and outputs under /mnt/fuse4_data/tae):
#
# 1) CPU prep stage:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --cpus-per-task=8 --mem=64G -t 02:00:00 -J baseline-prep -o /mnt/fuse4_data/tae/logs/baseline-prep-%j.log --export=ALL,BASELINE_STAGE=prep,BASELINE_MODELS=all,BASELINE_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000,BASELINE_PREPARED_DIR=/home/tae/protein-sequence-input-data /home/tae/resfold/benchmarks/cluster/official_baseline_job.sh'
#
# 2) GPU fold stage on fuse3 RTX PRO 6000 (SF_CARD=pro6000-any, 96 GB, MaxTime=08:00:00; use SF_CARD=pro6000 + PRO6000:2 only for exclusive reserve):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=256G --open-mode=append -t 08:00:00 -J baseline-fold -o /mnt/fuse4_data/tae/logs/baseline-fold-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,BASELINE_STAGE=fold,BASELINE_MODELS=all,BASELINE_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000,BASELINE_PREPARED_DIR=/home/tae/protein-sequence-input-data,BASELINE_STOP_AFTER_OOM=1,BASELINE_ALLOW_PARTIAL=1 /home/tae/resfold/benchmarks/cluster/official_baseline_job.sh'
#
# 3) CPU score + Markdown report stage:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --cpus-per-task=8 --mem=64G -t 01:00:00 -J baseline-score -o /mnt/fuse4_data/tae/logs/baseline-score-%j.log --export=ALL,BASELINE_STAGE=score,BASELINE_MODELS=all,BASELINE_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000,BASELINE_ALLOW_PARTIAL=1,BASELINE_MARKDOWN_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000/official_baselines.md /home/tae/resfold/benchmarks/cluster/official_baseline_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
BASELINE_STAGE="${BASELINE_STAGE:-all}"
BASELINE_OUT="${BASELINE_OUT:-}"
BASELINE_TARGETS="${BASELINE_TARGETS:-}"
BASELINE_PREPARED_DIR="${BASELINE_PREPARED_DIR:-}"

case "$BASELINE_STAGE" in
  prep|fold|score|all) ;;
  *) echo "ERROR: invalid BASELINE_STAGE='$BASELINE_STAGE' (expected prep, fold, score, or all)" >&2; exit 2 ;;
esac

[[ -n "$BASELINE_OUT" ]] || { echo "ERROR: BASELINE_OUT must be set" >&2; exit 2; }
if [[ "$BASELINE_STAGE" == prep || "$BASELINE_STAGE" == all ]]; then
  if [[ -z "$BASELINE_TARGETS" && -z "$BASELINE_PREPARED_DIR" ]]; then
    echo "ERROR: set BASELINE_TARGETS or BASELINE_PREPARED_DIR for BASELINE_STAGE=$BASELINE_STAGE" >&2
    exit 2
  fi
fi

# Hardware environment: enforce PCIe card guard + CUDA on GPU stages; hide GPUs on CPU stages.
if [[ "$BASELINE_STAGE" == fold || "$BASELINE_STAGE" == all ]]; then
  # shellcheck source=benchmarks/cluster/gpu_env.sh
  source "$REPO/benchmarks/cluster/gpu_env.sh"
else
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
fi

SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/cache/triton-resfold}"
mkdir -p "$TRITON_CACHE_DIR"

# ResFold submodule and fuse scratch venv defaults (respect caller overrides via :-).
export AF3_REPO="${AF3_REPO:-$REPO/benchmarks-models/alphafold3}"
export AF3_PY="${AF3_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/alphafold3/bin/python}"
export AF3_MODEL_DIR="${AF3_MODEL_DIR:-/mnt/fuse4_data/tae/alphafold3-weights}"
export B2_REPO="${B2_REPO:-$REPO/benchmarks-models/boltz2}"
export B2_PY="${B2_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/boltz2-sm120/bin/python}"
export B2_WEIGHTS_DIR="${B2_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/bench_v2/boltz2}"
export OF3_REPO="${OF3_REPO:-$REPO/benchmarks-models/openfold3}"
export OF3_PY="${OF3_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/openfold3-p2-0.4.3/bin/python}"
export OF3_WEIGHTS_DIR="${OF3_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/bench_v2/openfold3}"
export BIOIR_REPO="${BIOIR_REPO:-$REPO/benchmarks-models/bioir}"
export BIOIR_PY="${BIOIR_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/bioir-0.2.2/bin/python}"
export BOLTZ_CCD_PATH="${BOLTZ_CCD_PATH:-/mnt/fuse4_data/tae/bioir-two-models-20261005-v011/assets/ccd.pkl}"
export SCORE_PY="${SCORE_PY:-/mnt/fuse4_data/tae/venvs/boltz-cp-scoring/bin/python}"
export USALIGN="${USALIGN:-/mnt/fuse4_data/tae/tools/USalign/USalign}"

if [[ -z "${SF_PY:-}" && -x "$REPO/.venv/bin/python" ]]; then
  export SF_PY="$REPO/.venv/bin/python"
fi

COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')

echo "=== ResFold Official Baseline Job ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $COMMIT  Dirty tracked files: $DIRTY"
echo "Stage: $BASELINE_STAGE  Out: $BASELINE_OUT"
if [[ "$BASELINE_STAGE" == fold || "$BASELINE_STAGE" == all ]] && command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU:"
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

ARGS=(--out "$BASELINE_OUT" --stage "$BASELINE_STAGE")
[[ -z "$BASELINE_TARGETS" ]] || ARGS+=(--targets "$BASELINE_TARGETS")
[[ -z "$BASELINE_PREPARED_DIR" ]] || ARGS+=(--prepared-dir "$BASELINE_PREPARED_DIR")
# Convert Slurm --export-safe '+' separators to ',' while keeping comma lists backward-compatible.
[[ -z "${BASELINE_CASES:-}" ]] || ARGS+=(--cases "${BASELINE_CASES//+/,}")
[[ -z "${BASELINE_CROPS:-}" ]] || ARGS+=(--crops "${BASELINE_CROPS//+/,}")
[[ -z "${BASELINE_MODELS:-}" ]] || ARGS+=(--models "${BASELINE_MODELS//+/,}")
[[ -z "${BASELINE_SEEDS:-}" ]] || ARGS+=(--seeds "${BASELINE_SEEDS//+/,}")
[[ -z "${BASELINE_AF3_PRECISION:-}" ]] || ARGS+=(--af3-precision "$BASELINE_AF3_PRECISION")
[[ -z "${BASELINE_B2_PRECISION:-}" ]] || ARGS+=(--b2-precision "$BASELINE_B2_PRECISION")
[[ -z "${BASELINE_OF3_PRECISION:-}" ]] || ARGS+=(--of3-precision "$BASELINE_OF3_PRECISION")
[[ -z "${BASELINE_BIOIR_PRECISION:-}" ]] || ARGS+=(--bioir-precision "$BASELINE_BIOIR_PRECISION")
[[ -z "${BASELINE_BIOIR_CUDA_GRAPH:-}" ]] || ARGS+=(--bioir-cuda-graph "$BASELINE_BIOIR_CUDA_GRAPH")
[[ -z "${BASELINE_BIOIR_FRAME_REUSE:-}" ]] || ARGS+=(--bioir-frame-reuse "$BASELINE_BIOIR_FRAME_REUSE")
[[ -z "${BASELINE_BIOIR_COMPACT_CONFIDENCE:-}" ]] || ARGS+=(--bioir-compact-confidence "$BASELINE_BIOIR_COMPACT_CONFIDENCE")
[[ -z "${BASELINE_OF3_DEEPSPEED:-}" ]] || ARGS+=(--of3-deepspeed "$BASELINE_OF3_DEEPSPEED")
[[ -z "${BASELINE_AF3_MEMORY:-}" ]] || ARGS+=(--af3-memory "$BASELINE_AF3_MEMORY")
[[ -z "${BASELINE_AF3_FLASH_ATTENTION:-}" ]] || ARGS+=(--af3-flash-attention "$BASELINE_AF3_FLASH_ATTENTION")
[[ -z "${BASELINE_ALLOCATOR:-}" ]] || ARGS+=(--allocator "$BASELINE_ALLOCATOR")
[[ -z "${BASELINE_WARMUP:-}" ]] || ARGS+=(--warmup "$BASELINE_WARMUP")
[[ -z "${BASELINE_REPEATS:-}" ]] || ARGS+=(--repeats "$BASELINE_REPEATS")
[[ -z "${BASELINE_SAMPLES:-}" ]] || ARGS+=(--samples "$BASELINE_SAMPLES")
[[ -z "${BASELINE_STEPS:-}" ]] || ARGS+=(--steps "$BASELINE_STEPS")
[[ -z "${BASELINE_AF3_RECYCLES:-}" ]] || ARGS+=(--af3-recycles "$BASELINE_AF3_RECYCLES")
[[ -z "${BASELINE_B2_RECYCLES:-}" ]] || ARGS+=(--b2-recycles "$BASELINE_B2_RECYCLES")
[[ -z "${BASELINE_OF3_RECYCLES:-}" ]] || ARGS+=(--of3-recycles "$BASELINE_OF3_RECYCLES")
[[ -z "${BASELINE_OF3_CHUNK_SIZE:-}" ]] || ARGS+=(--of3-chunk-size "$BASELINE_OF3_CHUNK_SIZE")
[[ -z "${BASELINE_SUMMARY_DIR:-}" ]] || ARGS+=(--summary-dir "$BASELINE_SUMMARY_DIR")
[[ -z "${BASELINE_MONLIB:-}" ]] || ARGS+=(--monlib "$BASELINE_MONLIB")
[[ -z "${BASELINE_USALIGN:-}" ]] || ARGS+=(--usalign "$BASELINE_USALIGN")
[[ -z "${BASELINE_CCD:-}" ]] || ARGS+=(--ccd "$BASELINE_CCD")
[[ "${BASELINE_WITH_INTERFACES:-0}" != "1" ]] || ARGS+=(--with-interfaces)
[[ "${BASELINE_ALL_SAMPLES:-0}" != "1" ]] || ARGS+=(--all-samples)
[[ "${BASELINE_ALLOW_PARTIAL:-0}" != "1" ]] || ARGS+=(--allow-partial)
[[ "${BASELINE_STOP_AFTER_OOM:-0}" != "1" ]] || ARGS+=(--stop-after-oom)
[[ "${BASELINE_ALLOW_UNPINNED:-0}" != "1" ]] || ARGS+=(--allow-unpinned)
[[ -z "${BASELINE_MARKDOWN_OUT:-}" ]] || ARGS+=(--markdown-out "$BASELINE_MARKDOWN_OUT")
[[ -z "${BASELINE_MARKDOWN_TITLE:-}" ]] || ARGS+=(--markdown-title "$BASELINE_MARKDOWN_TITLE")
[[ -z "${BASELINE_DATASET_NOTE:-}" ]] || ARGS+=(--dataset-note "$BASELINE_DATASET_NOTE")
[[ "${BASELINE_OVERWRITE_MARKDOWN:-0}" != "1" ]] || ARGS+=(--overwrite-markdown)
[[ "${BASELINE_DRY_RUN:-0}" != "1" ]] || ARGS+=(--dry-run)

if [[ -n "${BASELINE_EXTRA_ARGS:-}" ]]; then
  read -r -a _extra <<< "$BASELINE_EXTRA_ARGS"
  ARGS+=("${_extra[@]}")
fi

exec bash "$REPO/benchmarks/accuracy/run_official_baseline.sh" "${ARGS[@]}"
