#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 75 Track A (Stage A1 5-seed 2k_30gd floor + Stage A2 4k_10fd L3 validation).
#
# Submit ONLY after explicit owner approval. Inside Slurm --export, use '+' or ':' instead of ',' because Slurm splits
# --export on commas; this wrapper converts '+' and ':' to ',' before calling Python.
#
# === Stage A1: 5-seed resolution floor on 2k_30gd (3 GPU shards on fuse3 pro6000-any + 0-GPU CPU scoring on fuse1) ===
# Default active arms (excludes retired pg_nvfp4_unified_tiered_z):
#   control_bf16+recycle_prog_nvfp4_de0_i4c1+pg_nvfp4_unified_de0_i4c1+pos_ctrl_z_4b0b_sublayer
# Note: /mnt/fuse4_data/tae/measure/logs already exists and each job creates G75_OUT; keep one command per ssh call.
#
# 1) A1-s12 (seeds 1..2 + seed 1 pos_ctrl = 14 folds, ~2.92 h, -t 03:45:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:45:00 -J rf-g75-a1-s12 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a1-s12-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_STAGE=a1_shard,G75_CASES=2k_30gd,G75_MODELS=af3+boltz2,G75_SEEDS=1+2,G75_POS_CTRL_SEEDS=1,G75_TRIATTN_ARM=pg_nvfp4_bf16_coarse_k20,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a1_2k_30gd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'
#
# 2) A1-s34 (seeds 3..4 = 12 folds; pos_ctrl skipped because seed 1 not in {3,4}, ~2.65 h, -t 03:30:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:30:00 -J rf-g75-a1-s34 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a1-s34-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_STAGE=a1_shard,G75_CASES=2k_30gd,G75_MODELS=af3+boltz2,G75_SEEDS=3+4,G75_POS_CTRL_SEEDS=1,G75_TRIATTN_ARM=pg_nvfp4_bf16_coarse_k20,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a1_2k_30gd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'
#
# 3) A1-s5 (seed 5 = 6 folds; pos_ctrl skipped, ~1.32 h, -t 02:00:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 02:00:00 -J rf-g75-a1-s5 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a1-s5-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_STAGE=a1_shard,G75_CASES=2k_30gd,G75_MODELS=af3+boltz2,G75_SEEDS=5,G75_POS_CTRL_SEEDS=1,G75_TRIATTN_ARM=pg_nvfp4_bf16_coarse_k20,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a1_2k_30gd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'
#
# 4) A1-score (0-GPU bioir-0.2.2 CPU scoring across all 32 folds on fuse1, ~25 min, -t 01:00:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g75-a1-score -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a1-score-%j.log --open-mode=append --export=ALL,G75_STAGE=score,G75_SCORE_STAGE=a1,G75_CASES=2k_30gd,G75_MODELS=af3+boltz2,G75_SEEDS=1+2+3+4+5,G75_POS_CTRL_SEEDS=1,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a1_2k_30gd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'
#
# === Stage A2: 4k_10fd Level-3 validation (gated on Stage A1 GO; set G75_ARMS to Stage A1 eligible arms + ctrl/pos_ctrl) ===
# 5) A2-af3 (4 folds on 4k_10fd seed 1, ~3.15 h, -t 04:00:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 04:00:00 -J rf-g75-a2-af3 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a2-af3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_STAGE=a2_shard,G75_CASES=4k_10fd,G75_MODELS=af3,G75_SEEDS=1,G75_POS_CTRL_SEEDS=1,G75_TRIATTN_ARM=pg_nvfp4_bf16_coarse_k20,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a2_4k_10fd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'
#
# 6) A2-boltz2 (4 folds on 4k_10fd seed 1, ~1.80 h, -t 03:00:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 03:00:00 -J rf-g75-a2-b2 -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a2-b2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G75_STAGE=a2_shard,G75_CASES=4k_10fd,G75_MODELS=boltz2,G75_SEEDS=1,G75_POS_CTRL_SEEDS=1,G75_TRIATTN_ARM=pg_nvfp4_bf16_coarse_k20,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a2_4k_10fd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'
#
# 7) A2-score (0-GPU bioir-0.2.2 CPU scoring on fuse1 against Stage A1 measured 5-seed floor, ~10 min, -t 00:45:00):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 00:45:00 -J rf-g75-a2-score -o /mnt/fuse4_data/tae/measure/logs/rf-g75-a2-score-%j.log --open-mode=append --export=ALL,G75_STAGE=score,G75_SCORE_STAGE=a2,G75_CASES=4k_10fd,G75_MODELS=af3+boltz2,G75_SEEDS=1,G75_POS_CTRL_SEEDS=1,G75_FLOOR_JSON=/mnt/fuse4_data/tae/measure/runs/gate75_a1_2k_30gd/gate75_a1_multiseed_summary.json,G75_OUT=/mnt/fuse4_data/tae/measure/runs/gate75_a2_4k_10fd /home/tae/resfold/benchmarks/cluster/gate75_track_a_job.sh'

set -euo pipefail

_g75_csv() {
  local v="$1"
  v="${v//+/,}"
  v="${v//:/,}"
  printf '%s' "$v"
}

REPO_ROOT="${SF_REPO:-/home/tae/resfold}"
G75_STAGE="${G75_STAGE:-a1_shard}"
case "$G75_STAGE" in
  a1_shard|a2_shard|score) ;;
  *) echo "ERROR: invalid G75_STAGE='$G75_STAGE' (expected a1_shard, a2_shard, or score)" >&2; exit 2 ;;
esac

DEFAULT_ACTIVE_ARMS="control_bf16+recycle_prog_nvfp4_de0_i4c1+pg_nvfp4_unified_de0_i4c1+pos_ctrl_z_4b0b_sublayer"
G75_DRY_RUN="${G75_DRY_RUN:-0}"

if [[ "$G75_STAGE" == "a1_shard" ]]; then
  if [[ -z "${G75_SEEDS:-}" ]]; then
    echo "ERROR: G75_SEEDS is required for G75_STAGE=a1_shard (e.g. 1+2, 3+4, or 5)" >&2
    exit 2
  fi
  G75_CASES="${G75_CASES:-2k_30gd}"
  G75_MODELS="${G75_MODELS:-af3+boltz2}"
  G75_ARMS="${G75_ARMS:-$DEFAULT_ACTIVE_ARMS}"
  G75_POS_CTRL_SEEDS="${G75_POS_CTRL_SEEDS:-1}"
elif [[ "$G75_STAGE" == "a2_shard" ]]; then
  G75_CASES="${G75_CASES:-4k_10fd}"
  G75_MODELS="${G75_MODELS:-af3+boltz2}"
  G75_SEEDS="${G75_SEEDS:-1}"
  G75_ARMS="${G75_ARMS:-$DEFAULT_ACTIVE_ARMS}"
  G75_POS_CTRL_SEEDS="${G75_POS_CTRL_SEEDS:-1}"
else
  G75_SCORE_STAGE="${G75_SCORE_STAGE:-auto}"
  case "$G75_SCORE_STAGE" in
    auto|a1|a2) ;;
    *) echo "ERROR: invalid G75_SCORE_STAGE='$G75_SCORE_STAGE' (expected auto, a1, or a2)" >&2; exit 2 ;;
  esac
  if [[ "$G75_SCORE_STAGE" == "a2" || -n "${G75_FLOOR_JSON:-}" ]]; then
    G75_CASES="${G75_CASES:-4k_10fd}"
    G75_SEEDS="${G75_SEEDS:-1}"
  else
    G75_CASES="${G75_CASES:-2k_30gd}"
    G75_SEEDS="${G75_SEEDS:-1+2+3+4+5}"
  fi
  G75_MODELS="${G75_MODELS:-af3+boltz2}"
  G75_ARMS="${G75_ARMS:-$DEFAULT_ACTIVE_ARMS}"
  G75_POS_CTRL_SEEDS="${G75_POS_CTRL_SEEDS:-1}"
fi

G75_CASES_CSV="$(_g75_csv "$G75_CASES")"
G75_MODELS_CSV="$(_g75_csv "$G75_MODELS")"
G75_SEEDS_CSV="$(_g75_csv "$G75_SEEDS")"
G75_ARMS_CSV="$(_g75_csv "$G75_ARMS")"
G75_POS_CTRL_SEEDS_CSV=""
if [[ -n "${G75_POS_CTRL_SEEDS:-}" ]]; then
  G75_POS_CTRL_SEEDS_CSV="$(_g75_csv "$G75_POS_CTRL_SEEDS")"
fi

if [[ "$G75_DRY_RUN" == "1" ]]; then
  SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  BIOIR_PY="${BIOIR_PY:-${G75_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}}"
  if [[ "$G75_STAGE" == "score" ]]; then
    PY="$BIOIR_PY"
  else
    PY="${PY:-/home/tae/boltz-cp/.venv/bin/python}"
  fi
else
  if [[ "$G75_STAGE" == "score" ]]; then
    export CUDA_VISIBLE_DEVICES=""
    export JAX_PLATFORMS=cpu
    export SF_REPO="$REPO_ROOT"
    export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
    BIOIR_PY="${BIOIR_PY:-${G75_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}}"
    export PY="$BIOIR_PY"
    export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    cd "$SF_REPO"
  else
    export BACKEND="${G75_BACKEND:-triton}"
    if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
      export SF_NODE="${SF_NODE:-fuse3}"
      export SF_CARD_ROLE="${SF_CARD_ROLE:-${SF_CARD:-pro6000-any}}"
      export SF_CARD="${SF_CARD:-$SF_CARD_ROLE}"
    fi
    # gpu_env.sh sources card_guard.sh, loads SF_SPACK_CUDA, and sets PY, weights, and caches.
    source "$REPO_ROOT/benchmarks/cluster/gpu_env.sh"
    if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
      export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    fi
  fi

  export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate75_track_a}"
  export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
  export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
  export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
  export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate75}"
  mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"
fi

RUN_TAG="${G75_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G75_OUT:-${G75_OUT_DIR:-$SF_DATA/measure/runs/gate75_${G75_STAGE}_${RUN_TAG}}}"
if [[ "$G75_DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT_DIR"
fi

G75_TRIATTN_ARM="${G75_TRIATTN_ARM:-pg_nvfp4_bf16_coarse_k20}"
DOCKQ_BIN="${G75_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"

if [[ "$G75_STAGE" == "score" ]]; then
  CMD=(
    "$PY" -u "$REPO_ROOT/benchmarks/accuracy/gate74_precision_grouped_nvfp4_gate.py"
    --stage score
    --gate75-stage "${G75_SCORE_STAGE:-auto}"
    --prepared-dir "${G75_DATA_DIR:-/home/tae/protein-sequence-input-data}"
    --cases "$G75_CASES_CSV"
    --models "$G75_MODELS_CSV"
    --seeds "$G75_SEEDS_CSV"
    --arms "$G75_ARMS_CSV"
    --device cpu
    --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
    --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
    --score-workers "${G75_SCORE_WORKERS:-1}"
    --out "$OUT_DIR"
  )
  if [[ -n "$G75_POS_CTRL_SEEDS_CSV" ]]; then
    CMD+=(--pos-ctrl-seeds "$G75_POS_CTRL_SEEDS_CSV")
  fi
  if [[ -n "${G75_FLOOR_JSON:-}" ]]; then
    CMD+=(--floor-json "$G75_FLOOR_JSON")
  fi
  if [[ "${G75_SKIP_DOCKQ:-0}" != "1" ]] && { [[ "$G75_DRY_RUN" == "1" ]] || [[ -x "$DOCKQ_BIN" ]]; }; then
    CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G75_DOCKQ_N_CPU:-1}")
  fi
else
  CMD=(
    "$PY" -u "$REPO_ROOT/benchmarks/accuracy/gate74_precision_grouped_nvfp4_gate.py"
    --stage t2
    --no-score
    --resume
    --prepared-dir "${G75_DATA_DIR:-/home/tae/protein-sequence-input-data}"
    --cases "$G75_CASES_CSV"
    --models "$G75_MODELS_CSV"
    --seeds "$G75_SEEDS_CSV"
    --arms "$G75_ARMS_CSV"
    --t2-triattn-arm "$G75_TRIATTN_ARM"
    --band-rows "${G75_BAND_ROWS:-64}"
    --trimul-band "${G75_TRIMUL_BAND:-256}"
    --chunk-rows "${G75_CHUNK_ROWS:-128}"
    --backend "${G75_BACKEND:-triton}"
    --device "${G75_DEVICE:-cuda}"
    --cell-timeout-s "${G75_CELL_TIMEOUT_S:-7200}"
    --out "$OUT_DIR"
  )
  if [[ -n "$G75_POS_CTRL_SEEDS_CSV" ]]; then
    CMD+=(--pos-ctrl-seeds "$G75_POS_CTRL_SEEDS_CSV")
  fi
fi

if [[ "$G75_DRY_RUN" == "1" ]]; then
  printf '%s\n' "${CMD[@]}"
  exit 0
fi

echo "=== ResFold Gate 75 Track A ($G75_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G75_STAGE" != "score" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G75_STAGE  Cases: $G75_CASES_CSV  Models: $G75_MODELS_CSV  Seeds: $G75_SEEDS_CSV  PosCtrlSeeds: ${G75_POS_CTRL_SEEDS_CSV:-all}  Arms: $G75_ARMS_CSV  Py: $PY  Out: $OUT_DIR"

"${CMD[@]}"

echo "=== Completed Gate 75 Track A ($G75_STAGE / $OUT_DIR) ==="
