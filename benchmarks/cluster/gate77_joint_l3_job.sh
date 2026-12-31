#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 77 (Joint 4b+4b Host-DRAM de0_i4_t16_c1 + Pure-Bulk Blackwell Low-Bit L3 Gate).
#
# Models: AF3 and Boltz-2 ONLY (OpenFold3 is deferred and explicitly rejected).
# Submit ONLY after explicit owner approval. Inside Slurm --export, use '+' or ':' instead of ',' because Slurm splits
# --export on commas; this wrapper converts '+' and ':' to ',' before calling Python.
#
# Default 6 arms:
#   ctrl_bf16+ctrl_z4b4b_bf16_compute+joint_z4b4b_nvfp4_trimul_fp8_triattn+joint_z4b4b_nvfp4_all+joint_z4b4b_nvfp4_late20+pos_ctrl_z_4b0b
# Note: /mnt/fuse4_data/tae/measure/logs already exists and each job creates G77_OUT; keep one command per ssh call.
#
# === Precheck (SR-1 GPU parity: De0HostPairStore + FP8 QKVP TriAttn + NVFP4 TriMul/TriAttn, ~5 min) ===
# 0) Precheck on fuse3 pro6000-any (-t 00:20:00, 96G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=96G -t 00:20:00 -J rf-g77-chk -o /mnt/fuse4_data/tae/measure/logs/rf-g77-chk-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G77_STAGE=check,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'
#
# === Wave 1 (Stage 1 screening on 2k_30gd, seed=1, 2 concurrent fuse3 cards + fuse1 0-GPU CPU score) ===
# 1a) Wave 1 AF3 2k_30gd (6 folds, -t 02:30:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 02:30:00 -J rf-g77-s1-2k-af3 -o /mnt/fuse4_data/tae/measure/logs/rf-g77-s1-2k-af3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G77_STAGE=fold,G77_CASES=2k_30gd,G77_MODELS=af3,G77_SEEDS=1,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'
#
# 1b) Wave 1 Boltz-2 2k_30gd (6 folds, -t 02:00:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 02:00:00 -J rf-g77-s1-2k-b2 -o /mnt/fuse4_data/tae/measure/logs/rf-g77-s1-2k-b2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G77_STAGE=fold,G77_CASES=2k_30gd,G77_MODELS=boltz2,G77_SEEDS=1,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'
#
# 1c) Wave 1 Score on fuse1 0-GPU (bioir-0.2.2 USalign/lDDT/CCP4 + DockQ v2, -t 00:45:00, 48G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 00:45:00 -J rf-g77-s1-2k-sc -o /mnt/fuse4_data/tae/measure/logs/rf-g77-s1-2k-sc-%j.log --open-mode=append --export=ALL,G77_STAGE=score,G77_VERDICT_STAGE=stage1,G77_CASES=2k_30gd,G77_MODELS=af3+boltz2,G77_SEEDS=1,G77_VERDICT_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3/gate77_s1_2k_verdict.json,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'
#
# === Wave 2 (Stage 1 screening on 4k_10fd, seed=1, gated on Wave 1 read-back / SR-2/3/4) ===
# 2a) Wave 2 AF3 4k_10fd (6 folds, -t 04:30:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 04:30:00 -J rf-g77-s1-4k-af3 -o /mnt/fuse4_data/tae/measure/logs/rf-g77-s1-4k-af3-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G77_STAGE=fold,G77_CASES=4k_10fd,G77_MODELS=af3,G77_SEEDS=1,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'
#
# 2b) Wave 2 Boltz-2 4k_10fd (6 folds, -t 04:00:00, 160G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G -t 04:00:00 -J rf-g77-s1-4k-b2 -o /mnt/fuse4_data/tae/measure/logs/rf-g77-s1-4k-b2-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,G77_STAGE=fold,G77_CASES=4k_10fd,G77_MODELS=boltz2,G77_SEEDS=1,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'
#
# 2c) Wave 2 Full Stage 1 Score on fuse1 0-GPU (2k_30gd + 4k_10fd combined Stage 1 verdict, -t 01:00:00, 48G):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=48G -t 01:00:00 -J rf-g77-s1-4k-sc -o /mnt/fuse4_data/tae/measure/logs/rf-g77-s1-4k-sc-%j.log --open-mode=append --export=ALL,G77_STAGE=score,G77_VERDICT_STAGE=stage1,G77_CASES=2k_30gd+4k_10fd,G77_MODELS=af3+boltz2,G77_SEEDS=1,G77_VERDICT_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3/gate77_stage1_verdict.json,G77_OUT=/mnt/fuse4_data/tae/measure/runs/gate77_joint_l3 /home/tae/resfold/benchmarks/cluster/gate77_joint_l3_job.sh'

set -euo pipefail

_g77_csv() {
  local v="$1"
  v="${v//+/,}"
  v="${v//:/,}"
  printf '%s' "$v"
}

REPO_ROOT="${SF_REPO:-/home/tae/resfold}"
G77_STAGE="${G77_STAGE:-fold}"
case "$G77_STAGE" in
  check|fold|score) ;;
  *) echo "ERROR: invalid G77_STAGE='$G77_STAGE' (expected check, fold, or score)" >&2; exit 2 ;;
esac

DEFAULT_ARMS="ctrl_bf16+ctrl_z4b4b_bf16_compute+joint_z4b4b_nvfp4_trimul_fp8_triattn+joint_z4b4b_nvfp4_all+joint_z4b4b_nvfp4_late20+pos_ctrl_z_4b0b"
G77_DRY_RUN="${G77_DRY_RUN:-0}"
G77_CASES="${G77_CASES:-2k_30gd+4k_10fd}"
G77_MODELS="${G77_MODELS:-af3+boltz2}"
G77_ARMS="${G77_ARMS:-$DEFAULT_ARMS}"
G77_SEEDS="${G77_SEEDS:-1}"
G77_POS_CTRL_SEEDS="${G77_POS_CTRL_SEEDS:-}"
G77_VERDICT_STAGE="${G77_VERDICT_STAGE:-auto}"

case "$G77_VERDICT_STAGE" in
  auto|stage1|stage2) ;;
  *) echo "ERROR: invalid G77_VERDICT_STAGE='$G77_VERDICT_STAGE' (expected auto, stage1, or stage2)" >&2; exit 2 ;;
esac

G77_CASES_CSV="$(_g77_csv "$G77_CASES")"
G77_MODELS_CSV="$(_g77_csv "$G77_MODELS")"
G77_ARMS_CSV="$(_g77_csv "$G77_ARMS")"
G77_SEEDS_CSV="$(_g77_csv "$G77_SEEDS")"
G77_POS_CTRL_SEEDS_CSV=""
if [[ -n "$G77_POS_CTRL_SEEDS" ]]; then
  G77_POS_CTRL_SEEDS_CSV="$(_g77_csv "$G77_POS_CTRL_SEEDS")"
fi

# Strictly validate models (AF3 and Boltz-2 ONLY; reject openfold3 or unknown models before dispatch).
IFS=',' read -r -a _model_arr <<< "$G77_MODELS_CSV"
for _m in "${_model_arr[@]}"; do
  case "$_m" in
    af3|boltz2) ;;
    *) echo "ERROR: unsupported Gate 77 model '$_m' (Gate 77 supports af3 and boltz2 only)" >&2; exit 2 ;;
  esac
done

# Strictly validate arms against the 6 Gate 77 arms.
IFS=',' read -r -a _arm_arr <<< "$G77_ARMS_CSV"
for _a in "${_arm_arr[@]}"; do
  case "$_a" in
    ctrl_bf16|ctrl_z4b4b_bf16_compute|joint_z4b4b_nvfp4_trimul_fp8_triattn|joint_z4b4b_nvfp4_all|joint_z4b4b_nvfp4_late20|pos_ctrl_z_4b0b) ;;
    *) echo "ERROR: unsupported Gate 77 arm '$_a'" >&2; exit 2 ;;
  esac
done

if [[ "$G77_DRY_RUN" == "1" ]]; then
  SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  BIOIR_PY="${BIOIR_PY:-${G77_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}}"
  if [[ "$G77_STAGE" == "score" ]]; then
    PY="$BIOIR_PY"
  else
    PY="${PY:-/home/tae/boltz-cp/.venv/bin/python}"
  fi
else
  if [[ "$G77_STAGE" == "score" ]]; then
    export CUDA_VISIBLE_DEVICES=""
    export JAX_PLATFORMS=cpu
    export SF_REPO="$REPO_ROOT"
    export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
    BIOIR_PY="${BIOIR_PY:-${G77_SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}}"
    export PY="$BIOIR_PY"
    export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    cd "$SF_REPO"
  else
    export BACKEND="${G77_BACKEND:-triton}"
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

  export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate77_joint_l3}"
  export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
  export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
  export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
  export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate77}"
  mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$SF_DATA/measure/logs"
fi

RUN_TAG="${G77_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${G77_OUT:-${G77_OUT_DIR:-$SF_DATA/measure/runs/gate77_${G77_STAGE}_${RUN_TAG}}}"
if [[ "$G77_DRY_RUN" != "1" ]]; then
  mkdir -p "$OUT_DIR"
fi

DOCKQ_BIN="${G77_DOCKQ_BIN:-$SF_DATA/venvs/boltz-cp-scoring/bin/DockQ}"

if [[ "$G77_STAGE" == "check" ]]; then
  CMD=(
    "$PY" -u "$REPO_ROOT/benchmarks/accuracy/gate77_joint_l3_gate.py"
    --stage check
    --device "${G77_DEVICE:-cuda}"
    --chunk-rows "${G77_CHUNK_ROWS:-128}"
    --seed "${G77_SEED:-1}"
    --out "$OUT_DIR"
  )
elif [[ "$G77_STAGE" == "score" ]]; then
  CMD=(
    "$PY" -u "$REPO_ROOT/benchmarks/accuracy/gate77_joint_l3_gate.py"
    --stage score
    --verdict-stage "$G77_VERDICT_STAGE"
    --prepared-dir "${G77_DATA_DIR:-/home/tae/protein-sequence-input-data}"
    --cases "$G77_CASES_CSV"
    --models "$G77_MODELS_CSV"
    --arms "$G77_ARMS_CSV"
    --seeds "$G77_SEEDS_CSV"
    --device cpu
    --usalign "${BENCH_USALIGN:-$SF_DATA/tools/USalign/USalign}"
    --monlib "${BENCH_MONLIB:-$SF_DATA/data/ccp4_monlib}"
    --score-workers "${G77_SCORE_WORKERS:-1}"
    --out "$OUT_DIR"
  )
  if [[ -n "$G77_POS_CTRL_SEEDS_CSV" ]]; then
    CMD+=(--pos-ctrl-seeds "$G77_POS_CTRL_SEEDS_CSV")
  fi
  if [[ -n "${G77_VERDICT_OUT:-}" ]]; then
    CMD+=(--verdict-out "$G77_VERDICT_OUT")
  fi
  if [[ "${G77_SKIP_DOCKQ:-0}" != "1" ]] && { [[ "$G77_DRY_RUN" == "1" ]] || [[ -x "$DOCKQ_BIN" ]]; }; then
    CMD+=(--dockq-bin "$DOCKQ_BIN" --dockq-n-cpu "${G77_DOCKQ_N_CPU:-1}")
  fi
else
  CMD=(
    "$PY" -u "$REPO_ROOT/benchmarks/accuracy/gate77_joint_l3_gate.py"
    --stage fold
    --resume
    --prepared-dir "${G77_DATA_DIR:-/home/tae/protein-sequence-input-data}"
    --cases "$G77_CASES_CSV"
    --models "$G77_MODELS_CSV"
    --arms "$G77_ARMS_CSV"
    --seeds "$G77_SEEDS_CSV"
    --band-rows "${G77_BAND_ROWS:-64}"
    --trimul-band "${G77_TRIMUL_BAND:-256}"
    --chunk-rows "${G77_CHUNK_ROWS:-128}"
    --backend "${G77_BACKEND:-triton}"
    --device "${G77_DEVICE:-cuda}"
    --cell-timeout-s "${G77_CELL_TIMEOUT_S:-7200}"
    --out "$OUT_DIR"
  )
  if [[ -n "$G77_POS_CTRL_SEEDS_CSV" ]]; then
    CMD+=(--pos-ctrl-seeds "$G77_POS_CTRL_SEEDS_CSV")
  fi
fi

if [[ "$G77_DRY_RUN" == "1" ]]; then
  printf '%s\n' "${CMD[@]}"
  exit 0
fi

echo "=== ResFold Gate 77 Joint L3 Gate ($G77_STAGE / $RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)  Card: ${SF_CARD_BUS:-unset}"
if [[ "$G77_STAGE" != "score" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi
echo "Stage: $G77_STAGE  Cases: $G77_CASES_CSV  Models: $G77_MODELS_CSV  Seeds: $G77_SEEDS_CSV  PosCtrlSeeds: ${G77_POS_CTRL_SEEDS_CSV:-all}  Arms: $G77_ARMS_CSV  Py: $PY  Out: $OUT_DIR"

"${CMD[@]}"

echo "=== Completed Gate 77 Joint L3 Gate ($G77_STAGE / $OUT_DIR) ==="
