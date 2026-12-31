#!/usr/bin/env bash
# 0-GPU CPU Slurm wrapper for OpenStructure (ost compare-structures) + CCP4 MonLib oligomer scoring
# via benchmarks/accuracy/score_oligomer_ost.py.
# Supports STAGE=check (dry-run) and STAGE=score (0-GPU CPU scoring); skips gpu_env.sh and card_guard.sh.
# Uses '+' instead of ',' inside --export values because Slurm splits commas in --export.
# Submit ONLY after explicit owner approval.
#
# Example sbatch invocation (one allowed command per ssh call, comma-free '+' env vars):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=8 --mem=64G -t 02:00:00 -J vf-ost-16k -o /mnt/fuse4_data/tae/measure/logs/vf-ost-16k-%j.log --open-mode=append --export=ALL,STAGE=score,MODEL=af3,ARM=virtualfold_bf16_force_ooc,CASE=16k_8wht,SEEDS=1+2+3,RUN_DIR=/mnt/fuse4_data/tae/measure/runs/vf_step3_16k_ooc_fast_fuse1,REFERENCE_CIF=/home/tae/protein-sequence-input-data/16k_8wht/8wht-assembly1.cif /home/tae/resfold/benchmarks/cluster/virtualfold_ost_score_job.sh'

set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO="/home/tae/resfold"
if [[ ! -d "$DEFAULT_REPO" ]]; then
  DEFAULT_REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
REPO="${SF_REPO:-$DEFAULT_REPO}"

STAGE="${STAGE:-check}"
case "$STAGE" in
  check|score) ;;
  *)
    echo "ERROR: invalid STAGE='$STAGE' (expected check or score)" >&2
    exit 2
    ;;
esac

export SF_REPO="$REPO"
if [[ -d /mnt/fuse4_data/tae ]]; then
  export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
else
  export SF_DATA="${SF_DATA:-${TMPDIR:-/tmp}/resfold_ost_score}"
fi

if [[ -n "${SCORE_PY:-}" ]]; then
  export PY="$SCORE_PY"
elif [[ -n "${PY:-}" ]]; then
  export PY
elif [[ -x "$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python" ]]; then
  export PY="$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python"
elif [[ -x "$SF_REPO/.venv/bin/python" ]]; then
  export PY="$SF_REPO/.venv/bin/python"
else
  echo "ERROR: scoring Python environment not found; set SCORE_PY or PY" >&2
  exit 2
fi

export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cd "$SF_REPO"

# Comma-free '+'-delimited parameters (converted locally to CSV for Python CLI).
SEEDS="${SEEDS:-1+2+3}"
MODEL="${MODEL:-af3}"
ARM="${ARM:-virtualfold_bf16_force_ooc}"
CASE="${CASE:-16k_8wht}"
RUN_DIR="${RUN_DIR:-}"
REFERENCE_CIF="${REFERENCE_CIF:-}"
OST_BIN="${OST_BIN:-/mnt/fuse4_data/tae/envs/openstructure/bin/ost}"
MONLIB="${MONLIB-$SF_DATA/data/ccp4_monlib}"
OST_TIMEOUT_S="${OST_TIMEOUT_S:-1800}"
OST_STEREOCHECKS="${OST_STEREOCHECKS:-0}"
OST_SKIP_TM_SCORE="${OST_SKIP_TM_SCORE:-0}"
ALLOW_BROKEN_POLYMER_LINKS="${ALLOW_BROKEN_POLYMER_LINKS:-0}"
USALIGN_CHAIN_MAP="${USALIGN_CHAIN_MAP:-0}"
USALIGN_BIN="${USALIGN_BIN:-/mnt/fuse4_data/tae/tools/USalign/USalign}"
USALIGN_FAST="${USALIGN_FAST:-0}"
USALIGN_TIMEOUT_S="${USALIGN_TIMEOUT_S:-}"
PRINT_OST_HELP="${PRINT_OST_HELP:-0}"
RESUME="${RESUME:-1}"
OST_EXTRA_ARGS="${OST_EXTRA_ARGS:-}"

SEEDS_CSV="${SEEDS//+/,}"

JOB_TAG="${SLURM_JOB_ID:-local}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
if [[ -z "${OUT_DIR:-}" ]]; then
  if [[ -n "$RUN_DIR" ]]; then
    OUT_DIR="$RUN_DIR/ost_score"
  else
    OUT_DIR="$SF_DATA/measure/runs/virtualfold_ost_score_${STAGE}_${RUN_TAG}"
  fi
fi

# Keep all caches, logs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/virtualfold_ost_${JOB_TAG}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"

mkdir -p \
  "$TMPDIR" \
  "$MPLCONFIGDIR" \
  "$XDG_CACHE_HOME" \
  "$SF_DATA/measure/logs" \
  "$OUT_DIR"

commit="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_HEAD="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python executable not found or not executable: $PY" >&2
  exit 2
fi

echo "=== VirtualFold Oligomer OpenStructure Scorer ($STAGE / $RUN_TAG) ==="
echo "STAGE: $STAGE  MODEL: $MODEL  ARM: $ARM  CASE: $CASE  SEEDS: $SEEDS_CSV"
echo "RUN_DIR: ${RUN_DIR:-unset}  REFERENCE_CIF: ${REFERENCE_CIF:-unset}"
echo "OST_BIN: $OST_BIN  MONLIB: ${MONLIB:-unset}  OST_TIMEOUT_S: $OST_TIMEOUT_S  OST_STEREOCHECKS: $OST_STEREOCHECKS  OST_SKIP_TM_SCORE: $OST_SKIP_TM_SCORE"
echo "USALIGN_CHAIN_MAP: $USALIGN_CHAIN_MAP  USALIGN_FAST: $USALIGN_FAST  ALLOW_BROKEN_POLYMER_LINKS: $ALLOW_BROKEN_POLYMER_LINKS  RESUME: $RESUME  PRINT_OST_HELP: $PRINT_OST_HELP"
echo "Commit: $commit ($GIT_HEAD)  GitDirty: $GIT_DIRTY"
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  SLURM_JOB_ID: $JOB_TAG"
echo "Py: $PY  Out: $OUT_DIR"

if [[ "$STAGE" == "check" ]]; then
  bash -n "${BASH_SOURCE[0]}"
  "$PY" -u "$REPO/benchmarks/accuracy/score_oligomer_ost.py" --help >/dev/null
  echo "== done virtualfold_ost_score: dry-run check exit 0"
  exit 0
fi

if [[ -z "$RUN_DIR" ]]; then
  echo "ERROR: STAGE=score requires RUN_DIR to be set" >&2
  exit 2
fi
if [[ -z "$REFERENCE_CIF" ]]; then
  echo "ERROR: STAGE=score requires REFERENCE_CIF to be set" >&2
  exit 2
fi

SCORE_ARGS=(
  --run-dir "$RUN_DIR"
  --model "$MODEL"
  --arm "$ARM"
  --case "$CASE"
  --seeds "$SEEDS_CSV"
  --reference-cif "$REFERENCE_CIF"
  --ost-bin "$OST_BIN"
  --out-dir "$OUT_DIR"
  --ost-timeout-s "$OST_TIMEOUT_S"
)

if [[ -n "$MONLIB" ]]; then
  if [[ -d "$MONLIB" ]]; then
    SCORE_ARGS+=(--monlib "$MONLIB")
  else
    echo "WARNING: MONLIB directory not found ($MONLIB); skipping --monlib" >&2
  fi
fi
[[ "$OST_STEREOCHECKS" != "1" ]] || SCORE_ARGS+=(--stereochecks)
[[ "$OST_SKIP_TM_SCORE" != "1" ]] || SCORE_ARGS+=(--skip-ost-tm-score)
[[ "$ALLOW_BROKEN_POLYMER_LINKS" != "1" ]] || SCORE_ARGS+=(--allow-broken-polymer-links)
if [[ "$USALIGN_CHAIN_MAP" == "1" ]]; then
  SCORE_ARGS+=(--usalign-chain-map --usalign-bin "$USALIGN_BIN")
  [[ "$USALIGN_FAST" != "1" ]] || SCORE_ARGS+=(--usalign-fast)
  [[ -z "$USALIGN_TIMEOUT_S" ]] || SCORE_ARGS+=(--usalign-timeout-s "$USALIGN_TIMEOUT_S")
fi
[[ "$PRINT_OST_HELP" != "1" ]] || SCORE_ARGS+=(--print-ost-help)
[[ "$RESUME" != "1" ]] || SCORE_ARGS+=(--resume)
[[ -z "$OST_EXTRA_ARGS" ]] || SCORE_ARGS+=("--ost-extra-args=$OST_EXTRA_ARGS")

"$PY" -u "$REPO/benchmarks/accuracy/score_oligomer_ost.py" "${SCORE_ARGS[@]}" "$@"

echo "=== Completed VirtualFold Oligomer OpenStructure Scorer ($STAGE / $OUT_DIR) ==="
