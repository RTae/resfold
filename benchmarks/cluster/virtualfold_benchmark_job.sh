#!/usr/bin/env bash
# Unified Slurm wrapper for VirtualFold production benchmarks via benchmarks/run/resfold_benchmark.py.
# Supports 2k/4k/8k, FoldBench, CASP Batch A (--cases / --cases-file), 12k-32k length ladders,
# STAGE=check dry-run validation, and STAGE=score 0-GPU CPU scoring (USalign + CCP4 MonLib).
# Uses '+' instead of ',' inside --export values because Slurm splits commas in --export.
# Submit ONLY after explicit owner approval.
#
# Card-role notice (benchmarks/cluster/README.md):
# - fuse1 h100 (27:00.0, max_mem=1000G) is the card of record for timed/host-copy/ceiling runs.
# - fuse2 h100 (D8:00.0, max_mem=250G) has role 'searches,accuracy-folds'.
# - fuse3 pro6000-any (96 GiB, max_mem=480G) supports concurrent non-host-copy jobs on separate cards.
#
# Example sbatch invocations (one allowed command per ssh call, comma-free '+' env vars):
# 1) 2k/4k/8k paired control_bf16 vs virtualfold_bf16 on fuse1 H100 (27:00.0):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --cpus-per-task=16 --mem=240G -t 04:00:00 -J vf-bench-8k -o /mnt/fuse4_data/tae/measure/logs/vf-bench-8k-%j.log --open-mode=append --export=ALL,SF_NODE=fuse1,SF_CARD=h100,STAGE=fold,BACKEND=cute,MODELS=af3+boltz2,ARMS=control_bf16+virtualfold_bf16,CASES=2k_30gd+4k_10fd+8k_8vb4,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/virtualfold_2k_8k /home/tae/resfold/benchmarks/cluster/virtualfold_benchmark_job.sh'
#
# 2) FoldBench or CASP Batch A case list via CASES_FILE on fuse2 H100 (D8:00.0):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 06:00:00 -J vf-bench-list -o /mnt/fuse4_data/tae/measure/logs/vf-bench-list-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=fold,BACKEND=cute,MODELS=af3+boltz2,ARMS=virtualfold_bf16,CASES_FILE=/mnt/fuse4_data/tae/lists/casp_batch_a.txt,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/virtualfold_casp_a /home/tae/resfold/benchmarks/cluster/virtualfold_benchmark_job.sh'
#
# 3) 12k-32k scaling ladder with stop-after-oom on fuse1 H100 (27:00.0):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --cpus-per-task=16 --mem=512G -t 08:00:00 -J vf-bench-32k -o /mnt/fuse4_data/tae/measure/logs/vf-bench-32k-%j.log --open-mode=append --export=ALL,SF_NODE=fuse1,SF_CARD=h100,STAGE=fold,BACKEND=cute,MODELS=af3+boltz2,ARMS=virtualfold_bf16,CASES=12k_9r9h+16k_8wht+20k_31li+24k_9k09+28k_9cba+32k_9e7z,STOP_AFTER_OOM=1,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/virtualfold_12k_32k /home/tae/resfold/benchmarks/cluster/virtualfold_benchmark_job.sh'
#
# 4) 0-GPU CPU USalign + CCP4 MonLib scoring (skips card_guard.sh):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=16 --mem=64G -t 01:00:00 -J vf-bench-score -o /mnt/fuse4_data/tae/measure/logs/vf-bench-score-%j.log --open-mode=append --export=ALL,STAGE=score,MODELS=af3+boltz2,ARMS=control_bf16+virtualfold_bf16,CASES=2k_30gd+4k_10fd+8k_8vb4,SCORE_WORKERS=8,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/virtualfold_2k_8k /home/tae/resfold/benchmarks/cluster/virtualfold_benchmark_job.sh'

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO="/home/tae/resfold"
if [[ ! -d "$DEFAULT_REPO" ]]; then
  DEFAULT_REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
REPO="${SF_REPO:-$DEFAULT_REPO}"

STAGE="${STAGE:-check}"
case "$STAGE" in
  check|fold|score|all) ;;
  *)
    echo "ERROR: invalid STAGE='$STAGE' (expected check, fold, score, or all)" >&2
    exit 2
    ;;
esac

# Validate card-guard mode exclusivity up front (benchmarks/cluster/README.md).
if [[ -n "${SF_NODE:-}${SF_CARD:-}" ]] && [[ -n "${SF_REQUIRE_PCI_BUS:-}${SF_REQUIRE_PCI_BUS_TRIES:-}" ]]; then
  echo "ERROR: card guard conflict: set either SF_NODE+SF_CARD or SF_REQUIRE_PCI_BUS, never both" >&2
  exit 2
fi
if [[ ( -n "${SF_NODE:-}" && -z "${SF_CARD:-}" ) || ( -z "${SF_NODE:-}" && -n "${SF_CARD:-}" ) ]]; then
  echo "ERROR: card guard requires both SF_NODE and SF_CARD together, or neither" >&2
  exit 2
fi

USE_GPU=1
if [[ "$STAGE" == "score" || "$STAGE" == "check" ]]; then
  USE_GPU=0
fi

# Comma-free '+'-delimited parameters (converted locally to CSV for Python CLIs).
MODELS="${MODELS:-af3+boltz2}"
ARMS="${ARMS:-virtualfold_bf16}"
CASES="${CASES:-}"
CASES_FILE="${CASES_FILE:-}"
SEEDS="${SEEDS:-1}"
SYNTHETIC="${SYNTHETIC:-0}"
TOKENS="${TOKENS:-2048+4096+8192}"
BACKEND="${BACKEND:-cute}"
WARMUP="${WARMUP:-0}"
REPEATS="${REPEATS:-1}"
RECYCLES="${RECYCLES:-}"
STEPS="${STEPS:-}"
SAMPLES="${SAMPLES:-}"
BAND_ROWS="${BAND_ROWS:-64}"
TRIMUL_BAND="${TRIMUL_BAND:-256}"
CELL_TIMEOUT_S="${CELL_TIMEOUT_S:-7200}"
RESUME="${RESUME:-1}"
STOP_AFTER_OOM="${STOP_AFTER_OOM:-0}"
WRITE_STRUCTURES="${WRITE_STRUCTURES:-1}"
NO_COMM_EVENTS="${NO_COMM_EVENTS:-0}"
NO_SCORE_CACHE="${NO_SCORE_CACHE:-0}"
USALIGN_FAST="${USALIGN_FAST:-0}"
TRACE_TIMELINE="${TRACE_TIMELINE:-0}"
TRACE_INTERVAL_S="${TRACE_INTERVAL_S:-}"
SCORE_WORKERS="${SCORE_WORKERS:-1}"
MIN_FREE_RAM_GIB="${MIN_FREE_RAM_GIB:-0}"
WEIGHTS="${WEIGHTS:-}"

MODELS_CSV="${MODELS//+/,}"
ARMS_CSV="${ARMS//+/,}"
CASES_CSV="${CASES//+/,}"
SEEDS_CSV="${SEEDS//+/,}"
TOKENS_CSV="${TOKENS//+/,}"

# Mirror Python model-arm refusal up front so dry-run checks never hide an invalid combo.
if [[ ",$MODELS_CSV," == *",openfold3,"* ]] && [[ ",$ARMS_CSV," == *",virtualfold_"* ]]; then
  echo "ERROR: VirtualFold arms ($ARMS_CSV) support models af3 and boltz2 only (openfold3 refused)" >&2
  exit 2
fi
if [[ ",$ARMS_CSV," == *",virtualfold_bf16_tf32,"* ]] && [[ ",$MODELS_CSV," == *",boltz2,"* || ",$MODELS_CSV," == *",openfold3,"* ]]; then
  echo "ERROR: arm virtualfold_bf16_tf32 supports model af3 only until Boltz-2 Step 2 lands (got MODELS=$MODELS_CSV)" >&2
  exit 2
fi

if [[ "$USE_GPU" == "0" ]]; then
  # 0-GPU CPU scoring or dry-run check: skip gpu_env.sh and card_guard.sh cleanly.
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  if [[ -d /mnt/fuse4_data/tae ]]; then
    export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  else
    export SF_DATA="${SF_DATA:-${TMPDIR:-/tmp}/resfold_virtualfold_bench}"
  fi
  if [[ "$STAGE" == "score" ]]; then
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
  else
    if [[ -n "${PY:-}" ]]; then
      export PY
    elif [[ -x "$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python" ]]; then
      export PY="$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python"
    elif [[ -x "$SF_REPO/.venv/bin/python" ]]; then
      export PY="$SF_REPO/.venv/bin/python"
    else
      echo "ERROR: project Python environment not found; set PY" >&2
      exit 2
    fi
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: GPU stage '$STAGE' must run inside a Slurm job (SLURM_JOB_ID is unset)" >&2
    exit 2
  fi
  export BACKEND
  if [[ -z "${SF_REQUIRE_PCI_BUS:-}" && -z "${SF_NODE:-}${SF_CARD:-}" ]]; then
    export SF_NODE="fuse1"
    export SF_CARD="h100"
  fi
  # gpu_env.sh invokes card_guard.sh, loads spack CUDA 12.9.0, binds PY, and cd's to SF_REPO.
  source "$REPO/benchmarks/cluster/gpu_env.sh"

  if [[ -z "${SF_CARD_BUS:-}" && -n "${SF_REQUIRE_PCI_BUS:-}" ]]; then
    case "$SF_REQUIRE_PCI_BUS" in
      *" "*|*,*|*$'\t'*) ;;
      *)
        if command -v nvidia-smi >/dev/null 2>&1; then
          _resolved_bus="$(nvidia-smi -i "$SF_REQUIRE_PCI_BUS" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \t' || true)"
          export SF_CARD_BUS="${_resolved_bus:-$SF_REQUIRE_PCI_BUS}"
        else
          export SF_CARD_BUS="$SF_REQUIRE_PCI_BUS"
        fi
        ;;
    esac
  fi

  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  fi
  if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME/lib64" ]]; then
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

JOB_TAG="${SLURM_JOB_ID:-local}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${OUT_DIR:-$SF_DATA/measure/runs/virtualfold_${STAGE}_${RUN_TAG}}"

# Keep all caches, logs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/virtualfold_${JOB_TAG}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SF_DATA/cache/triton-resfold}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_virtualfold}"
export RESFOLD_CUTE_CACHE_DIR="${RESFOLD_CUTE_CACHE_DIR:-$SF_DATA/cache/cute-resfold}"

mkdir -p \
  "$TMPDIR" \
  "$TRITON_CACHE_DIR" \
  "$CUDA_CACHE_PATH" \
  "$MPLCONFIGDIR" \
  "$XDG_CACHE_HOME" \
  "$TORCH_HOME" \
  "$HF_HOME" \
  "$TORCH_EXTENSIONS_DIR" \
  "$RESFOLD_CUTE_CACHE_DIR" \
  "$SF_DATA/measure/logs" \
  "$OUT_DIR"

PREPARED_DIR="${PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
if [[ ! -d "$PREPARED_DIR" && -d "$SF_DATA/protein-sequence-input-data" ]]; then
  PREPARED_DIR="$SF_DATA/protein-sequence-input-data"
fi
USALIGN="${USALIGN:-$SF_DATA/tools/USalign/USalign}"
MONLIB="${MONLIB:-$SF_DATA/data/ccp4_monlib}"

commit="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_HEAD="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python executable not found or not executable: $PY" >&2
  exit 2
fi

if [[ "$USE_GPU" == "1" && -r /proc/meminfo ]]; then
  HOST_MEM_AVAIL_GIB="$(awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)"
  echo "Host MemAvailable: ${HOST_MEM_AVAIL_GIB} GiB"
  if awk -v req="$MIN_FREE_RAM_GIB" -v avail="$HOST_MEM_AVAIL_GIB" 'BEGIN { exit !(req + 0 > 0 && avail + 0 < req + 0) }'; then
    echo "ERROR: Host MemAvailable=${HOST_MEM_AVAIL_GIB} GiB < MIN_FREE_RAM_GIB=${MIN_FREE_RAM_GIB} GiB on ${SLURM_NODELIST:-$(hostname)}" >&2
    exit 3
  fi
fi

echo "=== VirtualFold Production Benchmark ($STAGE / $RUN_TAG) ==="
echo "STAGE: $STAGE  MODELS: $MODELS_CSV  ARMS: $ARMS_CSV  SEEDS: $SEEDS_CSV"
echo "CASES: ${CASES_CSV:-auto}  CASES_FILE: ${CASES_FILE:-unset}  SYNTHETIC: $SYNTHETIC"
echo "BACKEND: $BACKEND  WARMUP: $WARMUP  REPEATS: $REPEATS  STOP_AFTER_OOM: $STOP_AFTER_OOM  USALIGN_FAST: $USALIGN_FAST"
echo "SF_NODE: ${SF_NODE:-unset}  SF_CARD: ${SF_CARD:-unset}  SF_CARD_BUS: ${SF_CARD_BUS:-unset}  SF_REQUIRE_PCI_BUS: ${SF_REQUIRE_PCI_BUS:-unset}"
echo "Commit: $commit ($GIT_HEAD)  GitDirty: $GIT_DIRTY"
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  SLURM_JOB_ID: $JOB_TAG"
echo "Py: $PY  Out: $OUT_DIR  PreparedDir: $PREPARED_DIR"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi ${SF_CARD_BUS:+-i "$SF_CARD_BUS"} --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

_snapshot_node_isolation() {
  local dest="$1"
  local node="${SLURM_NODELIST:-$(hostname -s)}"
  {
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit=$commit"
    echo "slurm_job_id=${SLURM_JOB_ID:-local}"
    echo "slurm_nodelist=${SLURM_NODELIST:-local}"
    echo "sf_card_bus=${SF_CARD_BUS:-unset}"
    echo "sf_require_pci_bus=${SF_REQUIRE_PCI_BUS:-unset}"
    if [[ -r /proc/meminfo ]]; then
      echo "--- meminfo ---"
      grep -E '^(MemTotal|MemFree|MemAvailable):' /proc/meminfo || true
    fi
    echo "--- squeue -a -h -w $node ---"
    if command -v squeue >/dev/null 2>&1 && [[ -n "${SLURM_NODELIST:-}" ]]; then
      squeue -a -h -w "$node" 2>&1 || true
    else
      echo "(squeue unavailable or outside Slurm)"
    fi
    echo "--- scontrol show node $node -d ---"
    if command -v scontrol >/dev/null 2>&1 && [[ -n "${SLURM_NODELIST:-}" ]]; then
      scontrol show node "$node" -d 2>&1 || true
    else
      echo "(scontrol unavailable or outside Slurm)"
    fi
    if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
      echo "--- nvidia-smi ---"
      nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1 || true
    fi
  } > "$dest"
}

if [[ "$STAGE" == "check" ]]; then
  bash -n "${BASH_SOURCE[0]}"
  "$PY" -u "$REPO/benchmarks/run/resfold_benchmark.py" --help >/dev/null
  CHECK_ARGS=(
    "$PY" -u "$REPO/benchmarks/run/resfold_benchmark.py"
    --synthetic
    --tokens 16
    --models "$MODELS_CSV"
    --arms "$ARMS_CSV"
    --seeds "$SEEDS_CSV"
    --stage all
    --device cpu
    --backend torch
    --out "$OUT_DIR/check_dry_run"
    --dry-run
  )
  [[ "$USALIGN_FAST" != "1" ]] || CHECK_ARGS+=(--usalign-fast)
  "${CHECK_ARGS[@]}"
  echo "== done virtualfold_benchmark: dry-run check exit 0"
  exit 0
fi

BENCH_ARGS=(
  --models "$MODELS_CSV"
  --arms "$ARMS_CSV"
  --stage "$STAGE"
  --seeds "$SEEDS_CSV"
  --warmup "$WARMUP"
  --repeats "$REPEATS"
  --band-rows "$BAND_ROWS"
  --trimul-band "$TRIMUL_BAND"
  --cell-timeout-s "$CELL_TIMEOUT_S"
  --usalign "$USALIGN"
  --score-workers "$SCORE_WORKERS"
  --out "$OUT_DIR"
)

if [[ "$SYNTHETIC" == "1" ]]; then
  BENCH_ARGS+=(--synthetic --tokens "$TOKENS_CSV")
else
  BENCH_ARGS+=(--prepared-dir "$PREPARED_DIR")
fi
[[ -z "$CASES_CSV" ]] || BENCH_ARGS+=(--cases "$CASES_CSV")
[[ -z "$CASES_FILE" ]] || BENCH_ARGS+=(--cases-file "$CASES_FILE")
[[ -z "$RECYCLES" ]] || BENCH_ARGS+=(--recycles "$RECYCLES")
[[ -z "$STEPS" ]] || BENCH_ARGS+=(--steps "$STEPS")
[[ -z "$SAMPLES" ]] || BENCH_ARGS+=(--samples "$SAMPLES")
[[ -z "$WEIGHTS" ]] || BENCH_ARGS+=(--weights "$WEIGHTS")
if [[ -d "$MONLIB" ]]; then
  BENCH_ARGS+=(--monlib "$MONLIB")
fi
[[ "$RESUME" != "1" ]] || BENCH_ARGS+=(--resume)
[[ "$STOP_AFTER_OOM" != "1" ]] || BENCH_ARGS+=(--stop-after-oom)
[[ "$WRITE_STRUCTURES" != "0" ]] || BENCH_ARGS+=(--no-write-structures)
[[ "$NO_COMM_EVENTS" != "1" ]] || BENCH_ARGS+=(--no-comm-events)
[[ "$NO_SCORE_CACHE" != "1" ]] || BENCH_ARGS+=(--no-score-cache)
[[ "$USALIGN_FAST" != "1" ]] || BENCH_ARGS+=(--usalign-fast)
[[ "$TRACE_TIMELINE" != "1" ]] || BENCH_ARGS+=(--trace-timeline)
[[ -z "$TRACE_INTERVAL_S" ]] || BENCH_ARGS+=(--trace-interval-s "$TRACE_INTERVAL_S")

if [[ "$STAGE" == "score" ]]; then
  BENCH_ARGS+=(--device cpu --backend torch)
  "$PY" -u "$REPO/benchmarks/run/resfold_benchmark.py" "${BENCH_ARGS[@]}" "$@"
else
  BENCH_ARGS+=(--device cuda --backend "$BACKEND")
  _snapshot_node_isolation "$OUT_DIR/node_isolation_start.txt"
  trap '_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"' EXIT
  "$PY" -u "$REPO/benchmarks/run/resfold_benchmark.py" "${BENCH_ARGS[@]}" "$@"
  trap - EXIT
  _snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"
fi

echo "=== Completed VirtualFold Production Benchmark ($STAGE / $OUT_DIR) ==="
