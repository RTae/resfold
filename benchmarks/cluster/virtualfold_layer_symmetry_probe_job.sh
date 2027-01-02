#!/usr/bin/env bash
# Slurm wrapper for the read-only per-layer inter-copy 2D pair symmetry probe
# (benchmarks/accuracy/virtualfold_layer_symmetry_probe.py).
# Supports STAGE=check (0-GPU dry-run) and STAGE=probe (GPU trace on 4k/8k symmetric assemblies).
# Uses '+' instead of ',' inside --export values because Slurm splits commas in --export.
# Submit ONLY after explicit owner approval.
#
# Card-role notice (benchmarks/cluster/README.md):
# - fuse1 h100 (27:00.0, max_mem=1000G) is the card of record for timed/host-copy runs.
# - fuse2 h100 (D8:00.0, max_mem=250G) has role 'searches,accuracy-folds'.
# - fuse3 pro6000-any (96 GiB, max_mem=480G) supports concurrent non-host-copy jobs on separate cards.
#
# Example sbatch invocation (one allowed command per ssh call, comma-free '+' env vars):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --cpus-per-task=16 --mem=240G -t 04:00:00 -J vf-layersym -o /mnt/fuse4_data/tae/measure/logs/vf-layersym-%j.log --open-mode=append --export=ALL,SF_NODE=fuse1,SF_CARD=h100,STAGE=probe,CASES=4k_10fd+8k_8vb4,MODE=raw+canonical_dedup,RESUME=1,BACKEND=cute,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/virtualfold_layer_symmetry_probe /home/tae/resfold/benchmarks/cluster/virtualfold_layer_symmetry_probe_job.sh'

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
  check|probe) ;;
  *)
    echo "ERROR: invalid STAGE='$STAGE' (expected check or probe)" >&2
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
if [[ "$STAGE" == "check" ]]; then
  USE_GPU=0
fi

# Comma-free '+'-delimited parameters (converted locally to CSV for Python CLIs).
CASES="${CASES:-4k_10fd+8k_8vb4}"
EXTRA_PREPARED_DIRS="${EXTRA_PREPARED_DIRS:-}"
MODE="${MODE:-both}"
RESUME="${RESUME:-0}"
RECYCLES="${RECYCLES:-10}"
STEPS="${STEPS:-200}"
SAMPLES="${SAMPLES:-1}"
SEED="${SEED:-1}"
BACKEND="${BACKEND:-cute}"
DTYPE="${DTYPE:-bf16}"
DIFFUSION_CACHE_DTYPE="${DIFFUSION_CACHE_DTYPE:-auto}"
EXECUTION="${EXECUTION:-auto}"
BAND_ROWS="${BAND_ROWS:-64}"
TRIMUL_BAND="${TRIMUL_BAND:-256}"
MAX_ROWS="${MAX_ROWS:-0}"
EXACT_TOL="${EXACT_TOL:-0.001}"
CUDA_GRAPH="${CUDA_GRAPH:-0}"
TRUNK_ONLY="${TRUNK_ONLY:-0}"
DUMP_HEATMAP_NPZ="${DUMP_HEATMAP_NPZ:-}"
HEATMAP_GRID_BINS="${HEATMAP_GRID_BINS:-192}"
WEIGHTS="${WEIGHTS:-}"
MIN_FREE_RAM_GIB="${MIN_FREE_RAM_GIB:-0}"

case "$RESUME" in
  0|1) ;;
  *)
    echo "ERROR: invalid RESUME='$RESUME' (expected 0 or 1)" >&2
    exit 2
    ;;
esac

case "$TRUNK_ONLY" in
  0|1) ;;
  *)
    echo "ERROR: invalid TRUNK_ONLY='$TRUNK_ONLY' (expected 0 or 1)" >&2
    exit 2
    ;;
esac

CASES_CSV="${CASES//+/,}"
EXTRA_PREPARED_DIRS_CSV="${EXTRA_PREPARED_DIRS//+/,}"
MODE_CSV="${MODE//+/,}"

if [[ "$USE_GPU" == "0" ]]; then
  # 0-GPU dry-run check: skip gpu_env.sh and card_guard.sh cleanly.
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  if [[ -d /mnt/fuse4_data/tae ]]; then
    export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  else
    export SF_DATA="${SF_DATA:-${TMPDIR:-/tmp}/resfold_layer_symmetry_probe}"
  fi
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
OUT_DIR="${OUT_DIR:-$SF_DATA/measure/runs/virtualfold_layer_symmetry_probe_${STAGE}_${RUN_TAG}}"

# Keep all caches, logs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
  if [[ -n "$DUMP_HEATMAP_NPZ" ]]; then
    case "$DUMP_HEATMAP_NPZ" in
      /home/*|[^/]*)
        echo "ERROR: DUMP_HEATMAP_NPZ='$DUMP_HEATMAP_NPZ' must be an absolute path under \$SF_DATA, not /home" >&2
        exit 2
        ;;
    esac
  fi
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/virtualfold_layersym_${JOB_TAG}}"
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

echo "=== VirtualFold Layer Symmetry Probe ($STAGE / $RUN_TAG) ==="
echo "STAGE: $STAGE  CASES: $CASES_CSV  MODE: $MODE_CSV  RESUME: $RESUME  RECYCLES: $RECYCLES  STEPS: $STEPS  SAMPLES: $SAMPLES  SEED: $SEED"
echo "BACKEND: $BACKEND  DTYPE: $DTYPE  DIFFUSION_CACHE_DTYPE: $DIFFUSION_CACHE_DTYPE  EXECUTION: $EXECUTION"
echo "BAND_ROWS: $BAND_ROWS  TRIMUL_BAND: $TRIMUL_BAND  MAX_ROWS: $MAX_ROWS  EXACT_TOL: $EXACT_TOL  CUDA_GRAPH: $CUDA_GRAPH"
echo "TRUNK_ONLY: $TRUNK_ONLY  HEATMAP_GRID_BINS: $HEATMAP_GRID_BINS  DUMP_HEATMAP_NPZ: ${DUMP_HEATMAP_NPZ:-unset}"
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

PROBE_ARGS=(
  --cases "$CASES_CSV"
  --prepared-dir "$PREPARED_DIR"
  --mode "$MODE_CSV"
  --recycles "$RECYCLES"
  --steps "$STEPS"
  --samples "$SAMPLES"
  --seed "$SEED"
  --device cuda
  --backend "$BACKEND"
  --dtype "$DTYPE"
  --diffusion-cache-dtype "$DIFFUSION_CACHE_DTYPE"
  --execution "$EXECUTION"
  --band-rows "$BAND_ROWS"
  --trimul-band "$TRIMUL_BAND"
  --max-rows "$MAX_ROWS"
  --exact-tol "$EXACT_TOL"
  --heatmap-grid-bins "$HEATMAP_GRID_BINS"
  --out-json "$OUT_DIR/layer_symmetry_probe.json"
  --out-csv "$OUT_DIR/layer_symmetry_probe.csv"
)

[[ "$RESUME" != "1" ]] || PROBE_ARGS+=(--resume)
[[ "$TRUNK_ONLY" != "1" ]] || PROBE_ARGS+=(--trunk-only)
[[ "$CUDA_GRAPH" != "1" ]] || PROBE_ARGS+=(--cuda-graph)
[[ -z "$DUMP_HEATMAP_NPZ" ]] || PROBE_ARGS+=(--dump-heatmap-npz "$DUMP_HEATMAP_NPZ")
[[ -z "$WEIGHTS" ]] || PROBE_ARGS+=(--weights "$WEIGHTS")
[[ -z "$EXTRA_PREPARED_DIRS_CSV" ]] || PROBE_ARGS+=(--extra-prepared-dirs "$EXTRA_PREPARED_DIRS_CSV")

if [[ "$STAGE" == "check" ]]; then
  bash -n "${BASH_SOURCE[0]}"
  "$PY" -u "$REPO/benchmarks/accuracy/virtualfold_layer_symmetry_probe.py" --help >/dev/null
  "$PY" -u -c "import sys; from benchmarks.accuracy import virtualfold_layer_symmetry_probe as p; ns = p.build_parser().parse_args(sys.argv[1:]); print('CHECK_PARSED_MODES=' + ','.join(p._resolve_modes(ns.mode))); print('CHECK_PARSED_RESUME=' + str(int(bool(ns.resume)))); print('CHECK_PARSED_TRUNK_ONLY=' + str(int(bool(ns.trunk_only)))); print('CHECK_PARSED_DUMP_HEATMAP_NPZ=' + ('' if ns.dump_heatmap_npz is None else str(ns.dump_heatmap_npz))); print('CHECK_PARSED_HEATMAP_GRID_BINS=' + str(ns.heatmap_grid_bins))" "${PROBE_ARGS[@]}" "$@"
  echo "== done virtualfold_layer_symmetry_probe: dry-run check exit 0"
  exit 0
fi

_snapshot_node_isolation "$OUT_DIR/node_isolation_start.txt"
trap '_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"' EXIT
"$PY" -u "$REPO/benchmarks/accuracy/virtualfold_layer_symmetry_probe.py" "${PROBE_ARGS[@]}" "$@"
trap - EXIT
_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"

echo "=== Completed VirtualFold Layer Symmetry Probe ($STAGE / $OUT_DIR) ==="
