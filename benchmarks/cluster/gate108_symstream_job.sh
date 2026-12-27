#!/usr/bin/env bash
# Unified Slurm wrapper for Gate 108 (SymStream): P1 HostStack L_orb, P3a Pure-CS Ring-Window
# A/B + 16k M=2 T_A=1 PCIe proof + 4k_10fd E2E, P3b 8k_8vb4 Pure-CS E2E, and 0-GPU CPU scoring.
# Uses '+' instead of ',' inside --export values because Slurm splits commas in --export.
# Submit ONLY after explicit owner approval.
#
# Card-role notice (benchmarks/cluster/README.md):
# - fuse2 h100 (D8:00.0, max_mem=250G) has role 'searches,accuracy-folds'; use it for timed or
#   host-copy runs ONLY with explicit owner approval.
# - fuse1 h100 (27:00.0, max_mem=1000G) is the card of record for 'time,host-copies,ceilings-of-record'.
#   Override SF_NODE=fuse1,SF_CARD=h100 (with --nodelist=fuse1) for card-of-record timed/PCIe runs.
#
# Example sbatch invocations (one allowed command per ssh call, comma-free '+' env vars):
# 1) P1 HostStack L_orb parity + 10/10 determinism + overlap on fuse2 H100 D8:00.0:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 00:45:00 -J rf-g108-p1 -o /mnt/fuse4_data/tae/measure/logs/rf-g108-p1-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=p1_host_l_orb,MODELS=af3+boltz2,CASES=4k_10fd,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate108_p1_host_l_orb /home/tae/resfold/benchmarks/cluster/gate108_symstream_job.sh'
#
# 2) P3a Ring-Window A/B + 16k M=2 T_A=1 PCIe proof + Pure-CS 4k_10fd E2E on fuse2 H100 D8:00.0:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 01:30:00 -J rf-g108-p3a -o /mnt/fuse4_data/tae/measure/logs/rf-g108-p3a-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=p3a_ring_pcie,MODELS=af3+boltz2,CASES=4k_10fd,SHAPES=4k_10fd+8k_8vb4+16k_8wht,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate108_p3a_ring_pcie /home/tae/resfold/benchmarks/cluster/gate108_symstream_job.sh'
#
# 3) P3b Pure-CS 8k_8vb4 E2E on fuse2 H100 D8:00.0:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 02:30:00 -J rf-g108-p3b -o /mnt/fuse4_data/tae/measure/logs/rf-g108-p3b-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=p3b_ring_8k,MODELS=af3+boltz2,CASES=8k_8vb4,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate108_p3b_ring_8k /home/tae/resfold/benchmarks/cluster/gate108_symstream_job.sh'
#
# 4) 0-GPU CPU USalign + CCP4 MonLib scoring (skips card_guard.sh):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 00:30:00 -J rf-g108-score -o /mnt/fuse4_data/tae/measure/logs/rf-g108-score-%j.log --open-mode=append --export=ALL,STAGE=score,MODELS=af3+boltz2,CASES=4k_10fd,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate108_p3a_ring_pcie /home/tae/resfold/benchmarks/cluster/gate108_symstream_job.sh'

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
  check|p1_host_l_orb|p3a_ring_pcie|p3b_ring_8k|score) ;;
  *)
    echo "ERROR: invalid STAGE='$STAGE' (expected check, p1_host_l_orb, p3a_ring_pcie, p3b_ring_8k, or score)" >&2
    exit 2
    ;;
esac

# Validate card-guard mode exclusivity up front (benchmarks/cluster/README.md:198-213).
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

if [[ "$USE_GPU" == "0" ]]; then
  # 0-GPU CPU scoring or dry-run check: skip gpu_env.sh and card_guard.sh cleanly.
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  if [[ -d /mnt/fuse4_data/tae ]]; then
    export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  else
    export SF_DATA="${SF_DATA:-${TMPDIR:-/tmp}/resfold_gate108}"
  fi
  if [[ "$STAGE" == "score" ]]; then
    export PY="${SCORE_PY:-$SF_DATA/venvs/bench_v2/bioir-0.2.2/bin/python}"
  else
    if [[ -n "${PY:-}" ]]; then
      export PY
    elif [[ -x "$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python" ]]; then
      export PY="$SF_DATA/venvs/streamfold-cute020-py312-20261028/bin/python"
    elif [[ -x "$SF_REPO/.venv/bin/python" ]]; then
      export PY="$SF_REPO/.venv/bin/python"
    else
      export PY="$(command -v python3)"
    fi
  fi
  export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  cd "$SF_REPO"
else
  export BACKEND="${BACKEND:-cute}"
  # Support BOTH row mode (SF_NODE+SF_CARD) and explicit-bus mode (SF_REQUIRE_PCI_BUS with SF_NODE/SF_CARD unset).
  if [[ -z "${SF_REQUIRE_PCI_BUS:-}" && -z "${SF_NODE:-}${SF_CARD:-}" ]]; then
    export SF_NODE="fuse2"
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
OUT_DIR="${OUT_DIR:-$SF_DATA/measure/runs/gate108_${STAGE}_${RUN_TAG}}"

# Keep all caches, logs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate108_${JOB_TAG}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SF_DATA/cache/triton-resfold}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate108}"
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

# Comma-free '+'-delimited parameters (converted locally to CSV for Python CLIs).
MODELS="${MODELS:-af3+boltz2}"
if [[ "$STAGE" == "p3b_ring_8k" ]]; then
  CASES="${CASES:-8k_8vb4}"
else
  CASES="${CASES:-4k_10fd}"
fi
ARMS="${ARMS:-stage2_whole_trunk_cyclic}"
SHAPES="${SHAPES:-4k_10fd+8k_8vb4+16k_8wht}"
DIRECTIONS="${DIRECTIONS:-outgoing+incoming}"
SEED="${SEED:-1}"
SAMPLES="${SAMPLES:-5}"
STEPS="${STEPS:-200}"
RECYCLES="${RECYCLES:-}"
BACKEND="${BACKEND:-cute}"
L_ORB_BACKEND="${L_ORB_BACKEND:-cute}"
L_ORB_DTYPE="${L_ORB_DTYPE:-bf16}"
AF3_L_ORB_DTYPE="${AF3_L_ORB_DTYPE:-$L_ORB_DTYPE}"
BOLTZ2_L_ORB_DTYPE="${BOLTZ2_L_ORB_DTYPE:-$L_ORB_DTYPE}"
L_ORB_OFFLOAD="${L_ORB_OFFLOAD:-auto}"
L_ORB_OFFLOAD_MAX_GIB="${L_ORB_OFFLOAD_MAX_GIB:-16.0}"
L_ORB_PREFETCH_DEPTH="${L_ORB_PREFETCH_DEPTH:-1}"
ATOM_LAYOUT="${ATOM_LAYOUT:-padded}"
CHANNEL_CHUNK="${CHANNEL_CHUNK:-32}"
OOC_CHANNEL_CHUNK="${OOC_CHANNEL_CHUNK:-16}"
OOC_ROW_BAND="${OOC_ROW_BAND:-256}"
OOC_DIRECTION="${OOC_DIRECTION:-outgoing}"
WARMUP="${WARMUP:-3}"
REPEATS="${REPEATS:-15}"
RESUME="${RESUME:-1}"
CTRL_DIR="${CTRL_DIR:-$SF_DATA/measure/runs/gate97_4k_ab_pro6000/l3_folds}"
PREPARED_DIR="${PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
if [[ ! -d "$PREPARED_DIR" && -d "$SF_DATA/protein-sequence-input-data" ]]; then
  PREPARED_DIR="$SF_DATA/protein-sequence-input-data"
fi
SCORE_WORKERS="${SCORE_WORKERS:-1}"
USALIGN="${USALIGN:-$SF_DATA/tools/USalign/USalign}"
MONLIB="${MONLIB:-$SF_DATA/data/ccp4_monlib}"

MODELS_CSV="${MODELS//+/,}"
CASES_CSV="${CASES//+/,}"
ARMS_CSV="${ARMS//+/,}"
SHAPES_CSV="${SHAPES//+/,}"
DIRECTIONS_CSV="${DIRECTIONS//+/,}"
CASE_FIRST="${CASES_CSV%%,*}"

commit="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_HEAD="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

echo "=== ResFold Gate 108 SymStream ($STAGE / $RUN_TAG) ==="
echo "STAGE: $STAGE  MODELS: $MODELS  CASES: $CASES  ARMS: $ARMS  SHAPES: $SHAPES"
echo "BACKEND: $BACKEND  L_ORB_BACKEND: $L_ORB_BACKEND  L_ORB_DTYPE: $L_ORB_DTYPE  L_ORB_OFFLOAD: $L_ORB_OFFLOAD"
echo "SF_NODE: ${SF_NODE:-unset}  SF_CARD: ${SF_CARD:-unset}  SF_CARD_BUS: ${SF_CARD_BUS:-unset}  SF_REQUIRE_PCI_BUS: ${SF_REQUIRE_PCI_BUS:-unset}"
echo "Commit: $commit ($GIT_HEAD)  GitDirty: $GIT_DIRTY"
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  SLURM_JOB_ID: $JOB_TAG"
echo "Py: $PY  Out: $OUT_DIR  CtrlDir: $CTRL_DIR  PreparedDir: $PREPARED_DIR"
if [[ "$USE_GPU" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi ${SF_CARD_BUS:+-i "$SF_CARD_BUS"} --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader
fi

if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python executable not found or not executable: $PY" >&2
  exit 2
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
  } > "$dest"
}

case "$STAGE" in
  check)
    bash -n "${BASH_SOURCE[0]}"
    "$PY" -u "$REPO/benchmarks/accuracy/gate108_host_l_orb_probe.py" --stage check
    "$PY" -u "$REPO/benchmarks/accuracy/gate108_ring_window_probe.py" --stage check
    echo "== done gate108: dry-run check exit 0"
    exit 0
    ;;

  p1_host_l_orb)
    _snapshot_node_isolation "$OUT_DIR/node_isolation_start.txt"
    trap '_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"' EXIT
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate108_host_l_orb_probe.py"
      --stage parity_gpu
      --models "$MODELS_CSV"
      --case "$CASE_FIRST"
      --prepared-dir "$PREPARED_DIR"
      --device cuda:0
      --l-orb-backend "$L_ORB_BACKEND"
      --l-orb-dtype "$L_ORB_DTYPE"
      --prefetch-depth "$L_ORB_PREFETCH_DEPTH"
      --samples "$SAMPLES"
      --warmup "$WARMUP"
      --repeats "$REPEATS"
      --seed "$SEED"
      --out "$OUT_DIR"
    )
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    trap - EXIT
    _snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"
    ;;

  p3a_ring_pcie)
    _snapshot_node_isolation "$OUT_DIR/node_isolation_start.txt"
    trap '_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"' EXIT
    echo "--- [P3a 1/3] Paired A/B TriMul (ring_window vs fft) ---"
    "$PY" -u "$REPO/benchmarks/accuracy/gate108_ring_window_probe.py" \
      --stage ab_trimul_gpu \
      --shapes "$SHAPES_CSV" \
      --directions "$DIRECTIONS_CSV" \
      --backend "$BACKEND" \
      --dtype bf16 \
      --bmm-dtype bf16 \
      --channel-chunk "$CHANNEL_CHUNK" \
      --warmup "$WARMUP" \
      --repeats "$REPEATS" \
      --seed "$SEED" \
      --device cuda:0 \
      --out "$OUT_DIR"

    echo "--- [P3a 2/3] Single-Block 16k M=2 T_A=1 PCIe Proof ---"
    "$PY" -u "$REPO/benchmarks/accuracy/gate108_ring_window_probe.py" \
      --stage pcie_16k_m2 \
      --n-tokens 16384 \
      --m-copies 2 \
      --channels 128 \
      --direction "$OOC_DIRECTION" \
      --backend "$BACKEND" \
      --dtype bf16 \
      --bmm-dtype bf16 \
      --channel-chunk "$OOC_CHANNEL_CHUNK" \
      --row-band "$OOC_ROW_BAND" \
      --seed "$SEED" \
      --device cuda:0 \
      --out "$OUT_DIR"

    echo "--- [P3a 3/3] Pure-CS Whole-Trunk E2E ($CASES_CSV / $MODELS_CSV) ---"
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py"
      --stage bench_l4
      --out "$OUT_DIR"
      --prepared-dir "$PREPARED_DIR"
      --cases "$CASES_CSV"
      --models "$MODELS_CSV"
      --arms "$ARMS_CSV"
      --seed "$SEED"
      --samples "$SAMPLES"
      --steps "$STEPS"
      --backend "$BACKEND"
      --l-orb-backend "$L_ORB_BACKEND"
      --bmm-dtype bf16
      --channel-chunk "$CHANNEL_CHUNK"
      --af3-l-orb-dtype "$AF3_L_ORB_DTYPE"
      --boltz2-l-orb-dtype "$BOLTZ2_L_ORB_DTYPE"
      --l-orb-offload "$L_ORB_OFFLOAD"
      --l-orb-offload-max-gib "$L_ORB_OFFLOAD_MAX_GIB"
      --l-orb-prefetch-depth "$L_ORB_PREFETCH_DEPTH"
      --atom-layout "$ATOM_LAYOUT"
      --stream-confidence-threshold 6000
      --pure-cs
    )
    if [[ -n "$RECYCLES" ]]; then
      CMD+=(--recycles "$RECYCLES")
    fi
    if [[ "$RESUME" == "1" ]]; then
      CMD+=(--resume)
    fi
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    trap - EXIT
    _snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"
    ;;

  p3b_ring_8k)
    _snapshot_node_isolation "$OUT_DIR/node_isolation_start.txt"
    trap '_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"' EXIT
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py"
      --stage bench_l4
      --out "$OUT_DIR"
      --prepared-dir "$PREPARED_DIR"
      --cases "$CASES_CSV"
      --models "$MODELS_CSV"
      --arms "$ARMS_CSV"
      --seed "$SEED"
      --samples "$SAMPLES"
      --steps "$STEPS"
      --backend "$BACKEND"
      --l-orb-backend "$L_ORB_BACKEND"
      --bmm-dtype bf16
      --channel-chunk "$CHANNEL_CHUNK"
      --af3-l-orb-dtype "$AF3_L_ORB_DTYPE"
      --boltz2-l-orb-dtype "$BOLTZ2_L_ORB_DTYPE"
      --l-orb-offload "$L_ORB_OFFLOAD"
      --l-orb-offload-max-gib "$L_ORB_OFFLOAD_MAX_GIB"
      --l-orb-prefetch-depth "$L_ORB_PREFETCH_DEPTH"
      --atom-layout "$ATOM_LAYOUT"
      --stream-confidence-threshold 6000
      --pure-cs
    )
    if [[ -n "$RECYCLES" ]]; then
      CMD+=(--recycles "$RECYCLES")
    fi
    if [[ "$RESUME" == "1" ]]; then
      CMD+=(--resume)
    fi
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    trap - EXIT
    _snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"
    ;;

  score)
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py"
      --stage score_l3
      --out "$OUT_DIR"
      --ctrl-folds-dir "$CTRL_DIR"
      --prepared-dir "$PREPARED_DIR"
      --cases "$CASES_CSV"
      --models "$MODELS_CSV"
      --arms "$ARMS_CSV"
      --seed "$SEED"
      --samples "$SAMPLES"
      --steps "$STEPS"
      --usalign "$USALIGN"
      --monlib "$MONLIB"
      --score-workers "$SCORE_WORKERS"
    )
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    ;;
esac

echo "=== Completed Gate 108 ($STAGE / $OUT_DIR) ==="
