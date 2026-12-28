#!/usr/bin/env bash
# Slurm wrapper for Gate 107: VirtualPair Falsification Probe (Checks A1, A2, B, C, and CPU scoring).
# Uses '+' instead of ',' inside --export values because Slurm splits commas in --export.
# Submit ONLY after explicit owner approval (Decisions 39, 40, 41).
#
# Example sbatch invocations (one allowed command per ssh call, comma-free '+' env vars):
# 1) Check A1 (J1) on fuse2 H100 D8:00.0 (row mode):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 00:20:00 -J rf-g107-j1 -o /mnt/fuse4_data/tae/measure/logs/rf-g107-j1-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=a1_l2,MODELS=af3+boltz2,CASES=4k_10fd+8k_8vb4,SEEDS=1,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate107_a1_l2 /home/tae/resfold/benchmarks/cluster/gate107_virtualpair_job.sh'
#
# 2) Check B (J3) SM120 preview on isolated fuse2 RTX 5090 98:00.0 (explicit-bus mode, SF_NODE/SF_CARD unset):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:5090:1 --cpus-per-task=16 --mem=128G -t 00:30:00 -J rf-g107-j3 -o /mnt/fuse4_data/tae/measure/logs/rf-g107-j3-%j.log --open-mode=append --export=ALL,SF_REQUIRE_PCI_BUS=98:00.0,SF_REQUIRE_PCI_BUS_TRIES=1,STAGE=b_sm120,SHAPES=4k_10fd+8k_8vb4+8k_dimer+16k_8wht,MODE_POLICY=auto,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate107_b_sm120 /home/tae/resfold/benchmarks/cluster/gate107_virtualpair_job.sh'
#
# 3) Check A2 (J2a/J2b) on fuse2 H100 D8:00.0:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:H100:1 --cpus-per-task=16 --mem=180G -t 01:20:00 -J rf-g107-j2a -o /mnt/fuse4_data/tae/measure/logs/rf-g107-j2a-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=h100,STAGE=a2_l3,MODELS=af3+boltz2,CASES=4k_10fd,SEEDS=1,MODE_POLICY=auto,A1_SUMMARY=/mnt/fuse4_data/tae/measure/runs/gate107_a1_l2/gate107_a1_l2_summary.json,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate107_a2_4k /home/tae/resfold/benchmarks/cluster/gate107_virtualpair_job.sh'
#
# 4) Check C (J4a/J4b) 16k_8wht E2E on fuse1 H100 27:00.0 (1000G RAM node):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --cpus-per-task=16 --mem=400G -t 02:30:00 -J rf-g107-j4a -o /mnt/fuse4_data/tae/measure/logs/rf-g107-j4a-%j.log --open-mode=append --export=ALL,SF_NODE=fuse1,SF_CARD=h100,STAGE=c_16k,MODELS=af3,CASES=16k_8wht,SEEDS=1,DIFF_L_DTYPE=bf16,AF3_ATOM_LAYOUT=packed,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate107_c_16k_af3 /home/tae/resfold/benchmarks/cluster/gate107_virtualpair_job.sh'
#
# 5) 0-GPU CPU USalign + CCP4 MonLib scoring (skips card_guard.sh):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --cpus-per-task=8 --mem=48G -t 00:30:00 -J rf-g107-j2as -o /mnt/fuse4_data/tae/measure/logs/rf-g107-j2as-%j.log --open-mode=append --export=ALL,STAGE=score,MODELS=af3+boltz2,CASES=4k_10fd,SEEDS=1,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate107_a2_4k /home/tae/resfold/benchmarks/cluster/gate107_virtualpair_job.sh'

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
  check|a1_l2|a2_l3|b_sm120|c_16k|score) ;;
  *)
    echo "ERROR: invalid STAGE='$STAGE' (expected check, a1_l2, a2_l3, b_sm120, c_16k, or score)" >&2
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
  # 0-GPU CPU scoring or local/cluster dry-run check: skip gpu_env.sh and card_guard.sh cleanly.
  export CUDA_VISIBLE_DEVICES=""
  export JAX_PLATFORMS=cpu
  export SF_REPO="$REPO"
  if [[ -d /mnt/fuse4_data/tae ]]; then
    export SF_DATA="${SF_DATA:-/mnt/fuse4_data/tae}"
  else
    export SF_DATA="${SF_DATA:-${TMPDIR:-/tmp}/resfold_gate107}"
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
    if [[ "$STAGE" == "b_sm120" ]]; then
      export SF_REQUIRE_PCI_BUS="98:00.0"
      export SF_REQUIRE_PCI_BUS_TRIES="${SF_REQUIRE_PCI_BUS_TRIES:-1}"
    elif [[ "$STAGE" == "c_16k" ]]; then
      export SF_NODE="fuse1"
      export SF_CARD="h100"
    else
      export SF_NODE="fuse2"
      export SF_CARD="h100"
    fi
  fi
  # gpu_env.sh invokes card_guard.sh, loads spack CUDA 12.9.0, binds PY, and cd's to SF_REPO.
  source "$REPO/benchmarks/cluster/gpu_env.sh"

  # In explicit-bus mode (e.g. fuse2 5090 preview), card_guard.sh validates SF_REQUIRE_PCI_BUS without
  # setting SF_CARD_BUS. Populate SF_CARD_BUS strictly from the single validated bus for nvidia-smi queries.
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
OUT_DIR="${OUT_DIR:-$SF_DATA/measure/runs/gate107_${STAGE}_${RUN_TAG}}"

# Keep all caches, logs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
fi

export TMPDIR="${TMPDIR:-$SF_DATA/tmp/gate107_${JOB_TAG}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SF_DATA/cache/triton-resfold}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate107}"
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
if [[ "$STAGE" == "c_16k" ]]; then
  CASES="${CASES:-16k_8wht}"
else
  CASES="${CASES:-4k_10fd+8k_8vb4}"
fi
SEEDS="${SEEDS:-1}"
SHAPES="${SHAPES:-4k_10fd+8k_8vb4+8k_dimer+16k_8wht}"
DIRECTIONS="${DIRECTIONS:-outgoing+incoming}"
MODE_POLICY="${MODE_POLICY:-auto}"
A1_SUMMARY="${A1_SUMMARY:-}"
CTRL_DIR="${CTRL_DIR:-$SF_DATA/measure/runs/gate79_4k_generalization/l3_folds}"
PREPARED_DIR="${PREPARED_DIR:-/home/tae/protein-sequence-input-data}"
if [[ ! -d "$PREPARED_DIR" && -d "$SF_DATA/protein-sequence-input-data" ]]; then
  PREPARED_DIR="$SF_DATA/protein-sequence-input-data"
fi
DIFF_L_DTYPE="${DIFF_L_DTYPE:-bf16}"
AF3_L_ORB_DTYPE="${AF3_L_ORB_DTYPE:-$DIFF_L_DTYPE}"
BOLTZ2_L_ORB_DTYPE="${BOLTZ2_L_ORB_DTYPE:-$DIFF_L_DTYPE}"
AF3_ATOM_LAYOUT="${AF3_ATOM_LAYOUT:-packed}"
WARMUP="${WARMUP:-3}"
REPEATS="${REPEATS:-30}"
SAMPLES="${SAMPLES:-5}"
STEPS="${STEPS:-200}"
RECYCLES="${RECYCLES:-}"
RESUME="${RESUME:-1}"
SCORE_TARGET="${SCORE_TARGET:-auto}"
SCORE_WORKERS="${SCORE_WORKERS:-1}"
USALIGN="${USALIGN:-$SF_DATA/tools/USalign/USalign}"
USALIGN_FAST="${USALIGN_FAST:-0}"
MONLIB="${MONLIB:-$SF_DATA/data/ccp4_monlib}"

MODELS_CSV="${MODELS//+/,}"
CASES_CSV="${CASES//+/,}"
SEEDS_CSV="${SEEDS//+/,}"
SHAPES_CSV="${SHAPES//+/,}"
DIRECTIONS_CSV="${DIRECTIONS//+/,}"
SEED_FIRST="${SEEDS_CSV%%,*}"

GIT_HEAD="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

echo "=== ResFold Gate 107 VirtualPair ($STAGE / $RUN_TAG) ==="
echo "STAGE: $STAGE  MODELS: $MODELS  CASES: $CASES  SEEDS: $SEEDS  SHAPES: $SHAPES"
echo "MODE_POLICY: $MODE_POLICY  A1_SUMMARY: ${A1_SUMMARY:-unset}  DIFF_L_DTYPE: $DIFF_L_DTYPE  AF3_ATOM_LAYOUT: $AF3_ATOM_LAYOUT  USALIGN_FAST: $USALIGN_FAST"
echo "SF_NODE: ${SF_NODE:-unset}  SF_CARD: ${SF_CARD:-unset}  SF_CARD_BUS: ${SF_CARD_BUS:-unset}  SF_REQUIRE_PCI_BUS: ${SF_REQUIRE_PCI_BUS:-unset}"
echo "Commit: $GIT_HEAD  GitDirty: $GIT_DIRTY"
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
    "$PY" -u "$REPO/benchmarks/kernels/gate107_sm120_prebutterfly_trimul_bench.py" \
      --check-only \
      --shapes "$SHAPES_CSV" \
      --directions "$DIRECTIONS_CSV" \
      --mode-policy "$MODE_POLICY"
    if [[ -f "$REPO/benchmarks/accuracy/gate107_virtualpair_probe.py" ]]; then
      "$PY" -u "$REPO/benchmarks/accuracy/gate107_virtualpair_probe.py" \
        --stage check \
        --device cpu
    fi
    echo "== done gate107: dry-run exit 0"
    exit 0
    ;;

  a1_l2)
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate107_virtualpair_probe.py"
      --stage l2_probe
      --models "$MODELS_CSV"
      --cases "$CASES_CSV"
      --seeds "$SEEDS_CSV"
      --out-dir "$OUT_DIR"
      --prepared-dir "$PREPARED_DIR"
      --mode-policy "$MODE_POLICY"
      --backend "$BACKEND"
      --device cuda
    )
    if [[ -n "$RECYCLES" ]]; then
      CMD+=(--recycles "$RECYCLES")
    fi
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    ;;

  a2_l3)
    if [[ ",$CASES_CSV," == *",4k_10fd,"* && ! -d "$CTRL_DIR" ]]; then
      echo "ERROR: preflight failed: CTRL_DIR='$CTRL_DIR' does not exist for STAGE=a2_l3 4k_10fd" >&2
      exit 2
    fi
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate107_virtualpair_probe.py"
      --stage l3_fold
      --models "$MODELS_CSV"
      --cases "$CASES_CSV"
      --seeds "$SEEDS_CSV"
      --out-dir "$OUT_DIR"
      --ctrl-dir "$CTRL_DIR"
      --prepared-dir "$PREPARED_DIR"
      --mode-policy "$MODE_POLICY"
      --backend "$BACKEND"
      --device cuda
    )
    if [[ -n "$A1_SUMMARY" ]]; then
      CMD+=(--a1-summary "$A1_SUMMARY")
    fi
    if [[ -n "$SAMPLES" ]]; then
      CMD+=(--samples "$SAMPLES")
    fi
    if [[ -n "$STEPS" ]]; then
      CMD+=(--steps "$STEPS")
    fi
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
    ;;

  b_sm120)
    _snapshot_node_isolation "$OUT_DIR/node_isolation_start.txt"
    trap '_snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"' EXIT
    CMD=(
      "$PY" -u "$REPO/benchmarks/kernels/gate107_sm120_prebutterfly_trimul_bench.py"
      --shapes "$SHAPES_CSV"
      --directions "$DIRECTIONS_CSV"
      --mode-policy "$MODE_POLICY"
      --warmup "$WARMUP"
      --repeats "$REPEATS"
      --prepared-dir "$PREPARED_DIR"
      --out-json "$OUT_DIR/gate107_b_sm120_trimul.json"
      --device cuda:0
    )
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    trap - EXIT
    _snapshot_node_isolation "$OUT_DIR/node_isolation_end.txt"
    ;;

  c_16k)
    CMD=(
      "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py"
      --stage bench_l4
      --out "$OUT_DIR"
      --prepared-dir "$PREPARED_DIR"
      --cases "$CASES_CSV"
      --models "$MODELS_CSV"
      --arms stage2_whole_trunk_cyclic
      --seed "$SEED_FIRST"
      --samples "$SAMPLES"
      --steps "$STEPS"
      --backend "$BACKEND"
      --l-orb-backend cute
      --bmm-dtype bf16
      --af3-l-orb-dtype "$AF3_L_ORB_DTYPE"
      --boltz2-l-orb-dtype "$BOLTZ2_L_ORB_DTYPE"
      --opm-mode auto
      --atom-layout "$AF3_ATOM_LAYOUT"
      --stream-confidence-threshold 6000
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
    ;;

  score)
    EFF_SCORE_TARGET="$SCORE_TARGET"
    if [[ "$EFF_SCORE_TARGET" == "auto" ]]; then
      if [[ ",$CASES_CSV," == *",16k_8wht,"* || -f "$OUT_DIR/gate105_bench_manifest.json" || -d "$OUT_DIR/l4_folds" ]]; then
        EFF_SCORE_TARGET="c_16k"
      else
        EFF_SCORE_TARGET="a2"
      fi
    fi

    if [[ "$EFF_SCORE_TARGET" == "c_16k" ]]; then
      CMD=(
        "$PY" -u "$REPO/benchmarks/accuracy/gate105_whole_trunk_bench.py"
        --stage score_l3
        --out "$OUT_DIR"
        --ctrl-folds-dir "$CTRL_DIR"
        --prepared-dir "$PREPARED_DIR"
        --cases "$CASES_CSV"
        --models "$MODELS_CSV"
        --arms stage2_whole_trunk_cyclic
        --seed "$SEED_FIRST"
        --samples "$SAMPLES"
        --steps "$STEPS"
        --usalign "$USALIGN"
        --monlib "$MONLIB"
        --score-workers "$SCORE_WORKERS"
      )
    else
      if [[ ",$CASES_CSV," == *",4k_10fd,"* && ! -d "$CTRL_DIR" ]]; then
        echo "ERROR: preflight failed: CTRL_DIR='$CTRL_DIR' does not exist for STAGE=score 4k_10fd" >&2
        exit 2
      fi
      CMD=(
        "$PY" -u "$REPO/benchmarks/accuracy/gate107_virtualpair_probe.py"
        --stage score
        --models "$MODELS_CSV"
        --cases "$CASES_CSV"
        --seeds "$SEEDS_CSV"
        --out-dir "$OUT_DIR"
        --ctrl-dir "$CTRL_DIR"
        --prepared-dir "$PREPARED_DIR"
        --usalign "$USALIGN"
        --monlib "$MONLIB"
        --score-workers "$SCORE_WORKERS"
      )
    fi
    if [[ "$USALIGN_FAST" == "1" ]]; then
      CMD+=(--usalign-fast)
    fi
    if (( $# > 0 )); then
      CMD+=("$@")
    fi
    "${CMD[@]}"
    ;;
esac

echo "=== Completed Gate 107 ($STAGE / $OUT_DIR) ==="
