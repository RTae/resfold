#!/usr/bin/env bash
# Ready-to-submit 0-GPU CPU Slurm wrapper for third-party structure cross-checking
# (USalign, CA lDDT, third-party DockQ v2 CLI, pinned CCP4 monlib geometry, optional OpenStructure ost CLI).
#
# Submit after owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --cpus-per-task=8 --mem=48G -t 01:00:00 -J crosscheck-4k -o /mnt/fuse4_data/tae/measure/logs/crosscheck-4k-%j.log --export=ALL,CROSSCHECK_CHECK_OST=1,CROSSCHECK_FETCH_MONLIB=1 /home/tae/resfold/benchmarks/cluster/crosscheck_third_party_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
DEFAULT_PY="$SCRATCH/venvs/boltz-cp-scoring/bin/python"
if [[ -x "$SCRATCH/venvs/bench_v2/bioir-0.2.2/bin/python" ]]; then
  DEFAULT_PY="$SCRATCH/venvs/bench_v2/bioir-0.2.2/bin/python"
fi
PY="${SCORE_PY:-$DEFAULT_PY}"
USALIGN_BIN="${USALIGN:-$SCRATCH/tools/USalign/USalign}"
DOCKQ_BIN="${DOCKQ_BIN:-$SCRATCH/venvs/boltz-cp-scoring/bin/DockQ}"
MONLIB_DIR="${MONLIB_DIR:-$SCRATCH/data/ccp4_monlib}"
MONLIB_SHA256="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c"
OST_IMAGE="${CROSSCHECK_OST_IMAGE:-registry.scicore.unibas.ch/schwede/openstructure:2.11.0}"

export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export SF_REPO="$REPO"
export SF_DATA="$SCRATCH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

RUN_TAG="${CROSSCHECK_RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT_DIR="${CROSSCHECK_OUT:-$SCRATCH/measure/runs/crosscheck_4k_third_party_$RUN_TAG}"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp/crosscheck-$RUN_TAG}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SCRATCH/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/cache}"
mkdir -p "$OUT_DIR" "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$SCRATCH/measure/logs"

echo "=== Third-Party Cross-Check ($RUN_TAG) ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Out: $OUT_DIR"

echo "--- Toolchain pre-check ---"
"$USALIGN_BIN" -h 2>&1 | grep -m1 Version || echo "USalign present at $USALIGN_BIN (no Version line)"
"$(dirname "$DOCKQ_BIN")/python" -c "import importlib.metadata as m; print('DockQ', m.version('DockQ'))" 2>/dev/null || echo "DockQ present at $DOCKQ_BIN"
"$PY" -c "import gemmi; print('gemmi', gemmi.__version__)"

OST_CMD="${CROSSCHECK_OST_CMD:-}"
if [[ "${CROSSCHECK_CHECK_OST:-0}" == "1" ]]; then
  if command -v ost >/dev/null 2>&1; then
    echo "ost native: $(command -v ost)"
    ost --version || true
    if [[ -z "$OST_CMD" && "${CROSSCHECK_USE_OST:-0}" == "1" ]]; then
      OST_CMD="ost"
    fi
  elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "docker daemon reachable; checking image $OST_IMAGE"
    if ! docker image inspect "$OST_IMAGE" >/dev/null 2>&1 && [[ "${CROSSCHECK_PULL_OST:-0}" == "1" ]]; then
      docker pull "$OST_IMAGE"
    fi
    if docker image inspect "$OST_IMAGE" >/dev/null 2>&1; then
      echo "OpenStructure container available: $OST_IMAGE"
      if [[ -z "$OST_CMD" && "${CROSSCHECK_USE_OST:-0}" == "1" ]]; then
        OST_CMD="docker run --rm -u $(id -u):$(id -g) -v /mnt/fuse4_data:/mnt/fuse4_data:ro -v /home/tae:/home/tae:ro -v $TMPDIR:$TMPDIR --entrypoint ost $OST_IMAGE"
      fi
    else
      echo "OpenStructure image not cached locally: $OST_IMAGE"
    fi
  else
    echo "OpenStructure unavailable (no native ost and docker daemon unreachable)"
  fi
fi

ARGS=(
  --usalign "$USALIGN_BIN"
  --out-dir "$OUT_DIR"
)
if [[ "${CROSSCHECK_SKIP_DOCKQ:-0}" != "1" ]]; then
  CROSSCHECK_DOCKQ_N_CPU="${CROSSCHECK_DOCKQ_N_CPU:-${SLURM_CPUS_PER_TASK:-1}}"
  ARGS+=(--dockq-bin "$DOCKQ_BIN")
  if (( CROSSCHECK_DOCKQ_N_CPU > 1 )); then
    ARGS+=(--dockq-n-cpu "$CROSSCHECK_DOCKQ_N_CPU")
  fi
fi
[[ "${CROSSCHECK_TOP_ONLY:-0}" != "1" ]] || ARGS+=(--top-only)
[[ "${CROSSCHECK_OVERWRITE:-0}" != "1" ]] || ARGS+=(--overwrite)

if [[ "${CROSSCHECK_FETCH_MONLIB:-0}" == "1" && ! -d "$MONLIB_DIR" ]]; then
  echo "Fetching pinned CCP4 monlib into $MONLIB_DIR ..."
  "$PY" "$REPO/benchmarks/accuracy/geometry_resources.py" "$MONLIB_DIR" --fetch --expected-sha256 "$MONLIB_SHA256"
fi
if [[ -d "$MONLIB_DIR" ]]; then
  "$PY" "$REPO/benchmarks/accuracy/geometry_resources.py" "$MONLIB_DIR" --expected-sha256 "$MONLIB_SHA256" >/dev/null
  ARGS+=(--monlib "$MONLIB_DIR")
else
  echo "Skipping --monlib: directory not present ($MONLIB_DIR); set CROSSCHECK_FETCH_MONLIB=1 to fetch"
fi

if [[ -n "$OST_CMD" ]]; then
  ARGS+=(--ost-cmd "$OST_CMD")
  CROSSCHECK_OST_WORKERS="${CROSSCHECK_OST_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}"
  if (( CROSSCHECK_OST_WORKERS > 1 )); then
    ARGS+=(--ost-workers "$CROSSCHECK_OST_WORKERS")
  fi
elif [[ "${CROSSCHECK_USE_OST:-0}" == "1" ]]; then
  echo "ERROR: CROSSCHECK_USE_OST=1 requested but no ost binary or runnable OpenStructure image was found" >&2
  exit 3
fi

if [[ -n "${CROSSCHECK_MANIFEST:-}" ]]; then
  ARGS+=(--manifest "$CROSSCHECK_MANIFEST")
elif [[ -n "${CROSSCHECK_ENTRIES:-}" ]]; then
  IFS=';' read -r -a _entries <<< "$CROSSCHECK_ENTRIES"
  for item in "${_entries[@]}"; do
    [[ -z "$item" ]] || ARGS+=(--entry "$item")
  done
else
  MANIFEST="$OUT_DIR/manifest_4k_10fd.json"
  cat > "$MANIFEST" <<'JSON'
{
  "entries": [
    {
      "label": "official-af3",
      "group": "4k_10fd",
      "seed": 1,
      "struct_root": "/mnt/fuse4_data/tae/runs/official_baseline_pro6000_v2_af3/af3/4k_10fd/seed-1/structures/10fd",
      "reference_cif": "/home/tae/protein-sequence-input-data/4k_10fd/10fd-assembly1.cif"
    },
    {
      "label": "resfold-af3-8405a4e",
      "group": "4k_10fd",
      "seed": 1,
      "struct_root": "/mnt/fuse4_data/tae/measure/runs/resfold-bench-3models-cute-pro6000/af3/resfold_mxfp8_head_mixed/4k_10fd/seed-1/structures/4k_10fd",
      "reference_cif": "/home/tae/protein-sequence-input-data/4k_10fd/10fd-assembly1.cif"
    },
    {
      "label": "bioir-boltz2",
      "group": "4k_10fd",
      "seed": 1,
      "struct_root": "/mnt/fuse4_data/tae/runs/official_baseline_pro6000_v2/bioir_boltz2/4k_10fd/seed-1/structures/10fd",
      "reference_cif": "/home/tae/protein-sequence-input-data/4k_10fd/10fd-assembly1.cif"
    },
    {
      "label": "resfold-boltz2-327f5c6",
      "group": "4k_10fd",
      "seed": 1,
      "struct_root": "/mnt/fuse4_data/tae/measure/runs/boltz2_fullmsa_4k_cute_327f5c6/boltz2/resfold_mxfp8_head_mixed/4k_10fd/seed-1/structures/4k_10fd",
      "reference_cif": "/home/tae/protein-sequence-input-data/4k_10fd/10fd-assembly1.cif"
    },
    {
      "label": "bioir-openfold3",
      "group": "4k_10fd",
      "seed": 1,
      "struct_root": "/mnt/fuse4_data/tae/runs/official_baseline_pro6000_v2/bioir_openfold3/4k_10fd/seed-1/structures/10fd",
      "reference_cif": "/home/tae/protein-sequence-input-data/4k_10fd/10fd-assembly1.cif"
    },
    {
      "label": "resfold-openfold3-ffde922",
      "group": "4k_10fd",
      "seed": 1,
      "struct_root": "/mnt/fuse4_data/tae/measure/runs/resfold-bench-3models-cute-pro6000-ffde922/openfold3/resfold_mxfp8_head_mixed/4k_10fd/seed-1/structures/4k_10fd",
      "reference_cif": "/home/tae/protein-sequence-input-data/4k_10fd/10fd-assembly1.cif"
    }
  ]
}
JSON
  ARGS+=(--manifest "$MANIFEST")
fi

"$PY" "$REPO/benchmarks/accuracy/crosscheck_third_party.py" "${ARGS[@]}"
echo "=== Completed Third-Party Cross-Check ($OUT_DIR) ==="
