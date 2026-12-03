#!/usr/bin/env bash
# Slurm job to build a dedicated AlphaFold 3 runtime venv on scratch from resfold's pinned submodule.
#
# Submit after owner approval on fuse3 (logs, uv caches, and venv stay under /mnt/fuse4_data/tae):
#   ssh -n fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G --open-mode=append -t 01:00:00 -J setup-af3-venv -o /mnt/fuse4_data/tae/logs/setup-af3-venv-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one /home/tae/resfold/benchmarks/cluster/setup_official_af3_venv_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
AF3_REPO="${AF3_REPO:-$REPO/benchmarks-models/alphafold3}"
AF3_VENV="${AF3_VENV:-/mnt/fuse4_data/tae/venvs/bench_v2/alphafold3}"
EXPECTED_AF3_COMMIT="c0f97eda2f1f482fd94d3a38bece18c7069b4a5c"

[[ -e "$AF3_REPO/.git" ]] || {
  echo "ERROR: missing initialized AF3 submodule at $AF3_REPO (run git submodule update --init benchmarks-models/alphafold3)" >&2
  exit 2
}

ACTUAL_COMMIT=$(git -C "$AF3_REPO" rev-parse HEAD)
[[ "$ACTUAL_COMMIT" == "$EXPECTED_AF3_COMMIT" ]] || {
  echo "ERROR: $AF3_REPO is at $ACTUAL_COMMIT, expected $EXPECTED_AF3_COMMIT" >&2
  exit 2
}

# Load cuda@12.9.0 and verify card assignment via card_guard.sh.
# shellcheck source=benchmarks/cluster/gpu_env.sh
source "$REPO/benchmarks/cluster/gpu_env.sh"

SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$SCRATCH/cache/uv-python}"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp/setup-af3-venv}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/cache/xdg}"

mkdir -p "$(dirname "$AF3_VENV")" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$SCRATCH/logs"

echo "=== Setup Official AlphaFold 3 Venv ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "AF3 repo: $AF3_REPO ($ACTUAL_COMMIT)"
echo "AF3 venv: $AF3_VENV"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader

UV_PROJECT_ENVIRONMENT="$AF3_VENV" uv sync --locked --project "$AF3_REPO"

# Verify alphafold3 resolves inside the pinned submodule and JAX sees the allocated GPU.
PYTHONPATH="$AF3_REPO/src:$AF3_REPO" "$AF3_VENV/bin/python" - "$AF3_REPO" <<'PY'
import inspect
import sys
from pathlib import Path

import alphafold3.model.model as m
import jax

af3_repo = Path(sys.argv[1]).resolve()
mod_file = Path(inspect.getfile(m)).resolve()
devs = jax.devices()
print("jax", jax.__version__, devs)
print("af3", mod_file)
if not mod_file.is_relative_to(af3_repo):
    raise SystemExit(f"ERROR: alphafold3 resolved outside pinned repo: {mod_file}")
if not any(d.platform == "gpu" for d in devs):
    raise SystemExit(f"ERROR: no GPU visible to JAX: {devs}")
PY

echo "DONE: $AF3_VENV ready"
