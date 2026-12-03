#!/usr/bin/env bash
# Slurm job to build a dedicated AlphaFold 3 runtime venv on scratch from resfold's pinned submodule.
#
# Submit after owner approval on fuse3 (logs, uv caches, and venv stay under /mnt/fuse4_data/tae):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=128G --open-mode=append -t 01:00:00 -J setup-af3-venv -o /mnt/fuse4_data/tae/logs/setup-af3-venv-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 /home/tae/resfold/benchmarks/cluster/setup_official_af3_venv_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
AF3_REPO="${AF3_REPO:-$REPO/benchmarks-models/alphafold3}"
AF3_VENV="${AF3_VENV:-/mnt/fuse4_data/tae/venvs/bench_v2/alphafold3}"
EXPECTED_AF3_COMMIT="c0f97eda2f1f482fd94d3a38bece18c7069b4a5c"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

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

UV="${UV:-/home/tae/.local/bin/uv}"
if [[ ! -x "$UV" ]]; then
  UV="$(command -v uv || true)"
fi
[[ -n "$UV" && -x "$UV" ]] || {
  echo "ERROR: uv executable not found (checked /home/tae/.local/bin/uv and PATH)" >&2
  exit 2
}

# Symlink pinned AF3 CCD resources instead of regenerating CCD with build_data.
AF3_RESOURCE_DIR="${AF3_RESOURCE_DIR:-${AF3_CCD_RESOURCE_DIR:-$SCRATCH/alphafold3/resources/c0f97eda2f1f}}"
CONVERTERS_DIR="$AF3_REPO/src/alphafold3/constants/converters"
if [[ -d "$AF3_RESOURCE_DIR" && -d "$CONVERTERS_DIR" ]]; then
  for pickle_name in ccd.pickle chemical_component_sets.pickle; do
    if [[ -f "$AF3_RESOURCE_DIR/$pickle_name" ]]; then
      ln -sfn "$AF3_RESOURCE_DIR/$pickle_name" "$CONVERTERS_DIR/$pickle_name"
    fi
  done
fi

echo "=== Setup Official AlphaFold 3 Venv ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "uv: $UV ($("$UV" --version))"
echo "AF3 repo: $AF3_REPO ($ACTUAL_COMMIT)"
echo "AF3 venv: $AF3_VENV"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader

CPP_SO_NAME="cpp.cpython-312-x86_64-linux-gnu.so"
CPP_SO_CACHED="$AF3_RESOURCE_DIR/$CPP_SO_NAME"
if [[ -n "${AF3_PREBUILT_CPP_SO:-}" && -f "$AF3_PREBUILT_CPP_SO" && ! -f "$CPP_SO_CACHED" ]]; then
  mkdir -p "$AF3_RESOURCE_DIR"
  cp -p "$AF3_PREBUILT_CPP_SO" "$CPP_SO_CACHED"
fi
if [[ -f "$CPP_SO_CACHED" ]]; then
  CPP_SO_SRC="$CPP_SO_CACHED"
elif [[ -n "${AF3_PREBUILT_CPP_SO:-}" && -f "$AF3_PREBUILT_CPP_SO" ]]; then
  CPP_SO_SRC="$AF3_PREBUILT_CPP_SO"
else
  CPP_SO_SRC=""
fi

if [[ "$SKIP_INSTALL" != "1" ]]; then
  "$UV" venv --clear --python 3.12 "$AF3_VENV"
  if [[ -n "$CPP_SO_SRC" ]]; then
    if [[ -n "${UV_DEFAULT_INDEX:-}" ]]; then
      REQ_FILE="$TMPDIR/af3-locked-requirements.txt"
      "$UV" export --frozen --no-emit-project --no-dev --offline --project "$AF3_REPO" -o "$REQ_FILE"
      "$UV" pip install --python "$AF3_VENV/bin/python" --require-hashes --default-index "$UV_DEFAULT_INDEX" -r "$REQ_FILE"
    else
      UV_PROJECT_ENVIRONMENT="$AF3_VENV" "$UV" sync --locked --python 3.12 --no-install-project --project "$AF3_REPO"
    fi
  else
    UV_PROJECT_ENVIRONMENT="$AF3_VENV" "$UV" sync --locked --python 3.12 --project "$AF3_REPO"
  fi
else
  [[ -x "$AF3_VENV/bin/python" ]] || {
    echo "ERROR: SKIP_INSTALL=1 requires $AF3_VENV/bin/python" >&2
    exit 2
  }
  echo "SKIP_INSTALL=1: reusing existing venv at $AF3_VENV"
fi

if [[ -n "$CPP_SO_SRC" ]]; then
  echo "Using prebuilt AF3 C++ extension ($ACTUAL_COMMIT): $CPP_SO_SRC"
  SITE_PKGS="$("$AF3_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  printf '%s\n' "$AF3_REPO/src" > "$SITE_PKGS/alphafold3.pth"
  ln -sfn "$CPP_SO_SRC" "$AF3_REPO/src/alphafold3/$CPP_SO_NAME"
  LIBCIFPP_CACHED="$AF3_RESOURCE_DIR/libcifpp"
  if [[ -n "${AF3_PREBUILT_LIBCIFPP_DIR:-}" && -f "$AF3_PREBUILT_LIBCIFPP_DIR/components.cif" && ! -f "$LIBCIFPP_CACHED/components.cif" ]]; then
    mkdir -p "$LIBCIFPP_CACHED"
    cp -p "$AF3_PREBUILT_LIBCIFPP_DIR"/* "$LIBCIFPP_CACHED/"
  fi
  if [[ -f "$LIBCIFPP_CACHED/components.cif" ]]; then
    mkdir -p "$SITE_PKGS/share"
    ln -sfn "$LIBCIFPP_CACHED" "$SITE_PKGS/share/libcifpp"
  elif [[ -n "${AF3_PREBUILT_LIBCIFPP_DIR:-}" && -f "$AF3_PREBUILT_LIBCIFPP_DIR/components.cif" ]]; then
    mkdir -p "$SITE_PKGS/share"
    ln -sfn "$AF3_PREBUILT_LIBCIFPP_DIR" "$SITE_PKGS/share/libcifpp"
  fi
fi

# Verify alphafold3 (including compiled C++ ext), pinned CCD, and GPU JAX bf16 matmul.
PYTHONPATH="$AF3_REPO" "$AF3_VENV/bin/python" - "$AF3_REPO" "$AF3_RESOURCE_DIR" <<'PY'
import inspect
import sys
from pathlib import Path

assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"

import alphafold3.cpp as af3_cpp
import alphafold3.model.model as m
import jax
import jax.numpy as jnp

af3_repo = Path(sys.argv[1]).resolve()
resource_dir = Path(sys.argv[2])
mod_file = Path(inspect.getfile(m)).resolve()
devs = jax.devices()
print("python", sys.version.split()[0], "cpp", af3_cpp.__file__)
print("jax", jax.__version__, devs)
print("af3", mod_file)
if not mod_file.is_relative_to(af3_repo):
    raise SystemExit(f"ERROR: alphafold3 resolved outside pinned repo: {mod_file}")
if not any(d.platform == "gpu" for d in devs):
    raise SystemExit(f"ERROR: no GPU visible to JAX: {devs}")

ccd_pickle = af3_repo / "src" / "alphafold3" / "constants" / "converters" / "ccd.pickle"
if (resource_dir / "ccd.pickle").is_file() and not ccd_pickle.is_file():
    raise SystemExit(f"ERROR: expected pinned ccd.pickle symlink at {ccd_pickle}")

gpu_devs = [d for d in devs if d.platform == "gpu"]
with jax.default_device(gpu_devs[0]):
    a = jnp.ones((4, 4), dtype=jnp.bfloat16)
    c = (a @ a).block_until_ready()
print("jax_bf16_matmul", c.dtype, c.shape, float(c[0, 0]))
PY

echo "DONE: $AF3_VENV ready"
