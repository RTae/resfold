#!/usr/bin/env bash
# Ready-to-submit 0-GPU CPU Slurm script to install OpenStructure (ost) via micromamba
# into /mnt/fuse4_data/tae/envs/openstructure (keeps caches and packages off /home).
#
# Submit after owner approval on fuse3 (0 GPUs):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --cpus-per-task=8 --mem=32G -t 01:00:00 -J setup-ost-env -o /mnt/fuse4_data/tae/measure/logs/setup-ost-env-%j.log /home/tae/resfold/benchmarks/cluster/setup_openstructure_env_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

MICROMAMBA_DIR="${MICROMAMBA_DIR:-$SCRATCH/tools/micromamba}"
MICROMAMBA_BIN="$MICROMAMBA_DIR/bin/micromamba"
MICROMAMBA_URL="${MICROMAMBA_URL:-https://micro.mamba.pm/api/micromamba/linux-64/latest}"
OST_ENV="${OST_ENV:-$SCRATCH/envs/openstructure}"
OST_SPEC="${OST_SPEC:-openstructure=2.11}"

export CUDA_VISIBLE_DEVICES=""
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$SCRATCH/cache/micromamba}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$SCRATCH/cache/conda-pkgs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/cache/xdg}"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp/setup-openstructure}"
export CONDARC="$TMPDIR/condarc"
export PYTHONDONTWRITEBYTECODE=1

mkdir -p \
  "$MICROMAMBA_DIR/bin" \
  "$(dirname "$OST_ENV")" \
  "$MAMBA_ROOT_PREFIX" \
  "$CONDA_PKGS_DIRS" \
  "$XDG_CACHE_HOME" \
  "$TMPDIR" \
  "$SCRATCH/measure/logs"
: > "$CONDARC"

if [[ ! -x "$MICROMAMBA_BIN" ]]; then
  echo "Downloading static micromamba binary into $MICROMAMBA_DIR ..."
  STAGE_DIR="$TMPDIR/micromamba-stage.$$"
  rm -rf "$STAGE_DIR"
  mkdir -p "$STAGE_DIR"
  curl -fsSL "$MICROMAMBA_URL" | tar -xj -C "$STAGE_DIR" bin/micromamba
  [[ -f "$STAGE_DIR/bin/micromamba" ]] || {
    echo "ERROR: micromamba archive did not extract bin/micromamba" >&2
    rm -rf "$STAGE_DIR"
    exit 2
  }
  chmod +x "$STAGE_DIR/bin/micromamba"
  mv -f "$STAGE_DIR/bin/micromamba" "$MICROMAMBA_BIN"
  rm -rf "$STAGE_DIR"
fi

echo "=== Setup OpenStructure Environment ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "micromamba: $MICROMAMBA_BIN ($("$MICROMAMBA_BIN" --version))"
echo "OST env: $OST_ENV  Spec: $OST_SPEC"

if [[ "$SKIP_INSTALL" != "1" ]]; then
  "$MICROMAMBA_BIN" create -y \
    -r "$MAMBA_ROOT_PREFIX" \
    -p "$OST_ENV" \
    --override-channels \
    -c conda-forge \
    -c bioconda \
    --channel-priority strict \
    "$OST_SPEC"
else
  [[ -x "$OST_ENV/bin/ost" ]] || {
    echo "ERROR: SKIP_INSTALL=1 requires executable $OST_ENV/bin/ost" >&2
    exit 2
  }
  echo "SKIP_INSTALL=1: reusing existing env at $OST_ENV"
fi

echo "=== Verify OpenStructure (ost) CLI and Python Module ==="
"$OST_ENV/bin/ost" --version
"$OST_ENV/bin/ost" compare-structures --help >/dev/null
"$OST_ENV/bin/python" -c "import ost; print('ost python module:', ost.__version__)"

echo "Use in crosscheck_third_party_job.sh via:"
echo "  CROSSCHECK_USE_OST=1,CROSSCHECK_OST_CMD=$OST_ENV/bin/ost"
echo "DONE: $OST_ENV ready and verified"
