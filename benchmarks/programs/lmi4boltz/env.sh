#!/usr/bin/env bash
# Source this support file with REPOSITORY VENV CACHE WEIGHTS, all absolute paths.
if [[ $# -lt 4 ]]; then
    echo "Usage: $0 REPOSITORY VENV CACHE WEIGHTS [model arguments]" >&2
    exit 2
fi
for path in "$1" "$2" "$3" "$4"; do
    [[ "$path" = /* ]] || { echo "Paths must be absolute: $path" >&2; exit 2; }
done
REPO=$(cd -- "$1" && pwd -P)
VENV=$2
CACHE=$3
WEIGHTS=$4
SOURCE="$REPO/benchmarks-models/lmi4boltz"
[[ -f "$SOURCE/pyproject.toml" && -f "$SOURCE/src/boltz/main.py" ]] || {
    echo "Initialize the pinned lmi4boltz submodule first: $SOURCE" >&2
    exit 2
}
mkdir -p "$CACHE" "$WEIGHTS"
CACHE=$(cd -- "$CACHE" && pwd -P)
WEIGHTS=$(cd -- "$WEIGHTS" && pwd -P)
case "$WEIGHTS/" in
    "$REPO/"*) echo "Weights must remain outside the repository" >&2; exit 2 ;;
esac
export BOLTZ_CACHE="$WEIGHTS"
export XDG_CACHE_HOME="$CACHE/xdg" UV_CACHE_DIR="$CACHE/uv" PIP_CACHE_DIR="$CACHE/pip"
export TRITON_CACHE_DIR="$CACHE/triton" TORCH_EXTENSIONS_DIR="$CACHE/torch-extensions"
export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" TORCH_HOME="$CACHE/torch" HF_HOME="$CACHE/hf"
export NUMBA_CACHE_DIR="$CACHE/numba" MPLCONFIGDIR="$CACHE/mpl"
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
