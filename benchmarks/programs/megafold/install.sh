#!/usr/bin/env bash
# Build MegaFold's pinned benchmark environment in a new folder. See README.md.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd -- "$HERE" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd -P)
[[ $# -eq 2 ]] || { echo "Usage: install.sh NEW_VENV CACHE" >&2; exit 2; }
VENV=$1 CACHE=$2
source "$HERE/../data_path.sh"   # absolute and outside /home, or under the data root SF_DATA
require_data_path "$VENV"
require_data_path "$CACHE"
[[ ! -e "$VENV" && ! -L "$VENV" ]] || { echo "Use a new environment folder. Existing environments stay unchanged" >&2; exit 2; }
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "This lock requires Linux x86_64" >&2; exit 2; }
REQUIREMENTS="$REPO/benchmarks-models/megafold/requirements.txt"
[[ -f "$REQUIREMENTS" ]] || {
  echo "No $REQUIREMENTS: initialize this checkout's megafold submodule as README.md describes" >&2; exit 2; }
PYTHON=${MEGAFOLD_PYTHON:-/mnt/fuse4_data/tae/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
[[ -x "$PYTHON" ]] || { echo "No Python at $PYTHON. Name a Python 3.12.13 with MEGAFOLD_PYTHON" >&2; exit 2; }
UV=${UV:-uv}
command -v "$UV" > /dev/null || {
  echo "No uv at '$UV'. A non-interactive shell on fuse needs UV=/home/tae/.local/bin/uv" >&2; exit 2; }
mkdir -p "$CACHE"/{uv,pip,xdg,mpl,triton,extensions,tmp,torch,hf}
export UV_CACHE_DIR="$CACHE/uv" PIP_CACHE_DIR="$CACHE/pip" XDG_CACHE_HOME="$CACHE/xdg" MPLCONFIGDIR="$CACHE/mpl"
export TRITON_CACHE_DIR="$CACHE/triton" TORCH_EXTENSIONS_DIR="$CACHE/extensions" TMPDIR="$CACHE/tmp"
export TORCH_HOME="$CACHE/torch" HF_HOME="$CACHE/hf" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none   # CPU only: the login node has no GPU
unset CUDA_HOME                                              # DeepSpeed imports without a CUDA toolkit on the CPU

echo "== 1. the environment and the locked packages"
"$UV" venv --python "$PYTHON" "$VENV"
"$VENV/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 12, 13), sys.version'
PYPI=${MEGAFOLD_PYPI_INDEX:-https://pypi.org/simple}
[[ "$PYPI" == https://* ]] || { echo "MEGAFOLD_PYPI_INDEX must be an https URL, not $PYPI" >&2; exit 2; }
echo "PyPI index: $PYPI"
"$UV" pip sync --python "$VENV/bin/python" --index-url "$PYPI" \
  --require-hashes "$HERE/requirements-linux-x86_64.lock"
"$UV" pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu128 --no-deps \
  --require-hashes -r "$HERE/requirements-torch.lock"

echo "== 2. the package check and the package list"
"$UV" pip check --python "$VENV/bin/python"
"$UV" pip freeze --python "$VENV/bin/python" > "$VENV/freeze.txt"

echo "== 3. the CPU check"
"$VENV/bin/python" -I "$REPO/tools/megafold_reference/env_check.py" \
  --lock "$HERE/requirements-linux-x86_64.lock" --lock "$HERE/requirements-torch.lock" \
  --requirements "$REQUIREMENTS" --json "$VENV/env_check.json"
echo "== done: $VENV, package list in $VENV/freeze.txt, CPU check in $VENV/env_check.json"
