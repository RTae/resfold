#!/usr/bin/env bash
# CPU source checks only. No native model, asset download, service, or GPU forward.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd)
CACHE_BASE=${MEGAFOLD_PREFLIGHT_CACHE_BASE:-/tmp/streamfold-megafold-preflight}
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none
export TRITON_CACHE_DIR="$CACHE_BASE/triton" TORCH_EXTENSIONS_DIR="$CACHE_BASE/torch_extensions"
export XDG_CACHE_HOME="$CACHE_BASE/xdg" UV_CACHE_DIR="$CACHE_BASE/uv" MPLCONFIGDIR="$CACHE_BASE/matplotlib"
export HF_HOME="$CACHE_BASE/hf" TORCH_HOME="$CACHE_BASE/torch"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
cd -- "$ROOT"
exec "${PYTHON:-python3}" -m tools.megafold_reference.preflight "$@"
