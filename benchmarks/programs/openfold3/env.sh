#!/usr/bin/env bash
# Source this file. The native Pixi environment installs this pinned source editable.
SF_REPO_ROOT=${SF_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd)}
export SF_REPO_ROOT
export SF_TIER2_ROOT=${SF_TIER2_ROOT:-${TMPDIR:-/tmp}/${USER:-user}/streamfold-tier2}
export OF3_SRC="$SF_REPO_ROOT/benchmarks-models/openfold3"
export OF3_PIXI_ENV=${OF3_PIXI_ENV:-openfold3-cuda12}
export OF3_PYTHON=${OF3_PYTHON:-$OF3_SRC/.pixi/envs/$OF3_PIXI_ENV/bin/python}
export OF3_PREFIX=${OF3_PREFIX:-$(dirname "$(dirname "$OF3_PYTHON")")}
export PATH="$OF3_PREFIX/bin:$PATH"
# Match the pinned Pixi kernel-build environment (benchmarks-models/openfold3/pixi.toml:374-376).
export CUTLASS_PATH=${CUTLASS_PATH:-DS_IGNORE_CUTLASS_DETECTION}
export CUDA_HOME=${CUDA_HOME:-$OF3_PREFIX}
export OF3_WEIGHTS=${OF3_WEIGHTS:-$SF_TIER2_ROOT/weights/openfold3}
export OF3_CKPT=${OF3_CKPT:-$OF3_WEIGHTS/of3-ob-2025-06-30-174k.pt}
export OPENFOLD_CACHE=${OPENFOLD_CACHE:-$OF3_WEIGHTS}
export OF3_CACHE_DIR=${OF3_CACHE_DIR:-$SF_TIER2_ROOT/cache/openfold3}
export PIXI_CACHE_DIR=${PIXI_CACHE_DIR:-$OF3_CACHE_DIR/pixi}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$OF3_CACHE_DIR/uv}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$OF3_CACHE_DIR/pip}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$OF3_CACHE_DIR/xdg}
export HF_HOME=${HF_HOME:-$OF3_CACHE_DIR/hf}
export TORCH_HOME=${TORCH_HOME:-$OF3_CACHE_DIR/torch}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$OF3_CACHE_DIR/triton}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$OF3_CACHE_DIR/torch_extensions}
export CUEQ_CACHE_DIR=${CUEQ_CACHE_DIR:-$OF3_CACHE_DIR/cueq}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$OF3_CACHE_DIR/mpl}
export WANDB_MODE=disabled
export WANDB_DIR=${WANDB_DIR:-$OF3_CACHE_DIR/wandb}
export PYTHONDONTWRITEBYTECODE=1
