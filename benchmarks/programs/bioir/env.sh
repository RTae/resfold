#!/usr/bin/env bash
# Set per-process CPU/offline policy. Source with an absolute cache directory.
[[ $# -eq 1 && "$1" = /* && "$1" != /home && "$1" != /home/* ]] || {
    echo "Use one absolute cache path outside /home" >&2; return 2 2>/dev/null || exit 2;
}
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none
BIOIR_SETUP_CACHE=$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$1") || {
    echo "Cannot resolve the cache path" >&2; return 2 2>/dev/null || exit 2;
}
BIOIR_SETUP_HOME_ROOT=$(python3 -c 'import pathlib; print(pathlib.Path("/home").resolve())') || {
    echo "Cannot resolve the protected /home path" >&2; return 2 2>/dev/null || exit 2;
}
[[ "$BIOIR_SETUP_CACHE" != /home && "$BIOIR_SETUP_CACHE" != /home/* &&
   "$BIOIR_SETUP_CACHE" != "$BIOIR_SETUP_HOME_ROOT" && "$BIOIR_SETUP_CACHE" != "$BIOIR_SETUP_HOME_ROOT"/* ]] || {
    echo "Use one absolute cache path outside /home, including symlink targets" >&2; return 2 2>/dev/null || exit 2;
}
export TRITON_CACHE_DIR="$BIOIR_SETUP_CACHE/triton" TORCH_EXTENSIONS_DIR="$BIOIR_SETUP_CACHE/extensions"
export XDG_CACHE_HOME="$BIOIR_SETUP_CACHE/xdg" UV_CACHE_DIR="$BIOIR_SETUP_CACHE/uv" MPLCONFIGDIR="$BIOIR_SETUP_CACHE/mpl"
export PIP_CACHE_DIR="$BIOIR_SETUP_CACHE/pip" TORCHINDUCTOR_CACHE_DIR="$BIOIR_SETUP_CACHE/inductor" TORCH_HOME="$BIOIR_SETUP_CACHE/torch"
export HF_HOME="$BIOIR_SETUP_CACHE/hf" HF_HUB_CACHE="$BIOIR_SETUP_CACHE/hf/hub" BIOIR_CACHE="$BIOIR_SETUP_CACHE/bioir"
export BIOIR_CHECKPOINTS="$BIOIR_SETUP_CACHE/checkpoints" BIOIR_METADATA="$BIOIR_SETUP_CACHE/metadata"
export CUDA_CACHE_PATH="$BIOIR_SETUP_CACHE/cuda" NUMBA_CACHE_DIR="$BIOIR_SETUP_CACHE/numba" UV_PYTHON_INSTALL_DIR="$BIOIR_SETUP_CACHE/python"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
