#!/usr/bin/env bash
# Build native OpenFold3 v0.5.0 in a new environment, with optional DeepSpeed. See README.md.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd -- "$HERE" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd -P)
DRY_RUN=0
[[ "${1:-}" == --dry-run ]] && { DRY_RUN=1; shift; }
[[ $# -eq 2 ]] || { echo "Usage: install_release.sh [--dry-run] NEW_VENV CACHE" >&2; exit 2; }
VENV=$1 CACHE=$2
source "$HERE/../data_path.sh"   # absolute and outside /home, or under the data root SF_DATA
require_data_path "$VENV"
require_data_path "$CACHE"
[[ ! -e "$VENV" && ! -L "$VENV" ]] || { echo "Use a new environment folder. Existing environments stay unchanged" >&2; exit 2; }
DEEPSPEED=${OF3_DEEPSPEED:-0}
[[ "$DEEPSPEED" == 0 || "$DEEPSPEED" == 1 ]] || { echo "OF3_DEEPSPEED must be 0 or 1, not $DEEPSPEED" >&2; exit 2; }
if [[ "$DEEPSPEED" == 1 ]]; then
  # The CUDA of step 3: spack's cuda@12.9.0. The SHA-256 of its crt/math_functions.h, read on fuse on 2026-10-07
  CUDA_SHA256=2f2189d1752d862e96122f985484c89e16bd03a485a01e1f114514f738a2ed4f
  SPACK=${SPACK:-/home/spack/spack/bin/spack}
  CUDA=${OF3_CUDA:-$("$SPACK" location -i cuda@12.9.0 2> /dev/null || true)}
  [[ "$CUDA" = /* ]] || {
    echo "No CUDA at '$CUDA': name spack's cuda@12.9.0 with SPACK, or its absolute path with OF3_CUDA" >&2; exit 2; }
  HEADER="$CUDA/targets/x86_64-linux/include/crt/math_functions.h"
  HEADER_SHA256=none
  [[ -f "$HEADER" ]] && HEADER_SHA256=$(sha256sum < "$HEADER" | cut -d' ' -f1)
  [[ "$HEADER_SHA256" == "$CUDA_SHA256" ]] || {
    echo "The crt/math_functions.h of $CUDA is not the recorded file of spack's cuda@12.9.0" >&2; exit 2; }
  [[ -x "$CUDA/bin/nvcc" ]] || { echo "No bin/nvcc in $CUDA" >&2; exit 2; }
fi
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "This lock requires Linux x86_64" >&2; exit 2; }
# The gitlink of the openfold3 submodule, which the tag v0.5.0 names (tools/tier2_reference/sources.py:13-14)
COMMIT=c4771653c5d0a3ebb0b3af71b05efd64bc44ee86 TAG=v0.5.0 VERSION=0.5.0
URL=https://github.com/aqlaboratory/openfold-3.git
CHECKPOINT=${OF3_CHECKPOINT:-/mnt/fuse4_data/tae/weights/programs/openfold3/of3-ob-2025-06-30-174k.pt}
[[ -f "$CHECKPOINT" ]] || { echo "No checkpoint at $CHECKPOINT: name of3-ob-2025-06-30-174k.pt with OF3_CHECKPOINT" >&2; exit 2; }
PYTHON=${OF3_PYTHON:-/mnt/fuse4_data/tae/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
[[ -x "$PYTHON" ]] || { echo "No Python at '$PYTHON': name CPython 3.12.13 with OF3_PYTHON" >&2; exit 2; }
UV=${UV:-uv}
command -v "$UV" > /dev/null || {
  echo "No uv at '$UV'. A non-interactive shell on fuse needs UV=/home/tae/.local/bin/uv" >&2; exit 2; }
PYPI=${OF3_PYPI_INDEX:-https://pypi.org/simple}
[[ "$PYPI" == https://* ]] || { echo "OF3_PYPI_INDEX must be an https URL, not $PYPI" >&2; exit 2; }
TORCH_INDEX=https://download.pytorch.org/whl/cu129
LOCKS=("$HERE/requirements-p2-linux-x86_64.lock" "$HERE/requirements-p2-torch.lock")
[[ "$DEEPSPEED" == 1 ]] && LOCKS+=("$HERE/requirements-p2-deepspeed.lock")
# The clone of step 2 comes after step 1 has filled NEW_VENV. So reach its tag first, by the clone's own route
GIT_TERMINAL_PROMPT=0 timeout 120 git ls-remote --exit-code "$URL" "refs/tags/$TAG" > /dev/null < /dev/null || {
  echo "Cannot reach the tag $TAG of $URL. Use the SSH rewrite in README.md under ssh -A" >&2; exit 2; }

if [[ "$DRY_RUN" == 1 ]]; then
  echo "== dry run: nothing is fetched, installed or made"
  reach=0
  for page in "$PYPI/absl-py/" "$TORCH_INDEX/torch/"; do
    if curl -fsSI --max-time 60 -o /dev/null "$page"; then echo "reachable: $page"; else echo "UNREACHABLE: $page"; reach=1; fi
  done
  echo "environment: $VENV, with $("$PYTHON" -c 'import sys; print(sys.version.split()[0])') from $PYTHON"
  echo "cache: $CACHE"
  echo "PyPI index: $PYPI"
  echo "PyTorch index: $TORCH_INDEX"
  echo "OpenFold3: $TAG at $COMMIT from $URL, installed without its dependencies"
  echo "DeepSpeed: $([[ "$DEEPSPEED" == 1 ]] && echo "built with its Evoformer attention for sm_90 by $CUDA" || echo "left out")"
  echo "checkpoint of the key check: $CHECKPOINT"
  echo "unhashed: the build backend of OpenFold3 (setuptools, wheel, setuptools-scm>=8 and their dependencies), from" \
    "$PYPI into uv's isolated build environment, as the locks hold no setuptools-scm"
  for lock in "${LOCKS[@]}"; do
    pins=$(grep -E '^[A-Za-z0-9]' "$lock" | cut -d' ' -f1)
    echo "lock $(basename "$lock"): $(wc -l <<< "$pins" | tr -d ' ') pinned files, each by its hash"
    sed 's/^/  /' <<< "$pins"
  done
  exit "$reach"
fi

mkdir -p "$CACHE"/{uv,pip,xdg,mpl,triton,extensions,tmp,torch,hf}
export UV_CACHE_DIR="$CACHE/uv" PIP_CACHE_DIR="$CACHE/pip" XDG_CACHE_HOME="$CACHE/xdg" MPLCONFIGDIR="$CACHE/mpl"
export TRITON_CACHE_DIR="$CACHE/triton" TORCH_EXTENSIONS_DIR="$CACHE/extensions" TMPDIR="$CACHE/tmp"
export TORCH_HOME="$CACHE/torch" HF_HOME="$CACHE/hf" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none   # CPU only: the login node has no GPU

echo "== 1. the environment and the locked packages"
"$UV" venv --python "$PYTHON" "$VENV"
"$VENV/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 12, 13), sys.version'
echo "PyPI index: $PYPI"
"$UV" pip sync --python "$VENV/bin/python" --index-url "$PYPI" \
  --require-hashes "$HERE/requirements-p2-linux-x86_64.lock"
"$UV" pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" --no-deps \
  --require-hashes -r "$HERE/requirements-p2-torch.lock"

echo "== 2. OpenFold3 $TAG at $COMMIT"
git clone --quiet "$URL" "$VENV/src/openfold-3"
git -C "$VENV/src/openfold-3" checkout --quiet --detach "$COMMIT"
[[ "$(git -C "$VENV/src/openfold-3" rev-parse "$TAG^{commit}")" == "$COMMIT" ]] || {
  echo "FAIL: the tag $TAG does not name $COMMIT" >&2; exit 1; }
"$UV" pip install --python "$VENV/bin/python" --index-url "$PYPI" --no-deps -e "$VENV/src/openfold-3"

if [[ "$DEEPSPEED" == 1 ]]; then
  echo "== 3. DeepSpeed with its Evoformer attention for sm_90"
  # CUDA headers must be system headers; build without isolation so DeepSpeed sees PyTorch.
  export CUDA_HOME="$CUDA" PATH="$CUDA/bin:$PATH" NVCC_APPEND_FLAGS="-isystem $CUDA/include"
  export CUTLASS_PATH="$VENV/lib/python3.12/site-packages/cutlass_library/source" TORCH_CUDA_ARCH_LIST=9.0
  export DS_ACCELERATOR=cuda DS_BUILD_OPS=0 DS_BUILD_EVOFORMER_ATTN=1 MAX_JOBS=${MAX_JOBS:-8}
  export PATH="$VENV/bin:$PATH"   # the ninja of the lock
  [[ -d "$CUTLASS_PATH/include/cutlass" ]] || { echo "FAIL: no CUTLASS headers in $CUTLASS_PATH" >&2; exit 1; }
  "$UV" pip install --python "$VENV/bin/python" --index-url "$PYPI" --no-deps --no-build-isolation --no-cache \
    --require-hashes -v -r "$HERE/requirements-p2-deepspeed.lock"
else
  echo "== 3. DeepSpeed left out (OF3_DEEPSPEED=0)"
fi
"$UV" pip check --python "$VENV/bin/python"

echo "== 4. the CPU checks"
"$VENV/bin/python" -I - "$VENV/src/openfold-3" "$VERSION" "$DEEPSPEED" <<'PY'
import importlib.metadata, importlib.util, sys
from pathlib import Path
import torch  # first: it loads the CUDA libraries of the environment, which libcue_ops.so needs (libnvrtc)
import cuequivariance_ops_torch, cuequivariance_torch, openfold3
assert Path(openfold3.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), openfold3.__file__
assert importlib.metadata.version("openfold3") == sys.argv[2], importlib.metadata.version("openfold3")
assert torch.version.cuda == "12.9" and not torch.cuda.is_available()
if sys.argv[3] == "1":
    import deepspeed
    from deepspeed.git_version_info import accelerator_name, installed_ops, torch_info
    assert installed_ops.get("evoformer_attn") and accelerator_name == "cuda", (installed_ops, accelerator_name)
    assert torch_info["version"] != "0.0", torch_info       # the fingerprint of a build that saw no PyTorch
else:
    assert importlib.util.find_spec("deepspeed") is None, "DeepSpeed is installed, but OF3_DEEPSPEED=0"
print("imports ok:", openfold3.__file__, "openfold3", importlib.metadata.version("openfold3"), "torch", torch.__version__)
PY
"$UV" pip freeze --python "$VENV/bin/python" > "$VENV/freeze.txt"
"$VENV/bin/python" "$REPO/tools/openfold3_reference/release.py" --key-check \
  --checkpoint "$CHECKPOINT" --cache-root "$CACHE/key-check"
echo "== done: $VENV, package list in $VENV/freeze.txt"
