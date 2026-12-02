#!/usr/bin/env bash
# Build native OpenFold3 0.4.3 and its optional Evoformer attention in a new environment. See README.md.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd -- "$HERE" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd -P)
[[ $# -eq 2 ]] || { echo "Usage: install_p2.sh NEW_VENV CACHE" >&2; exit 2; }
VENV=$1 CACHE=$2
MANIFEST=${OF3P2_ASSET_MANIFEST:-$REPO/tools/bioir_reference/assets_fuse_openfold3_preview2.json}
source "$HERE/../data_path.sh"   # absolute and outside /home, or under the data root SF_DATA
require_data_path "$VENV"
require_data_path "$CACHE"
[[ ! -e "$VENV" && ! -L "$VENV" ]] || { echo "Use a new environment folder. Existing environments stay unchanged" >&2; exit 2; }
# The CUDA of step 3: spack's cuda@12.9.0. The SHA-256 of its crt/math_functions.h, read on fuse on 2026-10-07
CUDA_SHA256=2f2189d1752d862e96122f985484c89e16bd03a485a01e1f114514f738a2ed4f
NO_DEEPSPEED=${OF3P2_NO_DEEPSPEED:-0}
[[ "$NO_DEEPSPEED" == 0 || "$NO_DEEPSPEED" == 1 ]] || {
  echo "OF3P2_NO_DEEPSPEED must be 0 or 1, not $NO_DEEPSPEED" >&2; exit 2; }
CUDA=
if [[ "$NO_DEEPSPEED" == 0 ]]; then
  SPACK=${SPACK:-/home/spack/spack/bin/spack}
  CUDA=${OF3P2_CUDA:-$("$SPACK" location -i cuda@12.9.0 2> /dev/null || true)}
  [[ "$CUDA" = /* ]] || {
    echo "No CUDA at '$CUDA': name spack's cuda@12.9.0 with SPACK, or its absolute path with OF3P2_CUDA" >&2; exit 2; }
  HEADER="$CUDA/targets/x86_64-linux/include/crt/math_functions.h"
  HEADER_SHA256=none
  [[ -f "$HEADER" ]] && HEADER_SHA256=$(sha256sum < "$HEADER" | cut -d' ' -f1)
  [[ "$HEADER_SHA256" == "$CUDA_SHA256" ]] || {
    echo "The crt/math_functions.h of $CUDA is not the recorded file of spack's cuda@12.9.0" >&2; exit 2; }
  [[ -x "$CUDA/bin/nvcc" ]] || { echo "No bin/nvcc in $CUDA" >&2; exit 2; }
fi
[[ -f "$MANIFEST" ]] || { echo "No asset manifest at '$MANIFEST': name one with OF3P2_ASSET_MANIFEST" >&2; exit 2; }
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "This lock requires Linux x86_64" >&2; exit 2; }
COMMIT=0bb17be5199846e806b6347b6e17c6249c88ff1b TAG=0.4.3
URL=https://github.com/aqlaboratory/openfold-3.git
PYTHON=${OF3P2_PYTHON:-/mnt/fuse4_data/tae/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
UV=${UV:-uv}
command -v "$UV" > /dev/null || {
  echo "No uv at '$UV'. A non-interactive shell on fuse needs UV=/home/tae/.local/bin/uv" >&2; exit 2; }
PYPI=${OF3P2_PYPI_INDEX:-https://pypi.org/simple}
[[ "$PYPI" == https://* ]] || { echo "OF3P2_PYPI_INDEX must be an https URL, not $PYPI" >&2; exit 2; }
# The clone of step 2 comes after step 1 has filled NEW_VENV. So reach its tag first, by the clone's own route
GIT_TERMINAL_PROMPT=0 timeout 120 git ls-remote --exit-code "$URL" "refs/tags/$TAG" > /dev/null < /dev/null || {
  echo "Cannot reach the tag $TAG of $URL. Use the SSH rewrite in README.md under ssh -A" >&2; exit 2; }
mkdir -p "$CACHE"/{uv,pip,xdg,mpl,triton,extensions,tmp,torch,hf}
export UV_CACHE_DIR="$CACHE/uv" PIP_CACHE_DIR="$CACHE/pip" XDG_CACHE_HOME="$CACHE/xdg" MPLCONFIGDIR="$CACHE/mpl"
export TRITON_CACHE_DIR="$CACHE/triton" TORCH_EXTENSIONS_DIR="$CACHE/extensions" TMPDIR="$CACHE/tmp"
export TORCH_HOME="$CACHE/torch" HF_HOME="$CACHE/hf" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none   # CPU only: the login node has no GPU

echo "== 1. the environment and the locked packages"
"$UV" venv --python "$PYTHON" "$VENV"
"$VENV/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 12, 13), sys.version'
"$UV" pip sync --python "$VENV/bin/python" --index-url "$PYPI" \
  --require-hashes "$HERE/requirements-p2-linux-x86_64.lock"
"$UV" pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu129 --no-deps \
  --require-hashes -r "$HERE/requirements-p2-torch.lock"

echo "== 2. OpenFold3 $TAG at $COMMIT"
git clone --quiet "$URL" "$VENV/src/openfold-3"
git -C "$VENV/src/openfold-3" checkout --quiet --detach "$COMMIT"
[[ "$(git -C "$VENV/src/openfold-3" rev-parse "$TAG^{commit}")" == "$COMMIT" ]] || {
  echo "FAIL: the tag $TAG does not name $COMMIT" >&2; exit 1; }
"$UV" pip install --python "$VENV/bin/python" --index-url "$PYPI" --no-deps -e "$VENV/src/openfold-3"

echo "== 3. DeepSpeed with its Evoformer attention for sm_90"
if [[ "$NO_DEEPSPEED" == 1 ]]; then
  echo "skipped: OF3P2_NO_DEEPSPEED=1"
else
  # PyTorch reads CUDA_HOME; -isystem accepts glibc 2.41's noexcept with CUDA 12.9's declarations.
  export CUDA_HOME="$CUDA" PATH="$CUDA/bin:$PATH" NVCC_APPEND_FLAGS="-isystem $CUDA/include"
  export CUTLASS_PATH="$VENV/lib/python3.12/site-packages/cutlass_library/source" TORCH_CUDA_ARCH_LIST=9.0
  export DS_ACCELERATOR=cuda DS_BUILD_OPS=0 DS_BUILD_EVOFORMER_ATTN=1 MAX_JOBS=${MAX_JOBS:-8}
  export PATH="$VENV/bin:$PATH"   # the ninja of the lock
  # Non-editable and verbose, without build isolation: an isolated build sees no PyTorch, falls back to the CPU
  # accelerator and builds no kernel, and only the verbose log shows that (deepspeed-evoformer.md:69-113 of BioIR)
  [[ -d "$CUTLASS_PATH/include/cutlass" ]] || { echo "FAIL: no CUTLASS headers in $CUTLASS_PATH" >&2; exit 1; }
  "$UV" pip install --python "$VENV/bin/python" --index-url "$PYPI" --no-deps --no-build-isolation --no-cache \
    --require-hashes -v -r "$HERE/requirements-p2-deepspeed.lock"
fi
"$UV" pip check --python "$VENV/bin/python"

echo "== 4. the CPU checks"
"$VENV/bin/python" -I - "$VENV/src/openfold-3" "$NO_DEEPSPEED" <<'PY'
import importlib.metadata, importlib.util, sys
from pathlib import Path
import torch  # first: it loads the CUDA libraries of the environment, which libcue_ops.so needs (libnvrtc)
import cuequivariance_ops_torch, cuequivariance_torch, openfold3
assert Path(openfold3.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), openfold3.__file__
assert importlib.metadata.version("openfold3") == "0.4.3", importlib.metadata.version("openfold3")
assert torch.version.cuda == "12.9" and not torch.cuda.is_available()
if sys.argv[2] == "1":
    assert importlib.util.find_spec("deepspeed") is None, "OF3P2_NO_DEEPSPEED=1, and DeepSpeed is installed"
    deepspeed_version = "absent"
else:
    import deepspeed
    from deepspeed.git_version_info import accelerator_name, installed_ops, torch_info
    assert installed_ops.get("evoformer_attn") and accelerator_name == "cuda", (installed_ops, accelerator_name)
    assert torch_info["version"] != "0.0", torch_info       # the fingerprint of a build that saw no PyTorch
    deepspeed_version = deepspeed.__version__
print("imports ok:", openfold3.__file__, "deepspeed", deepspeed_version, "torch", torch.__version__)
PY
"$UV" pip freeze --python "$VENV/bin/python" > "$VENV/freeze.txt"
# The record that a later check reads: with OF3P2_NO_DEEPSPEED=1, no DeepSpeed and no CUDA of step 3
if [[ "$NO_DEEPSPEED" == 1 ]]; then EVOFORMER=false CUDA_JSON=null; else EVOFORMER=true CUDA_JSON="\"$CUDA\""; fi
printf '{"installer": "benchmarks/programs/openfold3/install_p2.sh", "openfold3": "%s", "commit": "%s",\n' \
  "$TAG" "$COMMIT" > "$VENV/install_record.json"
printf ' "deepspeed_evoformer_attn": %s, "cuda": %s}\n' "$EVOFORMER" "$CUDA_JSON" >> "$VENV/install_record.json"
"$VENV/bin/python" "$REPO/tools/openfold3_reference/p2.py" --key-check \
  --asset-manifest "$MANIFEST" --cache-root "$CACHE/key-check"
echo "== done: $VENV, package list in $VENV/freeze.txt"
