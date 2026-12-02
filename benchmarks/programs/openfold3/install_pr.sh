#!/usr/bin/env bash
# Build OpenFold3 PR #318 or #321 at its pinned head in a new environment. See README.md.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd -- "$HERE" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd -P)
DRY_RUN=0
[[ "${1:-}" == --dry-run ]] && { DRY_RUN=1; shift; }
[[ $# -eq 3 ]] || { echo "Usage: install_pr.sh [--dry-run] PR NEW_VENV CACHE" >&2; exit 2; }
PR=$1 VENV=$2 CACHE=$3
source "$HERE/../data_path.sh"   # absolute and outside /home, or under the data root SF_DATA
require_data_path "$VENV"
require_data_path "$CACHE"
[[ ! -e "$VENV" && ! -L "$VENV" ]] || { echo "Use a new environment folder. Existing environments stay unchanged" >&2; exit 2; }
# The pinned heads of gate part 9, and each PR's checkpoint manifest (tools/openfold3_reference/pr.py, PROFILES)
case "$PR" in
  318) HEAD_COMMIT=f5e8e016ee11be12ca04d83dd39da45441f099e9
       DEFAULT_MANIFEST=$REPO/tools/bioir_reference/assets_fuse_openfold3_preview2.json ;;
  321) HEAD_COMMIT=5f9f58c4ac80faa2b2b7d1d1086e35dcbb809b6b
       DEFAULT_MANIFEST=$REPO/tools/openfold3_reference/assets_fuse_openfold3_openbind.json ;;
  *) echo "PR must be 318 or 321, not $PR" >&2; exit 2 ;;
esac
DEEPSPEED=${OF3PR_DEEPSPEED:-0}
[[ "$DEEPSPEED" == 0 || "$DEEPSPEED" == 1 ]] || { echo "OF3PR_DEEPSPEED must be 0 or 1, not $DEEPSPEED" >&2; exit 2; }
if [[ "$DEEPSPEED" == 1 ]]; then
  # The same recorded CUDA 12.9 headers as the release installer.
  CUDA_SHA256=2f2189d1752d862e96122f985484c89e16bd03a485a01e1f114514f738a2ed4f
  SPACK=${SPACK:-/home/spack/spack/bin/spack}
  CUDA=${OF3PR_CUDA:-$("$SPACK" location -i cuda@12.9.0 2> /dev/null || true)}
  [[ "$CUDA" = /* ]] || {
    echo "No CUDA at '$CUDA': name spack's cuda@12.9.0 with SPACK, or its absolute path with OF3PR_CUDA" >&2; exit 2; }
  HEADER="$CUDA/targets/x86_64-linux/include/crt/math_functions.h"
  HEADER_SHA256=none
  [[ -f "$HEADER" ]] && HEADER_SHA256=$(sha256sum < "$HEADER" | cut -d' ' -f1)
  [[ "$HEADER_SHA256" == "$CUDA_SHA256" ]] || {
    echo "The crt/math_functions.h of $CUDA is not the recorded file of spack's cuda@12.9.0" >&2; exit 2; }
  [[ -x "$CUDA/bin/nvcc" ]] || { echo "No bin/nvcc in $CUDA" >&2; exit 2; }
fi
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "This lock requires Linux x86_64" >&2; exit 2; }
URL=https://github.com/aqlaboratory/openfold-3.git REF=refs/pull/$PR/head
MANIFEST=${OF3PR_ASSET_MANIFEST:-$DEFAULT_MANIFEST}
[[ -f "$MANIFEST" ]] || { echo "No asset manifest at '$MANIFEST': name one with OF3PR_ASSET_MANIFEST" >&2; exit 2; }
CHECK_INPUT=${OF3PR_CHECK_INPUT:-/mnt/fuse4_data/tae/inputs/native/openfold3_inputs_32fd8899/openfold3-p2/n1024/query.json}
[[ -f "$CHECK_INPUT" ]] || { echo "No check input at '$CHECK_INPUT': name a query.json with OF3PR_CHECK_INPUT" >&2; exit 2; }
PYTHON=${OF3PR_PYTHON:-/mnt/fuse4_data/tae/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
[[ -x "$PYTHON" ]] || { echo "No Python at '$PYTHON': name CPython 3.12.13 with OF3PR_PYTHON" >&2; exit 2; }
UV=${UV:-uv}
command -v "$UV" > /dev/null || {
  echo "No uv at '$UV'. A non-interactive shell on fuse needs UV=/home/tae/.local/bin/uv" >&2; exit 2; }
PYPI=${OF3PR_PYPI_INDEX:-https://pypi.org/simple}
[[ "$PYPI" == https://* ]] || { echo "OF3PR_PYPI_INDEX must be an https URL, not $PYPI" >&2; exit 2; }
MOVED=${OF3PR_HEAD_MOVED:-refuse}
[[ "$MOVED" == refuse || "$MOVED" == keep-pinned ]] || {
  echo "OF3PR_HEAD_MOVED must be refuse or keep-pinned, not $MOVED" >&2; exit 2; }
TORCH_INDEX=https://download.pytorch.org/whl/cu129
LOCKS=("$HERE/requirements-p2-linux-x86_64.lock" "$HERE/requirements-p2-torch.lock")
[[ "$DEEPSPEED" == 1 ]] && LOCKS+=("$HERE/requirements-p2-deepspeed.lock")
# Stop rule 10: the PR's head must still be the pinned commit. Read it by the clone's own route, before any folder
REMOTE=$(GIT_TERMINAL_PROMPT=0 timeout 120 git ls-remote --exit-code "$URL" "$REF" < /dev/null) || {
  echo "Cannot read $REF of $URL. Use the SSH rewrite in README.md under ssh -A" >&2; exit 2; }
REMOTE_HEAD=$(cut -f1 <<< "$REMOTE" | head -n1)
if [[ "$REMOTE_HEAD" != "$HEAD_COMMIT" ]]; then
  if [[ "$MOVED" != keep-pinned ]]; then
    echo "$REF of $URL is now $REMOTE_HEAD, not the pinned $HEAD_COMMIT (stop rule 10). Tell the owner" >&2; exit 2
  fi
  echo "== $REF moved to $REMOTE_HEAD; OF3PR_HEAD_MOVED=keep-pinned installs the pinned $HEAD_COMMIT"
fi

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
  echo "OpenFold3: PR #$PR at $HEAD_COMMIT ($REF of $URL, now $REMOTE_HEAD), installed without its dependencies"
  echo "DeepSpeed: $([[ "$DEEPSPEED" == 1 ]] && echo "built with its Evoformer attention for sm_90 by $CUDA" || echo "left out")"
  echo "asset manifest of the key check: $MANIFEST"
  echo "input of the CPU check: $CHECK_INPUT"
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

echo "== 2. OpenFold3 PR #$PR at $HEAD_COMMIT"
CLONE="$VENV/src/openfold-3"
git clone --quiet "$URL" "$CLONE"
git -C "$CLONE" fetch --quiet origin "$REF"
[[ "$REMOTE_HEAD" == "$HEAD_COMMIT" ]] || git -C "$CLONE" fetch --quiet origin "$HEAD_COMMIT"
git -C "$CLONE" checkout --quiet --detach "$HEAD_COMMIT"
[[ "$(git -C "$CLONE" rev-parse HEAD)" == "$HEAD_COMMIT" ]] || {
  echo "FAIL: the clone is not at the pinned $HEAD_COMMIT" >&2; exit 1; }
"$UV" pip install --python "$VENV/bin/python" --index-url "$PYPI" --no-deps -e "$CLONE"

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
  echo "== 3. DeepSpeed left out (OF3PR_DEEPSPEED=0)"
fi
"$UV" pip check --python "$VENV/bin/python"

echo "== 4. the CPU checks"
"$VENV/bin/python" -I - "$CLONE" "$DEEPSPEED" <<'PY'
import importlib.metadata, importlib.util, sys
from pathlib import Path
import torch  # first: it loads the CUDA libraries of the environment, which libcue_ops.so needs (libnvrtc)
import cuequivariance_ops_torch, cuequivariance_torch, openfold3
assert Path(openfold3.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), openfold3.__file__
assert torch.version.cuda == "12.9" and not torch.cuda.is_available()
if sys.argv[2] == "1":
    import deepspeed
    from deepspeed.git_version_info import accelerator_name, installed_ops, torch_info
    assert installed_ops.get("evoformer_attn") and accelerator_name == "cuda", (installed_ops, accelerator_name)
    assert torch_info["version"] != "0.0", torch_info       # the fingerprint of a build that saw no PyTorch
else:
    assert importlib.util.find_spec("deepspeed") is None, "DeepSpeed is installed, but OF3PR_DEEPSPEED=0"
print("imports ok:", openfold3.__file__, "openfold3", importlib.metadata.version("openfold3"), "torch", torch.__version__)
PY
"$UV" pip freeze --python "$VENV/bin/python" > "$VENV/freeze.txt"
VERSION=$("$VENV/bin/python" -I -c 'import importlib.metadata as m; print(m.version("openfold3"))')
DEEPSPEED_JSON=$([[ "$DEEPSPEED" == 1 ]] && echo true || echo false)
printf '{"installer": "benchmarks/programs/openfold3/install_pr.sh", "pull_request": %s, "head": "%s",\n' \
  "$PR" "$HEAD_COMMIT" > "$VENV/install_record.json"
printf ' "remote_head": "%s", "url": "%s", "ref": "%s", "openfold3_version": "%s", "deepspeed": %s,\n' \
  "$REMOTE_HEAD" "$URL" "$REF" "$VERSION" "$DEEPSPEED_JSON" >> "$VENV/install_record.json"
printf ' "python": "%s", "pypi_index": "%s", "torch_index": "%s"}\n' "$PYTHON" "$PYPI" "$TORCH_INDEX" \
  >> "$VENV/install_record.json"
"$VENV/bin/python" "$REPO/tools/openfold3_reference/pr.py" --profile "pr$PR" --key-check \
  --asset-manifest "$MANIFEST" --cache-root "$CACHE/key-check"
"$VENV/bin/python" "$REPO/tools/openfold3_reference/pr.py" --profile "pr$PR" --cpu-check \
  --asset-manifest "$MANIFEST" --cache-root "$CACHE/cpu-check" --input-file "$CHECK_INPUT" --record "$VENV/cpu_check.json"
echo "== done: $VENV, package list in $VENV/freeze.txt, checks in $VENV/install_record.json and $VENV/cpu_check.json"
