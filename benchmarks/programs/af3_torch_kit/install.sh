#!/usr/bin/env bash
# Build the AF3-torch kit's environments and converted weights in new folders. See README.md.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd -- "$HERE" && until [[ -f pyproject.toml || $PWD == / ]]; do cd ..; done && pwd -P)
DRY_RUN=0
[[ "${1:-}" == --dry-run ]] && { DRY_RUN=1; shift; }
[[ $# -eq 4 ]] || { echo "Usage: install.sh [--dry-run] SRC ENVS PARAMS CACHE" >&2; exit 2; }
SRC=$1 ENVS=$2 PARAMS=$3 CACHE=$4
source "$HERE/../data_path.sh"   # absolute and outside /home, or under the data root SF_DATA
for p in "$SRC" "$ENVS" "$PARAMS" "$CACHE"; do require_data_path "$p"; done
for p in "$SRC" "$ENVS" "$PARAMS"; do
  [[ ! -e "$p" && ! -L "$p" ]] || { echo "Use a new folder for $p. Existing folders stay unchanged" >&2; exit 2; }
done
PYTHON=${KIT_PYTHON:-${SF_DATA:-/mnt/fuse4_data/tae}/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
PYVER=$("$PYTHON" -c 'import platform, sys; assert sys.implementation.name == "cpython"; print(platform.python_version())' \
  2>/dev/null) || { echo "No Python at '$PYTHON': name a CPython 3.12 with KIT_PYTHON" >&2; exit 2; }
[[ "$PYVER" == 3.12.* ]] || { echo "KIT_PYTHON is Python $PYVER, not 3.12 (af3_torch/STOCK.md:20-24)" >&2; exit 2; }
UV=${UV:-uv}
command -v "$UV" > /dev/null || {
  echo "No uv at '$UV'. A non-interactive shell needs UV=/home/tae/.local/bin/uv" >&2; exit 2; }
PYPI=${KIT_PYPI_INDEX:-https://pypi.org/simple}
[[ "$PYPI" == https://* ]] || { echo "KIT_PYPI_INDEX must be an https URL, not $PYPI" >&2; exit 2; }
ASSETS=${KIT_ASSET_MANIFEST:-$REPO/tools/bioir_reference/assets_fuse_openfold3_preview2.json}
[[ -f "$ASSETS" ]] || { echo "No asset manifest at $ASSETS: name it with KIT_ASSET_MANIFEST" >&2; exit 2; }
MIN_FREE_GB=${KIT_MIN_FREE_GB:-40}
[[ "$MIN_FREE_GB" =~ ^[0-9]+$ ]] || { echo "KIT_MIN_FREE_GB is a number of GB, not $MIN_FREE_GB" >&2; exit 2; }
JOBS=${KIT_BUILD_JOBS:-8}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "KIT_BUILD_JOBS is a positive number, not $JOBS" >&2; exit 2; }
CCD_FILE=${KIT_CCD_FILE:-} CCD_SHA=${KIT_CCD_SHA256:-} FORK_WHEEL=${KIT_FORK_WHEEL:-} FORK_WHEEL_SHA=${KIT_FORK_WHEEL_SHA256:-}
if [[ -n "$CCD_FILE" || -n "$CCD_SHA" ]]; then
  [[ -n "$CCD_FILE" && -n "$CCD_SHA" ]] || { echo "Set KIT_CCD_FILE and KIT_CCD_SHA256 together" >&2; exit 2; }
  [[ "$(basename "$CCD_FILE")" == components.cif ]] || { echo "KIT_CCD_FILE must be a file named components.cif" >&2; exit 2; }
  "$PYTHON" -I "$HERE/kit_install.py" digest "$CCD_FILE" "$CCD_SHA" || exit 2
fi
if [[ -n "$FORK_WHEEL" || -n "$FORK_WHEEL_SHA" ]]; then
  [[ -n "$FORK_WHEEL" && -n "$FORK_WHEEL_SHA" ]] || { echo "Set KIT_FORK_WHEEL and KIT_FORK_WHEEL_SHA256 together" >&2; exit 2; }
  "$PYTHON" -I "$HERE/kit_install.py" digest "$FORK_WHEEL" "$FORK_WHEEL_SHA" || exit 2
fi
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "The kit's locks require Linux x86_64" >&2; exit 2; }
for tool in git gcc g++ make patch zstd curl timeout df; do
  command -v "$tool" > /dev/null || { echo "No $tool on PATH: the fork's build needs it (af3_torch/STOCK.md:19-20)" >&2; exit 2; }
done
KIT_URL=https://github.com/anthropics/uplifting-biomolecular-modeling
KIT_COMMIT=f4f62fa6592ae4938d49b1757bea0cfeff9f468e
FORK_URL=https://github.com/sokrypton/alphafold3
FORK_COMMIT=bc32b22ff5902e3daffd5d1f7203d7f2ab6cb997
CIFPP_TAG=ac98531a2fc8daf21131faa0c3d73766efa46180   # libcifpp v7.0.3, the fork's CMakeLists.txt FetchContent pin
CLUSTER=ja; [[ -d /mnt/fuse4_data/tae ]] && CLUSTER=fuse
python_kit() { "$PYTHON" -I "$HERE/kit_install.py" "$@"; }
python_kit checkpoint "$ASSETS" || exit 2
CHECKPOINT=$("$PYTHON" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"]["path"])' "$ASSETS")
for p in "$ENVS" "$PARAMS" "$CACHE"; do   # on fuse each resolves to the tae export and its 501 GB quota
  parent=$p; until [[ -e "$parent" ]]; do parent=$(dirname "$parent"); done
  free_gb=$(df -Pk "$parent" | awk 'NR == 2 {print int($4 / 1048576)}')
  echo "free space: ${free_gb} GB on $(df -P "$parent" | awk 'NR == 2 {print $6}') (the filesystem of $parent)"
  (( free_gb >= MIN_FREE_GB )) || { echo "Only $free_gb GB free at $parent; the install needs $MIN_FREE_GB GB" >&2; exit 2; }
done
for url in "$KIT_URL" "$FORK_URL"; do
  GIT_TERMINAL_PROMPT=0 timeout 120 git ls-remote --exit-code "$url" HEAD > /dev/null < /dev/null || {
    echo "Cannot reach $url. Use the SSH rewrite in README.md under ssh -A" >&2; exit 2; }
done

if [[ "$DRY_RUN" == 1 ]]; then
  echo "== dry run: nothing is fetched, installed or made"
  reach=0
  urls=("$PYPI/torch/" https://download.pytorch.org/whl/cpu/torch/)
  [[ -z "$FORK_WHEEL" && -z "$CCD_FILE" ]] && urls+=(https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz)
  for url in "${urls[@]}"; do
    if curl -fsSI --max-time 60 -o /dev/null "$url"; then echo "reachable: $url"; else echo "UNREACHABLE: $url"; reach=1; fi
  done
  if [[ -z "$FORK_WHEEL" ]]; then   # the fork's build fetches Eigen. gitlab.com answers a HEAD request with 403
    url=https://gitlab.com/libeigen/eigen.git
    if GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote --exit-code "$url" HEAD > /dev/null < /dev/null; then
      echo "reachable: $url"; else echo "UNREACHABLE: $url"; reach=1; fi
  fi
  [[ -n "$CCD_FILE" ]] && echo "dictionary: copied $CCD_FILE (SHA-256 $CCD_SHA)"
  [[ -n "$FORK_WHEEL" ]] && echo "fork wheel: copied $FORK_WHEEL (SHA-256 $FORK_WHEEL_SHA), no build"
  echo "cluster: $CLUSTER; gcc $(gcc -dumpfullversion); git $(git --version | cut -d' ' -f3)"
  echo "kit: $KIT_URL at $KIT_COMMIT, sparse af3_torch and common, into $SRC"
  echo "fork: $FORK_URL at $FORK_COMMIT, built with $JOBS jobs, into $ENVS/alphafold"
  echo "environments: $ENVS/{torch,jax,run}, with Python $PYVER from $PYTHON and $("$UV" --version)"
  echo "weights: $CHECKPOINT converted into $PARAMS, no download"
  echo "cache: $CACHE; PyPI index: $PYPI"
  for lock in "$HERE"/requirements-*.lock; do
    pins=$(grep -E '^[A-Za-z0-9]' "$lock" | cut -d' ' -f1)
    echo "lock $(basename "$lock"): $(wc -l <<< "$pins" | tr -d ' ') pins, each by its hash"
    sed 's/^/  /' <<< "$pins"
  done
  exit "$reach"
fi

mkdir -p "$CACHE"/{uv,pip,xdg,tmp,triton,inductor,jax,wheels}
# UV_LINK_MODE=copy: on ja the data root is ZFS, where uv's reflink clone of a freshly written file can fail with
# EAGAIN (os error 11, seen on libnccl.so.2); a plain copy works on every filesystem.
export UV_CACHE_DIR="$CACHE/uv" PIP_CACHE_DIR="$CACHE/pip" XDG_CACHE_HOME="$CACHE/xdg" TMPDIR="$CACHE/tmp" UV_LINK_MODE=copy
export AF3_TORCH_CACHE_ROOT="$CACHE/af3_torch_cache" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none   # CPU only: the login node has no GPU
unset PYTHONPATH TRITON_CACHE_DIR

echo "== 1. the kit at $KIT_COMMIT"
GIT_TERMINAL_PROMPT=0 git clone --quiet --filter=blob:none --no-checkout "$KIT_URL" "$SRC"
git -C "$SRC" sparse-checkout set af3_torch common
git -C "$SRC" -c advice.detachedHead=false checkout --quiet --detach "$KIT_COMMIT"
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$KIT_COMMIT" ]] || { echo "FAIL: $SRC is not at $KIT_COMMIT" >&2; exit 1; }
python_kit check-locks "$SRC"
KIT=$SRC/af3_torch

echo "== 2. the torch environment"
"$UV" venv --quiet --python "$PYTHON" "$ENVS/torch"
"$UV" pip install --python "$ENVS/torch/bin/python" --index-url "$PYPI" --no-deps --require-hashes \
  -r "$HERE/requirements-torch.lock"
"$ENVS/torch/bin/python" -I -c '
import torch, triton
assert torch.__version__ == "2.13.0+cu130" and torch.version.cuda == "13.0", (torch.__version__, torch.version.cuda)
assert triton.__version__ == "3.7.1", triton.__version__
print("torch", torch.__version__, "CUDA", torch.version.cuda, "triton", triton.__version__)'

echo "== 3. the JAX environment and the fork"
"$UV" venv --quiet --python "$PYTHON" "$ENVS/jax"
"$UV" pip install --python "$ENVS/jax/bin/python" --index-url "$PYPI" --no-deps --require-hashes \
  -r "$HERE/requirements-jax.lock"
GIT_TERMINAL_PROMPT=0 git clone --quiet "$FORK_URL" "$ENVS/alphafold"
git -C "$ENVS/alphafold" -c advice.detachedHead=false checkout --quiet --detach "$FORK_COMMIT"
[[ "$(git -C "$ENVS/alphafold" rev-parse HEAD)" == "$FORK_COMMIT" ]] || { echo "FAIL: the fork is not at $FORK_COMMIT" >&2; exit 1; }
grep -q "GIT_TAG $CIFPP_TAG" "$ENVS/alphafold/CMakeLists.txt" || {
  echo "FAIL: the fork's CMakeLists.txt does not pin libcifpp at $CIFPP_TAG" >&2; exit 1; }
rm -rf "$ENVS/alphafold/.git"   # without .git the wheel builds as 3.1.4 (af3_torch/STOCK.md:43)
PATCH=$KIT/stock/patches/04_of3_empty_template_restype_gap.diff
patch -d "$ENVS/alphafold" -p1 < "$PATCH"
if [[ -n "$FORK_WHEEL" ]]; then
  WHEEL=$CACHE/wheels/$(basename "$FORK_WHEEL")
  cp -p "$FORK_WHEEL" "$WHEEL"
  WHEEL_SOURCE=copied
else
  defines=()
  if [[ -n "$CCD_FILE" ]]; then   # libcifpp at its pin with the copied dictionary: no wwPDB download
    GIT_TERMINAL_PROMPT=0 git clone --quiet https://github.com/pdb-redo/libcifpp "$CACHE/libcifpp"
    git -C "$CACHE/libcifpp" -c advice.detachedHead=false checkout --quiet --detach "$CIFPP_TAG"
    cp -p "$CCD_FILE" "$CACHE/libcifpp/rsrc/components.cif"
    defines=(--config-setting "cmake.define.FETCHCONTENT_SOURCE_DIR_CIFPP=$CACHE/libcifpp")
  fi
  grep -E '^numpy==' "$HERE/requirements-jax.lock" | cut -d' ' -f1 > "$CACHE/build-constraints.txt"
  CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=$JOBS "$UV" build --wheel --python "$ENVS/jax/bin/python" \
    --index-url "$PYPI" --build-constraint "$CACHE/build-constraints.txt" ${defines[@]+"${defines[@]}"} \
    --out-dir "$CACHE/wheels" "$ENVS/alphafold"
  WHEEL=$CACHE/wheels/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl
  WHEEL_SOURCE=build
fi
"$UV" pip install --python "$ENVS/jax/bin/python" --no-deps "$WHEEL"
if [[ -n "$CCD_FILE" ]]; then
  JAX_PLATFORMS=cpu LIBCIFPP_DATA_DIR=$(dirname "$CCD_FILE") "$ENVS/jax/bin/build_data"   # the kit's fork environment only
  CCD=$CCD_FILE CCD_SOURCE=copied
else
  JAX_PLATFORMS=cpu "$ENVS/jax/bin/build_data"   # the kit's fork only; never official AF3's pinned environment
  CCD=$("$ENVS/jax/bin/python" -I -c '
import pathlib, site
print(next(str(p) for s in site.getsitepackages() for p in [pathlib.Path(s) / "share/libcifpp/components.cif"] if p.exists()))')
  CCD_SOURCE=build
fi
python_kit input 256 kit_parse_check "$CACHE/tmp/kit_parse_check.json"
JAX_PLATFORMS=cpu "$ENVS/jax/bin/python" -I -c '
import sys
from alphafold3.common import folding_input
fold = folding_input.Input.from_json(open(sys.argv[1]).read())
print("the fork parses the synthetic input:", fold.name, len(fold.protein_chains[0].sequence), "residues")' \
  "$CACHE/tmp/kit_parse_check.json"

echo "== 4. the run environment and the weights"
"$UV" venv --quiet --seed --python "$PYTHON" "$ENVS/run"
export AF3_TORCH_PY=$ENVS/torch/bin/python AF3_TORCH_JAX_PY=$ENVS/jax/bin/python AF3_TORCH_JAX_REPO=$ENVS/alphafold
export PYTHONHASHSEED=0 CFLAGS=-g0 PIP_INDEX_URL=$PYPI   # PIP_INDEX_URL: run.sh install's pip builds the kit's packages
sitecustomize=()
for env in torch jax run; do
  if "$ENVS/$env/bin/python" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("sitecustomize") is None)'; then
    sitecustomize+=(1); else sitecustomize+=(0); fi
done
[[ "${sitecustomize[0]}${sitecustomize[2]}" == 00 ]] || {
  echo "FAIL: the torch or run environment has a sitecustomize, which would hide the job's hook module" >&2; exit 1; }
mkdir -p "$PARAMS"
python_kit convert "$SRC" "$CHECKPOINT" "$PARAMS"
if ! (cd "$KIT" && PATH="$ENVS/run/bin:$PATH" bash run.sh install --weights "$PARAMS") 2>&1 | tee "$CACHE/run_install.log"; then
  echo "FAIL: run.sh install failed (above)" >&2; exit 1
fi
grep -qE 'WEIGHTS (OK|UNPINNED)' "$CACHE/run_install.log" || {
  echo "FAIL: run.sh install printed neither WEIGHTS OK nor WEIGHTS UNPINNED" >&2; exit 1; }
[[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]] || { echo "FAIL: $SRC has changed tracked files" >&2; exit 1; }

echo "== 5. the manifest"
for env in torch jax run; do "$UV" pip freeze --python "$ENVS/$env/bin/python" > "$ENVS/$env-freeze.txt"; done
python_kit manifest "$ENVS/install_manifest.json" envs="$ENVS" cluster="$CLUSTER" python="$PYTHON" \
  uv_version="$("$UV" --version | cut -d' ' -f2)" pypi_index="$PYPI" patch_file="$PATCH" wheel_file="$WHEEL" \
  wheel_source="$WHEEL_SOURCE" xfold_file="$KIT/stock/xfold-22bdeed.tar.gz" ccd_source="$CCD_SOURCE" ccd_file="$CCD" \
  asset_manifest="$ASSETS" params="$PARAMS" converted_file="$PARAMS/of3_ported_weights.bin.zst" \
  weights_log="$CACHE/run_install.log" sitecustomize_torch="${sitecustomize[0]}" sitecustomize_jax="${sitecustomize[1]}" \
  sitecustomize_run="${sitecustomize[2]}"
echo "== done: AF3_TORCH_PY=$AF3_TORCH_PY AF3_TORCH_JAX_PY=$AF3_TORCH_JAX_PY AF3_TORCH_JAX_REPO=$AF3_TORCH_JAX_REPO"
echo "   AF3_TORCH_PARAMS_DIR=$PARAMS; run.sh runs on $ENVS/run/bin/python; manifest $ENVS/install_manifest.json"
