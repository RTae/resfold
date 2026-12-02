#!/usr/bin/env bash
# Build the AF3-JAX environments from this cluster's verified PyTorch-kit install. See README.md.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
DRY_RUN=0
[[ "${1:-}" == --dry-run ]] && { DRY_RUN=1; shift; }
[[ $# -eq 3 ]] || { echo "Usage: install.sh [--dry-run] SRC ENVS CACHE" >&2; exit 2; }
SRC=$1 ENVS=$2 CACHE=$3
source "$HERE/../data_path.sh"   # absolute and outside /home, or under the data root SF_DATA
for p in "$SRC" "$ENVS" "$CACHE"; do require_data_path "$p"; done
for p in "$SRC" "$ENVS"; do
  [[ ! -e "$p" && ! -L "$p" ]] || { echo "Use a new folder for $p. Existing folders stay unchanged" >&2; exit 2; }
done
PYTHON=${KIT_PYTHON:-${SF_DATA:-/mnt/fuse4_data/tae}/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
PYVER=$("$PYTHON" -c 'import platform, sys; assert sys.implementation.name == "cpython"; print(platform.python_version())' \
  2>/dev/null) || { echo "No Python at '$PYTHON': name a CPython 3.12 with KIT_PYTHON" >&2; exit 2; }
[[ "$PYVER" == 3.12.* ]] || { echo "KIT_PYTHON is Python $PYVER, not 3.12 (af3_jax/stock/PINS.json:57-58)" >&2; exit 2; }
UV=${UV:-uv}
command -v "$UV" > /dev/null || {
  echo "No uv at '$UV'. A non-interactive shell needs UV=/home/tae/.local/bin/uv" >&2; exit 2; }
PYPI=${KIT_PYPI_INDEX:-https://pypi.org/simple}
[[ "$PYPI" == https://* ]] || { echo "KIT_PYPI_INDEX must be an https URL, not $PYPI" >&2; exit 2; }
MIN_FREE_GB=${KIT_MIN_FREE_GB:-15}
[[ "$MIN_FREE_GB" =~ ^[0-9]+$ ]] || { echo "KIT_MIN_FREE_GB is a number of GB, not $MIN_FREE_GB" >&2; exit 2; }
TORCH_MANIFEST=${KIT_TORCH_MANIFEST:-} FORK_WHEEL=${KIT_FORK_WHEEL:-}
[[ -n "$TORCH_MANIFEST" && -n "$FORK_WHEEL" ]] || {
  echo "Set KIT_TORCH_MANIFEST and KIT_FORK_WHEEL: the PyTorch install's manifest and its fork wheel (README.md)" >&2; exit 2; }
[[ -f "$TORCH_MANIFEST" ]] || { echo "No PyTorch install manifest at $TORCH_MANIFEST" >&2; exit 2; }
CLUSTER=ja; [[ -d /mnt/fuse4_data/tae ]] && CLUSTER=fuse
python_kit() { "$PYTHON" -I "$HERE/jax_kit_install.py" "$@"; }
TORCH_PATHS=$(python_kit torch-install "$TORCH_MANIFEST" "$FORK_WHEEL" "$CLUSTER") || exit 2
MODEL_DIR=$(sed -n 's/^model_dir=//p' <<< "$TORCH_PATHS")
CCD_FILE=$(sed -n 's/^ccd_file=//p' <<< "$TORCH_PATHS")
CCD_SHA=$(sed -n 's/^ccd_sha256=//p' <<< "$TORCH_PATHS")
CONVERTED_SHA=$(sed -n 's/^converted_sha256=//p' <<< "$TORCH_PATHS")
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || { echo "The kit's lock requires Linux x86_64" >&2; exit 2; }
for tool in git patch tar curl timeout df; do
  command -v "$tool" > /dev/null || { echo "No $tool on PATH: the install needs it" >&2; exit 2; }
done
KIT_URL=https://github.com/anthropics/uplifting-biomolecular-modeling
KIT_COMMIT=f4f62fa6592ae4938d49b1757bea0cfeff9f468e
TORCH_URL=$(sed -n 's/^torch @ \([^ ]*\).*/\1/p' "$HERE/requirements.lock")
for p in "$SRC" "$ENVS" "$CACHE"; do   # on fuse each resolves to the tae export and its 501 GB quota
  parent=$p; until [[ -e "$parent" ]]; do parent=$(dirname "$parent"); done
  free_gb=$(df -Pk "$parent" | awk 'NR == 2 {print int($4 / 1048576)}')
  echo "free space: ${free_gb} GB on $(df -P "$parent" | awk 'NR == 2 {print $6}') (the filesystem of $parent)"
  (( free_gb >= MIN_FREE_GB )) || { echo "Only $free_gb GB free at $parent; the install needs $MIN_FREE_GB GB" >&2; exit 2; }
done
GIT_TERMINAL_PROMPT=0 timeout 120 git ls-remote --exit-code "$KIT_URL" HEAD > /dev/null < /dev/null || {
  echo "Cannot reach $KIT_URL. Use the SSH rewrite in README.md under ssh -A" >&2; exit 2; }

if [[ "$DRY_RUN" == 1 ]]; then
  echo "== dry run: nothing is fetched, installed or made"
  reach=0
  for url in "$PYPI/jax/" "$TORCH_URL"; do
    if curl -fsSI --max-time 60 -o /dev/null "$url"; then echo "reachable: $url"; else echo "UNREACHABLE: $url"; reach=1; fi
  done
  echo "cluster: $CLUSTER; git $(git --version | cut -d' ' -f3)"
  echo "kit: $KIT_URL at $KIT_COMMIT, sparse af3_jax and common, into $SRC"
  echo "fork: the kit's source archive with patch 04, into $ENVS/alphafold"
  echo "fork wheel: copied $FORK_WHEEL, no build"
  echo "dictionary: copied $CCD_FILE"
  echo "weights: $MODEL_DIR (converted SHA-256 $CONVERTED_SHA), read through --model_dir, no download"
  echo "environments: $ENVS/{stock,run}, with Python $PYVER from $PYTHON and $("$UV" --version)"
  echo "cache: $CACHE; PyPI index: $PYPI"
  pins=$(grep -E '^[A-Za-z0-9]' "$HERE/requirements.lock" | cut -d' ' -f1)
  echo "lock requirements.lock: $(wc -l <<< "$pins" | tr -d ' ') pins, each by its hash"
  sed 's/^/  /' <<< "$pins"
  exit "$reach"
fi

mkdir -p "$CACHE"/{uv,pip,xdg,tmp,wheels,ccd,checks}
# UV_LINK_MODE=copy: on ja the data root is ZFS, where uv's reflink clone of a new file can fail with EAGAIN
export UV_CACHE_DIR="$CACHE/uv" PIP_CACHE_DIR="$CACHE/pip" XDG_CACHE_HOME="$CACHE/xdg" TMPDIR="$CACHE/tmp" UV_LINK_MODE=copy
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none   # CPU only: the login node has no GPU
unset PYTHONPATH MODEL_OPT_JIT_ROOT
# The kit refuses any AF3_JAX_* name that it does not read (af3_jax/opt/af3_jax_opt/cli.py:304-306 at f4f62fa), and a
# parameters root starts a checkpoint download. So no caller's AF3_JAX_* name reaches the kit.
for name in $(compgen -e | grep '^AF3_JAX_' || true); do unset "$name"; done

echo "== 1. the kit at $KIT_COMMIT"
GIT_TERMINAL_PROMPT=0 git clone --quiet --filter=blob:none --no-checkout "$KIT_URL" "$SRC"
git -C "$SRC" sparse-checkout set af3_jax common
git -C "$SRC" -c advice.detachedHead=false checkout --quiet --detach "$KIT_COMMIT"
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$KIT_COMMIT" ]] || { echo "FAIL: $SRC is not at $KIT_COMMIT" >&2; exit 1; }
python_kit check-locks "$SRC"
KIT=$SRC/af3_jax

echo "== 2. the stock environment"
"$UV" venv --quiet --python "$PYTHON" "$ENVS/stock"
"$UV" pip install --python "$ENVS/stock/bin/python" --index-url "$PYPI" --no-deps --require-hashes \
  -r "$HERE/requirements.lock"
"$ENVS/stock/bin/python" -I -c '
import importlib.metadata as m
got = {n: m.version(n) for n in ("jax", "jaxlib", "tokamax")}
assert got == {"jax": "0.10.2", "jaxlib": "0.10.2", "tokamax": "0.0.12"}, got
print("stock:", ", ".join(f"{n} {v}" for n, v in got.items()))'

echo "== 3. the fork's source, wheel and dictionary"
PATH="$ENVS/stock/bin:$PATH" bash "$KIT/stock/unpack_src.sh" "$ENVS/alphafold"   # python3 reads PINS.json
python_kit wheel-source "$FORK_WHEEL" "$ENVS/alphafold"
WHEEL=$CACHE/wheels/$(basename "$FORK_WHEEL")
cp -p "$FORK_WHEEL" "$WHEEL"
"$UV" pip install --python "$ENVS/stock/bin/python" --no-deps "$WHEEL"
cp -p "$CCD_FILE" "$CACHE/ccd/components.cif"
"$PYTHON" -I "$HERE/../af3_torch_kit/kit_install.py" digest "$CACHE/ccd/components.cif" "$CCD_SHA"
JAX_PLATFORMS=cpu LIBCIFPP_DATA_DIR=$CACHE/ccd "$ENVS/stock/bin/build_data"   # writes into ENVS/stock only
python_kit input 256 kit_parse_check "$CACHE/tmp/kit_parse_check.json"
JAX_PLATFORMS=cpu "$ENVS/stock/bin/python" -I -c '
import sys
from alphafold3.common import folding_input
fold = folding_input.Input.from_json(open(sys.argv[1]).read())
print("the fork parses the synthetic input:", fold.name, len(fold.protein_chains[0].sequence), "residues")' \
  "$CACHE/tmp/kit_parse_check.json"

echo "== 4. the run environment, the kit's package and its checks"
"$UV" venv --quiet --seed --index-url "$PYPI" --python "$PYTHON" "$ENVS/run"   # pip and its seeds from the mirror
export AF3_JAX_PY=$ENVS/stock/bin/python AF3_JAX_REPO=$ENVS/alphafold AF3_JAX_CACHE_ROOT=$CACHE/af3_jax_cache
export PYTHONHASHSEED=0 PIP_INDEX_URL=$PYPI   # PIP_INDEX_URL: run.sh install's pip builds the kit's packages
sitecustomize=()
for env in stock run; do
  if "$ENVS/$env/bin/python" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("sitecustomize") is None)'; then
    sitecustomize+=(1); else sitecustomize+=(0); fi
done
[[ "${sitecustomize[1]}" == 0 ]] || {
  echo "FAIL: the run environment has a sitecustomize, which would hide the job's hook module" >&2; exit 1; }
if ! (cd "$KIT" && PATH="$ENVS/run/bin:$PATH" bash run.sh install --config h100) 2>&1 | tee "$CACHE/run_install.log"; then
  echo "FAIL: run.sh install failed (above)" >&2; exit 1
fi
grep -q 'the pin check passed' "$CACHE/run_install.log" || {
  echo "FAIL: run.sh install did not print that the pin check passed" >&2; exit 1; }
for mode in off exact fast big; do
  size=(); [[ "$mode" == big ]] && size=(--n_est 1536)   # the smoke's length of big (the gate's job K0)
  rc=0
  (cd "$KIT" && PATH="$ENVS/run/bin:$PATH" bash run.sh check --config h100 --variant p2 --mode "$mode" \
    --model_dir "$MODEL_DIR" --json ${size[@]+"${size[@]}"}) > "$CACHE/checks/check_$mode.json" \
    2> "$CACHE/checks/check_$mode.err" || rc=$?
  echo "$rc" > "$CACHE/checks/check_$mode.rc"
done
python_kit checks "$CACHE/checks" "$CONVERTED_SHA" "$CACHE/checks.json"
[[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]] || { echo "FAIL: $SRC has changed tracked files" >&2; exit 1; }

echo "== 5. the manifest"
for env in stock run; do "$UV" pip freeze --python "$ENVS/$env/bin/python" > "$ENVS/$env-freeze.txt"; done
rc=0
(cd "$KIT" && PATH="$ENVS/run/bin:$PATH" bash -c 'source configs/h100.env && python -I stock/check_pins.py --json') \
  > "$CACHE/pins.json" || rc=$?
(( rc == 0 )) || { echo "FAIL: the kit's pin check exited $rc ($CACHE/pins.json)" >&2; exit 1; }
python_kit manifest "$ENVS/install_manifest.json" envs="$ENVS" cluster="$CLUSTER" python="$PYTHON" \
  uv_version="$("$UV" --version | cut -d' ' -f2)" pypi_index="$PYPI" \
  patch_file="$KIT/stock/patches/04_of3_empty_template_restype_gap.diff" wheel_file="$WHEEL" fork_src="$ENVS/alphafold" \
  ccd_file="$CACHE/ccd/components.cif" converted_file="$MODEL_DIR/of3_ported_weights.bin.zst" \
  torch_manifest="$TORCH_MANIFEST" checks_file="$CACHE/checks.json" pins_file="$CACHE/pins.json" \
  sitecustomize_stock="${sitecustomize[0]}" sitecustomize_run="${sitecustomize[1]}"
echo "== done: AF3_JAX_PY=$AF3_JAX_PY AF3_JAX_REPO=$AF3_JAX_REPO; --model_dir $MODEL_DIR"
echo "   run.sh runs on $ENVS/run/bin/python; manifest $ENVS/install_manifest.json"
