#!/usr/bin/env bash
# Install the pinned submodule, never a Boltz wheel or a floating Git revision.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$HERE/env.sh" "$@"
[[ $# -eq 4 ]] || { echo "install.sh takes exactly four paths" >&2; exit 2; }
if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv --python "${PYTHON_VERSION:-3.12}" "$VENV"
fi
uv pip install --python "$VENV/bin/python" \
    --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}" \
    "torch==${TORCH_VERSION:-2.14.0+cu126}"
# Keep a matching cuEquivariance stack, including the CUDA 12 acceleration wheels.
CUEQ_VERSION=${CUEQ_VERSION:-0.12.0}
uv pip install --python "$VENV/bin/python" --editable "$SOURCE[cuda]" \
    "cuequivariance==$CUEQ_VERSION" "cuequivariance-torch==$CUEQ_VERSION" \
    "cuequivariance-ops-torch-cu12==$CUEQ_VERSION" "cuequivariance-ops-cu12==$CUEQ_VERSION"
uv pip freeze --python "$VENV/bin/python"
