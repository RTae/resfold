#!/usr/bin/env bash
# Slurm job to build a Blackwell sm_120 Boltz-2 runtime venv on scratch and verify Boltz-2 + OpenFold3 on sm_120.
#
# Submit after owner approval on fuse3 (logs, uv caches, and venv stay under /mnt/fuse4_data/tae):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=128G --open-mode=append -t 01:00:00 -J setup-boltz2-sm120 -o /mnt/fuse4_data/tae/logs/setup-boltz2-sm120-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 /home/tae/resfold/benchmarks/cluster/setup_official_boltz2_venv_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
B2_REPO="${B2_REPO:-$REPO/benchmarks-models/boltz2}"
OF3_REPO="${OF3_REPO:-$REPO/benchmarks-models/openfold3}"
EXPECTED_B2_COMMIT="cb04aeccdd480fd4db707f0bbafde538397fa2ac"
CHECK_OF3="${CHECK_OF3:-1}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

[[ -e "$B2_REPO/.git" ]] || {
  echo "ERROR: missing initialized Boltz-2 submodule at $B2_REPO (run git submodule update --init benchmarks-models/boltz2)" >&2
  exit 2
}

ACTUAL_COMMIT=$(git -C "$B2_REPO" rev-parse HEAD)
[[ "$ACTUAL_COMMIT" == "$EXPECTED_B2_COMMIT" ]] || {
  echo "ERROR: $B2_REPO is at $ACTUAL_COMMIT, expected $EXPECTED_B2_COMMIT" >&2
  exit 2
}

# Load cuda@12.9.0 and verify card assignment via card_guard.sh.
# shellcheck source=benchmarks/cluster/gpu_env.sh
source "$REPO/benchmarks/cluster/gpu_env.sh"

SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
B2_VENV="${B2_VENV:-$SCRATCH/venvs/bench_v2/boltz2-sm120}"
OF3_VENV="${OF3_VENV:-$SCRATCH/venvs/bench_v2/openfold3-p2-0.4.3}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$SCRATCH/cache/uv-python}"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp/setup-boltz2-sm120}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/cache/xdg}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/cache/triton-resfold}"

mkdir -p "$(dirname "$B2_VENV")" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$SCRATCH/logs"

UV="${UV:-/home/tae/.local/bin/uv}"
if [[ ! -x "$UV" ]]; then
  UV="$(command -v uv || true)"
fi
[[ -n "$UV" && -x "$UV" ]] || {
  echo "ERROR: uv executable not found (checked /home/tae/.local/bin/uv and PATH)" >&2
  exit 2
}

echo "=== Setup Official Boltz-2 sm_120 Venv ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "uv: $UV ($("$UV" --version))"
echo "Boltz-2 repo: $B2_REPO ($ACTUAL_COMMIT)"
echo "Boltz-2 venv: $B2_VENV"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader

if [[ "$SKIP_INSTALL" != "1" ]]; then
  "$UV" venv --clear --python 3.12 "$B2_VENV"
  "$UV" pip install --python "$B2_VENV/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match \
    "torch==2.12.1+cu129" \
    -e "${B2_REPO}[cuda]"
else
  [[ -x "$B2_VENV/bin/python" ]] || {
    echo "ERROR: SKIP_INSTALL=1 requires $B2_VENV/bin/python" >&2
    exit 2
  }
  echo "SKIP_INSTALL=1: reusing existing venv at $B2_VENV"
fi

echo "=== Verify Boltz-2 sm_120 + cuEquivariance ==="
PYTHONPATH="$B2_REPO/src" "$B2_VENV/bin/python" - "$B2_REPO" <<'PY'
import importlib
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import boltz.main as bm
import cuequivariance_torch.primitives.triangle as tri
import torch

tri_ops = importlib.import_module("cuequivariance_ops_torch.triangle_attention")

b2_repo = Path(sys.argv[1]).resolve()
main_file = Path(inspect.getfile(bm)).resolve()
expected_main = (b2_repo / "src" / "boltz" / "main.py").resolve()
if main_file != expected_main:
    raise SystemExit(f"ERROR: boltz.main imported from {main_file}, expected {expected_main}")

if not torch.cuda.is_available():
    raise SystemExit("ERROR: torch.cuda.is_available() is False")
cap = torch.cuda.get_device_capability()
arches = torch.cuda.get_arch_list()
print("torch", torch.__version__, torch.version.cuda, cap, arches)
if cap != (12, 0) or "sm_120" not in arches:
    raise SystemExit(f"ERROR: unexpected GPU capability/arch list: cap={cap}, arches={arches}")

a = torch.ones((4, 4), device="cuda", dtype=torch.bfloat16)
c = a @ a
torch.cuda.synchronize()
print("bf16_matmul", c.shape, float(c[0, 0]))

assert hasattr(tri, "triangle_multiplicative_update"), "missing triangle_multiplicative_update"
q = torch.randn((1, 4, 4, 256, 32), device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
bias = torch.zeros((1, 1, 4, 256, 256), device="cuda", dtype=torch.bfloat16)
mask = torch.ones((1, 4, 1, 1, 256), device="cuda", dtype=torch.bool)

fallback_calls = 0
orig_fb = tri_ops._triangle_attention_torch


def counted_fb(*args, **kwargs):
    global fallback_calls
    fallback_calls += 1
    return orig_fb(*args, **kwargs)


with patch.object(tri_ops, "_triangle_attention_torch", counted_fb):
    out = tri.triangle_attention(q, k, v, bias, mask=mask)
    torch.cuda.synchronize()

print("boltz2_cueq_tri_attn", tuple(out.shape), out.dtype, "fallback_calls", fallback_calls)
if fallback_calls != 0:
    raise SystemExit(f"ERROR: cuequivariance fell back to PyTorch {fallback_calls} times")
PY

if [[ "$CHECK_OF3" == "1" ]]; then
  echo "=== Verify OpenFold3 sm_120 + cuEquivariance ==="
  [[ -x "$OF3_VENV/bin/python" ]] || {
    echo "ERROR: missing OpenFold3 python at $OF3_VENV/bin/python" >&2
    exit 2
  }
  PYTHONPATH="$OF3_REPO" "$OF3_VENV/bin/python" - "$OF3_REPO" <<'PY'
import importlib
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import cuequivariance_torch.primitives.triangle as tri
import openfold3
import torch

tri_ops = importlib.import_module("cuequivariance_ops_torch.triangle_attention")

of3_repo = Path(sys.argv[1]).resolve()
of3_file = Path(inspect.getfile(openfold3)).resolve()
if of3_repo.exists() and not of3_file.is_relative_to(of3_repo):
    raise SystemExit(f"ERROR: openfold3 imported from {of3_file}, outside {of3_repo}")

if not torch.cuda.is_available():
    raise SystemExit("ERROR: torch.cuda.is_available() is False")
cap = torch.cuda.get_device_capability()
arches = torch.cuda.get_arch_list()
print("openfold3", of3_file)
print("torch", torch.__version__, torch.version.cuda, cap, arches)
if cap != (12, 0) or "sm_120" not in arches:
    raise SystemExit(f"ERROR: unexpected GPU capability/arch list: cap={cap}, arches={arches}")

a = torch.ones((4, 4), device="cuda", dtype=torch.bfloat16)
c = a @ a
torch.cuda.synchronize()

q = torch.randn((1, 4, 4, 256, 32), device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
bias = torch.zeros((1, 1, 4, 256, 256), device="cuda", dtype=torch.bfloat16)
mask = torch.ones((1, 4, 1, 1, 256), device="cuda", dtype=torch.bool)

fallback_calls = 0
orig_fb = tri_ops._triangle_attention_torch


def counted_fb(*args, **kwargs):
    global fallback_calls
    fallback_calls += 1
    return orig_fb(*args, **kwargs)


with patch.object(tri_ops, "_triangle_attention_torch", counted_fb):
    out = tri.triangle_attention(q, k, v, bias, mask=mask)
    torch.cuda.synchronize()

print("openfold3_cueq_tri_attn", tuple(out.shape), out.dtype, "fallback_calls", fallback_calls)
if fallback_calls != 0:
    raise SystemExit(f"ERROR: openfold3 cuequivariance fell back to PyTorch {fallback_calls} times")
PY
fi

echo "DONE: $B2_VENV ready and verified on sm_120"
