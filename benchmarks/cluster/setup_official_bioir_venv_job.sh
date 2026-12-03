#!/usr/bin/env bash
# Slurm job to build the pinned BioNeMo Inference Runtime (bioir v0.2.2) venv on scratch and verify CUDA kernels.
#
# Submit after owner approval on fuse3 (logs, uv caches, and venv stay under /mnt/fuse4_data/tae):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=128G --open-mode=append -t 01:00:00 -J setup-bioir-v022 -o /mnt/fuse4_data/tae/logs/setup-bioir-v022-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-one /home/tae/resfold/benchmarks/cluster/setup_official_bioir_venv_job.sh'

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
BIOIR_REPO="${BIOIR_REPO:-$REPO/benchmarks-models/bioir}"
EXPECTED_BIOIR_COMMIT="a7ab1d6455c2776a6f0f790da798555ac5d80bdb"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

[[ -e "$BIOIR_REPO/.git" ]] || {
  echo "ERROR: missing initialized BioIR submodule at $BIOIR_REPO (run git submodule update --init benchmarks-models/bioir)" >&2
  exit 2
}

ACTUAL_COMMIT=$(git -C "$BIOIR_REPO" rev-parse HEAD)
[[ "$ACTUAL_COMMIT" == "$EXPECTED_BIOIR_COMMIT" ]] || {
  echo "ERROR: $BIOIR_REPO is at $ACTUAL_COMMIT, expected $EXPECTED_BIOIR_COMMIT" >&2
  exit 2
}

DIRTY_BIOIR=$(git -C "$BIOIR_REPO" status --porcelain --untracked-files=no)
[[ -z "$DIRTY_BIOIR" ]] || {
  echo "ERROR: $BIOIR_REPO has modified tracked files: $DIRTY_BIOIR" >&2
  exit 2
}

# Load cuda@12.9.0 and verify card assignment via card_guard.sh.
# shellcheck source=benchmarks/cluster/gpu_env.sh
source "$REPO/benchmarks/cluster/gpu_env.sh"

SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
BIOIR_VENV="${BIOIR_VENV:-$SCRATCH/venvs/bench_v2/bioir-0.2.2}"
BIOIR_RESOURCE_DIR="${BIOIR_RESOURCE_DIR:-$SCRATCH/cache/bioir/resources/a7ab1d6455c2}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$SCRATCH/cache/uv-python}"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp/setup-bioir-v022}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/cache/xdg}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/cache/triton-resfold}"

mkdir -p "$(dirname "$BIOIR_VENV")" "$BIOIR_RESOURCE_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$SCRATCH/logs"

UV="${UV:-/home/tae/.local/bin/uv}"
if [[ ! -x "$UV" ]]; then
  UV="$(command -v uv || true)"
fi
[[ -n "$UV" && -x "$UV" ]] || {
  echo "ERROR: uv executable not found (checked /home/tae/.local/bin/uv and PATH)" >&2
  exit 2
}

echo "=== Setup Official BioIR v0.2.2 Venv ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "uv: $UV ($("$UV" --version))"
echo "BioIR repo: $BIOIR_REPO ($ACTUAL_COMMIT)"
echo "BioIR venv: $BIOIR_VENV"
echo "BioIR resources: $BIOIR_RESOURCE_DIR"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv,noheader

if [[ "$SKIP_INSTALL" != "1" ]]; then
  "$UV" venv --clear --python 3.12 "$BIOIR_VENV"
  "$UV" pip install --python "$BIOIR_VENV/bin/python" \
    "bionemo-ir==0.2.2" \
    gemmi \
    pyyaml

  # Extract precompiled _cutedsl_kernels*.so to scratch, remove wheel Python copy, and bind submodule via .pth.
  "$BIOIR_VENV/bin/python" - "$BIOIR_REPO" "$BIOIR_RESOURCE_DIR" <<'PY'
import os
import shutil
import sys
import sysconfig
from pathlib import Path

bioir_repo = Path(sys.argv[1]).resolve()
resource_dir = Path(sys.argv[2]).resolve()
purelib = Path(sysconfig.get_path("purelib")).resolve()
platlib = Path(sysconfig.get_path("platlib")).resolve()

site_dirs = list(dict.fromkeys((platlib, purelib)))
copied_sos: list[Path] = []
for site_dir in site_dirs:
    libs_dir = site_dir / "bionemo_ir" / "libs"
    if libs_dir.is_dir():
        for so_path in sorted(libs_dir.glob("_cutedsl_kernels*.so")):
            dst = resource_dir / so_path.name
            shutil.copy2(so_path, dst)
            copied_sos.append(dst)

if not copied_sos:
    raise SystemExit("ERROR: bionemo-ir==0.2.2 wheel did not provide _cutedsl_kernels*.so")

for site_dir in site_dirs:
    pkg_dir = site_dir / "bionemo_ir"
    if pkg_dir.exists() or pkg_dir.is_symlink():
        shutil.rmtree(pkg_dir) if pkg_dir.is_dir() and not pkg_dir.is_symlink() else pkg_dir.unlink()
    for info_dir in site_dir.glob("bionemo_ir-*.dist-info"):
        shutil.rmtree(info_dir)

target_libs = bioir_repo / "bionemo_ir" / "libs"
target_libs.mkdir(parents=True, exist_ok=True)
for cached_so in copied_sos:
    link_path = target_libs / cached_so.name
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    os.symlink(cached_so, link_path)

pth_path = platlib / "bionemo_ir.pth"
pth_path.write_text(f"{bioir_repo}\n", encoding="utf-8")
print("Staged precompiled BioIR kernels:", [p.name for p in copied_sos])
print("Wrote", pth_path, "->", bioir_repo)
PY
else
  [[ -x "$BIOIR_VENV/bin/python" ]] || {
    echo "ERROR: SKIP_INSTALL=1 requires $BIOIR_VENV/bin/python" >&2
    exit 2
  }
  echo "SKIP_INSTALL=1: reusing existing venv at $BIOIR_VENV"
fi

DIRTY_AFTER=$(git -C "$BIOIR_REPO" status --porcelain --untracked-files=no)
[[ -z "$DIRTY_AFTER" ]] || {
  echo "ERROR: $BIOIR_REPO tracked tree became dirty after linking extensions: $DIRTY_AFTER" >&2
  exit 2
}

echo "=== Verify BioIR v0.2.2 Submodule Import + Kernels ==="
"$BIOIR_VENV/bin/python" - "$BIOIR_REPO" <<'PY'
import inspect
import sys
from pathlib import Path

import bionemo_ir
import bionemo_ir.libs._cutedsl_kernels as klib
import torch
from bionemo_ir._torch.attention_backend import auto_select_triangle_attention_backend
from bionemo_ir.models.boltz2 import Boltz2
from bionemo_ir.models.openfold3 import OpenFold3

bioir_repo = Path(sys.argv[1]).resolve()
bioir_file = Path(inspect.getfile(bionemo_ir)).resolve()
if not bioir_file.is_relative_to(bioir_repo):
    raise SystemExit(f"ERROR: bionemo_ir imported from {bioir_file}, outside {bioir_repo}")

if not torch.cuda.is_available():
    raise SystemExit("ERROR: torch.cuda.is_available() is False")
cap = torch.cuda.get_device_capability()
arches = torch.cuda.get_arch_list()
tri_backend = auto_select_triangle_attention_backend(torch.bfloat16)
print("bionemo_ir", getattr(bionemo_ir, "__version__", None), bioir_file)
print("_cutedsl_kernels", Path(inspect.getfile(klib)).resolve())
print("torch", torch.__version__, torch.version.cuda, cap, arches, "tri_backend_bf16=", tri_backend)
if tri_backend == "VANILLA":
    raise SystemExit("ERROR: bf16 auto_select_triangle_attention_backend resolved to VANILLA")

b2_cfg = Boltz2.get_pretrained_config("boltz-2")
of3_cfg = OpenFold3.get_pretrained_config("openfold3")
print("Boltz2 trunk tri backend:", b2_cfg.trunk.triangle_attention_backend)
print("OpenFold3 trunk tri backend:", of3_cfg.trunk.triangle_attention_backend)
PY

"$BIOIR_VENV/bin/python" "$REPO/tools/official_baseline/bioir.py" --help >/dev/null
echo "DONE: $BIOIR_VENV ready and verified"
