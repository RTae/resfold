"""Pinned platform checks and offline process policy. This module imports no model."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from tools.datapath import check_data_path

ARMS = {"bioir-boltz2": "boltz-2", "bioir-openfold3-preview2": "openfold3"}
BIOIR_COMMIT = "b6d02a7392e9d7d265a3e0f1d4b5d52a79c4582d"
OPENFOLD3_COMMIT = "0bb17be5199846e806b6347b6e17c6249c88ff1b"
REPO = Path(__file__).resolve().parents[2]


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def source_identity(repo: str | Path = REPO, arm: str | None = None) -> dict[str, Any]:
    """Verify one unchanged BioIR checkout and the pin of preview2's OpenFold3 control.

    Every arm reads the control's pin from BioIR's own index, which needs no nested checkout. Only a call that names
    no arm, the CPU setup of both arms, also checks the nested checkout benchmarks-models/bioir/3rdparty/openfold-3. Neither BioIR arm
    imports upstream OpenFold3, and on fuse each nested clone would land under /home (the main repository's .git).
    The native control runs its own clone at the same commit (tools/openfold3_reference/p2.py).
    """
    if arm is not None and arm not in ARMS:
        raise ValueError(f"Unsupported BioIR arm: {arm}")
    repo = Path(repo)
    nested_checkout = arm is None
    result = {"release": "v0.1.1", "commit": BIOIR_COMMIT, "path": str(repo / "benchmarks-models/bioir")}
    for root, relative, expected, checkout in ((repo, "benchmarks-models/bioir", BIOIR_COMMIT, True),
                                               (repo / "benchmarks-models/bioir", "3rdparty/openfold-3", OPENFOLD3_COMMIT,
                                                nested_checkout)):
        source = root / relative
        rows = _git(root, "ls-files", "--stage", "--", relative).splitlines()
        if len(rows) != 1 or rows[0].split(maxsplit=3)[:3] != ["160000", expected, "0"]:
            raise RuntimeError(f"Unresolved or unexpected upstream Gitlink: {source}")
        if not checkout:
            continue
        if _git(source, "rev-parse", "HEAD") != expected:
            raise RuntimeError(f"Checkout differs from the upstream pin: {source}")
        if _git(source, "status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError(f"Modified upstream source: {source}")
    if _git(repo / "benchmarks-models/bioir", "rev-parse", "v0.1.1^{commit}") != BIOIR_COMMIT:
        raise RuntimeError("BioIR release tag differs from the pinned Gitlink")
    return {**result, "preview2_control_commit": OPENFOLD3_COMMIT,
            "preview2_control_checkout_checked": nested_checkout}


def offline_process(cache_root: str | Path, cpu: bool = False) -> dict[str, str]:
    """Set process-local caches and refuse all automatic Hugging Face downloads.

    HF_HOME alone cannot relocate BioIR's hardcoded ~/.cache/hf checkpoint path
    (benchmarks-models/bioir/bionemo_ir/hubs/hf.py:125-140). Explicit local loading is mandatory.
    """
    root = Path(cache_root)
    check_data_path(root, "The cache path")
    variables = {
        "TRITON_CACHE_DIR": "triton", "TORCH_EXTENSIONS_DIR": "extensions",
        "XDG_CACHE_HOME": "xdg", "UV_CACHE_DIR": "uv", "MPLCONFIGDIR": "mpl",
        "PIP_CACHE_DIR": "pip", "TORCHINDUCTOR_CACHE_DIR": "inductor", "TORCH_HOME": "torch",
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "BIOIR_CACHE": "bioir",
        "BIOIR_CHECKPOINTS": "checkpoints", "BIOIR_METADATA": "metadata",
        "CUDA_CACHE_PATH": "cuda", "NUMBA_CACHE_DIR": "numba",
        # BioIR's compiled kernels and the CuTe DSL's own file cache, else under /tmp and shared by later jobs
        # (benchmarks-models/bioir/bionemo_ir/dsl_kernels/cache_base.py:153-162)
        "BIOIR_KERNEL_CACHE_DIR": "bioir_kernels", "CUTE_DSL_CACHE_DIR": "cute_dsl",
    }
    for key, directory in variables.items():
        os.environ[key] = str(root / directory)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1")
    if cpu:
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            raise RuntimeError("CPU smoke requires a new process without an initialized CUDA context")
        os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none")
    return {key: os.environ[key] for key in (*variables, "HF_HUB_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN")}


def platform_report() -> dict[str, Any]:
    """Report CPU and distribution metadata. Never initialize CUDA or call a factory."""
    libc, version = platform.libc_ver()
    glibc_ok = libc == "glibc" and tuple(map(int, version.split(".")[:2])) >= (2, 34)
    checks = {"linux": sys.platform == "linux", "python312": sys.version_info[:2] == (3, 12),
              "architecture": platform.machine() in ("x86_64", "aarch64"), "glibc234": glibc_ok}
    packages = {}
    for name in ("bionemo-ir", "torch", "triton", "cuda-python", "cuequivariance",
                 "cuequivariance-ops-cu13", "cuequivariance-ops-torch-cu13",
                 "nvidia-cutlass-dsl", "biotite", "rdkit"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    from packaging.requirements import Requirement

    dependency_checks = {}
    for line in (REPO / "benchmarks-models/bioir" / "requirements.txt").read_text().splitlines():
        requirement = Requirement(line.split("#", 1)[0].strip())
        try:
            installed = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        dependency_checks[str(requirement)] = {
            "installed": installed, "compatible": installed is not None and installed in requirement.specifier,
        }
    dependency_checks["bionemo-ir==0.1.1"] = {
        "installed": packages["bionemo-ir"], "compatible": packages["bionemo-ir"] == "0.1.1",
    }
    return {"python": platform.python_version(), "platform": platform.platform(), "checks": checks,
            "packages": packages, "dependency_checks": dependency_checks,
            "dependencies_compatible": all(item["compatible"] for item in dependency_checks.values()),
            "wheel_platform_compatible": all(checks.values()),
            "driver_requirement": ">=580; no forward-compatibility shim",
            "driver_verified": False, "gpu_qualified": False}
