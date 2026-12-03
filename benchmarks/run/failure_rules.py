"""Slurm failure classification, OOM counters, and device/package provenance helpers.

Extracted from legacy ceiling/runner scripts so ``benchmarks/run/`` operates without external harnesses.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

GIB = 2**30
SIGTERM_TIME_LIMIT_SLACK_S = 120.0
MEMORY_CLASSES = ("framework_oom", "outside_allocator")
HOST_MEMORY_KINDS = ("pytorch", "streamfold", "rival")

KERNEL_LIMIT_RE = re.compile(r"shared memory|out of resource", re.I)
TORCH_FRAMEWORK_RE = re.compile(r"Tried to allocate|CUDA out of memory|OutOfMemoryError", re.I)
TORCH_OUTSIDE_RE = re.compile(
    r"out of memory|cudaMalloc|alloc_failed|cublas(Lt)?Create\(|cusolver(Dn|Sp)Create\(", re.I
)
TORCH_HOST_ALLOC_RE = re.compile(r"DefaultCPUAllocator|can't allocate memory", re.I)
XLA_FRAMEWORK_RE = re.compile(
    r"Out of memory while trying to allocate|Failed to allocate request for", re.I
)
XLA_OUTSIDE_RE = re.compile(
    r"blas support|cublas handle|cublas_status_alloc_failed|cudnn handle"
    r"|cusolver|create cufft|instantiate command buffer"
    r"|cuda_error_out_of_memory|cudamalloc|cublas.*(alloc|memory)"
    r"|(alloc|memory).*cublas",
    re.I,
)
XLA_GENERIC_RE = re.compile(r"RESOURCE_EXHAUSTED|out of memory", re.I)
ERROR_LINE_RE = re.compile(
    r"^\S*(Error|Exception)\b|RESOURCE_EXHAUSTED|out of memory|Check failed|CUDA_ERROR_", re.I
)

_PACKAGE_NAMES = ("torch", "boltz", "cuequivariance-torch", "cuequivariance-ops-torch-cu12")


def host_memory_class(kind: str) -> str:
    """Return failure class when PyTorch's host CPU allocator runs out of memory."""
    return "outside_allocator" if kind in HOST_MEMORY_KINDS else "other"


def classify_line(line: str, kind: str) -> str:
    """Classify an error line as ``framework_oom``, ``outside_allocator``, or ``other``."""
    if not line:
        return "other"
    if kind in HOST_MEMORY_KINDS and TORCH_HOST_ALLOC_RE.search(line):
        return host_memory_class(kind)
    if kind in ("pytorch", "streamfold", "rival"):
        if TORCH_FRAMEWORK_RE.search(line):
            return "framework_oom"
        if KERNEL_LIMIT_RE.search(line):
            return "other"
        return "outside_allocator" if TORCH_OUTSIDE_RE.search(line) else "other"
    if XLA_FRAMEWORK_RE.search(line):
        return "framework_oom"
    if KERNEL_LIMIT_RE.search(line):
        return "other"
    if XLA_OUTSIDE_RE.search(line):
        return "outside_allocator"
    return "framework_oom" if XLA_GENERIC_RE.search(line) else "other"


def parse_slurm_duration(text: str | None) -> int | None:
    """Return seconds in a Slurm duration such as ``1-02:03:04``, ``02:03:04``, or ``03:04``, else None."""
    text = (text or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def slurm_end_epoch() -> float | None:
    """Return the active Slurm job's end time as Unix seconds, else None."""
    end = os.environ.get("SLURM_JOB_END_TIME", "")
    if end.isdigit():
        return float(end)
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not shutil.which("squeue"):
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    left = parse_slurm_duration(out)
    return time.time() + left if left is not None else None


def sigterm_class(now: float, slurm_end: float | None, slack_s: float = SIGTERM_TIME_LIMIT_SLACK_S) -> str:
    """Distinguish ``cancelled`` (more than ``slack_s`` before Slurm end) from ``time_limit``."""
    if slurm_end is not None and now < slurm_end - slack_s:
        return "cancelled"
    return "time_limit"


def oom_kill_count() -> int | None:
    """Return the process memory cgroup's ``oom_kill`` counter when readable, else None."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        hid, controllers, path = (line.split(":", 2) + ["", ""])[:3]
        if "memory" in controllers.split(","):
            f = Path("/sys/fs/cgroup/memory") / path.lstrip("/") / "memory.oom_control"
        elif hid == "0" and not controllers:
            f = Path("/sys/fs/cgroup") / path.lstrip("/") / "memory.events"
        else:
            continue
        try:
            m = re.search(r"^oom_kill (\d+)$", f.read_text(), re.M)
        except OSError:
            continue
        if m:
            return int(m.group(1))
    return None


def versions() -> dict[str, str]:
    """Return installed versions of key runtime packages when present."""
    result: dict[str, str] = {}
    for package in _PACKAGE_NAMES:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def device_identity(torch_mod) -> dict[str, str]:
    """Identify the CUDA-visible device name, UUID, PCI bus ID, and driver via ``nvidia-smi``."""
    uuid = str(torch_mod.cuda.get_device_properties(0).uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    result = subprocess.run(
        ["nvidia-smi", f"--id={uuid}", "--query-gpu=name,uuid,pci.bus_id,driver_version", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [value.strip() for value in result.stdout.strip().split(",")]
    if len(values) != 4:
        raise RuntimeError("nvidia-smi did not identify the CUDA-visible card")
    return dict(zip(("gpu", "gpu_uuid", "pci_bus", "driver"), values))
