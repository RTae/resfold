"""Shared host helpers for CUTLASS CuTe DSL kernel launchers (``_*_cute.py``).

Mirrors ``src/kernels/_triton_common.py`` with zero top-level ``cutlass`` or
``cuda`` imports so public modules remain importable in CPU-only environments.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys
from collections.abc import Callable
from typing import Any

import torch

CUTE_MIN_CAPABILITY = (9, 0)
DTYPE_BF16 = 0
DTYPE_FP16 = 1
DTYPE_FP32 = 2

_ORIG_IMPORT_MODULE = importlib.import_module
_VALIDATED_DEVICES: dict[tuple[Any, Any, int], tuple[int, int]] = {}
_CUDA_DRIVER_MOD: Any = None
_CU_STREAM_CACHE: dict[int, Any] = {}


def ceil_div(a: int, b: int) -> int:
    """Return ceiling integer division ``ceil(a / b)`` for positive ``b``."""
    return (a + b - 1) // b


def is_cute_dsl_available() -> bool:
    """Return True if ``cutlass`` (``nvidia-cutlass-dsl``) is discoverable."""
    return importlib.util.find_spec("cutlass") is not None


def cute_dsl_version() -> str | None:
    """Return installed ``nvidia-cutlass-dsl`` package version, or None."""
    for pkg in ("nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-cu13"):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def check_cute_device(device) -> tuple[int, int]:
    """Validate that ``device`` is a CUDA SM90+ (Hopper/Blackwell) GPU.

    Never falls back silently to CPU or another backend. Keeps ``SM90`` in
    diagnostic error messages for Hopper/Blackwell gate clarity.
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is not None:
        cache_key = (torch.cuda.get_device_capability, torch.cuda.is_available, dev.index)
        cached = _VALIDATED_DEVICES.get(cache_key)
        if cached is not None:
            return cached
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"CUTLASS CuTe backend requires a CUDA SM90+ (Hopper/Blackwell) device, got {dev}; no fallback"
        )
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cap = torch.cuda.get_device_capability(idx)
    if cap < CUTE_MIN_CAPABILITY:
        raise RuntimeError(
            f"CUTLASS CuTe backend requires CUDA SM90+ compute capability (>= (9, 0)), got {cap}; no fallback"
        )
    _VALIDATED_DEVICES[(torch.cuda.get_device_capability, torch.cuda.is_available, idx)] = cap
    return cap


def cute_launcher(name: str, t: torch.Tensor):
    """Lazily import ``src.kernels.<name>`` after validating ``t.device``."""
    check_cute_device(t.device)
    full = f"src.kernels.{name}"
    if importlib.import_module is _ORIG_IMPORT_MODULE:
        mod = sys.modules.get(full)
        if mod is not None:
            return mod
    try:
        return importlib.import_module(full)
    except ImportError as exc:
        raise RuntimeError("the CUTLASS CuTe backend requires nvidia-cutlass-dsl and cuda-python") from exc


def current_cu_stream(device):
    """Return ``cuda.bindings.driver.CUstream`` wrapping PyTorch's current stream on ``device``."""
    global _CUDA_DRIVER_MOD
    if _CUDA_DRIVER_MOD is None:
        import cuda.bindings.driver as cuda_driver

        _CUDA_DRIVER_MOD = cuda_driver
    dev = device if isinstance(device, torch.device) else torch.device(device)
    raw = torch.cuda.current_stream(dev).cuda_stream
    cu_stream = _CU_STREAM_CACHE.get(raw)
    if cu_stream is None:
        if len(_CU_STREAM_CACHE) >= 256:
            _CU_STREAM_CACHE.clear()
        cu_stream = _CUDA_DRIVER_MOD.CUstream(raw)
        _CU_STREAM_CACHE[raw] = cu_stream
    return cu_stream


def dtype_code(dt: torch.dtype) -> int:
    """Encode ``torch.bfloat16 -> 0``, ``torch.float16 -> 1``, ``torch.float32 -> 2``."""
    if dt == torch.bfloat16:
        return DTYPE_BF16
    if dt == torch.float16:
        return DTYPE_FP16
    if dt == torch.float32:
        return DTYPE_FP32
    raise TypeError(f"unsupported dtype for CuTe kernel: {dt}")


def get_compiled(cache: dict, key: tuple, builder_fn: Callable[[], Any], *args):
    """Lookup or lazily JIT-compile a ``cute`` kernel via ``cute.compile``."""
    compiled = cache.get(key)
    if compiled is None:
        import cutlass.cute as cute

        kern = builder_fn()
        compiled = cache[key] = cute.compile(kern, *args)
    return compiled
