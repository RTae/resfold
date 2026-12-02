"""Helpers that the Triton launchers (``_*_triton.py``) and their public modules share.

This module imports no Triton, so a public module can import it for the torch backend too.
``triton_launcher`` imports a launcher only when a caller asks for the Triton backend.
"""

from __future__ import annotations

import contextlib
import importlib
import os

import torch

from src.kernels import constants


def triton_launcher(name, t):
    """Import the launcher module ``name``, for example ``"_trimul_triton"``, to run on the tensor ``t``.

    The Triton backend needs CUDA tensors, or ``TRITON_INTERPRET=1`` for CPU tensors in tests, and a
    working Triton installation. Without them it raises ``RuntimeError``. No backend falls back.
    """
    if t.device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("the Triton backend needs CUDA tensors, or TRITON_INTERPRET=1; no fallback")
    try:
        return importlib.import_module(f".{name}", __package__)
    except ImportError as exc:
        raise RuntimeError("the Triton backend needs a working Triton installation") from exc


def launch_kernel(kernel, grid, device, /, *args, **kwargs):
    """Launch the Triton ``kernel`` on ``grid`` with ``device`` as the current CUDA device."""
    with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
        kernel[grid](*args, **kwargs)


def fp32_launch(dtype, block_m, block_n):
    """The rows and columns of a tile and the pipeline stages for ``dtype``.

    Float32 tiles are twice as wide: cap the rows and columns at ``FP32_MAX_BLOCK`` and keep
    ``FP32_NUM_STAGES`` pipeline stage, so every program fits the RTX 4090's shared memory. Float32 is the
    verification path. 16-bit tiles keep ``HALF_NUM_STAGES`` stages (``constants.py``).
    """
    if dtype == torch.float32:
        cap = constants.FP32_MAX_BLOCK
        return min(block_m, cap), min(block_n, cap), constants.FP32_NUM_STAGES
    return block_m, block_n, constants.HALF_NUM_STAGES


def trimul_chunked(c: int) -> bool:
    """Whether a triangle multiplication of ``c`` channels runs the chunked kernels of ``_trimul_triton``: C above
    ``TRIMUL_CHANNEL_CHUNK`` must be a multiple of it, and any other C a power of two."""
    chunk = constants.TRIMUL_CHANNEL_CHUNK
    if c > chunk:
        if c % chunk:
            raise ValueError(f"the triangle multiplication's C above {chunk} must be a multiple of {chunk}, got {c}")
        return True
    if c & (c - 1):
        raise ValueError(f"the triangle multiplication's C up to {chunk} must be a power of two, got {c}")
    return False
