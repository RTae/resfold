"""A projection with one fixed tile, so that a band of rows keeps the bits of the whole product.

    fixed_tile_projection:  out[a, b, n] = sum_k x[a, b, k] w[k, n]

cuBLAS picks its kernel from the shape of a product, so a band of rows of a product can round
differently from the same rows of the whole product (``ops/bands.py:15-16``). The Triton kernel here runs
one tile (:data:`TILE`) for every shape. Each program sums over ``k`` in one fixed order, one slice of
``block_k`` after the next. The rows of ``x`` flatten to ``A * B`` rows, and each program owns a tile of
``block_m`` of them and ``block_n`` columns. A band of rows gives the bits of the same rows of the whole product when its tiles
hold the same rows as tiles of the whole product. That holds when the band's first flattened row and its
length are multiples of ``block_m``, or when it ends at the last row. So a band of a multiple of 64 rows
of an ``[N, N, C]`` grid meets it for any ``N``. One block of ``block_n`` columns gives the bits of those
columns of a wider product in the same way. The tests check bands of 128 and 48 rows at two lengths on a
GPU, and every one of them meets the rule. No test covers a band that starts inside a tile. There, the
flash kernel's IEEE float32 products changed the last bits (``ops/attention.py``,
``flash_self_attention``).

Rows may be a strided view with two leading axes, for example a band of rows of the pair grid, and the
result may be written into any strided view, for example a ``[heads, rows, N]`` bias read as
``[rows, N, heads]``. ``x`` is float32 or BF16. The kernel converts a BF16 ``x`` to float32 as it loads it, with
the same tile. ``allow_tf32`` runs the products in TF32, and otherwise they are IEEE float32. The sums are float32,
and the store rounds each sum to the dtype of the result, which is that of ``x`` unless ``out`` is given. The torch
backend is the reference, ``primitives.linear`` on a float32 copy of a BF16 ``x``, which makes no claim about bands.
"""

from __future__ import annotations

import torch

from src.kernels._cute_common import check_same_device, cute_launcher
from src.kernels._triton_common import triton_launcher
from src.kernels.constants import PROJECTION_TILE as TILE
from src.kernels.primitives import linear

# TILE: the one tile, for every shape and every GPU (constants.py, PROJECTION_TILE).
__all__ = ["TILE", "fixed_tile_projection", "reference_projection"]


def reference_projection(x, weight):
    """``x @ weight`` with ``primitives.linear``: ``x`` is ``[..., K]`` and ``weight`` ``[K, Nout]``."""
    return linear(x, weight)


def _as_3d(t, name):
    if t.ndim == 3:
        return t
    if t.ndim == 2:
        return t[None]
    raise ValueError(f"{name} must have two or three axes, got {tuple(t.shape)}")


@torch.no_grad()
def fixed_tile_projection(x, weight, *, out=None, backend="torch", allow_tf32=False):
    """``x @ weight`` on one fixed tile. ``x`` is ``[A, B, K]`` or ``[B, K]``, ``weight`` ``[K, Nout]``.

    ``out`` may be any strided tensor of shape ``[..., Nout]`` matching ``x``. The result is returned, without
    ``out`` in the dtype of ``x``. ``x`` is float32 or BF16, and a BF16 ``x`` is multiplied as its float32 copy.
    ``backend="triton"`` runs the fixed tile on a CUDA device, or ``TRITON_INTERPRET=1`` for CPU tensors in tests.
    ``allow_tf32`` selects TF32 products there. The torch backend follows the global PyTorch precision instead. No
    backend falls back silently.
    """
    if weight.ndim != 2 or weight.shape[0] != x.shape[-1]:
        raise ValueError(f"weight {tuple(weight.shape)} does not fit K={x.shape[-1]}")
    shape = (*x.shape[:-1], weight.shape[1])
    if out is not None and tuple(out.shape) != shape:
        raise ValueError(f"out must have shape {shape}, got {tuple(out.shape)}")
    if backend == "torch":
        # A BF16 x is multiplied as its float32 copy, as the kernel does, and the result rounds to BF16.
        y = reference_projection(x.float() if x.dtype == torch.bfloat16 else x, weight)
        return y.to(x.dtype) if out is None else out.copy_(y)
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    check_same_device(x, weight=weight, out=out)
    if x.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"the fixed-tile projection runs float32 or bfloat16, got {x.dtype}")
    kernels = cute_launcher("_projection_cute", x) if backend == "cute" else triton_launcher("_projection_triton", x)
    if out is None:
        out = torch.empty(shape, device=x.device, dtype=x.dtype)
    kernels.project(_as_3d(x, "x"), weight.to(torch.float32), _as_3d(out, "out"), bool(allow_tf32), TILE)
    return out
