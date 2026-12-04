"""Flash attention with an additive pair bias and a key mask, for inference.

One kernel serves every AlphaFold 3 attention: triangle attention (the bias ``[H, N, N]`` is shared
by all ``N`` rows, passed with a zero batch stride), the single-track attention of the pairformer,
and the diffusion token attention. The similarity matrix never exists in memory. Each program owns
one block of queries for one (batch, head) and streams key and value blocks with an online softmax
in float32 (FlashAttention-2).

Masking follows the two official conventions. ``mask_mode="where"`` replaces masked logits with the
float32 minimum, as the Tokamax flash kernel does in ``GridSelfAttention``. ``mask_mode="additive"``
adds ``-mask_value`` to masked logits, as ``self_attention`` in ``diffusion_transformer.py`` does. The
two differ only when every key of a query is masked.

BF16 inputs multiply on tensor cores with float32 accumulation. Float32 inputs use IEEE products, so
the kernel can be verified tightly against the float32 reference. Shapes and strides are runtime
arguments. A new length compiles a new variant only when it changes EVEN_K or how Triton specializes
an integer argument (a multiple of 16, or 1), so it adds at most a few variants.
"""

from __future__ import annotations

import math

import torch

from src.kernels._cute_common import check_same_device, cute_launcher
from src.kernels._triton_common import triton_launcher
from src.kernels.constants import (
    ADDITIVE_MASK_VALUE,
    FLASH_BLOCK_K,
    FLASH_NUM_STAGES,
    FLASH_NUM_WARPS,
    FLOAT32_MIN,
    QUERY_BLOCK_ROWS,
)

# QUERY_BLOCK_ROWS is the query rows of one program on the Triton backend when the caller passes no
# ``block_q``. Queries in bands of a multiple of it keep the bits of one call (``ops/attention.py``).
__all__ = ["QUERY_BLOCK_ROWS", "flash_attention", "reference_attention"]


def reference_attention(q, k, v, *, bias=None, key_mask=None, scale=None, mask_mode,
                        mask_value=ADDITIVE_MASK_VALUE):
    """The float32 reference on ``[B, H, T, D]`` tensors. Bias broadcasts to ``[B, H, Tq, Tk]``."""
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
    if bias is not None:
        logits = logits + bias.float()
    if key_mask is not None:
        keep = key_mask.bool()[:, None, None, :]
        if mask_mode == "where":
            logits = logits.masked_fill(~keep, FLOAT32_MIN)
        elif mask_mode == "additive":
            logits = logits - mask_value * (~keep).float()
        else:
            raise ValueError("mask_mode must be 'where' or 'additive'")
    weights = torch.softmax(logits, dim=-1).to(v.dtype)
    return torch.einsum("bhqk,bhkd->bhqd", weights.float(), v.float()).to(q.dtype)


def _check(q, k, v, bias, key_mask):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be [B, H, T, D]")
    b, h, tq, d = q.shape
    if k.shape[:2] != (b, h) or v.shape[:3] != k.shape[:3] or not (k.shape[-1] == v.shape[-1] == d):
        raise ValueError(f"incompatible q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype) or q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError("q, k, v must share a float32, bfloat16 or float16 dtype")
    tk = k.shape[2]
    if bias is not None:
        bias = bias.expand(b, h, tq, tk)
    if key_mask is not None:
        if key_mask.shape != (b, tk):
            raise ValueError(f"key_mask must be [B, Tk], got {tuple(key_mask.shape)}")
    return bias


def flash_attention(q, k, v, *, bias=None, key_mask=None, scale=None, mask_mode,
                    mask_value=ADDITIVE_MASK_VALUE, backend="torch", out=None, allow_tf32=False, block_q=None,
                    block_k=None, num_warps=FLASH_NUM_WARPS, num_stages=None, batch_group=None, rows=None):
    """Attention on ``[B, H, T, D]`` with the same head width ``D`` for q, k and v.

    ``bias`` broadcasts to ``[B, H, Tq, Tk]``. ``key_mask`` is ``[B, Tk]``, true for allowed keys.
    ``q``, ``k``, ``v`` and ``out`` may have any strides, so heads can stay interleaved in a projection buffer.
    Float32 inputs use full float32 products unless ``allow_tf32`` enables TF32 on Triton.
    The torch backend follows the global PyTorch setting. ``backend="triton"``
    needs a CUDA device, or ``TRITON_INTERPRET=1`` for CPU tensors in tests. No backend falls back
    silently. ``batch_group`` G starts the Triton programs in the grouped order, groups of G batch entries within
    each head, so the programs that share a bias tile run side by side (``_program_tile``). None keeps today's
    order. The order changes no value. The torch backend ignores it. ``rows`` R of 1, 2 or 3 runs the Triton
    programs on row blocks of R batch entries, which load each tile of the shared bias once (``_flash_fwd_rows``).
    It takes 16-bit inputs and a bias with batch stride 0 only, and raises NotImplementedError for any other. None
    keeps today's kernel. The torch backend ignores it.
    """
    if out is not None and out.shape != q.shape:
        raise ValueError(f"out must have the shape of q, got {tuple(out.shape)}")
    if mask_mode not in ("where", "additive"):
        raise ValueError("mask_mode must be 'where' or 'additive'")
    bias = _check(q, k, v, bias, key_mask)
    if backend == "torch":
        result = reference_attention(q, k, v, bias=bias, key_mask=key_mask, scale=scale, mask_mode=mask_mode,
                                     mask_value=mask_value)
        return result if out is None else out.copy_(result)
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    check_same_device(q, k=k, v=v, bias=bias, key_mask=key_mask, out=out)
    kernels = cute_launcher("_flash_cute", q) if backend == "cute" else triton_launcher("_flash_triton", q)
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else float(scale)
    # The default tile was measured inside the real triangle attention (constants.py, QUERY_BLOCK_ROWS).
    block_q, block_k = block_q or QUERY_BLOCK_ROWS, block_k or FLASH_BLOCK_K
    num_stages = num_stages or FLASH_NUM_STAGES
    return kernels.launch(q, k, v, bias, key_mask, scale, mask_mode == "additive", float(mask_value), block_q,
                          block_k, out=out, num_warps=num_warps, num_stages=num_stages, allow_tf32=allow_tf32,
                          batch_group=batch_group, rows=rows)
