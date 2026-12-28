"""Indirect table-indexed FlashAttention over compact VirtualFold pair-bias tables.

Computes exact multi-copy token attention on ``Q, K, V [B, H, M, L, D]`` where the pair bias
between query copy ``u`` and key copy ``v`` is resolved through a ``[M, M]`` integer lookup table
``block_lut[u, v] -> phys_block_id`` into ``bias_table [H, K_phys, L, L_stride]``:

    score[b, h, (u, i), (v, j)] = (q[b, h, u, i] . k[b, h, v, j]) * scale
                                + bias_table[h, block_lut[u, v], i, j]

Trailing stride padding columns ``[L:L_stride]`` are never read (immune to NaN pad poison).
Dispatches strictly to ``backend="torch"`` (exact FP32-softmax reference) or ``backend="cute"``
(SM90+/SM120 CUTLASS CuTe DSL via ``src/kernels/_offset_bias_cute.py``) with no silent fallback.
"""

from __future__ import annotations

import torch

from src.kernels import constants
from src.kernels._cute_common import ceil_div, check_cute_device, check_same_device, cute_launcher

__all__ = [
    "estimate_cute_offset_bias_smem_bytes",
    "offset_bias_attention",
    "offset_bias_attention_ref",
    "pad_bias_table_stride",
]

# Above 16M score elements, the reference switches to exact per-(b, u) chunking to bound memory.
_REF_VECTORIZED_MAX_ELEMS = 16_000_000


def estimate_cute_offset_bias_smem_bytes(d: int, *, allow_tf32: bool = False) -> int:
    """Return shared memory bytes per CTA required by the CuTe FP32 offset-bias kernel."""
    if isinstance(d, bool) or int(d) < 1:
        raise ValueError(f"head dimension d must be a positive integer, got {d!r}")
    d_tiles = ceil_div(int(d), 16)
    d_pad = d_tiles * 16
    d_stride = d_pad + 4
    sq_words = 64 * d_stride
    sk_words = 32 * d_stride
    sv_words = (d_pad * 36) if allow_tf32 else (32 * d_stride)
    skv_words = sk_words if sk_words >= sv_words else sv_words
    sp_words = (64 * 36) if allow_tf32 else 0
    return (sq_words + skv_words + sp_words + 64) * 4


def pad_bias_table_stride(bias_table: torch.Tensor, align: int = 8) -> torch.Tensor:
    """Zero-pad ``bias_table [H, K_phys, L, L_cur]`` on the last dim to a multiple of ``align``."""
    if bias_table.ndim != 4:
        raise ValueError(f"bias_table must be 4D [H, K_phys, L, L_stride], got {tuple(bias_table.shape)}")
    if isinstance(align, bool) or int(align) < 1:
        raise ValueError(f"align must be a positive integer, got {align!r}")
    if int(align) == 1:
        return bias_table.contiguous()
    last = int(bias_table.shape[-1])
    rem = last % int(align)
    if rem == 0:
        return bias_table.contiguous()
    pad = int(align) - rem
    out = torch.zeros((*bias_table.shape[:-1], last + pad), device=bias_table.device, dtype=bias_table.dtype)
    out[..., :last].copy_(bias_table)
    return out


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_table: torch.Tensor,
    block_lut: torch.Tensor,
    key_mask: torch.Tensor | None,
    mask_mode: str,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 5 or k.ndim != 5 or v.ndim != 5:
        raise ValueError(
            f"q, k, v must be 5D [B, H, M, L, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q, k, v shapes must match: {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError(f"q, k, v dtypes must match: {q.dtype}, {k.dtype}, {v.dtype}")
    if q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"q, k, v dtype must be float32, bfloat16, or float16, got {q.dtype}")
    b, h, m, unit_len, d = (int(x) for x in q.shape)
    if b <= 0 or h <= 0 or m <= 0 or unit_len <= 0 or d <= 0:
        raise ValueError(f"q dimensions must all be positive, got {(b, h, m, unit_len, d)}")
    if bias_table.ndim != 4:
        raise ValueError(f"bias_table must be 4D [H, K_phys, L, L_stride], got {tuple(bias_table.shape)}")
    if bias_table.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"bias_table dtype must be float32, bfloat16, or float16, got {bias_table.dtype}")
    if int(bias_table.shape[0]) != h or int(bias_table.shape[2]) != unit_len or int(bias_table.shape[3]) < unit_len:
        raise ValueError(
            f"bias_table shape {tuple(bias_table.shape)} incompatible with H={h}, L={unit_len}"
        )
    k_phys = int(bias_table.shape[1])
    if k_phys <= 0:
        raise ValueError(f"bias_table K_phys must be positive, got {k_phys}")
    if block_lut.ndim != 2 or tuple(block_lut.shape) != (m, m):
        raise ValueError(f"block_lut must have shape {(m, m)}, got {tuple(block_lut.shape)}")
    if block_lut.is_floating_point() or block_lut.dtype == torch.bool:
        raise TypeError(f"block_lut must be an integer tensor, got {block_lut.dtype}")
    if block_lut.device.type == "cpu":
        lut_min = int(block_lut.min().item())
        lut_max = int(block_lut.max().item())
        if lut_min < 0 or lut_max >= k_phys:
            raise ValueError(f"block_lut entries [{lut_min}, {lut_max}] out of range [0, {k_phys})")
    if key_mask is not None and tuple(key_mask.shape) != (b, m, unit_len):
        raise ValueError(f"key_mask must have shape {(b, m, unit_len)}, got {tuple(key_mask.shape)}")
    if mask_mode not in ("additive", "where"):
        raise ValueError(f"mask_mode must be 'additive' or 'where', got {mask_mode!r}")
    return b, h, m, unit_len, d, k_phys


@torch.no_grad()
def offset_bias_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_table: torch.Tensor,
    block_lut: torch.Tensor,
    key_mask: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    mask_mode: str = "additive",
    force_chunked: bool = False,
) -> torch.Tensor:
    """Exact FP32-softmax PyTorch reference for indirect table-indexed attention on ``[B, H, M, L, D]``.

    Switches automatically to exact per-``(b, u)`` chunked evaluation when the full score matrix would
    exceed ``_REF_VECTORIZED_MAX_ELEMS`` (or when ``force_chunked=True``).
    """
    b, h, m, unit_len, d, k_phys = _validate_inputs(q, k, v, bias_table, block_lut, key_mask, mask_mode)
    lut_long = block_lut.to(device=q.device, dtype=torch.long)
    if not (lut_long.is_cuda and torch.cuda.is_current_stream_capturing()):
        lut_min = int(lut_long.min().item())
        lut_max = int(lut_long.max().item())
        if lut_min < 0 or lut_max >= k_phys:
            raise ValueError(f"block_lut entries [{lut_min}, {lut_max}] out of range [0, {k_phys})")

    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)
    n_tok = m * unit_len
    # Slice away trailing stride-padding columns [unit_len:l_stride] so pad poison is never read.
    l_trim = bias_table[:, :, :, :unit_len].to(device=q.device)
    km_flat = None if key_mask is None else (key_mask.to(device=q.device) != 0).reshape(b, n_tok)

    if not force_chunked and (b * h * n_tok * n_tok) <= _REF_VECTORIZED_MAX_ELEMS:
        bias_dense = l_trim[:, lut_long].permute(0, 1, 3, 2, 4).reshape(h, n_tok, n_tok).float()
        qf = q.reshape(b, h, n_tok, d).float()
        kf = k.reshape(b, h, n_tok, d).float()
        vf = v.reshape(b, h, n_tok, d).float()
        scores = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * eff_scale + bias_dense.unsqueeze(0)
        if km_flat is not None:
            if mask_mode == "additive":
                scores = scores - (1.0 - km_flat.float())[:, None, None, :] * float(mask_value)
            else:
                scores = torch.where(km_flat[:, None, None, :], scores, torch.full_like(scores, constants.FLOAT32_MIN))
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhqk,bhkd->bhqd", probs, vf).to(dtype=v.dtype)
        return out.reshape(b, h, m, unit_len, d)

    out = torch.empty((b, h, m, unit_len, d), device=q.device, dtype=v.dtype)
    for bi in range(b):
        kf = k[bi].reshape(h, n_tok, d).float()
        vf = v[bi].reshape(h, n_tok, d).float()
        km_b = None if km_flat is None else km_flat[bi]
        for u in range(m):
            qu = q[bi, :, u].float()
            bias_u = l_trim[:, lut_long[u]].permute(0, 2, 1, 3).reshape(h, unit_len, n_tok).float()
            scores_u = torch.bmm(qu, kf.transpose(1, 2)) * eff_scale + bias_u
            del bias_u
            if km_b is not None:
                if mask_mode == "additive":
                    scores_u = scores_u - (1.0 - km_b.float())[None, None, :] * float(mask_value)
                else:
                    scores_u = torch.where(
                        km_b[None, None, :], scores_u, torch.full_like(scores_u, constants.FLOAT32_MIN)
                    )
            probs_u = torch.softmax(scores_u, dim=-1)
            del scores_u
            out[bi, :, u] = torch.bmm(probs_u, vf).to(dtype=v.dtype)
            del probs_u
    return out


@torch.no_grad()
def offset_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_table: torch.Tensor,
    block_lut: torch.Tensor,
    *,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    mask_mode: str = "additive",
    allow_tf32: bool = False,
    backend: str = "torch",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run indirect table-indexed FlashAttention on ``backend='torch'`` or ``backend='cute'``.

    Fails clearly with ``RuntimeError`` if ``backend='cute'`` is requested without a CUDA SM90+
    device or CUTLASS CuTe DSL installation (never falls back silently).
    """
    if backend not in ("torch", "cute"):
        raise ValueError(f"backend must be 'torch' or 'cute', got {backend!r}")
    _b, _h, _m, _unit_len, d, _k_phys = _validate_inputs(
        q, k, v, bias_table, block_lut, key_mask, mask_mode,
    )
    if out is not None and (tuple(out.shape) != tuple(v.shape) or out.device != v.device):
        raise ValueError(
            f"out shape/device {tuple(out.shape)}/{out.device} mismatches v {tuple(v.shape)}/{v.device}"
        )
    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)

    if backend == "torch":
        ref = offset_bias_attention_ref(
            q, k, v, bias_table, block_lut, key_mask=key_mask,
            scale=eff_scale, mask_value=mask_value, mask_mode=mask_mode,
        )
        if out is not None:
            out.copy_(ref)
            return out
        return ref

    # Explicit CuTe backend: fail clearly on CPU, pre-SM90, or missing CuTe DSL (no fallback).
    check_cute_device(q.device)
    check_same_device(q, k=k, v=v, bias_table=bias_table, key_mask=key_mask, out=out)
    if q.dtype != torch.float32:
        raise NotImplementedError(
            f"offset_bias_attention(backend='cute') requires FP32 Q/K/V, got {q.dtype}; no fallback"
        )
    smem_bytes = estimate_cute_offset_bias_smem_bytes(d, allow_tf32=allow_tf32)
    if smem_bytes > constants.RTX_4090_SHARED_MEMORY:
        raise ValueError(
            f"offset_bias_attention(backend='cute') shared memory {smem_bytes} B exceeds "
            f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B (d={d}, allow_tf32={allow_tf32})"
        )
    cute_mod = cute_launcher("_offset_bias_cute", q)
    return cute_mod.launch(
        q, k, v, bias_table, block_lut,
        key_mask=key_mask,
        scale=eff_scale,
        additive=(mask_mode == "additive"),
        mask_value=float(mask_value),
        allow_tf32=allow_tf32,
        out=out,
    )
