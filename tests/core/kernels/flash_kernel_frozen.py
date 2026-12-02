"""A frozen copy of main's flash kernel and its launch before the grouped launch order: ``_flash_fwd`` and
``launch`` of ``src/kernels/_flash_triton.py``, with the values of the constants that they read and of ``launch_kernel``
written in. Never edit it: ``tests/core/kernels/test_launch_order.py`` takes it as the oracle of today's order. It
imports Triton, so a test imports it only where Triton runs."""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl

# The values of src/kernels/constants.py: LOG2_E, FLOAT32_MIN, DOT_MIN_SIZE, FLASH_NUM_WARPS and FLASH_NUM_STAGES
LOG2_E = tl.constexpr(1.4426950408889634)
FLOAT32_MIN = tl.constexpr(-3.4028234663852886e38)
DOT_MIN_SIZE = 16
FLASH_NUM_WARPS = 4
FLASH_NUM_STAGES = 2


def launch_kernel(kernel, grid, device, /, *args, **kwargs):
    """src/kernels/_triton_common.py: launch ``kernel`` on ``grid`` with ``device`` as the current CUDA device."""
    with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
        kernel[grid](*args, **kwargs)


@triton.jit
def _flash_fwd(
    Q, K, V, BIAS, MASK, OUT,
    sqb, sqh, sqt, sqd,
    skb, skh, skt, skd,
    svb, svh, svt, svd,
    sbb, sbh, sbq, sbk,
    smb, smk,
    sob, soh, sot, sod,
    H, TQ, TK, scale, mask_value,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr, HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, IEEE: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, BLOCK_D)
    q_valid = offs_q < TQ
    d_valid = (offs_d < D) | (D == BLOCK_D)

    q = tl.load(Q + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                mask=q_valid[:, None] & d_valid[None, :], other=0.0)
    m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_Q], tl.float32)
    acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
    # Logits in base 2: exp(x) = exp2(x * LOG2_E), with LOG2_E folded into every term once.
    qk_scale = scale * LOG2_E
    add_mask = mask_value * LOG2_E

    for start in range(0, TK, BLOCK_K):
        offs_k = start + tl.arange(0, BLOCK_K)
        # EVEN_K: every key block is full, so no key needs a bounds check.
        k_valid = (offs_k < TK) | EVEN_K
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                    mask=k_valid[:, None] & d_valid[None, :], other=0.0)
        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            s = tl.dot(q, tl.trans(k))
        s = s * qk_scale
        if HAS_BIAS:
            s += tl.load(BIAS + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                         mask=q_valid[:, None] & k_valid[None, :], other=0.0).to(tl.float32) * LOG2_E
        if HAS_MASK:
            keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            if ADDITIVE:
                s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
            else:
                s = tl.where(keep[None, :], s, FLOAT32_MIN)
        if not EVEN_K:
            s = tl.where(k_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                    mask=k_valid[:, None] & d_valid[None, :], other=0.0)
        if IEEE:
            pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            pv = tl.dot(p.to(v.dtype), v)
        acc = acc * alpha[:, None] + pv
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
             out.to(OUT.dtype.element_ty), mask=q_valid[:, None] & d_valid[None, :])


def launch(q, k, v, bias, key_mask, scale, additive, mask_value, block_q, block_k, out=None,
           num_warps=FLASH_NUM_WARPS, num_stages=FLASH_NUM_STAGES, allow_tf32=False):
    batch, heads, tq, d = q.shape
    tk = k.shape[2]
    if out is None:
        out = torch.empty((batch, heads, tq, d), device=q.device, dtype=q.dtype)
    block_d = max(DOT_MIN_SIZE, triton.next_power_of_2(d))
    bias_arg = bias if bias is not None else q
    bias_strides = bias.stride() if bias is not None else (0, 0, 0, 0)
    mask_arg = key_mask if key_mask is not None else q
    mask_strides = key_mask.stride() if key_mask is not None else (0, 0)
    if key_mask is not None and key_mask.dtype == torch.bool:
        mask_arg = key_mask.to(torch.uint8)
        mask_strides = mask_arg.stride()
    grid = (triton.cdiv(tq, block_q), batch * heads)
    launch_kernel(
        _flash_fwd, grid, q.device,
        q, k, v, bias_arg, mask_arg, out,
        *q.stride(), *k.stride(), *v.stride(), *bias_strides, *mask_strides, *out.stride(),
        heads, tq, tk, scale, mask_value,
        D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k,
        HAS_BIAS=bias is not None, HAS_MASK=key_mask is not None, ADDITIVE=additive,
        IEEE=q.dtype == torch.float32 and not allow_tf32, EVEN_K=tk % block_k == 0,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
