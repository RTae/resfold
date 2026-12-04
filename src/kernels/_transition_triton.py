"""The Triton programs behind ``fused_transition``. Import only through that function.

Each program normalizes its rows in float32, then loops over the intermediate axis in blocks: it forms
the gate and value products for that block, applies the GLU, and immediately accumulates the block's
contribution to the output projection.

Rows of at most ``TRANSITION_RESIDENT_MAX_C`` = 256 channels (``constants.py``), as in the pair and MSA
transitions, run
``_transition_resident``. Its grid has one axis, the row blocks, and the normalized rows stay in
registers. Wider rows, as in the 384-channel single transition, run ``_transition_fwd``. Its grid has two
axes, row blocks and output-channel blocks of at most 128 channels. Each output block of a row block
recomputes the GLU of those rows. When there are several output blocks, the residual is added after
the kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from src.kernels import constants
from src.kernels._triton_common import launch_kernel


@triton.jit
def _transition_fwd(
    X, SCALE, OFFSET, W1, W2, OUT,
    M, sxm, sxc, sw1c, sw1g, sw1i, sw2i, sw2c, som, soc, eps,
    C: tl.constexpr, INTER: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_OUT: tl.constexpr,
    HAS_SCALE: tl.constexpr, HAS_OFFSET: tl.constexpr, SWISH: tl.constexpr, FAST_VAR: tl.constexpr,
    IEEE: tl.constexpr, HAS_RES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_o = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    rows64 = rows.to(tl.int64)
    cols_out = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_ok = cols_out < C

    # LayerNorm statistics in float32.
    total = tl.zeros([BLOCK_M], tl.float32)
    total_sq = tl.zeros([BLOCK_M], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        xv = tl.load(X + rows64[:, None] * sxm + cc[None, :] * sxc,
                     mask=row_ok[:, None] & (cc[None, :] < C), other=0.0).to(tl.float32)
        total += tl.sum(xv, 1)
        total_sq += tl.sum(xv * xv, 1)
    mean = total / C
    if FAST_VAR:
        var = total_sq / C - mean * mean
    else:
        dev = tl.zeros([BLOCK_M], tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            xv = tl.load(X + rows64[:, None] * sxm + cc[None, :] * sxc,
                         mask=row_ok[:, None] & (cc[None, :] < C), other=0.0).to(tl.float32)
            d = tl.where(cc[None, :] < C, xv - mean[:, None], 0.0)
            dev += tl.sum(d * d, 1)
        var = dev / C
    rstd = 1.0 / tl.sqrt(var + eps)

    acc = tl.zeros([BLOCK_M, BLOCK_OUT], tl.float32)
    for i0 in range(0, INTER, BLOCK_I):
        ii = i0 + tl.arange(0, BLOCK_I)
        i_ok = ii < INTER
        gate = tl.zeros([BLOCK_M, BLOCK_I], tl.float32)
        proj = tl.zeros([BLOCK_M, BLOCK_I], tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            c_ok = cc < C
            xv = tl.load(X + rows64[:, None] * sxm + cc[None, :] * sxc,
                         mask=row_ok[:, None] & c_ok[None, :], other=0.0).to(tl.float32)
            xn = (xv - mean[:, None]) * rstd[:, None]
            if HAS_SCALE:
                xn = xn * tl.load(SCALE + cc, mask=c_ok, other=0.0).to(tl.float32)[None, :]
            if HAS_OFFSET:
                xn = xn + tl.load(OFFSET + cc, mask=c_ok, other=0.0).to(tl.float32)[None, :]
            xn = tl.where(c_ok[None, :], xn, 0.0).to(W1.dtype.element_ty)
            wg = tl.load(W1 + cc[:, None] * sw1c + ii[None, :] * sw1i,
                         mask=c_ok[:, None] & i_ok[None, :], other=0.0)
            wp = tl.load(W1 + cc[:, None] * sw1c + sw1g + ii[None, :] * sw1i,
                         mask=c_ok[:, None] & i_ok[None, :], other=0.0)
            if IEEE:
                gate += tl.dot(xn, wg, input_precision="ieee")
                proj += tl.dot(xn, wp, input_precision="ieee")
            else:
                gate += tl.dot(xn, wg)
                proj += tl.dot(xn, wp)
        # Round both products to the input dtype, then activate in float32, as the Tokamax GLU does.
        gate = gate.to(W1.dtype.element_ty).to(tl.float32)
        proj = proj.to(W1.dtype.element_ty).to(tl.float32)
        if SWISH:
            act = gate * tl.sigmoid(gate)
        else:
            act = tl.sigmoid(gate)
        h = (act * proj).to(W2.dtype.element_ty)
        w2 = tl.load(W2 + ii[:, None] * sw2i + cols_out[None, :] * sw2c,
                     mask=i_ok[:, None] & out_ok[None, :], other=0.0)
        if IEEE:
            acc += tl.dot(h, w2, input_precision="ieee")
        else:
            acc += tl.dot(h, w2)

    y = acc.to(OUT.dtype.element_ty)
    if HAS_RES:
        # OUT is X: this program read its rows above and no other program reads them.
        r = tl.load(X + rows64[:, None] * sxm + cols_out[None, :] * sxc, mask=row_ok[:, None] & out_ok[None, :],
                    other=0.0).to(tl.float32)
        y = (r + y.to(tl.float32)).to(OUT.dtype.element_ty)
    tl.store(OUT + rows64[:, None] * som + cols_out[None, :] * soc, y, mask=row_ok[:, None] & out_ok[None, :])


@triton.jit
def _transition_resident(
    X, SCALE, OFFSET, W1, W2, OUT,
    M, sxm, sxc, sw1c, sw1g, sw1i, sw2i, sw2c, som, soc, eps,
    C: tl.constexpr, INTER: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_C: tl.constexpr,
    HAS_SCALE: tl.constexpr, HAS_OFFSET: tl.constexpr, SWISH: tl.constexpr, FAST_VAR: tl.constexpr,
    IEEE: tl.constexpr, HAS_RES: tl.constexpr,
):
    """The same function for narrow rows (C <= 256): the normalized rows stay in registers."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    rows64 = rows.to(tl.int64)
    cc = tl.arange(0, BLOCK_C)
    c_ok = cc < C
    tile_ok = row_ok[:, None] & c_ok[None, :]
    xv = tl.load(X + rows64[:, None] * sxm + cc[None, :] * sxc, mask=tile_ok, other=0.0).to(tl.float32)
    mean = tl.sum(xv, 1) / C
    if FAST_VAR:
        var = tl.sum(xv * xv, 1) / C - mean * mean
    else:
        dev = tl.where(c_ok[None, :], xv - mean[:, None], 0.0)
        var = tl.sum(dev * dev, 1) / C
    xn = (xv - mean[:, None]) * (1.0 / tl.sqrt(var + eps))[:, None]
    if HAS_SCALE:
        xn = xn * tl.load(SCALE + cc, mask=c_ok, other=0.0).to(tl.float32)[None, :]
    if HAS_OFFSET:
        xn = xn + tl.load(OFFSET + cc, mask=c_ok, other=0.0).to(tl.float32)[None, :]
    xn = tl.where(c_ok[None, :], xn, 0.0).to(W1.dtype.element_ty)

    acc = tl.zeros([BLOCK_M, BLOCK_C], tl.float32)
    for i0 in range(0, INTER, BLOCK_I):
        ii = i0 + tl.arange(0, BLOCK_I)
        w_ok = c_ok[:, None] & (ii < INTER)[None, :]
        wg = tl.load(W1 + cc[:, None] * sw1c + ii[None, :] * sw1i, mask=w_ok, other=0.0)
        wp = tl.load(W1 + cc[:, None] * sw1c + sw1g + ii[None, :] * sw1i, mask=w_ok, other=0.0)
        if IEEE:
            gate = tl.dot(xn, wg, input_precision="ieee")
            proj = tl.dot(xn, wp, input_precision="ieee")
        else:
            gate = tl.dot(xn, wg)
            proj = tl.dot(xn, wp)
        gate = gate.to(W1.dtype.element_ty).to(tl.float32)
        proj = proj.to(W1.dtype.element_ty).to(tl.float32)
        if SWISH:
            act = gate * tl.sigmoid(gate)
        else:
            act = tl.sigmoid(gate)
        h = (act * proj).to(W2.dtype.element_ty)
        w2 = tl.load(W2 + ii[:, None] * sw2i + cc[None, :] * sw2c, mask=(ii < INTER)[:, None] & c_ok[None, :],
                     other=0.0)
        if IEEE:
            acc += tl.dot(h, w2, input_precision="ieee")
        else:
            acc += tl.dot(h, w2)

    y = acc.to(OUT.dtype.element_ty)
    if HAS_RES:
        y = (xv + y.to(tl.float32)).to(OUT.dtype.element_ty)
    tl.store(OUT + rows64[:, None] * som + cc[None, :] * soc, y, mask=tile_ok)


def launch(x, scale, offset, w1, w2, swish, eps, fast_variance, block_m, block_i, block_c, residual=False,
           num_warps=constants.TRANSITION_NUM_WARPS, num_stages=constants.TRANSITION_NUM_STAGES):
    """With ``residual`` the result is ``x + transition(x)``, written into ``x`` and returned.

    Rows of at most ``TRANSITION_RESIDENT_MAX_C`` channels use the resident program, which ignores
    ``block_c``.
    """
    m, c = x.shape
    inter = w1.shape[2]
    if x.dtype == torch.float32:
        # Float32 tiles are twice as wide: keep every program within the RTX 4090's shared memory.
        cap = constants.FP32_MAX_BLOCK
        block_m, block_i, block_c = min(block_m, cap), min(block_i, cap), min(block_c, cap)
        num_stages = constants.FP32_NUM_STAGES
    resident_max_c = 128 if x.dtype == torch.float32 else constants.TRANSITION_RESIDENT_MAX_C
    if c <= resident_max_c:
        out = x if residual else torch.empty((m, c), device=x.device, dtype=x.dtype)
        scale_arg = scale.float().contiguous() if scale is not None else x
        offset_arg = offset.float().contiguous() if offset is not None else x
        kwargs = dict(C=c, INTER=inter, BLOCK_M=block_m, BLOCK_I=block_i,
                      BLOCK_C=max(constants.DOT_MIN_SIZE, triton.next_power_of_2(c)),
                      HAS_SCALE=scale is not None, HAS_OFFSET=offset is not None, SWISH=swish,
                      FAST_VAR=fast_variance, IEEE=x.dtype == torch.float32, HAS_RES=residual,
                      num_warps=num_warps, num_stages=num_stages)
        args = (x, scale_arg, offset_arg, w1, w2, out, m, *x.stride(), *w1.stride(), *w2.stride(),
                *out.stride(), float(eps))
        launch_kernel(_transition_resident, (triton.cdiv(m, block_m),), x.device, *args, **kwargs)
        return out
    block_out = min(constants.TRANSITION_MAX_BLOCK_OUT,
                    max(constants.DOT_MIN_SIZE, triton.next_power_of_2(c)))
    grid = (triton.cdiv(m, block_m), triton.cdiv(c, block_out))
    # In place only when one program owns whole rows. Otherwise another program may still read them.
    in_place = residual and grid[1] == 1
    out = x if in_place else torch.empty((m, c), device=x.device, dtype=x.dtype)
    scale_arg = scale.float().contiguous() if scale is not None else x
    offset_arg = offset.float().contiguous() if offset is not None else x
    kwargs = dict(C=c, INTER=inter, BLOCK_M=block_m, BLOCK_I=block_i, BLOCK_C=block_c, BLOCK_OUT=block_out,
                  HAS_SCALE=scale is not None, HAS_OFFSET=offset is not None, SWISH=swish,
                  FAST_VAR=fast_variance, IEEE=x.dtype == torch.float32, HAS_RES=in_place,
                  num_warps=num_warps, num_stages=num_stages)
    args = (x, scale_arg, offset_arg, w1, w2, out, m, *x.stride(), *w1.stride(), *w2.stride(),
            *out.stride(), float(eps))
    launch_kernel(_transition_fwd, grid, x.device, *args, **kwargs)
    if residual and not in_place:
        return x.add_(out)
    return out
