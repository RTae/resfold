"""The Triton program behind ``flash_attention``. Import only through ``triton_launcher``, from that function.
The keyword ``batch_group`` of ``launch`` turns on the grouped launch order. Its default runs today's order. The keyword
``rows`` runs ``_flash_fwd_rows``, whose programs serve several batch entries that share one bias. Its default runs
``_flash_fwd``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from src.kernels import constants
from src.kernels._triton_common import launch_kernel

# The constants that the kernel reads, as tl.constexpr globals (kernels/constants.py says why).
LOG2_E = tl.constexpr(constants.LOG2_E)
FLOAT32_MIN = tl.constexpr(constants.FLOAT32_MIN)


@triton.jit
def _program_tile(H, B, G, TQ, BLOCK_Q: tl.constexpr, GROUPED: tl.constexpr):
    """The query block, batch entry and head of this program. Today's order runs the grid (query blocks, B * H): the
    query blocks of one batch entry and head start side by side, so every batch entry reads the shared bias again. The
    grouped order runs a grid of one axis: the head slowest, then groups of G batch entries, then the query blocks,
    then the batch entries of the group. The G programs that read one bias tile then start side by side, and the
    programs of a group read their keys and values while L2 holds them. The last group may be short. The order
    changes only which program computes which tile. Triton compiles the taken branch only."""
    if GROUPED:
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        per_head = B * nq
        h = pid // per_head
        r = pid - h * per_head
        per_group = G * nq
        gi = r // per_group
        g0 = gi * G
        gs = tl.minimum(B - g0, G)
        r = r - gi * per_group
        pid_q = r // gs
        b = (g0 + r % gs).to(tl.int64)
        h = h.to(tl.int64)
    else:
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)
    return pid_q, b, h


# B and G are runtime integers without specialization, so a band of another size compiles no new variant.
@triton.jit(do_not_specialize=["B", "G"])
def _flash_fwd(
    Q, K, V, BIAS, MASK, OUT,
    sqb, sqh, sqt, sqd,
    skb, skh, skt, skd,
    svb, svh, svt, svd,
    sbb, sbh, sbq, sbk,
    smb, smk,
    sob, soh, sot, sod,
    H, TQ, TK, scale, mask_value, B, G,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr, HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, IEEE: tl.constexpr,
    EVEN_K: tl.constexpr, GROUPED: tl.constexpr,
):
    pid_q, b, h = _program_tile(H, B, G, TQ, BLOCK_Q, GROUPED)
    offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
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
        offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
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


# The rows kernel (gate 39): one program serves R consecutive batch entries, a row block, which share one bias tile.
ROWS = (1, 2, 3)   # the row counts R that _flash_fwd_rows unrolls


@triton.jit
def _program_rows(H, B, G, TQ, BLOCK_Q: tl.constexpr, R: tl.constexpr, GROUPED: tl.constexpr):
    """The query block, the first batch entry, the count of entries and the head of this program of _flash_fwd_rows.
    The batch splits into cdiv(B, R) row blocks of R consecutive entries, and _program_tile's order runs over the row
    blocks: a group holds G row blocks. Only the last row block may hold fewer than R entries."""
    pid_q, block, h = _program_tile(H, tl.cdiv(B, R), G, TQ, BLOCK_Q, GROUPED)
    b0 = (block * R).to(tl.int64)
    count = tl.minimum(B - b0, R)
    return pid_q, b0, count, h


@triton.jit
def _rows_step(q, m_i, l_i, acc, bias, K, V, MASK, b, h, offs_k, offs_d, k_valid, d_valid,
               skb, skh, skt, skd, svb, svh, svt, svd, smb, smk, qk_scale, add_mask,
               HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, EVEN_K: tl.constexpr):
    """One key block of the batch entry ``b``: the body of _flash_fwd's key loop for 16-bit inputs, with the bias tile
    ``bias`` that the program loaded once for its entries. The expressions and their order are _flash_fwd's."""
    k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :], other=0.0)
    s = tl.dot(q, tl.trans(k))
    s = s * qk_scale
    s += bias.to(tl.float32) * LOG2_E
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
    pv = tl.dot(p.to(v.dtype), v)
    acc = acc * alpha[:, None] + pv
    return m_new, l_i, acc


# B and G are runtime integers without specialization, as for _flash_fwd. The bias has no batch stride: every entry of
# the batch reads the same [H, TQ, TK] bias, so the program loads each bias tile once for its R entries.
@triton.jit(do_not_specialize=["B", "G"])
def _flash_fwd_rows(
    Q, K, V, BIAS, MASK, OUT,
    sqb, sqh, sqt, sqd,
    skb, skh, skt, skd,
    svb, svh, svt, svd,
    sbh, sbq, sbk,
    smb, smk,
    sob, soh, sot, sod,
    H, TQ, TK, scale, mask_value, B, G,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, R: tl.constexpr,
    HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, EVEN_K: tl.constexpr, GROUPED: tl.constexpr,
):
    pid_q, b0, count, h = _program_rows(H, B, G, TQ, BLOCK_Q, R, GROUPED)
    offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
    q_valid = offs_q < TQ
    d_valid = (offs_d < D) | (D == BLOCK_D)
    # The entries of the row block, unrolled. An entry past the end of a short row block repeats its last entry, so
    # every load stays in the batch, and stores nothing.
    b1 = b0 + tl.minimum(count - 1, 1)
    b2 = b0 + tl.minimum(count - 1, 2)
    q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                 mask=q_valid[:, None] & d_valid[None, :], other=0.0)
    m0 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
    l0 = tl.zeros([BLOCK_Q], tl.float32)
    acc0 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
    if R >= 2:
        q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                     mask=q_valid[:, None] & d_valid[None, :], other=0.0)
        m1 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l1 = tl.zeros([BLOCK_Q], tl.float32)
        acc1 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
    if R >= 3:
        q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                     mask=q_valid[:, None] & d_valid[None, :], other=0.0)
        m2 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l2 = tl.zeros([BLOCK_Q], tl.float32)
        acc2 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
    # Logits in base 2, as in _flash_fwd
    qk_scale = scale * LOG2_E
    add_mask = mask_value * LOG2_E

    for start in range(0, TK, BLOCK_K):
        offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
        k_valid = (offs_k < TK) | EVEN_K
        bias = tl.load(BIAS + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                       mask=q_valid[:, None] & k_valid[None, :], other=0.0)
        m0, l0, acc0 = _rows_step(q0, m0, l0, acc0, bias, K, V, MASK, b0, h, offs_k, offs_d, k_valid, d_valid,
                                  skb, skh, skt, skd, svb, svh, svt, svd, smb, smk, qk_scale, add_mask,
                                  HAS_MASK, ADDITIVE, EVEN_K)
        if R >= 2:
            m1, l1, acc1 = _rows_step(q1, m1, l1, acc1, bias, K, V, MASK, b1, h, offs_k, offs_d, k_valid, d_valid,
                                      skb, skh, skt, skd, svb, svh, svt, svd, smb, smk, qk_scale, add_mask,
                                      HAS_MASK, ADDITIVE, EVEN_K)
        if R >= 3:
            m2, l2, acc2 = _rows_step(q2, m2, l2, acc2, bias, K, V, MASK, b2, h, offs_k, offs_d, k_valid, d_valid,
                                      skb, skh, skt, skd, svb, svh, svt, svd, smb, smk, qk_scale, add_mask,
                                      HAS_MASK, ADDITIVE, EVEN_K)

    out_mask = q_valid[:, None] & d_valid[None, :]
    out0 = acc0 / l0[:, None]
    tl.store(OUT + b0 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
             out0.to(OUT.dtype.element_ty), mask=out_mask)
    if R >= 2:
        out1 = acc1 / l1[:, None]
        tl.store(OUT + b1 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 out1.to(OUT.dtype.element_ty), mask=out_mask & (count > 1))
    if R >= 3:
        out2 = acc2 / l2[:, None]
        tl.store(OUT + b2 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 out2.to(OUT.dtype.element_ty), mask=out_mask & (count > 2))


def _check_rows(q, bias, rows):
    """Refuse what _flash_fwd_rows does not run: a row count other than ROWS, float32 inputs, and a bias that is absent
    or differs between batch entries. A batch of one entry reads one bias, whatever its batch stride."""
    if isinstance(rows, bool) or rows not in ROWS:
        raise ValueError(f"rows is None or one of {', '.join(map(str, ROWS))}, not {rows!r}")
    if q.dtype == torch.float32:
        raise NotImplementedError("the rows kernel runs 16-bit inputs only, and float32 keeps _flash_fwd")
    if bias is None or (bias.shape[0] > 1 and bias.stride(0) != 0):
        raise NotImplementedError("the rows kernel needs one bias shared by the batch entries, with batch stride 0")


def launch(q, k, v, bias, key_mask, scale, additive, mask_value, block_q, block_k, out=None,
           num_warps=constants.FLASH_NUM_WARPS, num_stages=constants.FLASH_NUM_STAGES, allow_tf32=False, *,
           batch_group=None, rows=None):
    """``batch_group`` None runs today's order. A whole number G of 1 or more runs the grouped order with groups of G
    batch entries (``_program_tile``). ``rows`` None runs ``_flash_fwd``. A row count R of 1, 2 or 3 runs
    ``_flash_fwd_rows``, whose programs serve R batch entries each, in the order of ``batch_group`` over row blocks
    (``_program_rows``)."""
    if batch_group is not None and (isinstance(batch_group, bool) or not isinstance(batch_group, int)
                                    or batch_group < 1):
        raise ValueError(f"batch_group is None or a whole number of 1 or more, not {batch_group!r}")
    if rows is not None:
        _check_rows(q, bias, rows)
    batch, heads, tq, d = q.shape
    tk = k.shape[2]
    if out is None:
        out = torch.empty((batch, heads, tq, d), device=q.device, dtype=q.dtype)
    block_d = max(constants.DOT_MIN_SIZE, triton.next_power_of_2(d))
    elem = q.element_size()
    q_bytes = (rows or 1) * block_q * block_d * elem
    bias_bytes = (block_q * block_k * bias.element_size()) if bias is not None else 0
    stage_bytes = 2 * block_k * block_d * elem + bias_bytes
    if q_bytes + num_stages * stage_bytes > constants.RTX_4090_SHARED_MEMORY:
        if q.dtype == torch.float32:
            num_stages = min(num_stages, constants.FP32_NUM_STAGES)
        if q_bytes + num_stages * stage_bytes > constants.RTX_4090_SHARED_MEMORY:
            raise ValueError(
                f"Triton flash attention shared memory {q_bytes + num_stages * stage_bytes} B exceeds "
                f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B"
            )
    bias_arg = bias if bias is not None else q
    bias_strides = bias.stride() if bias is not None else (0, 0, 0, 0)
    mask_arg = key_mask if key_mask is not None else q
    mask_strides = key_mask.stride() if key_mask is not None else (0, 0)
    if key_mask is not None and key_mask.dtype == torch.bool:
        mask_arg = key_mask.to(torch.uint8)
        mask_strides = mask_arg.stride()
    grouped = batch_group is not None
    if rows is not None:
        blocks = triton.cdiv(batch, rows)   # the row blocks of _program_rows
        grid = (heads * blocks * triton.cdiv(tq, block_q),) if grouped else (triton.cdiv(tq, block_q), blocks * heads)
        launch_kernel(
            _flash_fwd_rows, grid, q.device,
            q, k, v, bias, mask_arg, out,
            *q.stride(), *k.stride(), *v.stride(), *bias_strides[1:], *mask_strides, *out.stride(),
            heads, tq, tk, scale, mask_value, batch, batch_group if grouped else 1,
            D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k, R=rows,
            HAS_MASK=key_mask is not None, ADDITIVE=additive, EVEN_K=tk % block_k == 0, GROUPED=grouped,
            num_warps=num_warps, num_stages=num_stages,
        )
        return out
    grid = (heads * batch * triton.cdiv(tq, block_q),) if grouped else (triton.cdiv(tq, block_q), batch * heads)
    launch_kernel(
        _flash_fwd, grid, q.device,
        q, k, v, bias_arg, mask_arg, out,
        *q.stride(), *k.stride(), *v.stride(), *bias_strides, *mask_strides, *out.stride(),
        heads, tq, tk, scale, mask_value, batch, batch_group if grouped else 1,
        D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k,
        HAS_BIAS=bias is not None, HAS_MASK=key_mask is not None, ADDITIVE=additive,
        IEEE=q.dtype == torch.float32 and not allow_tf32, EVEN_K=tk % block_k == 0, GROUPED=grouped,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
