"""Hopper SM90 CuTe DSL FP8 E4M3 triangle-attention kernel (QGMMA.64x{32,64}x32.F32.E4M3.E4M3).

Key architectural advantages over both BF16 sm90-fab1-n8-pv and INT8 IGMMA:
- ACCUMULATE=True directly onto FP32 bias in acc_s -> ZERO I2FP, ZERO dequant FFMA, ZERO mKScale LDG,
  ZERO acc_i32 registers (~129 consumer regs << 160 -> ZERO spills at key_chunk=64 WITH in_flight PV!),
- 8-bit Q/K + BF16 bias frees 80 KiB SMEM -> enables 128-key single-release bias stage (1 brel / 128 keys),
- optional register row-sum (reg_rowsum=True) eliminates all 16 sum_mma HGMMA.64x8x16 per key-step,
- optional hybrid/FMA degree-3 exp2 breaks the 4,297-cycle Hopper MUFU.EX2 wall.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup

from src.kernels._triattn_sm90_cute import (
    BAR_LOADERS_DONE,
    BIAS_WARP,
    CONSUMER_REGS,
    CONSUMER_WARPS,
    DIAG_DRAIN,
    DIMS,
    FAIL_FIELDS,
    FENCE_WARP,
    KV_EMPTY,
    KV_FULL,
    KV_STAGES,
    KV_WARP,
    LOADER_THREADS,
    ONES_N8,
    PRODUCER_REGS,
    Q_EMPTY,
    Q_FULL,
    Q_STAGES,
    WARPGROUPS,
    WG,
    bounded_wait,
    decode,
    drain,
    issue_pv,
    release_read,
    run_fence,
    softmax_finish,
    warp_release,
)
from src.kernels._triattn_sm90_int8_cute import (
    B_FULL_BASE,
    B_STEP_STAGES,
    _tma_tile,
    fma_exp2_deg3,
    issue_pv_only,
    load_bias_compact,
    load_bias_step,
    load_qkv_i8,
    quad_sum_f32,
    softmax_finish_regsum,
    unpack_bf16_hi,
    unpack_bf16_lo,
)
from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_FENCE_STEPS,
    SM90_KEY_TILE,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)
from src.kernels.triattn_sm90 import MASKED, fail_field


class Fp8FragmentProbe:
    """Dump (row, col) of every float32 accumulator register for QGMMA m64n{key_chunk}k32.f32.e4m3.e4m3."""

    def __init__(self, key_chunk: int = 64):
        self.key_chunk = key_chunk

    @cute.jit
    def __call__(self, mRows: cute.Tensor, mCols: cute.Tensor, stream: cuda.CUstream):
        f8 = cutlass.Float8E4M3FN
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            f8,
            f8,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            (64, self.key_chunk),
            warpgroup.OperandSource.SMEM,
        )
        self.kernel(tiled_mma, mRows, mCols).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, mRows: cute.Tensor, mCols: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        identity = cute.make_identity_tensor((64, self.key_chunk))
        coords = tiled_mma.get_slice(tidx).partition_C(identity)
        for v in cutlass.range_constexpr(cute.size(coords)):
            row, col = coords[v]
            mRows[tidx, v] = row
            mCols[tidx, v] = col


@cute.jit
def lazy_max_update_fp8(
    acc_o, acc_l, l_local, m_run, neg_run, mx, r, i, h2, scale_log2, ones_n,
    alpha_run=None, grew=None, reg_rowsum=True,
):
    """Exact lazy running max with scale_log2 (supports pf single-flag grew and reg_rowsum)."""
    if cute.arch.vote_any_sync(mx > m_run[r]):
        mx = cute.arch.warp_reduction_max(mx, threads_in_group=4)
        old = m_run[r]
        new = cute.arch.fmax(old, mx)
        grow = (new - old) * scale_log2 > 0.0
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(
                cutlass.select_(grow, cute.math.exp2((old - new) * scale_log2, fastmath=True), 1.0)
            )
            m_run[r] = cutlass.select_(grow, new, old)
            if cutlass.const_expr(reg_rowsum):
                l_local[r] = l_local[r] * alpha
            if cutlass.const_expr(alpha_run is None):
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha
                if cutlass.const_expr(not reg_rowsum):
                    for v in cutlass.range_constexpr(ones_n // 2):
                        if cutlass.const_expr((v // 2) % 2 == i):
                            acc_l[v, h2, 0] = acc_l[v, h2, 0] * alpha
            else:
                alpha_run[r] = alpha
                if cutlass.const_expr(grew is not None):
                    grew[0] = cutlass.Int32(1)
        m = m_run[r]
        neg_run[r] = cutlass.Float32(cutlass.select_(m == -cutlass.Float32.inf, 0.0, -m * scale_log2))
    return neg_run[r]


@cute.jit
def softmax_chunk_fp8(
    acc_s, tOrP, acc_o, acc_l, l_local, m_run, neg_run, word, lc, scale_log2, ones_n, fold, vals_per_half,
    alpha_run=None, grew=None, write_p_now=True, exp2_mode="mufu", reg_rowsum=True,
):
    """Online softmax for FP8 QGMMA (scale_log2 * s + neg, hybrid/FMA exp2, reg_rowsum)."""
    if cutlass.const_expr(not fold):
        wl = word >> (2 * lc)
        for h2 in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(vals_per_half):
                x = acc_s[v, h2, 0]
                keep = ((wl >> (8 * (v // 4) + v % 2)) & 1) != 0
                acc_s[v, h2, 0] = cutlass.select_(keep, x, cutlass.min(x, cutlass.Float32(MASKED)))
    if cutlass.const_expr(alpha_run is not None and grew is None):
        alpha_run.fill(1.0)
    for h2 in cutlass.range_constexpr(2):
        use_fma = (exp2_mode == "fma") or (exp2_mode == "hybrid" and h2 == 1)
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = acc_s[2 * i, h2, 0]
            for v in cutlass.range_constexpr(vals_per_half):
                if cutlass.const_expr((v // 2) % 2 == i and v != 2 * i):
                    mx = cute.arch.fmax(mx, acc_s[v, h2, 0])
            neg = lazy_max_update_fp8(
                acc_o, acc_l, l_local, m_run, neg_run, mx, r, i, h2, scale_log2, ones_n, alpha_run, grew, reg_rowsum
            )
            if cutlass.const_expr(reg_rowsum):
                psum = cutlass.Float32(0.0)
                for v in cutlass.range_constexpr(vals_per_half):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        if cutlass.const_expr(use_fma):
                            pv = fma_exp2_deg3(acc_s[v, h2, 0] * scale_log2 + neg)
                        else:
                            pv = cute.math.exp2(acc_s[v, h2, 0] * scale_log2 + neg, fastmath=True)
                        acc_s[v, h2, 0] = pv
                        psum = psum + pv
                l_local[r] = l_local[r] + psum
            else:
                for v in cutlass.range_constexpr(vals_per_half):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        if cutlass.const_expr(use_fma):
                            acc_s[v, h2, 0] = fma_exp2_deg3(acc_s[v, h2, 0] * scale_log2 + neg)
                        else:
                            acc_s[v, h2, 0] = cute.math.exp2(acc_s[v, h2, 0] * scale_log2 + neg, fastmath=True)
    if cutlass.const_expr(write_p_now and alpha_run is None):
        kbs = vals_per_half // 8
        for h2 in cutlass.range_constexpr(2):
            for kb in cutlass.range_constexpr(kbs):
                for u in cutlass.range_constexpr(8):
                    tOrP[u, h2, kb] = cutlass.BFloat16(acc_s[u + 8 * kb, h2, 0])


@cute.jit
def apply_alpha_only(acc_o, acc_l, alpha_run, grew, ones_n, reg_rowsum):
    """Apply pf single-flag alpha_run to acc_o (and acc_l if not reg_rowsum)."""
    if cute.arch.vote_any_sync(grew[0] != 0):
        for h2 in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(2):
                r = i + 2 * h2
                if cute.arch.vote_any_sync(alpha_run[r] != 1.0):
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i):
                            acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha_run[r]
                    if cutlass.const_expr(not reg_rowsum):
                        for v in cutlass.range_constexpr(ones_n // 2):
                            if cutlass.const_expr((v // 2) % 2 == i):
                                acc_l[v, h2, 0] = acc_l[v, h2, 0] * alpha_run[r]
        alpha_run.fill(1.0)
        grew[0] = cutlass.Int32(0)


@cute.jit
def consume_fp8(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, sBu32, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, key_chunk, bias_is_bf16, fold, q_smem, in_flight,
    bias_per_step, exp2_mode, reg_rowsum, field=16,
):
    """Consumer warpgroup: zero-dequant FP8 QGMMA (ACCUMULATE=True) + 128-key bias + BF16 PV."""
    ci = wg - 1
    chunks = SM90_KEY_TILE // key_chunk
    nj = key_chunk // 8
    vals_per_half = 4 * nj
    slot_elems = SM90_QUERY_TILE * key_chunk
    step_elems = SM90_QUERY_TILE * SM90_KEY_TILE
    b_empty_base = B_FULL_BASE + (B_STEP_STAGES if bias_per_step else chunks)
    ones_n = ONES_N8

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    sm = sum_mma.get_slice(local)
    tSsQ = qk.partition_A(sQ)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ)
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ[None, None, None, 0])
    sKc = cute.local_tile(sK, (key_chunk, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))

    # Native FP32 accumulator directly for QGMMA (NO acc_i32 -> saves 64 regs -> 0 spills at k64!).
    acc_s = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
    acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    tOrP = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, 32)), cutlass.BFloat16)

    acc_l = None
    l_local = None
    if cutlass.const_expr(reg_rowsum):
        l_local = cute.make_rmem_tensor((4,), cutlass.Float32)
    else:
        acc_l = cute.make_rmem_tensor(((2, 2, ones_n // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float32)

    sBt = None
    sBt_u32 = None
    acc_b = None
    b2 = None
    if cutlass.const_expr(bias_is_bf16):
        if cutlass.const_expr(bias_per_step):
            sBt_u32 = cute.make_tensor(
                sBu32.iterator,
                cute.make_layout(
                    ((2, WG), (nj, 2), chunks, B_STEP_STAGES),
                    stride=((1, 2), (2 * WG, 2 * WG * nj), slot_elems // 2, step_elems // 2),
                ),
            )
        else:
            sBt_u32 = cute.make_tensor(
                sBu32.iterator,
                cute.make_layout(
                    ((2, WG), (nj, 2), chunks),
                    stride=((1, 2), (2 * WG, 2 * WG * nj), slot_elems // 2),
                ),
            )
        b2 = cute.make_rmem_tensor((2,), cutlass.Int32)
    else:
        sBt = cute.make_tensor(
            sB.iterator,
            cute.make_layout(((4, WG), (nj, 2), chunks), stride=((1, 4), (4 * WG, 4 * WG * nj), slot_elems)),
        )
        acc_b = cute.make_tensor(acc_s.iterator, cute.make_layout((4, (nj, 2)), stride=(1, (4, vals_per_half))))

    m_run = cute.make_rmem_tensor((4,), cutlass.Float32)
    neg_run = cute.make_rmem_tensor((4,), cutlass.Float32)
    alpha_run = None
    grew = None
    if cutlass.const_expr(in_flight):
        alpha_run = cute.make_rmem_tensor((4,), cutlass.Float32)
        grew = cute.make_rmem_tensor((1,), cutlass.Int32)
        alpha_run.fill(1.0)
        grew[0] = cutlass.Int32(0)
    if cutlass.const_expr(not fold):
        words = cute.make_rmem_tensor((chunks,), cutlass.Int32)

    # QGMMA accumulates directly on top of bias loaded into acc_s!
    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode(tile, n_rg, n_qt, sr, sq)
        row = rg * SM90_ROW_GROUP + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        if cutlass.const_expr(fold):
            valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = i % Q_STAGES
        bounded_wait(bars, Q_FULL + qs, (i // Q_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
        q_row = qs * SM90_ROW_GROUP + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()
            release_read(bars, Q_EMPTY + qs, lane)

        acc_o.fill(0.0)
        if cutlass.const_expr(reg_rowsum):
            l_local.fill(0.0)
        else:
            acc_l.fill(0.0)
        m_run.fill(-cutlass.Float32.inf)
        neg_run.fill(0.0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            st = s * SM90_ROW_GROUP + ci
            bs = g % B_STEP_STAGES
            if cutlass.const_expr(not fold):
                for c_w in cutlass.range_constexpr(chunks):
                    words[c_w] = mBits[brow, kt * chunks + c_w]

            for c in cutlass.range_constexpr(chunks):
                if cutlass.const_expr(c == 0):
                    bounded_wait(bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
                    if cutlass.const_expr(bias_per_step):
                        bounded_wait(
                            bars, B_FULL_BASE + bs, (g // B_STEP_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field
                        )
                if cutlass.const_expr(not bias_per_step):
                    bounded_wait(bars, B_FULL_BASE + c, g % 2, budget, sFails, sProgAll, wg, i, g, field)

                # Load bias directly into acc_s (zero extra bias_reg, zero dequant!).
                if cutlass.const_expr(bias_is_bf16):
                    for h2 in cutlass.range_constexpr(2):
                        for j in cutlass.range_constexpr(nj):
                            if cutlass.const_expr(bias_per_step):
                                cute.autovec_copy(sBt_u32[(None, local), (j, h2), c, bs], b2)
                            else:
                                cute.autovec_copy(sBt_u32[(None, local), (j, h2), c], b2)
                            acc_s[4 * j + 0, h2, 0] = unpack_bf16_lo(b2[0])
                            acc_s[4 * j + 1, h2, 0] = unpack_bf16_hi(b2[0])
                            acc_s[4 * j + 2, h2, 0] = unpack_bf16_lo(b2[1])
                            acc_s[4 * j + 3, h2, 0] = unpack_bf16_hi(b2[1])
                else:
                    cute.autovec_copy(sBt[(None, local), None, c], acc_b)

                warpgroup.fence()
                # Release bias slot ONCE per 128-key step when bias_per_step=True!
                if cutlass.const_expr(bias_per_step):
                    if cutlass.const_expr(c == chunks - 1):
                        release_read(bars, b_empty_base + bs, lane)
                else:
                    release_read(bars, b_empty_base + c, lane)

                # Issue native FP8 QGMMA.64x{32,64}x32.F32.E4M3.E4M3 directly onto acc_s!
                if cutlass.const_expr(fold):
                    if valid != 0:
                        if cutlass.const_expr(q_smem):
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, 0, q_row], tSrK[None, None, 0, c, st], acc_s)
                        else:
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, 0], tSrK[None, None, 0, c, st], acc_s)
                        warpgroup.commit_group()
                else:
                    if cutlass.const_expr(q_smem):
                        cute.gemm(qk_mma, acc_s, tSrQ[None, None, 0, q_row], tSrK[None, None, 0, c, st], acc_s)
                    else:
                        cute.gemm(qk_mma, acc_s, tSrQ[None, None, 0], tSrK[None, None, 0, c, st], acc_s)
                    warpgroup.commit_group()

                # Overlap previous chunk's trailing 32-key PV (works for BOTH k32 and k64!).
                if cutlass.const_expr(in_flight):
                    pv_last_sub = 3  # last 32-key sub-chunk of a 128-key step
                    pv_prev_sub = (c - 1) if key_chunk == 32 else (2 * c - 1)
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                        else:
                            if cutlass.const_expr(reg_rowsum):
                                issue_pv_only(pv_mma, acc_o, tOrP, tOrV, pv_last_sub, ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci)
                            else:
                                issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, pv_last_sub, ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci)
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                    else:
                        if cutlass.const_expr(reg_rowsum):
                            issue_pv_only(pv_mma, acc_o, tOrP, tOrV, pv_prev_sub, st)
                        else:
                            issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, pv_prev_sub, st)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                else:
                    warpgroup.wait_group(0)

                if cutlass.const_expr(fold):
                    if valid == 0:
                        for h2 in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(vals_per_half):
                                acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))

                if cutlass.const_expr(key_chunk == 32):
                    if cutlass.const_expr(fold):
                        softmax_chunk_fp8(
                            acc_s, tOrP, acc_o, acc_l, l_local, m_run, neg_run, None, lc, scale_log2, ones_n,
                            True, vals_per_half, alpha_run, grew, True, exp2_mode, reg_rowsum,
                        )
                    else:
                        softmax_chunk_fp8(
                            acc_s, tOrP, acc_o, acc_l, l_local, m_run, neg_run, words[c], lc, scale_log2, ones_n,
                            False, vals_per_half, alpha_run, grew, True, exp2_mode, reg_rowsum,
                        )
                    if cutlass.const_expr(in_flight):
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(c == 0):
                            if kt > 0:
                                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                                if local == 0:
                                    sProg[wg] = cutlass.Int16(g)
                        if cutlass.const_expr(reg_rowsum):
                            softmax_finish_regsum(acc_s, tOrP, acc_o, alpha_run, grew)
                        else:
                            softmax_finish(acc_s, tOrP, acc_o, acc_l, alpha_run, ones_n, grew)
                    else:
                        warpgroup.fence()
                        if cutlass.const_expr(reg_rowsum):
                            issue_pv_only(pv_mma, acc_o, tOrP, tOrV, c, st)
                        else:
                            issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, c, st)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(c == chunks - 1):
                            warp_release(bars, KV_EMPTY + s, lane)
                else:
                    # key_chunk == 64: run 64-key softmax while prev sub=1 PV is in flight!
                    softmax_chunk_fp8(
                        acc_s, tOrP, acc_o, acc_l, l_local, m_run, neg_run, None, lc, scale_log2, ones_n,
                        True, vals_per_half, alpha_run, grew, False, exp2_mode, reg_rowsum,
                    )
                    if cutlass.const_expr(in_flight):
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(c == 0):
                            if kt > 0:
                                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                                if local == 0:
                                    sProg[wg] = cutlass.Int16(g)
                        apply_alpha_only(acc_o, acc_l, alpha_run, grew, ones_n, reg_rowsum)
                    # Sub-chunk 0 (keys 0..31 of chunk c)
                    for h2 in cutlass.range_constexpr(2):
                        for kb in cutlass.range_constexpr(2):
                            for u in cutlass.range_constexpr(8):
                                tOrP[u, h2, kb] = cutlass.BFloat16(acc_s[u + 8 * kb, h2, 0])
                    warpgroup.fence()
                    if cutlass.const_expr(reg_rowsum):
                        issue_pv_only(pv_mma, acc_o, tOrP, tOrV, 2 * c, st)
                    else:
                        issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, 2 * c, st)
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    # Sub-chunk 1 (keys 32..63 of chunk c)
                    for h2 in cutlass.range_constexpr(2):
                        for kb in cutlass.range_constexpr(2):
                            for u in cutlass.range_constexpr(8):
                                tOrP[u, h2, kb] = cutlass.BFloat16(acc_s[16 + u + 8 * kb, h2, 0])
                    if cutlass.const_expr(not in_flight):
                        warpgroup.fence()
                        if cutlass.const_expr(reg_rowsum):
                            issue_pv_only(pv_mma, acc_o, tOrP, tOrV, 2 * c + 1, st)
                        else:
                            issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, 2 * c + 1, st)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(c == chunks - 1):
                            warp_release(bars, KV_EMPTY + s, lane)

            if cutlass.const_expr(not in_flight):
                if local == 0:
                    sProg[wg] = cutlass.Int16(g + 1)
            g = g + 1

        if cutlass.const_expr(in_flight):
            warpgroup.fence()
            if cutlass.const_expr(reg_rowsum):
                issue_pv_only(pv_mma, acc_o, tOrP, tOrV, 3, ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci)
            else:
                issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, 3, ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
            if local == 0:
                sProg[wg] = cutlass.Int16(g)
        if cutlass.const_expr(q_smem):
            warp_release(bars, Q_EMPTY + qs, lane)

        # Epilogue: O / row_sum in BF16.
        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                if cutlass.const_expr(reg_rowsum):
                    inv = 1.0 / quad_sum_f32(l_local[i2 + 2 * h2])
                else:
                    inv = 1.0 / acc_l[2 * i2, h2, 0]
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            mO[q_idx, d, row, head] = cutlass.BFloat16(acc_o[v, h2, 0] * inv)


class Fp8Attention:
    """Hopper SM90 FP8 E4M3 triangle attention (QGMMA.64x{32,64}x32.F32.E4M3.E4M3 + BF16 PV)."""

    def __init__(
        self,
        *,
        key_chunk: int = 64,
        bias_dtype: str = "bf16",
        fold: bool = True,
        q_in_registers: bool = False,
        in_flight: bool = True,
        bias_per_step: bool = True,
        exp2_mode: str = "mufu",
        reg_rowsum: bool = True,
    ):
        if key_chunk not in (32, 64) or bias_dtype not in ("fp32", "bf16"):
            raise ValueError(f"unsupported Fp8Attention config: {key_chunk}, {bias_dtype}")
        if key_chunk == 64 and not fold:
            raise ValueError("key_chunk=64 requires fold=True")
        if bias_per_step and bias_dtype != "bf16":
            raise ValueError("bias_per_step=True requires bias_dtype='bf16'")
        if exp2_mode not in ("mufu", "hybrid", "fma"):
            raise ValueError(f"unsupported exp2_mode={exp2_mode!r}")
        self.key_chunk = key_chunk
        self.chunks = SM90_KEY_TILE // key_chunk
        self.bias_dtype = bias_dtype
        self.bias_is_bf16 = (bias_dtype == "bf16")
        self.bias_type = cutlass.Float32 if bias_dtype == "fp32" else cutlass.BFloat16
        self.bias_bytes = 4 if bias_dtype == "fp32" else 2
        self.fold = fold
        self.q_in_registers = q_in_registers
        self.in_flight = in_flight
        self.bias_per_step = bias_per_step
        self.exp2_mode = exp2_mode
        self.reg_rowsum = reg_rowsum
        self.b_slots = B_STEP_STAGES if bias_per_step else self.chunks
        self.field = fail_field(self.b_slots)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mCounters: cute.Tensor,
        mTimeouts: cute.Tensor,
        mFails: cute.Tensor,
        n: cutlass.Int32,
        band: cutlass.Int32,
        n_rg: cutlass.Int32,
        n_qt: cutlass.Int32,
        tiles: cutlass.Int32,
        sr: cutlass.Int32,
        sq: cutlass.Int32,
        fence: cutlass.Int32,
        scale_log2: cutlass.Float32,
        budget: cutlass.Int64,
        diag: cutlass.Int32,
        blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        f8, bf16 = cutlass.Float8E4M3FN, cutlass.BFloat16
        k_major, mn_major = utils.LayoutEnum.ROW_MAJOR, utils.LayoutEnum.COL_MAJOR
        q_stages_rows = Q_STAGES * SM90_ROW_GROUP
        kv_stages_rows = KV_STAGES * SM90_ROW_GROUP

        q_layout = sm90_utils.make_smem_layout_a(k_major, (SM90_QUERY_TILE, self.key_chunk, DIMS), f8, q_stages_rows)
        k_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), f8, kv_stages_rows)
        v_tma_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), bf16, kv_stages_rows)
        v_layout = sm90_utils.make_smem_layout_b(mn_major, (64, DIMS, SM90_KEY_TILE), bf16, kv_stages_rows)
        ones_layout = sm90_utils.make_smem_layout_b(k_major, (64, ONES_N8, 32), bf16, 1)

        tma_q, tQ = _tma_tile(mQ, q_layout)
        tma_k, tK = _tma_tile(mK, k_layout)
        tma_v, tV = _tma_tile(mV, v_tma_layout)

        k_mode, mn_mode, rmem = (
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            warpgroup.OperandSource.RMEM,
        )
        q_source = rmem if self.q_in_registers else warpgroup.OperandSource.SMEM
        qk_mma = sm90_utils.make_trivial_tiled_mma(
            f8, f8, k_mode, k_mode, cutlass.Float32, (1, 1, 1), (64, self.key_chunk), q_source
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_mode, mn_mode, cutlass.Float32, (1, 1, 1), (64, DIMS), rmem
        )
        sum_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_mode, k_mode, cutlass.Float32, (1, 1, 1), (64, ONES_N8), rmem
        )

        slot_elems = SM90_QUERY_TILE * SM90_KEY_TILE if self.bias_per_step else SM90_QUERY_TILE * self.key_chunk
        bias_layout = cute.make_layout((slot_elems, self.b_slots), stride=(1, slot_elems))
        fails_layout = cute.make_layout((WARPGROUPS, FAIL_FIELDS), stride=(FAIL_FIELDS, 1))
        barriers = B_FULL_BASE + 2 * self.b_slots
        btype = self.bias_type

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, WARPGROUPS * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, WARPGROUPS], 8]
            sq: cute.struct.Align[cute.struct.MemRange[f8, cute.cosize(q_layout)], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[f8, cute.cosize(k_layout)], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_tma_layout)], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(ones_layout)], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[btype, cute.cosize(bias_layout)], 128]

        self.storage = Storage
        self.kernel(
            qk_mma, pv_mma, sum_mma, tma_q, tQ, tma_k, tK, tma_v, tV,
            mO, mBias, mBits, mCounters, mTimeouts, mFails,
            q_layout, k_layout, v_tma_layout, v_layout, ones_layout, bias_layout, fails_layout,
            n, band, n_rg, n_qt, tiles, sr, sq, fence, scale_log2, budget, diag,
        ).launch(grid=[blocks, 1, 1], block=[WARPGROUPS * WG, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(
        self,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        sum_mma: cute.TiledMma,
        tma_q: cute.CopyAtom,
        tQ: cute.Tensor,
        tma_k: cute.CopyAtom,
        tK: cute.Tensor,
        tma_v: cute.CopyAtom,
        tV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mCounters: cute.Tensor,
        mTimeouts: cute.Tensor,
        mFails: cute.Tensor,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_tma_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        ones_layout: cute.ComposedLayout,
        bias_layout: cute.Layout,
        fails_layout: cute.Layout,
        n: cutlass.Int32,
        band: cutlass.Int32,
        n_rg: cutlass.Int32,
        n_qt: cutlass.Int32,
        tiles: cutlass.Int32,
        sr: cutlass.Int32,
        sq: cutlass.Int32,
        fence: cutlass.Int32,
        scale_log2: cutlass.Float32,
        budget: cutlass.Int64,
        diag: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(tidx // WG)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        sQ = storage.sq.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sK = storage.sk.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = storage.sv.get_tensor(v_tma_layout.outer, swizzle=v_tma_layout.inner)
        sVt = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sOnes = storage.sones.get_tensor(ones_layout.outer, swizzle=ones_layout.inner)
        sB = storage.sb.get_tensor(bias_layout)
        sBu32 = storage.sb.get_tensor(cute.make_layout(cute.cosize(bias_layout) // 2), dtype=cutlass.Int32)
        sFails = storage.fails.get_tensor(fails_layout)
        sProg = storage.prog.get_tensor(cute.make_layout(WARPGROUPS))
        sProgAll = storage.prog.get_tensor(cute.make_layout(1), dtype=cutlass.Int64)

        if tidx == 0:
            for r in cutlass.range_constexpr(WARPGROUPS):
                sProg[r] = cutlass.Int16(0)
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    sFails[r, f] = cutlass.Int64(0)
            for s in cutlass.range_constexpr(Q_STAGES):
                cute.arch.mbarrier_init(bars + Q_FULL + s, 1)
                cute.arch.mbarrier_init(bars + Q_EMPTY + s, CONSUMER_WARPS)
            for s in cutlass.range_constexpr(KV_STAGES):
                cute.arch.mbarrier_init(bars + KV_FULL + s, 1)
                cute.arch.mbarrier_init(bars + KV_EMPTY + s, CONSUMER_WARPS)
            for c in cutlass.range_constexpr(self.b_slots):
                cute.arch.mbarrier_init(bars + B_FULL_BASE + c, 1)
                cute.arch.mbarrier_init(bars + B_FULL_BASE + self.b_slots + c, CONSUMER_WARPS)
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(not self.reg_rowsum):
            if tidx < ONES_N8 * 32:
                sOnes[tidx // 32, tidx % 32, 0] = cutlass.BFloat16(1.0)
            cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        n_kt = (n + SM90_KEY_TILE - 1) // SM90_KEY_TILE
        n_kc = n_kt * self.chunks
        mine = (tiles - block + SM90_BLOCKS - 1) // SM90_BLOCKS
        arrive_step = n_kt - SM90_FENCE_STEPS
        if arrive_step < 0:
            arrive_step = 0

        if wg == 0:
            cute.arch.setmaxregister_decrease(PRODUCER_REGS)
            if warp == KV_WARP:
                load_qkv_i8(
                    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
                    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane, field=self.field,
                )
            if warp == BIAS_WARP:
                if cutlass.const_expr(self.bias_per_step):
                    load_bias_step(
                        mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
                        block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
                        SM90_QUERY_TILE * SM90_KEY_TILE, self.bias_bytes, self.bias_type, field=self.field,
                    )
                else:
                    load_bias_compact(
                        mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
                        block, mine, n_rg, n_qt, n_kt, n_kc, sr, sq, arrive_step, fence, budget, lane,
                        self.chunks, SM90_QUERY_TILE * self.key_chunk, self.bias_bytes, self.bias_type,
                        field=self.field,
                    )
            if warp == FENCE_WARP and fence != 0:
                run_fence(mCounters, mTimeouts, mine, tiles, fence, diag, lane)
            if warp <= BIAS_WARP:
                if (diag & DIAG_DRAIN) != 0:
                    drain(sFails)
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=BAR_LOADERS_DONE, number_of_threads=LOADER_THREADS)
                if warp == KV_WARP and lane == 0:
                    for f in cutlass.range_constexpr(FAIL_FIELDS):
                        mFails[block * WARPGROUPS, f] = sFails[0, f]
        else:
            cute.arch.setmaxregister_increase(CONSUMER_REGS)
            local = tidx % WG
            consume_fp8(
                qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, sBu32, bars,
                mO, mBits, sFails, sProg, sProgAll,
                block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2, budget,
                self.key_chunk, self.bias_is_bf16, self.fold, not self.q_in_registers, self.in_flight,
                self.bias_per_step, self.exp2_mode, self.reg_rowsum, field=self.field,
            )
            if (diag & DIAG_DRAIN) != 0:
                drain(sFails)
            cute.arch.barrier(barrier_id=wg, number_of_threads=WG)
            if local == 0:
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    mFails[block * WARPGROUPS + wg, f] = sFails[wg, f]
