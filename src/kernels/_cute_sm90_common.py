"""Shared Hopper SM90 CUTLASS CuTe DSL synchronization, TMA, and MMA primitives."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_FENCE_TIMEOUT_NS,
    SM90_QUERY_TILE,
)
from src.kernels.triattn_cute import (
    DIAG_DRAIN,
    DIAG_WARP_FENCE,
    DIMS,
    FAIL_FIELDS,
    FENCE_DEADLINE_TRIAL_NS,
    FENCE_TIMELINE,
)

WG = 128
PRODUCER_REGS, CONSUMER_REGS = 32, 160
FENCE_SLEEP_NS = 64
DRAIN_NS = 200_000
KV_WARP, BIAS_WARP, FENCE_WARP = 0, 1, 3
LOADER_THREADS = 2 * 32
FENCE_THREADS = 3 * 32
ONES_N8 = 8

__all__ = [
    "BIAS_WARP",
    "CONSUMER_REGS",
    "DIAG_DRAIN",
    "DIAG_WARP_FENCE",
    "DIMS",
    "DRAIN_NS",
    "FAIL_FIELDS",
    "FENCE_DEADLINE_TRIAL_NS",
    "FENCE_SLEEP_NS",
    "FENCE_THREADS",
    "FENCE_TIMELINE",
    "FENCE_WARP",
    "KV_WARP",
    "LOADER_THREADS",
    "ONES_N8",
    "PRODUCER_REGS",
    "WG",
    "_tma_tile",
    "activemask",
    "bounded_wait",
    "counter_load",
    "decode",
    "fence_arrive",
    "fence_wait",
    "fence_wait_warp",
    "global_timer",
    "issue_pv_kblocks",
    "issue_qk_chunk",
    "nanosleep",
    "quad_sum_f32",
    "release_read",
    "wait_mbar",
    "warp_release",
]


@dsl_user_op
def global_timer(*, loc=None, ip=None):
    """%globaltimer in nanoseconds."""
    return cutlass.Int64(nvvm.read_ptx_sreg_globaltimer(T.i64(), loc=loc, ip=ip))


@dsl_user_op
def nanosleep(ns, *, loc=None, ip=None):
    """nanosleep.u32 by inline PTX: the DSL has no wrapper."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def activemask(*, loc=None, ip=None):
    """activemask.b32 by inline PTX: active lanes in the warp."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(), [], "activemask.b32 $0;", "=r", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip
        )
    )


@dsl_user_op
def quad_sum_f32(x, *, loc=None, ip=None):
    """4-lane quad reduction sum across lc = 0..3 in 2 butterfly shuffles."""
    ptx = (
        "{"
        ".reg .f32 %a, %b;"
        "shfl.sync.bfly.b32 %a, $1, 1, 31, 0xffffffff;"
        "add.f32 %b, $1, %a;"
        "shfl.sync.bfly.b32 %a, %b, 2, 31, 0xffffffff;"
        "add.f32 $0, %b, %a;"
        "}"
    )
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            ptx,
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def counter_load(ptr, fence):
    """A fence counter: an acquire load with ``fence`` 1, a relaxed load with ``fence`` 2."""
    seen = cutlass.Int32(0)
    if fence == 2:
        seen = cute.arch.load(ptr, cutlass.Int32, sem="relaxed", scope="gpu")
    else:
        seen = cute.arch.load(ptr, cutlass.Int32, sem="acquire", scope="gpu")
    return seen


@cute.jit
def bounded_wait(bars, index, phase, budget, sFails, sProgAll, wg, i, g, field=16):
    """Wait for the phase of mbarrier ``index``, at most ``budget`` ns, recording the first failure."""
    done = cute.arch.mbarrier_try_wait(bars + index, phase)
    if not done:
        start = global_timer()
        while not done and global_timer() - start < budget:
            done = cute.arch.mbarrier_try_wait(bars + index, phase)
        if not done:
            mask = activemask()
            code = (
                cutlass.Int64(1)
                + cutlass.Int64(index) * 2
                + cutlass.Int64(phase) * (2 * field)
                + cutlass.Int64(wg) * (4 * field)
                + cutlass.Int64(i) * (16 * field)
                + cutlass.Int64(g) * (1048576 * field)
            )
            first = cute.arch.atomic_cas(
                sFails.iterator + wg * FAIL_FIELDS, cmp=cutlass.Int64(0), val=code, sem="relaxed", scope="cta"
            )
            if first == 0:
                sFails[wg, 1] = global_timer()
                sFails[wg, 2] = cutlass.Int64(cute.arch.lane_idx()) | (cutlass.Int64(mask) << cutlass.Int64(32))
                cute.arch.atomic_cas(
                    sFails.iterator + wg * FAIL_FIELDS + 3,
                    cmp=cutlass.Int64(0),
                    val=sProgAll[0],
                    sem="relaxed",
                    scope="cta",
                )


@cute.jit
def wait_mbar(bars, index, phase, budget, sFails, sProgAll, wg, i, g, fast_wait=False, field=16):
    """Wait for mbarrier phase: hardware NANOSLEEP.SYNCS when fast_wait=True, else bounded_wait."""
    if cutlass.const_expr(fast_wait):
        done = cute.arch.mbarrier_try_wait(bars + index, phase)
        if not done:
            cute.arch.mbarrier_wait(bars + index, phase)
    else:
        bounded_wait(bars, index, phase, budget, sFails, sProgAll, wg, i, g, field)


@cute.jit
def fence_wait_warp(mCounters, mTimeouts, i, tiles, fence, lane):
    """Wave fence wait by the whole producer warp (diagnostic switch DIAG_WARP_FENCE)."""
    size = tiles - (i - 1) * SM90_BLOCKS
    if size > SM90_BLOCKS:
        size = SM90_BLOCKS
    start = global_timer()
    seen = cute.arch.shuffle_sync(counter_load(mCounters.iterator + (i - 1), fence), 0)
    late = cutlass.Int32(0)
    while seen < size and late == 0:
        nanosleep(FENCE_SLEEP_NS)
        seen = counter_load(mCounters.iterator + (i - 1), fence)
        if global_timer() - start > SM90_FENCE_TIMEOUT_NS:
            late = cutlass.Int32(1)
        seen = cute.arch.shuffle_sync(seen, 0)
        late = cute.arch.shuffle_sync(late, 0)
    if late != 0 and lane == 0:
        cute.arch.atomic_add(mTimeouts.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def fence_wait(mCounters, mTimeouts, i, tiles, fence, detail=False, mTimeline=None, block=0, d35=False):
    """Wave fence wait by lane 0 of the fence warp."""
    if cutlass.const_expr(d35):
        deadline = FENCE_DEADLINE_TRIAL_NS
    else:
        deadline = SM90_FENCE_TIMEOUT_NS
    size = tiles - (i - 1) * SM90_BLOCKS
    if size > SM90_BLOCKS:
        size = SM90_BLOCKS
    start = global_timer()
    seen = counter_load(mCounters.iterator + (i - 1), fence)
    late = cutlass.Int32(0)
    while seen < size and late == 0:
        nanosleep(FENCE_SLEEP_NS)
        seen = counter_load(mCounters.iterator + (i - 1), fence)
        if global_timer() - start > deadline:
            late = cutlass.Int32(1)
    if late != 0:
        cute.arch.atomic_add(mTimeouts.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")
        if cutlass.const_expr(detail):
            waited = cutlass.Int32(global_timer() - start)
            if seen < size:
                cute.arch.atomic_add(mTimeouts.iterator + 1, cutlass.Int32(1), sem="relaxed", scope="gpu")
                cute.arch.atomic_add(mTimeouts.iterator + 2, size - seen, sem="relaxed", scope="gpu")
            cute.arch.atomic_add(mTimeouts.iterator + 3, waited, sem="relaxed", scope="gpu")
    if cutlass.const_expr(mTimeline is not None):
        entries = mTimeline.shape[0] // (1 + len(FENCE_TIMELINE))
        slot = i * SM90_BLOCKS + block
        code = cutlass.Int32(0)
        if late != 0:
            code = 1 + size - seen
        mTimeline[2 * entries + slot] = start
        mTimeline[3 * entries + slot] = cutlass.Int64(code)


@cute.jit
def fence_arrive(mCounters, i, fence, mTimeline=None, block=0):
    """Block arrival at wave ``i`` fence."""
    if cutlass.const_expr(mTimeline is not None):
        entries = mTimeline.shape[0] // (1 + len(FENCE_TIMELINE))
        mTimeline[entries + i * SM90_BLOCKS + block] = global_timer()
    if fence == 2:
        cute.arch.atomic_add(mCounters.iterator + i, cutlass.Int32(1), sem="relaxed", scope="gpu")
    else:
        cute.arch.atomic_add(mCounters.iterator + i, cutlass.Int32(1), sem="release", scope="gpu")


@cute.jit
def decode(t, n_rg, n_qt, sr, sq):
    """Decode tile index ``t`` into ``(head, rg, qt)``."""
    per_head = n_rg * n_qt
    head = t // per_head
    u = t - head * per_head
    r0 = (u // (sr * n_qt)) * sr
    rr = n_rg - r0
    if rr > sr:
        rr = sr
    v = u - r0 * n_qt
    q0 = (v // (rr * sq)) * sq
    w = v - q0 * rr
    return head, r0 + w % rr, q0 + w // rr


@cute.jit
def warp_release(bars, index, lane):
    """Arrive on mbarrier ``index`` from lane 0 after syncing the warp."""
    cute.arch.sync_warp()
    if lane == 0:
        cute.arch.mbarrier_arrive(bars + index)


@cute.jit
def release_read(bars, index, lane):
    """Fence generic ld.shared reads before signaling an async-proxy mbarrier arrival."""
    cute.arch.fence_view_async_shared()
    warp_release(bars, index, lane)


def _tma_tile(mX, smem_layout):
    """Construct a G2S bulk TMA atom for a 128x32 SM90 tile."""
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mX, smem_layout, (SM90_QUERY_TILE, DIMS))


@cute.jit
def issue_pv_kblocks(
    pv_mma,
    acc_o,
    tOrP,
    tOrV,
    v_kb_base,
    stage,
    pv_kblocks,
    sum_mma=None,
    acc_l=None,
    tLrOnes=None,
    use_sum_mma=False,
):
    """Issue ``pv_kblocks`` of P@V HGMMA (plus optional grouped HGMMA row-sum)."""
    for kb in cutlass.range_constexpr(pv_kblocks):
        cute.gemm(pv_mma, acc_o, tOrP[None, None, kb], tOrV[None, None, v_kb_base + kb, stage], acc_o)
    if cutlass.const_expr(use_sum_mma):
        for kb in cutlass.range_constexpr(pv_kblocks):
            cute.gemm(sum_mma, acc_l, tOrP[None, None, kb], tLrOnes[None, None, kb % 2, 0], acc_l)


@cute.jit
def issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, c, st, q_row, q_smem):
    """Issue 2 k-blocks of 128-row Q@K^T into ``acc_s`` and commit the group."""
    for kb in cutlass.range_constexpr(2):
        if cutlass.const_expr(q_smem):
            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb, q_row], tSrK[None, None, kb, c, st], acc_s)
        else:
            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb], tSrK[None, None, kb, c, st], acc_s)
    warpgroup.commit_group()
