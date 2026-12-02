"""The CuTe DSL program of our Hopper triangle attention, step 1 of gate 21: M1, the traffic replica, and two
probes of its parts. Only the entry of
``src/kernels/triattn_sm90.py`` and the probe job import this module, as it imports cutlass.

Our own code, from the toolchain spike (``benchmarks/kernels/cute_sm90_kernels.py``) and the API of nvidia-cutlass-dsl
4.5.2. It takes ideas from the papers and kernels that the gate names, and copies no line of them.

* ``Replica`` moves every byte of the real kernel and does no math. 114 persistent blocks of 4 warpgroups take the
  work tiles round robin, in the order of ``triattn_sm90.order_tiles``. Warpgroup 0 holds the producer at 32
  registers, its work over its warps (gate 21, B4a), so the copies of K and V no longer wait behind the bias slots in
  one stream of instructions. Warp KV_WARP loads Q, K and V by TMA from the strided views, with all 32 lanes (the DSL
  elects the issuing lane with ``elect.sync``), and records the start of each tile. Warp BIAS_WARP copies the bias
  slots of 16 KiB and adds the block's arrival to the wave fence. Warp FENCE_WARP runs the fence's wait. Warp 2 is
  kept for the store of O. Each warp runs its own waits on its lane 0, and lanes 1 to 31 run no parity wait, so a
  warp that leaves a lane-0 region in two groups cannot misread a phase. Warpgroups 1 to 3 hold the consumers at 160
  registers, one pair row of the row group each. Each consumer waits for its data, spins ``spin`` SM cycles for each
  chunk of 32 keys, releases the data, and writes its row of O.
* The producer's warps meet at named barriers, which the consumers' barriers 1 to 3 leave free. With the fence, before
  each tile after the first, the two loader warps and the fence warp meet at BAR_TILE_DONE: both loaders have issued
  every copy of the tile before. The fence warp then waits for the wave before, and the three meet at
  BAR_FENCE_PASSED, so the fence holds back the first load of each loader's next tile. Without the fence, the loaders
  meet nowhere before their last tile. At the end, the loaders meet at BAR_LOADERS_DONE before the copy of the
  producer's record.
* The rings: Q, 2 stages of 3 rows (48 KiB); K and V, 2 stages of 3 rows (96 KiB); the bias, 4 slots (64 KiB).
* The wave fence: a block adds 1 to the counter of its wave ``SM90_FENCE_STEPS`` key steps before the end of its
  tile. Before the next tile, the producer waits until the counter of the wave before reaches that wave's size, or
  ``SM90_FENCE_TIMEOUT_NS`` pass, which adds 1 to the timeout count. ``fence`` 1, the design, spins with acquire loads
  and arrives with a release add. ``fence`` 2 loads and adds relaxed, a switch for tests only. With the earlier
  design, in which the whole warp ran the producer's waits, waits failed with both fences: lanes 1 to 31 left the
  fence's lane-0 loop without lane 0, fell behind it, and misread a ``B_EMPTY`` parity (gate 21). The semantics of
  the fence are not the cause.
* Every mbarrier wait is bounded: after ``budget`` nanoseconds (an argument, ``triattn_sm90.WAIT_BUDGET_NS``, 10 ms,
  by default) it keeps the warpgroup's first failed wait in shared memory (a compare-and-swap keeps the first one,
  packed by ``triattn_sm90.fail_code``, then the time, the lane with its warp's active mask, and the progress words:
  the key steps that each warpgroup had finished) and goes on. A split probe after the fence and before each
  producer wait keeps the first point where a producer warp ran with fewer than 32 lanes
  (``triattn_sm90.SPLIT_SITES``), but in M2's builds with change F. The probes at the TMA copies made ptxas spill the
  32-register producer. The record holds no register in the loops: each warpgroup copies its record to its row of
  ``fails`` once, after its last tile.
  A thread waits about 540 times in a band at 1,001 tokens (1 + 5 for each key step of each of its tiles), so with
  the default budget a copy that never lands still ends the band within about 6 s, inside the probe's process limit
  of 25 s.
* ``diag`` holds the producer's mode (``triattn_sm90.replica_diag``). The design sets lane-0 waits and the drain: a
  block with a failed wait waits ``DRAIN_NS`` before it exits, so its copies in flight land. The test switches of the
  fence's root-cause run give the whole warp the producer's waits, give the whole warp the fence's wait, or leave out
  the drain. Whole-warp waits run M1's producer: warp 0 alone does all of the producer's work in one stream, the
  earlier design, which the CUDA test keeps as a control that must still fail. The producer is a build choice,
  ``Replica(split)``, and ``diag`` stays a value at run time. A kernel that held both producers made ptxas spill
  (gate 21), and a ``diag`` fixed at build time lets LLVM fold ``producer_wait``'s test, as in a build that spilled.
* ``DecodeProbe`` writes the kernel's decode of every tile index, for a comparison with ``triattn_sm90.decode_tile``.
* ``FragmentProbe`` writes, for each thread of a warpgroup, the (row, column) of each float32 accumulator value of
  the tiled MMA ``m64n32k16``, for a comparison with the slot order of the staged bias.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_FENCE_STEPS,
    SM90_FENCE_TIMEOUT_NS,
    SM90_KEY_CHUNK,
    SM90_KEY_TILE,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)
from src.kernels.triattn_sm90 import (
    DIAG_DRAIN,
    DIAG_LANE0_WAITS,
    DIAG_WARP_FENCE,
    FAIL_FIELDS,
    FENCE_DEADLINE_TRIAL_NS,
    FENCE_TIMELINE,
    M2_MODES,
    MASKED,
    SPLIT_SITES,
    bias_slots,
    fail_field,
    m2_changes,
)

DIMS = 32
WG = 128
WARPGROUPS = 4
# The producer at 32 registers, as in ClaudeKit, not the plan's 24: at 24, the failure records of the producer's waits
# made ptxas emit 12 spill loads and stores (gate 21, "The replica, as built"). 32 x 128 + 160 x 384 = 65,536.
PRODUCER_REGS, CONSUMER_REGS = 32, 160
CHUNKS = SM90_KEY_TILE // SM90_KEY_CHUNK          # bias slots of one key tile
SLOT_FLOATS = SM90_QUERY_TILE * SM90_KEY_CHUNK     # 4,096 float32, 16 KiB
TILE_BYTES = SM90_QUERY_TILE * DIMS * 2            # one row's Q, K or V tile in BF16, 8 KiB
Q_STAGES = KV_STAGES = 2
FENCE_SLEEP_NS = 64
DRAIN_NS = 200_000    # DIAG_DRAIN, the design: after a failed wait, the block waits 200 us before it exits
# The barriers, as offsets into one array of mbarriers: full and empty for each stage of Q, K and V, and each slot
Q_FULL = 0
Q_EMPTY = Q_FULL + Q_STAGES
KV_FULL = Q_EMPTY + Q_STAGES
KV_EMPTY = KV_FULL + KV_STAGES
B_FULL = KV_EMPTY + KV_STAGES
B_EMPTY = B_FULL + CHUNKS
BARRIERS = B_EMPTY + CHUNKS
# The producer's split probes, numbered from 1 in the order of triattn_sm90.SPLIT_SITES; slot c's wait is
# SITE_B_WAIT + c
SITE_FENCE = SPLIT_SITES.index("after the fence") + 1
SITE_Q_WAIT = SPLIT_SITES.index("Q_EMPTY wait") + 1
SITE_KV_WAIT = SPLIT_SITES.index("KV_EMPTY wait") + 1
SITE_B_WAIT = SPLIT_SITES.index("B_EMPTY[0] wait") + 1
# The producer's warps, with warp 2 kept for the store of O, and the named barriers at which they meet: the consumers'
# warpgroups take barriers 1 to 3, and barrier 0 is the block's
KV_WARP, BIAS_WARP, FENCE_WARP = 0, 1, 3
BAR_TILE_DONE, BAR_FENCE_PASSED, BAR_LOADERS_DONE = WARPGROUPS, WARPGROUPS + 1, WARPGROUPS + 2
LOADER_THREADS = 2 * 32    # KV_WARP and BIAS_WARP
FENCE_THREADS = 3 * 32     # the two loaders and FENCE_WARP


@dsl_user_op
def global_timer(*, loc=None, ip=None):
    """%globaltimer in nanoseconds."""
    return cutlass.Int64(nvvm.read_ptx_sreg_globaltimer(T.i64(), loc=loc, ip=ip))


@dsl_user_op
def clock64(*, loc=None, ip=None):
    """The SM's cycle counter."""
    return cutlass.Int64(nvvm.read_ptx_sreg_clock64(T.i64(), loc=loc, ip=ip))


@dsl_user_op
def nanosleep(ns, *, loc=None, ip=None):
    """nanosleep.u32 by inline PTX: the DSL has no wrapper."""
    llvm.inline_asm(None, [cutlass.Int32(ns).ir_value(loc=loc, ip=ip)], "nanosleep.u32 $0;", "r",
                    has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def activemask(*, loc=None, ip=None):
    """activemask.b32 by inline PTX: the lanes of the warp that run this instruction together, -1 for all 32."""
    return cutlass.Int32(llvm.inline_asm(T.i32(), [], "activemask.b32 $0;", "=r", has_side_effects=True,
                                         asm_dialect=0, loc=loc, ip=ip))


@cute.jit
def bounded_wait(bars, index, phase, budget, sFails, sProgAll, wg, i, g, field=16):
    """Wait for the phase of mbarrier ``index``, at most ``budget`` ns. Then keep the warpgroup's first failed wait in
    its row of the shared record ``sFails`` (``triattn_sm90.fail_code`` of the barrier, phase, warpgroup, tile ``i``
    and step ``g``, the time, the lane with its warp's active mask, and the progress words ``sProgAll`` of the four
    warpgroups) and go on. ``field``, a constant of the build, is the code's barrier field
    (``triattn_sm90.fail_field``): 16, or 32 for the 18 mbarriers of change H."""
    done = cute.arch.mbarrier_try_wait(bars + index, phase)
    if not done:
        start = global_timer()
        while not done and global_timer() - start < budget:
            done = cute.arch.mbarrier_try_wait(bars + index, phase)
        if not done:
            mask = activemask()    # the lanes that failed together, before the compare-and-swap picks one of them
            code = (cutlass.Int64(1) + cutlass.Int64(index) * 2 + cutlass.Int64(phase) * (2 * field)
                    + cutlass.Int64(wg) * (4 * field) + cutlass.Int64(i) * (16 * field)
                    + cutlass.Int64(g) * (1048576 * field))
            first = cute.arch.atomic_cas(sFails.iterator + wg * FAIL_FIELDS, cmp=cutlass.Int64(0), val=code,
                                         sem="relaxed", scope="cta")
            if first == 0:
                sFails[wg, 1] = global_timer()
                sFails[wg, 2] = cutlass.Int64(cute.arch.lane_idx()) | (cutlass.Int64(mask) << cutlass.Int64(32))
                # The four 16-bit progress words in one 64-bit load, written by a compare-and-swap: plain stores of
                # fields 2 and 3 merge into one 128-bit store, and its aligned register quad made the producer spill
                cute.arch.atomic_cas(sFails.iterator + wg * FAIL_FIELDS + 3, cmp=cutlass.Int64(0), val=sProgAll[0],
                                     sem="relaxed", scope="cta")


@cute.jit
def split_probe(sFails, site, g):
    """When the producer warp reaches probe ``site`` (from 1, ``triattn_sm90.SPLIT_SITES``) with fewer than 32 lanes,
    keep the first such split in the producer's row of ``sFails``: the active mask + ``site`` << 32 + key step ``g``
    << 40, then the time."""
    mask = activemask()
    if mask != cutlass.Int32(-1):
        word = (cutlass.Int64(cutlass.Uint32(mask)) | (cutlass.Int64(site) << cutlass.Int64(32))
                | (cutlass.Int64(g) << cutlass.Int64(40)))
        first = cute.arch.atomic_cas(sFails.iterator + 4, cmp=cutlass.Int64(0), val=word, sem="relaxed", scope="cta")
        if first == 0:
            sFails[0, 5] = global_timer()


@cute.jit
def producer_wait(bars, index, phase, budget, sFails, sProgAll, i, g, lane, diag):
    """A wait of M1's producer: by lane 0 alone with DIAG_LANE0_WAITS, or by its whole warp, the earlier design kept as
    a test switch. Lanes 1 to 31 then reach the next TMA copy's ``elect.sync`` at once and wait there for lane 0. The
    branch on the switch is the same for every lane. The host builds M1's producer only without DIAG_LANE0_WAITS, and
    the design's warps call ``bounded_wait`` on their lane 0. The test stays at run time (``Replica``)."""
    if (diag & DIAG_LANE0_WAITS) == 0:
        bounded_wait(bars, index, phase, budget, sFails, sProgAll, 0, i, g)
    else:
        if lane == 0:
            bounded_wait(bars, index, phase, budget, sFails, sProgAll, 0, i, g)


@cute.jit
def fence_wait_warp(mCounters, mTimeouts, i, tiles, fence, lane):
    """The fence's wait by the whole producer warp, the switch DIAG_WARP_FENCE: every lane spins as lane 0 does in the
    design, and each pass takes lane 0's counter and late flag by shfl, so the warp leaves the loop together. Lane 0
    alone adds the timeout."""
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
    """The fence's wait by one thread, lane 0 of the fence warp or of M1's producer: before tile ``i``, spin until the
    counter of wave ``i - 1`` reaches that wave's size, or SM90_FENCE_TIMEOUT_NS of %globaltimer pass, which adds 1 to
    the timeout count. ``detail``, a constant of the build (change FD), adds to ``mTimeouts[1:4]`` after a late wait:
    1 when the wave was still short at the last poll, the blocks it was short by, and the wait's nanoseconds. The
    loop and the first count are unchanged. TL stores the original start and exit code after the poll loop.
    D35 specializes the deadline at compile time."""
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
    """The block's arrival at the fence of wave ``i``: a release add with ``fence`` 1, a relaxed add with fence 2."""
    if cutlass.const_expr(mTimeline is not None):
        # Sample at the producer, just before signaling; this is not a timestamp of remote visibility.
        entries = mTimeline.shape[0] // (1 + len(FENCE_TIMELINE))
        mTimeline[entries + i * SM90_BLOCKS + block] = global_timer()
    if fence == 2:
        cute.arch.atomic_add(mCounters.iterator + i, cutlass.Int32(1), sem="relaxed", scope="gpu")
    else:
        cute.arch.atomic_add(mCounters.iterator + i, cutlass.Int32(1), sem="release", scope="gpu")


@cute.jit
def drain(sFails):
    """DIAG_DRAIN, the design: when any warpgroup of the block has a failed wait, wait DRAIN_NS of %globaltimer, so
    the copies in flight land before the block exits."""
    failed = cutlass.Int64(0)
    for r in cutlass.range_constexpr(WARPGROUPS):
        failed = failed | sFails[r, 0]
    if failed != 0:
        start = global_timer()
        while global_timer() - start < DRAIN_NS:
            nanosleep(FENCE_SLEEP_NS)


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
def spin(cycles):
    """Spin ``cycles`` SM cycles."""
    limit = cutlass.Int64(cycles)
    start = clock64()
    now = start
    while now - start < limit:
        now = clock64()


@cute.jit
def bias_ring(g, c, slots):
    """Change H's ring, the mirror of ``triattn_sm90.bias_ring`` term for term: chunk ``j = 4 g + c`` of the block's
    key steps takes slot ``j mod slots`` at phase ``(j div slots) mod 2``."""
    j = g * CHUNKS + c
    q = j // slots
    return j - q * slots, q % 2


@cute.jit
def decode(t, n_rg, n_qt, sr, sq):
    """The kernel's mirror of ``triattn_sm90.decode_tile``: the same arithmetic, term for term."""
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


def _tma_view(mX):
    """A TMA load atom for 128 tokens x 32 dims of a view [tokens, dims, rows, heads]."""
    box = cute.make_layout((SM90_QUERY_TILE, DIMS), stride=(DIMS, 1))
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mX, box, (SM90_QUERY_TILE, DIMS))


def meet_fence():
    """A loader warp's side of the fence before its next tile: at BAR_TILE_DONE it has issued every copy of its tile,
    and BAR_FENCE_PASSED holds it until the fence warp has waited for the wave before. A named barrier takes whole
    warps, so ``sync_warp`` joins the warp's lanes first."""
    cute.arch.sync_warp()
    cute.arch.barrier(barrier_id=BAR_TILE_DONE, number_of_threads=FENCE_THREADS)
    cute.arch.barrier(barrier_id=BAR_FENCE_PASSED, number_of_threads=FENCE_THREADS)


@cute.jit
def load_qkv(tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, mStarts, sFails, sProgAll, block, mine, n_rg, n_qt,
             n_kt, band, sr, sq, fence, record, budget, lane, probes, field=16):
    """The producer's warp KV_WARP: Q for each tile and K and V for each key step by TMA, with all 32 lanes in each
    copy. Lane 0 alone runs the warp's waits, posts the expected bytes and records the start of each tile. With the
    fence, the warp meets the fence before each tile after the first (``meet_fence``). ``probes``, a constant of the
    build, keeps the split probes: M1's builds and M2's without change F. ``field`` is ``bounded_wait``'s."""
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        if fence != 0 and i > 0:
            meet_fence()
        if cutlass.const_expr(probes):
            split_probe(sFails, SITE_FENCE, g)
        if record != 0 and lane == 0:
            mStarts[i * SM90_BLOCKS + block] = global_timer()
        # Q: the 3 rows of the row group; the last group of a band repeats its last row
        qs = i % Q_STAGES
        if cutlass.const_expr(probes):
            split_probe(sFails, SITE_Q_WAIT, g)
        if lane == 0:
            bounded_wait(bars, Q_EMPTY + qs, ((i // Q_STAGES) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, field)
            cute.arch.mbarrier_arrive_and_expect_tx(bars + Q_FULL + qs, SM90_ROW_GROUP * TILE_BYTES)
        for j in cutlass.range_constexpr(SM90_ROW_GROUP):
            row = rg * SM90_ROW_GROUP + j
            if row > band - 1:
                row = band - 1
            gQ = cute.local_tile(tQ, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
            tQs, tQg = cpasync.tma_partition(tma_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2),
                                             cute.group_modes(gQ, 0, 2))
            cute.copy(tma_q, tQg[None, qt], tQs[None, qs * SM90_ROW_GROUP + j], tma_bar_ptr=bars + Q_FULL + qs)
        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            if cutlass.const_expr(probes):
                split_probe(sFails, SITE_KV_WAIT, g)
            if lane == 0:
                bounded_wait(bars, KV_EMPTY + s, ((g // KV_STAGES) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g,
                             field)
                cute.arch.mbarrier_arrive_and_expect_tx(bars + KV_FULL + s, 2 * SM90_ROW_GROUP * TILE_BYTES)
            for j in cutlass.range_constexpr(SM90_ROW_GROUP):
                row = rg * SM90_ROW_GROUP + j
                if row > band - 1:
                    row = band - 1
                gK = cute.local_tile(tK, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tKs, tKg = cpasync.tma_partition(tma_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2),
                                                 cute.group_modes(gK, 0, 2))
                cute.copy(tma_k, tKg[None, kt], tKs[None, s * SM90_ROW_GROUP + j], tma_bar_ptr=bars + KV_FULL + s)
                gV = cute.local_tile(tV, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tVs, tVg = cpasync.tma_partition(tma_v, 0, cute.make_layout(1), cute.group_modes(sV, 0, 2),
                                                 cute.group_modes(gV, 0, 2))
                cute.copy(tma_v, tVg[None, kt], tVs[None, s * SM90_ROW_GROUP + j], tma_bar_ptr=bars + KV_FULL + s)
            g = g + 1


@cute.jit
def load_bias(mBias, sB, bars, mCounters, sFails, sProg, sProgAll, block, mine, n_rg, n_qt, n_kt, n_kc, sr, sq,
              arrive_step, fence, budget, lane, probes, slots=CHUNKS, field=16, mTimeline=None):
    """The producer's warp BIAS_WARP: one bulk copy of 16 KiB for each bias slot of each key step. Lane 0 alone runs the
    warp's waits, posts the expected bytes, issues the copies, keeps the producer's progress word, and adds the
    block's arrival to the counter of its wave after the slots of key step ``arrive_step``. Lanes 1 to 31 pass through
    the loop with no wait, so the whole warp meets the fence before each tile after the first (``meet_fence``).
    ``probes``, a constant of the build, keeps the split probes: M1's builds and M2's without change F. ``slots``, a
    constant of the build, is the ring's slots: CHUNKS, chunk c's own slot, or 5 with change H, which takes slot and
    phase from ``bias_ring``. ``field`` is ``bounded_wait``'s."""
    slot_copy = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), cutlass.Float32, num_bits_per_copy=SLOT_FLOATS * 32)
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        if fence != 0 and i > 0:
            meet_fence()
        for kt in cutlass.range(n_kt, unroll=1):
            for c in cutlass.range_constexpr(CHUNKS):
                if cutlass.const_expr(probes):
                    split_probe(sFails, SITE_B_WAIT + c, g)
                if lane == 0:
                    if cutlass.const_expr(slots == CHUNKS):
                        bounded_wait(bars, B_EMPTY + c, (g % 2) ^ 1, budget, sFails, sProgAll, 0, i, g)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL + c, SLOT_FLOATS * 4)
                        slot = (head * n_qt + qt) * n_kc + kt * CHUNKS + c
                        src, dst = cpasync.group_bulk_copy_modes(mBias[slot, None], sB[None, c])
                        cute.copy(slot_copy, src, dst, mbar_ptr=bars + B_FULL + c)
                    else:
                        # change H: the slot of the ring for chunk 4 g + c, and the empty barriers after the full ones
                        ring, phase = bias_ring(g, c, slots)
                        bounded_wait(bars, B_FULL + slots + ring, phase ^ 1, budget, sFails, sProgAll, 0, i, g, field)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL + ring, SLOT_FLOATS * 4)
                        slot = (head * n_qt + qt) * n_kc + kt * CHUNKS + c
                        src, dst = cpasync.group_bulk_copy_modes(mBias[slot, None], sB[None, ring])
                        cute.copy(slot_copy, src, dst, mbar_ptr=bars + B_FULL + ring)
                    if cutlass.const_expr(c == CHUNKS - 1):
                        sProg[0] = cutlass.Int16(g + 1)    # lane 0 has issued every bias slot of key step g
            if fence != 0 and kt == arrive_step and lane == 0:
                fence_arrive(mCounters, i, fence, mTimeline, block)
            g = g + 1


@cute.jit
def run_fence(mCounters, mTimeouts, mine, tiles, fence, diag, lane, detail=False, mTimeline=None, block=0, d35=False):
    """The producer's warp FENCE_WARP, with the fence on: before each tile after the first, it meets both loader warps
    at BAR_TILE_DONE, so its wait starts once they have issued every copy of the tile before, as M1's did. Then it
    waits for the wave before (``fence_wait`` on lane 0, or ``fence_wait_warp`` with DIAG_WARP_FENCE), and
    BAR_FENCE_PASSED lets the loaders start the tile. ``detail`` is ``fence_wait``'s."""
    for i in cutlass.range(mine, unroll=1):
        if i > 0:
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=BAR_TILE_DONE, number_of_threads=FENCE_THREADS)
            if (diag & DIAG_WARP_FENCE) != 0:
                fence_wait_warp(mCounters, mTimeouts, i, tiles, fence, lane)
            else:
                if lane == 0:
                    fence_wait(mCounters, mTimeouts, i, tiles, fence, detail, mTimeline, block, d35)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=BAR_FENCE_PASSED, number_of_threads=FENCE_THREADS)


class Replica:
    """M1: the producer and the rings of step 1, with consumers that wait in place of the math. ``split`` builds the
    design's producer, its work over its warps, and ``split=False`` builds M1's producer of one warp, the CUDA test's
    control. Each build holds one producer."""

    def __init__(self, split: bool = True):
        self.split = split

    @cute.jit
    def __call__(self, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor, mBias: cute.Tensor,
                 mCounters: cute.Tensor, mTimeouts: cute.Tensor, mStarts: cute.Tensor, mFails: cute.Tensor,
                 n: cutlass.Int32, band: cutlass.Int32, n_rg: cutlass.Int32,
                 n_qt: cutlass.Int32, tiles: cutlass.Int32, sr: cutlass.Int32, sq: cutlass.Int32,
                 fence: cutlass.Int32, spin_cycles: cutlass.Int32, record: cutlass.Int32, budget: cutlass.Int64,
                 diag: cutlass.Int32, blocks: cutlass.Int32, stream: cuda.CUstream):
        tma_q, tQ = _tma_view(mQ)
        tma_k, tK = _tma_view(mK)
        tma_v, tV = _tma_view(mV)
        q_layout = cute.make_layout((SM90_QUERY_TILE, DIMS, Q_STAGES * SM90_ROW_GROUP),
                                    stride=(DIMS, 1, SM90_QUERY_TILE * DIMS))
        kv_layout = cute.make_layout((SM90_QUERY_TILE, DIMS, KV_STAGES * SM90_ROW_GROUP),
                                     stride=(DIMS, 1, SM90_QUERY_TILE * DIMS))
        bias_layout = cute.make_layout((SLOT_FLOATS, CHUNKS), stride=(1, SLOT_FLOATS))
        fails_layout = cute.make_layout((WARPGROUPS, FAIL_FIELDS), stride=(FAIL_FIELDS, 1))

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, BARRIERS]
            fails: cute.struct.MemRange[cutlass.Int64, WARPGROUPS * FAIL_FIELDS]    # each warpgroup's first failure
            # the key steps that each warpgroup has finished, 16 bits each, so one 64-bit load reads all four
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, WARPGROUPS], 8]
            sq: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(q_layout)], 128]
            sk: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(kv_layout)], 128]
            sv: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(kv_layout)], 128]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(bias_layout)], 128]

        self.storage = Storage
        self.kernel(tma_q, tQ, tma_k, tK, tma_v, tV, mO, mBias, mCounters, mTimeouts, mStarts, mFails,
                    q_layout, kv_layout, bias_layout, fails_layout, n, band, n_rg, n_qt, tiles, sr, sq, fence,
                    spin_cycles, record, budget, diag).launch(grid=[blocks, 1, 1], block=[WARPGROUPS * WG, 1, 1],
                                                              stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, tma_q: cute.CopyAtom, tQ: cute.Tensor, tma_k: cute.CopyAtom, tK: cute.Tensor,
               tma_v: cute.CopyAtom, tV: cute.Tensor, mO: cute.Tensor, mBias: cute.Tensor, mCounters: cute.Tensor,
               mTimeouts: cute.Tensor, mStarts: cute.Tensor, mFails: cute.Tensor, q_layout: cute.Layout,
               kv_layout: cute.Layout, bias_layout: cute.Layout, fails_layout: cute.Layout, n: cutlass.Int32,
               band: cutlass.Int32, n_rg: cutlass.Int32, n_qt: cutlass.Int32, tiles: cutlass.Int32,
               sr: cutlass.Int32, sq: cutlass.Int32, fence: cutlass.Int32, spin_cycles: cutlass.Int32,
               record: cutlass.Int32, budget: cutlass.Int64, diag: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(tidx // WG)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        sQ = storage.sq.get_tensor(q_layout)
        sK = storage.sk.get_tensor(kv_layout)
        sV = storage.sv.get_tensor(kv_layout)
        sB = storage.sb.get_tensor(bias_layout)
        sFails = storage.fails.get_tensor(fails_layout)
        sProg = storage.prog.get_tensor(cute.make_layout(WARPGROUPS))
        sProgAll = storage.prog.get_tensor(cute.make_layout(1), dtype=cutlass.Int64)    # the four words as one
        if tidx == 0:
            for r in cutlass.range_constexpr(WARPGROUPS):
                sProg[r] = cutlass.Int16(0)
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    sFails[r, f] = cutlass.Int64(0)
            for s in cutlass.range_constexpr(Q_STAGES):
                cute.arch.mbarrier_init(bars + Q_FULL + s, 1)
                cute.arch.mbarrier_init(bars + Q_EMPTY + s, SM90_ROW_GROUP)
            for s in cutlass.range_constexpr(KV_STAGES):
                cute.arch.mbarrier_init(bars + KV_FULL + s, 1)
                cute.arch.mbarrier_init(bars + KV_EMPTY + s, SM90_ROW_GROUP)
            for c in cutlass.range_constexpr(CHUNKS):
                cute.arch.mbarrier_init(bars + B_FULL + c, 1)
                cute.arch.mbarrier_init(bars + B_EMPTY + c, SM90_ROW_GROUP)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        n_kt = (n + SM90_KEY_TILE - 1) // SM90_KEY_TILE
        n_kc = n_kt * CHUNKS
        mine = (tiles - block + SM90_BLOCKS - 1) // SM90_BLOCKS    # the tiles of this block
        arrive_step = n_kt - SM90_FENCE_STEPS
        if arrive_step < 0:
            arrive_step = 0
        if wg == 0:
            cute.arch.setmaxregister_decrease(PRODUCER_REGS)
            # The design (gate 21, B4a): the producer's work over its warps, each warp's waits on its lane 0
            if cutlass.const_expr(self.split):
                if warp == KV_WARP:
                    load_qkv(tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, mStarts, sFails, sProgAll, block,
                             mine, n_rg, n_qt, n_kt, band, sr, sq, fence, record, budget, lane, True)
                if warp == BIAS_WARP:
                    load_bias(mBias, sB, bars, mCounters, sFails, sProg, sProgAll, block, mine, n_rg, n_qt, n_kt,
                              n_kc, sr, sq, arrive_step, fence, budget, lane, True)
                if warp == FENCE_WARP and fence != 0:
                    run_fence(mCounters, mTimeouts, mine, tiles, fence, diag, lane)
                if warp <= BIAS_WARP:    # the two loader warps, the only producer warps that wait on an mbarrier
                    if (diag & DIAG_DRAIN) != 0:
                        drain(sFails)
                    # the producer's record, once, after both loaders have run their last wait
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=BAR_LOADERS_DONE, number_of_threads=LOADER_THREADS)
                    if warp == KV_WARP and lane == 0:
                        for f in cutlass.range_constexpr(FAIL_FIELDS):
                            mFails[block * WARPGROUPS, f] = sFails[0, f]
            # Else M1's build, a test switch: warp 0 alone does all of the producer's work in one stream, and its
            # whole warp runs the waits (producer_wait). A build holds one producer: one that held both spilled
            elif warp == 0:
                slot_copy = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), cutlass.Float32,
                                                num_bits_per_copy=SLOT_FLOATS * 32)
                g = cutlass.Int32(0)
                for i in cutlass.range(mine, unroll=1):
                    head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
                    if (diag & DIAG_WARP_FENCE) != 0:
                        if fence != 0 and i > 0:
                            fence_wait_warp(mCounters, mTimeouts, i, tiles, fence, lane)
                    else:
                        if fence != 0 and i > 0 and lane == 0:
                            fence_wait(mCounters, mTimeouts, i, tiles, fence)
                    split_probe(sFails, SITE_FENCE, g)
                    if record != 0 and lane == 0:
                        mStarts[i * SM90_BLOCKS + block] = global_timer()
                    # Q: the 3 rows of the row group; the last group of a band repeats its last row
                    qs = i % Q_STAGES
                    split_probe(sFails, SITE_Q_WAIT, g)
                    producer_wait(bars, Q_EMPTY + qs, ((i // Q_STAGES) % 2) ^ 1, budget, sFails, sProgAll, i, g,
                                  lane, diag)
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + Q_FULL + qs, SM90_ROW_GROUP * TILE_BYTES)
                    for j in cutlass.range_constexpr(SM90_ROW_GROUP):
                        row = rg * SM90_ROW_GROUP + j
                        if row > band - 1:
                            row = band - 1
                        gQ = cute.local_tile(tQ, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                        tQs, tQg = cpasync.tma_partition(tma_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2),
                                                         cute.group_modes(gQ, 0, 2))
                        cute.copy(tma_q, tQg[None, qt], tQs[None, qs * SM90_ROW_GROUP + j],
                                  tma_bar_ptr=bars + Q_FULL + qs)
                    for kt in cutlass.range(n_kt, unroll=1):
                        s = g % KV_STAGES
                        split_probe(sFails, SITE_KV_WAIT, g)
                        producer_wait(bars, KV_EMPTY + s, ((g // KV_STAGES) % 2) ^ 1, budget, sFails, sProgAll, i,
                                      g, lane, diag)
                        if lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(bars + KV_FULL + s,
                                                                    2 * SM90_ROW_GROUP * TILE_BYTES)
                        for j in cutlass.range_constexpr(SM90_ROW_GROUP):
                            row = rg * SM90_ROW_GROUP + j
                            if row > band - 1:
                                row = band - 1
                            gK = cute.local_tile(tK, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                            tKs, tKg = cpasync.tma_partition(tma_k, 0, cute.make_layout(1),
                                                             cute.group_modes(sK, 0, 2), cute.group_modes(gK, 0, 2))
                            cute.copy(tma_k, tKg[None, kt], tKs[None, s * SM90_ROW_GROUP + j],
                                      tma_bar_ptr=bars + KV_FULL + s)
                            gV = cute.local_tile(tV, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                            tVs, tVg = cpasync.tma_partition(tma_v, 0, cute.make_layout(1),
                                                             cute.group_modes(sV, 0, 2), cute.group_modes(gV, 0, 2))
                            cute.copy(tma_v, tVg[None, kt], tVs[None, s * SM90_ROW_GROUP + j],
                                      tma_bar_ptr=bars + KV_FULL + s)
                        for c in cutlass.range_constexpr(CHUNKS):
                            split_probe(sFails, SITE_B_WAIT + c, g)
                            producer_wait(bars, B_EMPTY + c, (g % 2) ^ 1, budget, sFails, sProgAll, i, g, lane,
                                          diag)
                            if lane == 0:
                                cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL + c, SLOT_FLOATS * 4)
                                slot = (head * n_qt + qt) * n_kc + kt * CHUNKS + c
                                src, dst = cpasync.group_bulk_copy_modes(mBias[slot, None], sB[None, c])
                                cute.copy(slot_copy, src, dst, mbar_ptr=bars + B_FULL + c)
                                if cutlass.const_expr(c == CHUNKS - 1):
                                    sProg[0] = cutlass.Int16(g + 1)    # lane 0 has issued every copy of key step g
                        if fence != 0 and kt == arrive_step and lane == 0:
                            fence_arrive(mCounters, i, fence)
                        g = g + 1
                if (diag & DIAG_DRAIN) != 0:
                    drain(sFails)
                cute.arch.sync_warp()    # the producer's record, once, after its last tile
                if lane == 0:
                    for f in cutlass.range_constexpr(FAIL_FIELDS):
                        mFails[block * WARPGROUPS, f] = sFails[0, f]
        else:
            cute.arch.setmaxregister_increase(CONSUMER_REGS)
            ci = wg - 1
            local = tidx % WG
            g = cutlass.Int32(0)
            for i in cutlass.range(mine, unroll=1):
                head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
                row = rg * SM90_ROW_GROUP + ci
                qs = i % Q_STAGES
                bounded_wait(bars, Q_FULL + qs, (i // Q_STAGES) % 2, budget, sFails, sProgAll, wg, i, g)
                for kt in cutlass.range(n_kt, unroll=1):
                    s = g % KV_STAGES
                    bounded_wait(bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g)
                    for c in cutlass.range_constexpr(CHUNKS):
                        bounded_wait(bars, B_FULL + c, g % 2, budget, sFails, sProgAll, wg, i, g)
                        spin(spin_cycles)
                        if local == 0:
                            cute.arch.mbarrier_arrive(bars + B_EMPTY + c)
                    if local == 0:
                        cute.arch.mbarrier_arrive(bars + KV_EMPTY + s)
                        sProg[wg] = cutlass.Int16(g + 1)    # this warpgroup has freed key step g
                    g = g + 1
                q = qt * SM90_QUERY_TILE + local
                if row < band and q < n:
                    for d in cutlass.range_constexpr(DIMS):
                        mO[q, d, row, head] = cutlass.BFloat16(0.0)
                if local == 0:
                    cute.arch.mbarrier_arrive(bars + Q_EMPTY + qs)
            if (diag & DIAG_DRAIN) != 0:
                drain(sFails)
            # the warpgroup's record, once, after its last tile, behind a named barrier of its 128 threads
            cute.arch.barrier(barrier_id=wg, number_of_threads=WG)
            if local == 0:
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    mFails[block * WARPGROUPS + wg, f] = sFails[wg, f]


class DecodeProbe:
    """Writes the kernel's decode of tile ``t`` to ``out[t, 0:3]`` for every tile, one thread for each tile."""

    @cute.jit
    def __call__(self, mOut: cute.Tensor, n_rg: cutlass.Int32, n_qt: cutlass.Int32, tiles: cutlass.Int32,
                 sr: cutlass.Int32, sq: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(mOut, n_rg, n_qt, tiles, sr, sq).launch(grid=[(tiles + WG - 1) // WG, 1, 1], block=[WG, 1, 1],
                                                            stream=stream)

    @cute.kernel
    def kernel(self, mOut: cute.Tensor, n_rg: cutlass.Int32, n_qt: cutlass.Int32, tiles: cutlass.Int32,
               sr: cutlass.Int32, sq: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        t = bidx * WG + tidx
        if t < tiles:
            head, rg, qt = decode(t, n_rg, n_qt, sr, sq)
            mOut[t, 0] = head
            mOut[t, 1] = rg
            mOut[t, 2] = qt


class FragmentProbe:
    """For each thread of one warpgroup and each float32 accumulator value of the tiled MMA ``m64n32k16`` over a
    64 x 32 tile, the value's row and column: ``rows[thread, value]`` and ``cols[thread, value]``, by the partition of
    an identity tensor."""

    @cute.jit
    def __call__(self, mRows: cute.Tensor, mCols: cute.Tensor, stream: cuda.CUstream):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16, cutlass.BFloat16, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32, (1, 1, 1), (64, SM90_KEY_CHUNK), warpgroup.OperandSource.RMEM)
        self.kernel(tiled_mma, mRows, mCols).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, mRows: cute.Tensor, mCols: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        identity = cute.make_identity_tensor((64, SM90_KEY_CHUNK))
        coords = tiled_mma.get_slice(tidx).partition_C(identity)
        for v in cutlass.range_constexpr(cute.size(coords)):
            row, col = coords[v]
            mRows[tidx, v] = row
            mCols[tidx, v] = col


# M2, the full kernel of step 1 (gate 21, B4b): the design's producer with the consumers' math. Q, K and V land by TMA
# in the 64-byte swizzle that wgmma reads, so M2 has smem layouts of its own. V lands as K does, as [keys, dims], and
# the MMA reads the same bytes as V's transpose, an MN-major B
# The columns of the tile of ones: m64n16k16 gives a row's sum in each column. An n8 accumulator's value mode
# (2, 2, 1) holds a mode of size 1. Its fragment from partition_shape_C lost that mode, ((2,2),2,1), and cute.gemm's
# verifier refused it (job 21505). So change n8, the tile of 8 ones, builds its accumulator from a shape that keeps it
ONES_N = 16
ONES_N8 = 8    # change n8: 8 registers fewer for each consumer thread, and half the row sums' reads of shared memory
# The rescale's threshold in exp2's domain: 0, so a row's running max moves whenever a chunk raises it (decision 80 a).
# At 8, the row's top key could take a P up to 2^8 that BF16 holds inexactly, and job C4b missed its bound
RESCALE_LOG2 = 0.0
CONSUMER_WARPS = 3 * 4    # an empty barrier of M2 completes with one arrival from each warp of the three consumers


def _tma_tile(mX, smem_layout):
    """M2's TMA load atom for 128 tokens x 32 dims of a view [tokens, dims, rows, heads], into one stage of the
    swizzled ``smem_layout``, whose last mode is the stage."""
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mX, smem_layout, (SM90_QUERY_TILE, DIMS))


@cute.jit
def warp_release(bars, index, lane):
    """One arrival of a consumer warp on mbarrier ``index``: ``sync_warp`` joins the warp's lanes, then lane 0
    arrives. It frees data that the warp's wgmma read, after their ``wait_group``, or data that it never read (the
    feed build). Data that the warp read with its own loads goes through ``release_read``."""
    cute.arch.sync_warp()
    if lane == 0:
        cute.arch.mbarrier_arrive(bars + index)


@cute.jit
def release_read(bars, index, lane):
    """The release of a slot that a consumer warp read into its registers with generic loads (ld.shared), which the
    producer then refills with an async-proxy copy (TMA or the bulk copy). The caller runs ``warpgroup.fence()``
    after the loads, which waits until their data is in the registers. Then the DSL's pattern for a buffer that the
    async proxy writes next: ``fence_view_async_shared`` (fence.proxy.async.shared::cta, cutlass_dsl's
    cute/arch/nvvm_wrappers.py:997-1013: "required to synchronize the shared memory load/store and let the pipeline
    release or commit the buffer"), and only then the arrival (decision 81 a)."""
    cute.arch.fence_view_async_shared()
    warp_release(bars, index, lane)


@cute.jit
def write_scores(mScores, acc_s, ci, kt, c, w4, lr, lc):
    """The debug switch: consumer ``ci``'s scores of chunk ``c`` of key step ``kt``, the staged bias plus Q K^T before
    the key bits, at ``mScores[ci, query, key]``. Value ``v`` of half ``h2`` sits at query 64 h2 + 16 w4 + 8 i + lr
    and key 8 j + 2 lc + kk of the chunk, with v = kk + 2 i + 4 j (the slot order of ``triattn_sm90.SLOT_ORDER``)."""
    for h2 in cutlass.range_constexpr(2):
        for v in cutlass.range_constexpr(16):
            q = 64 * h2 + 16 * w4 + 8 * ((v // 2) % 2) + lr
            key = kt * SM90_KEY_TILE + c * SM90_KEY_CHUNK + 8 * (v // 4) + 2 * lc + v % 2
            mScores[ci, q, key] = acc_s[v, h2, 0]


@cute.jit
def lazy_max_update(acc_o, acc_l, m_run, neg_run, mx, r, i, h2, scale_log2, ones_n, alpha_run=None, grew=None):
    """Change B1, the lazy exact max, for row ``r`` of a thread: ``mx`` is the max of the thread's own 8 values of the
    row in this chunk. One FSETP against the running max and one vote of the warp's 8 rows: only a vote that a thread
    passes opens the branch, which runs today's update (``softmax_chunk``) from the shuffles to ``-m c``, kept in
    ``neg_run``. A row's max grows only when one of its 4 threads passes the test, so the bits stay today's. Returns
    ``-m c`` of the row. With ``alpha_run``, change PV, the branch keeps alpha in ``alpha_run[r]`` in place of the
    multiplies (``softmax_chunk``). With ``grew``, change PF, it also sets the warp's flag: the votes before this write
    make every thread take the branch, so the write reaches them all."""
    if cute.arch.vote_any_sync(mx > m_run[r]):
        mx = cute.arch.warp_reduction_max(mx, threads_in_group=4)
        old = m_run[r]
        new = cute.arch.fmax(old, mx)
        grow = (new - old) * scale_log2 > RESCALE_LOG2
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2((old - new) * scale_log2, fastmath=True),
                                                    1.0))
            m_run[r] = cutlass.select_(grow, new, old)
            if cutlass.const_expr(alpha_run is None):
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha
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
def softmax_chunk(acc_s, tOrP, acc_o, acc_l, m_run, word, lc, scale_log2, ones_n, lazy_max, neg_run, fold,
                  alpha_run=None, grew=None, rowmax_first=False):
    """The key bits, the lazy rescale and the base-2 exponent of one chunk of 32 keys, in place. A thread holds 4 rows,
    row ``r = i + 2 h2``, each with 8 values of the chunk: ``v = kk + 2 i + 4 j``, key ``8 j + 2 lc + kk``.

    * A masked key (bit 0 of ``word``) takes ``min(S, -2^30)``: -2^30 for a key before the end, and the staged bias's
      -inf for a key past it, which then weighs nothing.
    * The 4 threads of a row share its max by two shuffles. A row's running max moves when the chunk raises it by
      more than RESCALE_LOG2 in exp2's domain, 0, so the max stays exact. Then O and the row sums of that row take
      ``2^((old - new) c)``, where ``c = scale_log2``. Only a warp with such a row runs the multiplies.
    * ``P = 2^(S c - m c)``, at most 2^RESCALE_LOG2 = 1, goes to ``tOrP`` in BF16, the A operand of P V. The A value u of
      k-block kb is the S value u + 8 kb, as the wgmma's C and A fragments of 16-bit operands share their order.
    * ``lazy_max``, change B1, a constant of the build: each thread tests the max of its own 8 values of a row against
      the running max, and the warp votes once for each row slot (``lazy_max_update``). ``neg_run`` keeps ``-m c`` of
      the 4 rows between chunks.
    * ``fold``, change A, a constant of the build: the staged bias holds the key mask, so the chunk applies no key
      bits, and ``word`` is None.
    * ``alpha_run``, change PV, 4 registers or None: P V of the chunk before is still in flight, so the chunk keeps
      each row's alpha there, 1 for a row whose max stays, and writes neither O, the row sums nor P. After the wait
      that ends that P V, ``softmax_finish`` runs the multiplies and writes P, so each value takes today's operations
      in today's order.
    * ``grew``, change PF, 1 register or None: the warp's flag that some row wrote ``alpha_run``. Each write of alpha
      sets it, so no path writes alpha without the flag. ``alpha_run`` then holds 1 on entry, as the last
      ``softmax_finish`` or the fill before the first tile left it, so this chunk does not fill it.
    * ``rowmax_first``, experimental change RM: four FP32 local maxima are built before any row's update or exp2,
      with each row's fmax operands in the same order. The build requires B1 and PV."""
    if cutlass.const_expr(not fold):
        wl = word >> (2 * lc)    # bit 8 j + kk of wl is key 8 j + 2 lc + kk of the chunk
        for h2 in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(16):
                x = acc_s[v, h2, 0]
                keep = ((wl >> (8 * (v // 4) + v % 2)) & 1) != 0
                acc_s[v, h2, 0] = cutlass.select_(keep, x, cutlass.min(x, cutlass.Float32(MASKED)))
    if cutlass.const_expr(alpha_run is not None and grew is None):
        alpha_run.fill(1.0)    # change PV: a row whose max stays keeps O and its sums
    if cutlass.const_expr(rowmax_first):
        local_max = cute.make_rmem_tensor((4,), cutlass.Float32)
        for h2 in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(2):
                mx = acc_s[2 * i, h2, 0]
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i and v != 2 * i):
                        mx = cute.arch.fmax(mx, acc_s[v, h2, 0])
                local_max[i + 2 * h2] = mx
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            if cutlass.const_expr(rowmax_first):
                mx = local_max[r]
            else:
                mx = acc_s[2 * i, h2, 0]
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i and v != 2 * i):
                        mx = cute.arch.fmax(mx, acc_s[v, h2, 0])
            if cutlass.const_expr(lazy_max):
                neg = lazy_max_update(acc_o, acc_l, m_run, neg_run, mx, r, i, h2, scale_log2, ones_n, alpha_run, grew)
            else:
                mx = cute.arch.warp_reduction_max(mx, threads_in_group=4)
                old = m_run[r]
                new = cute.arch.fmax(old, mx)
                grow = (new - old) * scale_log2 > RESCALE_LOG2    # from -inf: always; never from a NaN difference
                if cute.arch.vote_any_sync(grow):
                    # select_ gives an IR value, so Float32 wraps each result that takes part in arithmetic
                    alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2((old - new) * scale_log2,
                                                                                 fastmath=True), 1.0))
                    m_run[r] = cutlass.select_(grow, new, old)
                    if cutlass.const_expr(alpha_run is None):
                        for v in cutlass.range_constexpr(16):
                            if cutlass.const_expr((v // 2) % 2 == i):
                                acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha
                        for v in cutlass.range_constexpr(ones_n // 2):    # the row's 2 sums for each 8 columns
                            if cutlass.const_expr((v // 2) % 2 == i):
                                acc_l[v, h2, 0] = acc_l[v, h2, 0] * alpha
                    else:
                        alpha_run[r] = alpha
                        if cutlass.const_expr(grew is not None):
                            grew[0] = cutlass.Int32(1)
                m = m_run[r]
                neg = cutlass.Float32(cutlass.select_(m == -cutlass.Float32.inf, 0.0, -m * scale_log2))
            for v in cutlass.range_constexpr(16):
                if cutlass.const_expr((v // 2) % 2 == i):
                    acc_s[v, h2, 0] = cute.math.exp2(acc_s[v, h2, 0] * scale_log2 + neg, fastmath=True)
    if cutlass.const_expr(alpha_run is None):
        for h2 in cutlass.range_constexpr(2):
            for kb in cutlass.range_constexpr(2):
                for u in cutlass.range_constexpr(8):
                    tOrP[u, h2, kb] = cutlass.BFloat16(acc_s[u + 8 * kb, h2, 0])


@cute.jit
def alpha_multiplies(acc_o, acc_l, alpha_run, ones_n):
    """Each row's multiplies of O and of the row sums by its alpha, in a warp with a row that grew, as today's branch
    does them: one vote for each of the 4 row slots."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            if cute.arch.vote_any_sync(alpha_run[r] != 1.0):
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha_run[r]
                for v in cutlass.range_constexpr(ones_n // 2):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        acc_l[v, h2, 0] = acc_l[v, h2, 0] * alpha_run[r]


@cute.jit
def softmax_finish(acc_s, tOrP, acc_o, acc_l, alpha_run, ones_n, grew=None):
    """Change PV, after the wait that ends P V of the chunk before: each row's multiplies of O and of the row sums by
    its alpha of ``softmax_chunk`` (``alpha_multiplies``), then P in BF16. A multiply by an alpha of 1 keeps the value,
    so the bits stay today's. ``grew``, change PF: one vote of the warp's flag in place of the 4 votes. Without the flag
    no row wrote ``alpha_run`` since it held 1, so those 4 votes would open nothing. With it, the 4 votes and the
    multiplies run, and only then ``alpha_run`` holds 1 again and the flag clears. P is written in either case."""
    if cutlass.const_expr(grew is None):
        alpha_multiplies(acc_o, acc_l, alpha_run, ones_n)
    else:
        if cute.arch.vote_any_sync(grew[0] != 0):
            alpha_multiplies(acc_o, acc_l, alpha_run, ones_n)
            alpha_run.fill(1.0)
            grew[0] = cutlass.Int32(0)
    for h2 in cutlass.range_constexpr(2):
        for kb in cutlass.range_constexpr(2):
            for u in cutlass.range_constexpr(8):
                tOrP[u, h2, kb] = cutlass.BFloat16(acc_s[u + 8 * kb, h2, 0])


@cute.jit
def issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, chunk, stage):
    """Change PV: the wgmma of P V and of the row sums of chunk ``chunk`` of a key step, with V of ``stage``, as
    today's chunk issues them. The caller fences before and commits the group after."""
    for kb in cutlass.range_constexpr(2):    # P's k-block kb is keys 16 kb to 16 kb + 15 of the chunk
        cute.gemm(pv_mma, acc_o, tOrP[None, None, kb], tOrV[None, None, 2 * chunk + kb, stage], acc_o)
        cute.gemm(sum_mma, acc_l, tOrP[None, None, kb], tLrOnes[None, None, kb, 0], acc_l)


@cute.jit
def consume(qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits, mScores, sFails, sProg, sProgAll,
            block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2, debug_tile, budget, q_first,
            q_smem, debug_check, ones_n, lazy_max, fold, late_release=False, slots=CHUNKS, field=16,
            in_flight=False, one_test=False, rowmax_first=False):
    """The math of consumer warpgroup ``wg`` (M2, ``Attention``): pair row ``ci = wg - 1`` of each row group and the
    tile's 128 queries, as two halves of 64 for the wgmma's m64. Each wait is ``bounded_wait``, each release one
    arrival of each warp (``warp_release``). Three of a build's constants: ``q_first`` is the math row's, where every
    tile reads the Q of the block's first tile, as the producer copies no later one. ``q_smem`` is the SS switch (gate
    21, B4c): Q K^T reads Q from shared memory in each chunk, so the Q stage stays busy until the tile's last chunk.
    ``debug_check`` keeps the test of the debug tile in each chunk: a build with change F has it only when it writes
    the scores. ``ones_n`` is the columns of the tile of ones: ONES_N, or ONES_N8 with change n8. ``lazy_max`` is change
    B1 (``softmax_chunk``). ``fold`` is change A: ``mBits`` holds one flag for each row of the band
    (``triattn_sm90.row_flags``), read once for each tile in place of the key bits, and a padded row skips Q K^T.
    ``late_release`` is change W of phase 2: each bias slot's release follows the wait that ends its chunk's Q K^T.
    ``slots`` is the bias ring's slots: CHUNKS, or 5 with change H, whose chunks take slot and phase from
    ``bias_ring``. ``field`` is ``bounded_wait``'s. ``in_flight`` is change PV: chunk c + 1 issues its Q K^T, then
    P V and the row sums of chunk c, and waits with ``wait_group(1)`` for its Q K^T alone, so its softmax runs while
    that P V does. ``wait_group(0)`` then ends it before O and the row sums take alpha and before P is written
    (``softmax_finish``). A tile's first chunk has no P V in flight and waits with ``wait_group(0)``. A key step's K
    and V are freed after the wait of its last P V, in the next key step's first chunk, and the tile's last P V ends
    before the epilogue. ``one_test`` is change PF, on a build with changes B1 and PV: ``softmax_finish`` tests one flag
    of the warp in place of its 4 votes. ``alpha_run`` and the flag then stay live between chunks and between tiles, so
    they are set once, before the first tile."""
    ci = wg - 1
    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    sm = sum_mma.get_slice(local)
    tSsQ = qk.partition_A(sQ)                                   # (MMA, 2 halves, 2 k-blocks, stage x row)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ)    # descriptors of each Q stage: the SS form
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ[None, None, None, 0])    # Q in registers: the RS form
    # K for each chunk of 32 keys, (keys, dims, chunk, stage x row), so B of one chunk keeps its N mode: (MMA, 1)
    sKc = cute.local_tile(sK, (SM90_KEY_CHUNK, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))    # (MMA, 1, 2 k-blocks, 4 chunks, stage x row)
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))          # (MMA, 1, 8 k-blocks of 16 keys, stage x row)
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))    # (MMA, 1, 2 k-blocks, 1)
    acc_s = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, SM90_KEY_CHUNK)))    # S of one chunk
    acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    if cutlass.const_expr(ones_n == ONES_N):
        acc_l = sm.make_fragment_C(sm.partition_shape_C((SM90_QUERY_TILE, ONES_N)))    # the row sums, in each column
    else:
        # change n8: the value mode (2, 2, 1) of m64n8 with its mode of size 1, then the 2 halves of 64 and N = 1
        acc_l = cute.make_rmem_tensor(((2, 2, ones_n // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float32)
    tOrP = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, SM90_KEY_CHUNK)), cutlass.BFloat16)
    # A thread's 32 values of a bias slot in the order of acc_s: (kk, i), then the n8 block j, then the half h2.
    # Consecutive threads read consecutive 16 bytes (triattn_sm90.SLOT_ORDER)
    sBt = cute.make_tensor(sB.iterator, cute.make_layout(((4, WG), (4, 2), slots),
                                                         stride=((1, 4), (SLOT_FLOATS // 8, SLOT_FLOATS // 2),
                                                                 SLOT_FLOATS)))
    acc_b = cute.make_tensor(acc_s.iterator, cute.make_layout((4, (4, 2)), stride=(1, (4, 16))))
    m_run = cute.make_rmem_tensor((4,), cutlass.Float32)    # the running max of row i + 2 h2
    neg_run = None
    if cutlass.const_expr(lazy_max):
        neg_run = cute.make_rmem_tensor((4,), cutlass.Float32)    # change B1: -m c of row i + 2 h2
    alpha_run = None
    if cutlass.const_expr(in_flight):
        alpha_run = cute.make_rmem_tensor((4,), cutlass.Float32)    # change PV: alpha of row i + 2 h2
    grew = None
    if cutlass.const_expr(one_test):
        grew = cute.make_rmem_tensor((1,), cutlass.Int32)    # change PF: the warp's flag that a row wrote alpha_run
        alpha_run.fill(1.0)    # once: softmax_finish keeps it so after each chunk that wrote it, so no read is unset
        grew[0] = cutlass.Int32(0)
    if cutlass.const_expr(not fold):
        words = cute.make_rmem_tensor((CHUNKS,), cutlass.Int32)    # the key bits of the row's chunks of one key step
    qk_mma.set(warpgroup.Field.ACCUMULATE, True)    # S starts from the staged bias
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)    # O and the row sums start from 0 in each tile
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)
    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode(tile, n_rg, n_qt, sr, sq)
        row = rg * SM90_ROW_GROUP + ci
        brow = row    # the producer repeats the last row of a band in the last row group, and so do the key bits
        if brow > band - 1:
            brow = band - 1
        if cutlass.const_expr(fold):
            valid = cute.arch.make_warp_uniform(mBits[brow, 0])    # change A: 0 for a padded row, in each warp alike
        qs = i % Q_STAGES
        bounded_wait(bars, Q_FULL + qs, (i // Q_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
        q_row = qs * SM90_ROW_GROUP + ci
        if cutlass.const_expr(q_first):
            q_row = ci    # the first tile's stage
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()    # waits until Q's loads are in the registers
            release_read(bars, Q_EMPTY + qs, lane)    # Q now lives in the registers
        acc_o.fill(0.0)
        acc_l.fill(0.0)
        m_run.fill(-cutlass.Float32.inf)
        if cutlass.const_expr(lazy_max):
            neg_run.fill(0.0)    # today's -m c of a running max of -inf
        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            st = s * SM90_ROW_GROUP + ci
            if cutlass.const_expr(not fold):
                for c in cutlass.range_constexpr(CHUNKS):
                    words[c] = mBits[brow, kt * CHUNKS + c]
            for c in cutlass.range_constexpr(CHUNKS):
                # Chunk c's math reads keys 32 c to 32 c + 31 of K and V only. Freeing K and V for each chunk moves
                # this wait, and the release after the chunk, into every chunk
                if cutlass.const_expr(c == 0):
                    bounded_wait(bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
                if cutlass.const_expr(slots == CHUNKS):
                    ring, phase, b_empty = c, g % 2, B_EMPTY    # chunk c's own slot
                else:
                    ring, phase = bias_ring(g, c, slots)    # change H
                    b_empty = B_FULL + slots
                bounded_wait(bars, B_FULL + ring, phase, budget, sFails, sProgAll, wg, i, g, field)
                cute.autovec_copy(sBt[(None, local), None, ring], acc_b)    # the staged bias is S's first value
                warpgroup.fence()    # the wgmma's fence: it also waits until the bias's loads are in the registers
                if cutlass.const_expr(not late_release):
                    # Decisions 25 a and 81 a: the slot is free once its loads have returned, before the scores' wgmma
                    release_read(bars, b_empty + ring, lane)
                if cutlass.const_expr(fold):
                    # Change A: a padded row skips Q K^T in a branch that its whole warpgroup takes, and its scores
                    # become min(staged, -2^30): -2^30 for a key before N and -inf past it, today's values
                    if valid != 0:
                        for kb in cutlass.range_constexpr(2):
                            if cutlass.const_expr(q_smem):
                                cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb, q_row], tSrK[None, None, kb, c, st],
                                          acc_s)
                            else:
                                cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb], tSrK[None, None, kb, c, st], acc_s)
                        warpgroup.commit_group()
                        if cutlass.const_expr(not in_flight):
                            warpgroup.wait_group(0)
                    else:
                        if cutlass.const_expr(not in_flight):    # change PV takes the minimum after its wait, below
                            for h2 in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(16):
                                    acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
                else:
                    # Each call is (V, M) x (V, N) => (V, M, N): both halves of 64 queries, one k-block of 16 dims.
                    # The verifier refuses rank-1 operands, so no call slices the halves apart (job 21503)
                    for kb in cutlass.range_constexpr(2):
                        if cutlass.const_expr(q_smem):
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb, q_row], tSrK[None, None, kb, c, st], acc_s)
                        else:
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb], tSrK[None, None, kb, c, st], acc_s)
                    warpgroup.commit_group()
                    if cutlass.const_expr(not in_flight):
                        warpgroup.wait_group(0)
                if cutlass.const_expr(in_flight):
                    # Change PV: P V of the chunk before, committed after this chunk's Q K^T, so wait_group(1) ends
                    # the Q K^T alone. A padded row commits no Q K^T, and its wait leaves P V in flight
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)    # a tile's first chunk: no P V in flight
                        else:
                            issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, CHUNKS - 1,
                                     ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci)    # the last of key step g - 1
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                    else:
                        issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, c - 1, st)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                if cutlass.const_expr(fold and in_flight):
                    # Change PV: a padded row's minimum, after the wait that ends a valid row's Q K^T. A write of S's
                    # registers between a Q K^T and its wait, on any path, makes ptxas serialize every wgmma (job
                    # C6a). P V reads P and writes O and the row sums only, so S keeps today's values
                    if valid == 0:
                        for h2 in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(16):
                                acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
                if cutlass.const_expr(late_release):
                    # Change W: the release, its proxy fence and then its arrival, after the wait that ends the
                    # chunk's Q K^T, and after a padded row's minimum. The bias's loads returned before that wgmma
                    release_read(bars, b_empty + ring, lane)
                if cutlass.const_expr(debug_check):
                    if debug_tile == tile:
                        write_scores(mScores, acc_s, ci, kt, c, w4, lr, lc)
                if cutlass.const_expr(fold):
                    softmax_chunk(acc_s, tOrP, acc_o, acc_l, m_run, None, lc, scale_log2, ones_n, lazy_max, neg_run,
                                  True, alpha_run, grew, rowmax_first)
                else:
                    softmax_chunk(acc_s, tOrP, acc_o, acc_l, m_run, words[c], lc, scale_log2, ones_n, lazy_max,
                                  neg_run, False, alpha_run, grew, rowmax_first)
                if cutlass.const_expr(in_flight):
                    warpgroup.wait_group(0)    # change PV: P V of the chunk before ends, outside B1's branch
                    if cutlass.const_expr(c == 0):
                        if kt > 0:
                            # the last P V of key step g - 1 has ended, so its K and V are free
                            warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                            if local == 0:
                                sProg[wg] = cutlass.Int16(g)    # this warpgroup has freed key step g - 1
                    softmax_finish(acc_s, tOrP, acc_o, acc_l, alpha_run, ones_n, grew)
                else:
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(2):    # P's k-block kb is keys 16 kb to 16 kb + 15 of the chunk
                        cute.gemm(pv_mma, acc_o, tOrP[None, None, kb], tOrV[None, None, 2 * c + kb, st], acc_o)
                        cute.gemm(sum_mma, acc_l, tOrP[None, None, kb], tLrOnes[None, None, kb, 0], acc_l)
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    if cutlass.const_expr(c == CHUNKS - 1):    # with chunk-wise freeing, every chunk frees its own
                        warp_release(bars, KV_EMPTY + s, lane)
            if cutlass.const_expr(not in_flight):
                if local == 0:
                    sProg[wg] = cutlass.Int16(g + 1)    # this warpgroup has freed key step g
            g = g + 1
        if cutlass.const_expr(in_flight):
            # Change PV: the tile's last P V ends before the epilogue, and then the last key step's K and V are free
            warpgroup.fence()
            issue_pv(pv_mma, sum_mma, acc_o, acc_l, tOrP, tOrV, tLrOnes, CHUNKS - 1,
                     ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
            if local == 0:
                sProg[wg] = cutlass.Int16(g)    # this warpgroup has freed key step g - 1, the tile's last
        if cutlass.const_expr(q_smem):
            warp_release(bars, Q_EMPTY + qs, lane)    # the tile's last Q K^T has read the Q stage
        # The epilogue: O over its row sums, in BF16, with plain stores from the registers
        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                inv = 1.0 / acc_l[2 * i2, h2, 0]    # the sum of row i2, in every column of the tile of ones
                q = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            mO[q, d, row, head] = cutlass.BFloat16(acc_o[v, h2, 0] * inv)


@cute.jit
def consume_feed(bars, mO, sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq,
                 budget, slots=CHUNKS, field=16):
    """M2's feed row (gate 21, B5c): consumer warpgroup ``wg`` without its math. It waits for each full barrier and
    frees it at once, in M2's order and with M2's releases. Then it writes its row of O as zeros, 64 bytes for each
    thread, so every copy of the producer, the fence and the bytes of O stay. ``slots`` and ``field`` are
    ``consume``'s: the bias ring of change H takes the producer's rotation (``bias_ring``)."""
    ci = wg - 1
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        row = rg * SM90_ROW_GROUP + ci
        qs = i % Q_STAGES
        bounded_wait(bars, Q_FULL + qs, (i // Q_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
        warp_release(bars, Q_EMPTY + qs, lane)
        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            bounded_wait(bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
            for c in cutlass.range_constexpr(CHUNKS):
                if cutlass.const_expr(slots == CHUNKS):
                    bounded_wait(bars, B_FULL + c, g % 2, budget, sFails, sProgAll, wg, i, g)
                    warp_release(bars, B_EMPTY + c, lane)
                else:
                    ring, phase = bias_ring(g, c, slots)    # change H
                    bounded_wait(bars, B_FULL + ring, phase, budget, sFails, sProgAll, wg, i, g, field)
                    warp_release(bars, B_FULL + slots + ring, lane)
            warp_release(bars, KV_EMPTY + s, lane)
            if local == 0:
                sProg[wg] = cutlass.Int16(g + 1)    # this warpgroup has freed key step g
            g = g + 1
        q = qt * SM90_QUERY_TILE + local
        if row < band and q < n:
            for d in cutlass.range_constexpr(DIMS):
                mO[q, d, row, head] = cutlass.BFloat16(0.0)


@cute.jit
def arrive_qkv(bars, sFails, sProgAll, mine, n_kt, budget, lane, field=16):
    """M2's math row (gate 21, B5c): warp KV_WARP's tiles after the first, with no copy. Lane 0 waits for each stage of
    Q and of K and V to be free, as ``load_qkv`` does, then arrives on its full barrier with no bytes. So each wait of
    the consumers ends at once, and they read the Q, K and V of the block's first tile, which stay in shared memory."""
    g = n_kt    # the key steps of the first tile, which load_qkv copied
    for j in cutlass.range(mine - 1, unroll=1):
        i = j + 1
        qs = i % Q_STAGES
        if lane == 0:
            bounded_wait(bars, Q_EMPTY + qs, ((i // Q_STAGES) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, field)
            cute.arch.mbarrier_arrive(bars + Q_FULL + qs)
        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            if lane == 0:
                bounded_wait(bars, KV_EMPTY + s, ((g // KV_STAGES) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g,
                             field)
                cute.arch.mbarrier_arrive(bars + KV_FULL + s)
            g = g + 1


@cute.jit
def arrive_bias(bars, sFails, sProg, sProgAll, mine, n_kt, budget, lane, slots=CHUNKS, field=16):
    """M2's math row: warp BIAS_WARP's tiles after the first, with no copy. Lane 0 waits for each slot to be free, as
    ``load_bias`` does, arrives on its full barrier with no bytes, and keeps the producer's progress word. ``slots``
    and ``field`` are ``load_bias``'s: the ring of change H counts its chunks from the first tile's, as ``g`` does."""
    g = n_kt
    for j in cutlass.range(mine - 1, unroll=1):
        for kt in cutlass.range(n_kt, unroll=1):
            for c in cutlass.range_constexpr(CHUNKS):
                if lane == 0:
                    if cutlass.const_expr(slots == CHUNKS):
                        bounded_wait(bars, B_EMPTY + c, (g % 2) ^ 1, budget, sFails, sProgAll, 0, j + 1, g)
                        cute.arch.mbarrier_arrive(bars + B_FULL + c)
                    else:
                        ring, phase = bias_ring(g, c, slots)    # change H
                        bounded_wait(bars, B_FULL + slots + ring, phase ^ 1, budget, sFails, sProgAll, 0, j + 1, g,
                                     field)
                        cute.arch.mbarrier_arrive(bars + B_FULL + ring)
                    if cutlass.const_expr(c == CHUNKS - 1):
                        sProg[0] = cutlass.Int16(g + 1)    # lane 0 has filled every bias slot of key step g
            g = g + 1


class Attention:
    """M2: the design's producer, its work over its warps as in ``Replica(True)``, with the consumers' math (gate 21,
    B4b). A build holds that one producer and never M1's, as gate 21 asks of M2. The consumers (``consume``) take
    one pair row of the row group each, and the tile's 128 queries:

    * Q in registers (RS): a consumer loads its row's Q once for each tile, then frees the Q stage.
    * Each chunk of 32 keys: the staged bias slot is the first value of the accumulator, and the consumer frees the
      slot as soon as it has read it (decision 25 a). Then S by wgmma m64n32k16, the key bits, the base-2 softmax with
      the lazy rescale (``softmax_chunk``), and P V and P against a tile of ones, the row sums, by wgmma.
    * Each chunk reads only its own keys of K and V. Today a consumer waits for a key step's K and V at its first
      chunk and frees them after its last.
    * The empty barriers count one arrival from each consumer warp (CONSUMER_WARPS), after the warp's reads.
    * ``debug_tile``, a tile index or -1: each consumer writes that tile's scores to ``mScores`` (``write_scores``).

    ``mode``, one of ``triattn_sm90.M2_MODES``, picks the build of a row of the producer-speed check (gate 21, B5c).
    "design" is M2. "feed" runs every copy, but the consumers only wait and release (``consume_feed``). "math" runs
    all the math, but the producer copies the block's first tile only and then arrives with no bytes (``arrive_qkv``,
    ``arrive_bias``), so the tiles stay in shared memory. The math build needs the fence off, as no loader of it meets
    the fence after the first tile.

    ``q_in_registers=False`` is the SS switch (gate 21, B4c): Q K^T reads Q from shared memory, the SS form of the
    wgmma, and the consumers free each Q stage at the end of its tile. The row ``sm90-ss`` of job P1 runs it.

    ``changes`` names the build's changes of phases 1 to 3 of M2's math (``triattn_sm90.M2_CHANGES``, gate 21). Each
    is a constant of the build (``cutlass.const_expr``), so a build traces the code of its own changes only, and a
    build with none is the row ``sm90``. ``debug`` marks a build that writes the scores of the debug tile.

    * "f", the cleanup: the loaders run no split probe (``load_qkv``, ``load_bias``), and the consumers test the debug
      tile in each chunk only in a build with ``debug``. No value of the math changes.
    * "n8": the row sums take a tile of ONES_N8 ones in place of ONES_N. The same 16 products of P enter each column's
      sum, but the tensor core may round a sum one float32 ulp apart, so job C5b compares its bits.
    * "b1", the lazy exact max: the shuffles and the update of a row's max run only when a thread's own max of the
      chunk passes the running max (``lazy_max_update``), and ``-m c`` stays in registers. The bits stay today's.
    * "a", the key mask in the staged bias, for a key mask of rank 1 (``triattn_sm90.stage_call``): the consumers read
      one flag for each row and tile in place of the key bits and apply no mask. In a valid row a masked key's score
      is -2^30 plus q k: its P stays +0, and alpha = 0 wipes a max that started there. A padded row skips Q K^T but
      still waits on each full barrier and arrives on each empty one.
    * "w", phase 2: each consumer warp frees its bias slot after the wait that ends the chunk's Q K^T, and in a padded
      row after its minimum, in place of before that wgmma. The release keeps its order: the loads, the wgmma's fence,
      the proxy fence, then the arrival. No value changes.
    * "pv", phase 2: P V and the row sums of each chunk stay in flight during the next chunk's softmax (``consume``,
      ``softmax_finish``). Each accumulator keeps the order of its operations: P V(c), alpha of chunk c + 1, then
      P V(c + 1), and P(c + 1) is written after P V(c) ends. P then takes registers of its own, as the next chunk's
      bias lands in the registers of S.
    * "h", phase 2: the bias ring holds BIAS_SLOTS_H slots, 5, in place of one for each chunk of a key step. Chunk
      ``4 g + c`` takes the slot and phase of ``bias_ring`` in the producer, the consumers and the feed and math
      builds, and the 5 empty barriers follow the 5 full ones. Each chunk reads the same values from another slot. A
      failed wait's code then packs its barrier in a field of 32 (``triattn_sm90.fail_field``). M1 keeps 4 slots.
    * "pf", phase 3, on a build with "b1" and "pv": B1's branch sets a flag of the warp beside each write of
      ``alpha_run``, and ``softmax_finish`` votes on that flag in place of its 4 votes (``alpha_multiplies``). A warp
      without the flag holds only alphas of 1, so the same multiplies run on the same values in the same order.
    * "tl", diagnostic only: record each bias warp's arrival at the wave counter and the next wait's start and code.
    * "d35", deadline trial only: raise the design's lane-0 fence deadline to 35 microseconds.
    """

    def __init__(self, mode: str = "design", q_in_registers: bool = True, changes: tuple = (), debug: bool = False):
        if mode not in M2_MODES:
            raise ValueError(f"M2's build is one of {M2_MODES}, got {mode!r}")
        self.mode, self.q_in_registers, self.changes = mode, q_in_registers, m2_changes(changes)
        if "d35" in self.changes and mode != "design":
            raise ValueError("M2's change D35 needs the design's lane-0 fence")
        self.debug = debug
        self.ones_n = ONES_N8 if "n8" in self.changes else ONES_N
        # change H: the bias ring's slots, and the barrier field of a failed wait's code for its 18 mbarriers
        self.slots, self.field = bias_slots(self.changes), fail_field(bias_slots(self.changes))

    @cute.jit
    def __call__(self, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor, mBias: cute.Tensor,
                 mBits: cute.Tensor, mScores: cute.Tensor, mCounters: cute.Tensor, mTimeouts: cute.Tensor,
                 mStarts: cute.Tensor, mFails: cute.Tensor, n: cutlass.Int32, band: cutlass.Int32,
                 n_rg: cutlass.Int32, n_qt: cutlass.Int32, tiles: cutlass.Int32, sr: cutlass.Int32,
                 sq: cutlass.Int32, fence: cutlass.Int32, scale_log2: cutlass.Float32, debug_tile: cutlass.Int32,
                 record: cutlass.Int32, budget: cutlass.Int64, diag: cutlass.Int32, blocks: cutlass.Int32,
                 stream: cuda.CUstream):
        bf16, staged = cutlass.BFloat16, Q_STAGES * SM90_ROW_GROUP    # Q and K/V: 2 stages of 3 rows each
        k_major, mn_major = utils.LayoutEnum.ROW_MAJOR, utils.LayoutEnum.COL_MAJOR
        # (queries, dims, stage x row), (keys, dims, stage x row), and V as (dims, keys, stage x row) on K's order
        q_layout = sm90_utils.make_smem_layout_a(k_major, (SM90_QUERY_TILE, SM90_KEY_CHUNK, DIMS), bf16, staged)
        k_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), bf16, KV_STAGES * SM90_ROW_GROUP)
        v_layout = sm90_utils.make_smem_layout_b(mn_major, (64, DIMS, SM90_KEY_TILE), bf16,
                                                 KV_STAGES * SM90_ROW_GROUP)
        ones_layout = sm90_utils.make_smem_layout_b(k_major, (64, self.ones_n, SM90_KEY_CHUNK), bf16, 1)
        tma_q, tQ = _tma_tile(mQ, q_layout)
        tma_k, tK = _tma_tile(mK, k_layout)
        tma_v, tV = _tma_tile(mV, k_layout)
        k_mode, mn_mode, rmem = (cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,
                                 warpgroup.OperandSource.RMEM)
        q_source = rmem if self.q_in_registers else warpgroup.OperandSource.SMEM
        qk_mma = sm90_utils.make_trivial_tiled_mma(bf16, bf16, k_mode, k_mode, cutlass.Float32, (1, 1, 1),
                                                   (64, SM90_KEY_CHUNK), q_source)
        pv_mma = sm90_utils.make_trivial_tiled_mma(bf16, bf16, k_mode, mn_mode, cutlass.Float32, (1, 1, 1),
                                                   (64, DIMS), rmem)
        sum_mma = sm90_utils.make_trivial_tiled_mma(bf16, bf16, k_mode, k_mode, cutlass.Float32, (1, 1, 1),
                                                    (64, self.ones_n), rmem)
        bias_layout = cute.make_layout((SLOT_FLOATS, self.slots), stride=(1, SLOT_FLOATS))
        fails_layout = cute.make_layout((WARPGROUPS, FAIL_FIELDS), stride=(FAIL_FIELDS, 1))
        barriers = B_FULL + 2 * self.slots    # BARRIERS, or 2 more with change H

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, WARPGROUPS * FAIL_FIELDS]    # each warpgroup's first failure
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, WARPGROUPS], 8]
            sq: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_layout)], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_layout)], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_layout)], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(ones_layout)], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(bias_layout)], 128]

        self.storage = Storage
        self.kernel(qk_mma, pv_mma, sum_mma, tma_q, tQ, tma_k, tK, tma_v, tV, mO, mBias, mBits, mScores, mCounters,
                    mTimeouts, mStarts, mFails, q_layout, k_layout, v_layout, ones_layout, bias_layout, fails_layout,
                    n, band, n_rg, n_qt, tiles, sr, sq, fence, scale_log2, debug_tile, record, budget,
                    diag).launch(grid=[blocks, 1, 1], block=[WARPGROUPS * WG, 1, 1], stream=stream,
                                 min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, qk_mma: cute.TiledMma, pv_mma: cute.TiledMma, sum_mma: cute.TiledMma, tma_q: cute.CopyAtom,
               tQ: cute.Tensor, tma_k: cute.CopyAtom, tK: cute.Tensor, tma_v: cute.CopyAtom, tV: cute.Tensor,
               mO: cute.Tensor, mBias: cute.Tensor, mBits: cute.Tensor, mScores: cute.Tensor, mCounters: cute.Tensor,
               mTimeouts: cute.Tensor, mStarts: cute.Tensor, mFails: cute.Tensor, q_layout: cute.ComposedLayout,
               k_layout: cute.ComposedLayout, v_layout: cute.ComposedLayout, ones_layout: cute.ComposedLayout,
               bias_layout: cute.Layout, fails_layout: cute.Layout, n: cutlass.Int32, band: cutlass.Int32,
               n_rg: cutlass.Int32, n_qt: cutlass.Int32, tiles: cutlass.Int32, sr: cutlass.Int32, sq: cutlass.Int32,
               fence: cutlass.Int32, scale_log2: cutlass.Float32, debug_tile: cutlass.Int32, record: cutlass.Int32,
               budget: cutlass.Int64, diag: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(tidx // WG)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        # The swizzle sits on the pointer, as the wgmma's operands take an affine layout
        sQ = storage.sq.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sK = storage.sk.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = storage.sv.get_tensor(k_layout.outer, swizzle=k_layout.inner)     # the TMA's view, as K's
        sVt = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)    # the MMA's view of the same bytes
        sOnes = storage.sones.get_tensor(ones_layout.outer, swizzle=ones_layout.inner)
        sB = storage.sb.get_tensor(bias_layout)
        sFails = storage.fails.get_tensor(fails_layout)
        sProg = storage.prog.get_tensor(cute.make_layout(WARPGROUPS))
        sProgAll = storage.prog.get_tensor(cute.make_layout(1), dtype=cutlass.Int64)    # the four words as one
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
            for c in cutlass.range_constexpr(self.slots):    # change H: the empty barriers after its 5 full ones
                cute.arch.mbarrier_init(bars + B_FULL + c, 1)
                cute.arch.mbarrier_init(bars + B_FULL + self.slots + c, CONSUMER_WARPS)
            cute.arch.mbarrier_init_fence()
        if tidx < self.ones_n * SM90_KEY_CHUNK:    # each value once: the swizzle only moves them
            sOnes[tidx // SM90_KEY_CHUNK, tidx % SM90_KEY_CHUNK, 0] = cutlass.BFloat16(1.0)
        cute.arch.fence_proxy("async.shared", space="cta")    # the wgmma reads the ones through the async proxy
        cute.arch.sync_threads()
        n_kt = (n + SM90_KEY_TILE - 1) // SM90_KEY_TILE
        n_kc = n_kt * CHUNKS
        mine = (tiles - block + SM90_BLOCKS - 1) // SM90_BLOCKS    # the tiles of this block
        arrive_step = n_kt - SM90_FENCE_STEPS
        if arrive_step < 0:
            arrive_step = 0
        if wg == 0:
            cute.arch.setmaxregister_decrease(PRODUCER_REGS)
            # The design's producer, as in Replica(True): its work over its warps, each warp's waits on its lane 0.
            # The math build copies the first tile only (copied = 1) and arrives with no bytes after it
            copied = mine
            timeline = None
            if cutlass.const_expr("tl" in self.changes):
                timeline = mStarts
            if cutlass.const_expr(self.mode == "math"):
                if copied > 1:
                    copied = 1
            if warp == KV_WARP:
                load_qkv(tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, mStarts, sFails, sProgAll, block, copied,
                         n_rg, n_qt, n_kt, band, sr, sq, fence, record, budget, lane, "f" not in self.changes,
                         field=self.field)
                if cutlass.const_expr(self.mode == "math"):
                    arrive_qkv(bars, sFails, sProgAll, mine, n_kt, budget, lane, field=self.field)
            if warp == BIAS_WARP:
                load_bias(mBias, sB, bars, mCounters, sFails, sProg, sProgAll, block, copied, n_rg, n_qt, n_kt, n_kc,
                          sr, sq, arrive_step, fence, budget, lane, "f" not in self.changes, slots=self.slots,
                          field=self.field, mTimeline=timeline)
                if cutlass.const_expr(self.mode == "math"):
                    arrive_bias(bars, sFails, sProg, sProgAll, mine, n_kt, budget, lane, slots=self.slots,
                                field=self.field)
            if warp == FENCE_WARP and fence != 0:
                run_fence(mCounters, mTimeouts, mine, tiles, fence, diag, lane, "fd" in self.changes, timeline, block,
                          "d35" in self.changes)
            if warp <= BIAS_WARP:    # the two loader warps, the only producer warps that wait on an mbarrier
                if (diag & DIAG_DRAIN) != 0:
                    drain(sFails)
                cute.arch.sync_warp()    # the producer's record, once, after both loaders have run their last wait
                cute.arch.barrier(barrier_id=BAR_LOADERS_DONE, number_of_threads=LOADER_THREADS)
                if warp == KV_WARP and lane == 0:
                    for f in cutlass.range_constexpr(FAIL_FIELDS):
                        mFails[block * WARPGROUPS, f] = sFails[0, f]
        else:
            cute.arch.setmaxregister_increase(CONSUMER_REGS)
            local = tidx % WG
            if cutlass.const_expr(self.mode == "feed"):
                consume_feed(bars, mO, sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt,
                             n_kt, sr, sq, budget, slots=self.slots, field=self.field)
            else:
                consume(qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits, mScores, sFails, sProg,
                        sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2,
                        debug_tile, budget, self.mode == "math", not self.q_in_registers,
                        "f" not in self.changes or self.debug, self.ones_n, "b1" in self.changes,
                        "a" in self.changes, late_release="w" in self.changes, slots=self.slots, field=self.field,
                        in_flight="pv" in self.changes, one_test="pf" in self.changes,
                        rowmax_first="rm" in self.changes)
            if (diag & DIAG_DRAIN) != 0:
                drain(sFails)
            # the warpgroup's record, once, after its last tile, behind a named barrier of its 128 threads
            cute.arch.barrier(barrier_id=wg, number_of_threads=WG)
            if local == 0:
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    mFails[block * WARPGROUPS + wg, f] = sFails[wg, f]
