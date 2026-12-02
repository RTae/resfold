"""Our own Hopper triangle attention, step 1 of gate 21:
the parts that a CPU can check. The CuTe DSL kernel mirrors each of them, and a GPU check compares the two.

* **The schedule.** A band of ``R`` pair rows at ``N`` tokens and ``H`` heads has ``H x ceil(R / 3) x ceil(N / 128)``
  work tiles, one for each head, row group of 3 rows and query tile of 128 queries. ``order_tiles`` gives their order:
  head slowest, then super-tiles of ``sr`` row groups x ``sq`` query tiles, row group fastest inside. ``(1, n_qt)`` is
  query tile fastest. ``decode_tile`` maps a tile index back to its tile with integer arithmetic only, as the kernel
  does. Tile ``t`` runs on block ``t % B`` as the ``t // B``-th tile of that block, so wave ``w`` holds tiles
  ``[w B, (w + 1) B)``. ``wave_size`` gives the blocks that the fence of a wave waits for.
* **The key bits.** ``key_bits`` packs a key mask, True for a key that may be attended (the meaning of
  ``flash_attention``, ``src/kernels/flash_attention.py:82``), into 32-bit words, one bit for each key.
* **The staged bias.** ``stage_bias`` writes ``float32(bias) / scale`` once for each node call, in slots of 128
  queries x 32 keys, 16 KiB each, with ``-inf`` for each key at or after ``N``. The kernel copies one slot for each
  chunk of 32 keys. The order of the values inside a slot follows the float32 accumulator of wgmma ``m64n32``
  (``SLOT_ORDER``), so each consumer thread reads its own values. The probe's dump of the accumulator's partition on
  the H100 confirms that order (``benchmarks/kernels/cute_sm90_probe.py``, the probe ``fragment``).
* **The key mask in the staged bias** (change A of phase 1, gate 21). ``stage_call`` tests once for each node call
  whether the key mask has rank 1 (``rank_one``). Then the staging writes ``MASKED`` in each column of a masked key,
  and each band passes one flag for each row (``row_flags``) in place of its key bits. Any other mask runs the key
  bits.
"""

from __future__ import annotations

import torch

from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_FENCE_STEPS,
    SM90_KEY_CHUNK,
    SM90_KEY_TILE,
    SM90_ORDER,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)


def tile_counts(n: int, band: int) -> tuple[int, int]:
    """The row groups and query tiles of one band: ``ceil(band / 3)`` and ``ceil(n / 128)``."""
    if n < 1 or band < 1:
        raise ValueError(f"tokens and band rows are positive, got {n} and {band}")
    return -(-band // SM90_ROW_GROUP), -(-n // SM90_QUERY_TILE)


def check_order(sr: int, sq: int) -> None:
    """A super-tile has at least one row group and one query tile."""
    if sr < 1 or sq < 1:
        raise ValueError(f"the order (sr, sq) takes positive integers, got ({sr}, {sq})")


def order_tiles(n_rg: int, n_qt: int, heads: int, sr: int, sq: int):
    """The tiles ``(head, row group, query tile)`` in the order of the schedule."""
    check_order(sr, sq)
    for head in range(heads):
        for r0 in range(0, n_rg, sr):
            for q0 in range(0, n_qt, sq):
                for qt in range(q0, min(q0 + sq, n_qt)):
                    for rg in range(r0, min(r0 + sr, n_rg)):
                        yield head, rg, qt


def decode_tile(t: int, n_rg: int, n_qt: int, sr: int, sq: int) -> tuple[int, int, int]:
    """Tile index ``t`` of ``order_tiles`` to ``(head, row group, query tile)``, by ``//``, ``%``, ``*``, ``+``, ``-``
    and one comparison, so the kernel's mirror is the same arithmetic. The row blocks before the last one hold ``sr``
    row groups, so a row block starts every ``sr * n_qt`` tiles. Inside a row block of ``rr`` row groups, a query
    block starts every ``rr * sq`` tiles, and the row group runs fastest."""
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


def wave_size(wave: int, tiles: int, blocks: int = SM90_BLOCKS) -> int:
    """The tiles of wave ``wave``, and so the blocks that arrive at its fence: ``blocks``, or fewer in the last."""
    if not 0 <= wave * blocks < tiles:
        raise ValueError(f"wave {wave} holds no tile of {tiles} on {blocks} blocks")
    return min(blocks, tiles - wave * blocks)


def block_tiles(block: int, tiles: int, blocks: int = SM90_BLOCKS) -> int:
    """The tiles of block ``block``, the kernel's ``mine``: the waves in which it arrives at a fence."""
    return (tiles - block + blocks - 1) // blocks


def arrive_step(n: int) -> int:
    """The key step at which a block arrives at its wave's fence, the kernel's ``arrive_step``: ``SM90_FENCE_STEPS``
    steps before the end of its tile, or its first step when the tile has fewer."""
    return max(-(-n // SM90_KEY_TILE) - SM90_FENCE_STEPS, 0)


def key_bits(key_mask: torch.Tensor) -> torch.Tensor:
    """A key mask ``[R, N]`` (True: the key may be attended) to ``[R, ceil(N / 32)]`` int32 words. Bit ``j % 32`` of
    word ``j // 32`` is key ``j``. The bits from ``N`` on are 0, so keys past the end count as masked. The words are
    built in int64: bit 31 makes an int32 word negative, so they wrap to int32 by subtraction, never by a cast."""
    if key_mask.dtype != torch.bool or key_mask.dim() != 2:
        raise ValueError(f"key_mask is a bool [R, N] tensor, got {key_mask.dtype} {tuple(key_mask.shape)}")
    rows, n = key_mask.shape
    words = -(-n // 32)
    bits = torch.zeros((rows, words * 32), dtype=torch.int64, device=key_mask.device)
    bits[:, :n] = key_mask.to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64, device=key_mask.device)
    packed = (bits.view(rows, words, 32) << shifts).sum(-1)
    return torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed).to(torch.int32)


def unpack_key_bits(bits: torch.Tensor, n: int) -> torch.Tensor:
    """The inverse of ``key_bits``: ``[R, ceil(N / 32)]`` int32 words to the ``[R, N]`` bool mask."""
    words = bits.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, dtype=torch.int64, device=bits.device)
    return ((words[..., None] >> shifts) & 1).flatten(-2)[:, :n].to(torch.bool)


# The order of one slot of the staged bias, which the probe's dump of the accumulator confirms. A slot is
# [8, 128, 4] float32: chunk c, consumer thread t, element e. Query q = 64 h2 + 16 w + 8 i + lr and key
# k = 8 j + 2 lc + kk of the slot, with t = 32 w + 4 lr + lc, c = 4 h2 + j and e = 2 i + kk: thread t's register
# 4 c + e of the two m64n32 accumulators of its warpgroup, so 32 consecutive threads read 16 consecutive bytes each.
SLOT_ORDER = "h, qt, kc, (h2, j), (w, lr, lc), (i, kk)"
SLOT_SHAPE = (8, 128, 4)
SLOT_FLOATS = 8 * 128 * 4    # 16 KiB of float32


def _tile_view(staged: torch.Tensor, qt: int) -> torch.Tensor:
    """Query tile ``qt`` of the staged bias as ``[H, 2, 4, 2, 8, n_kc, 4, 4, 2]``: (h, h2, w, i, lr) and
    (kc, j, lc, kk), so that ``.view(H, 128, n_kc * 32)`` of a contiguous tensor of that shape is (query, key). A
    strided view of the slots' memory, by the slot order. The queries of a tile are no strided axis of the slots, so
    the bias moves one query tile at a time."""
    heads, _, n_kc = staged.shape[:3]
    t9 = staged[:, qt].view(heads, n_kc, 2, 4, 4, 8, 4, 2, 2)    # h, kc, h2, j, w, lr, lc, i, kk
    return t9.permute(0, 2, 4, 7, 5, 1, 3, 6, 8)                   # h, h2, w, i, lr, kc, j, lc, kk


MASKED = -float(2 ** 30)    # a masked key's score: finite, so a fully masked row takes equal weights (gate 21)


def stage_bias(bias: torch.Tensor, scale: float, key_valid: torch.Tensor | None = None) -> torch.Tensor:
    """The float32 bias over the scale, once for each node call: ``bias [H, N, N]`` (query, key, any strides and
    float dtype) to ``[H, n_qt, n_kc, 8, 128, 4]`` float32, ``n_kc = 4 ceil(N / 128)`` chunks of 32 keys. Each value
    equals ``bias.float() / scale`` bit for bit. Keys at or after ``N`` hold ``-inf``, and queries at or after ``N``
    hold 0. With ``key_valid [N]`` (change A), each key before ``N`` that no row attends holds ``MASKED`` in every
    query before ``N``. One query tile at a time passes through a float32 buffer of ``H x 128 x n_kc 32``, so the call
    holds one staged bias and that buffer."""
    if bias.dim() != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"bias is [H, N, N], got {tuple(bias.shape)}")
    heads, n, _ = bias.shape
    if key_valid is not None and (key_valid.dtype != torch.bool or tuple(key_valid.shape) != (n,)):
        raise ValueError(f"key_valid is a bool [{n}] tensor, got {key_valid.dtype} {tuple(key_valid.shape)}")
    n_qt, n_kt = -(-n // SM90_QUERY_TILE), -(-n // SM90_KEY_TILE)
    n_kc = n_kt * SM90_KEY_TILE // SM90_KEY_CHUNK
    staged = torch.empty((heads, n_qt, n_kc, *SLOT_SHAPE), dtype=torch.float32, device=bias.device)
    tile = torch.empty((heads, SM90_QUERY_TILE, n_kc * SM90_KEY_CHUNK), dtype=torch.float32, device=bias.device)
    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        rows = min(SM90_QUERY_TILE, n - q0)
        tile[:, :rows, :n].copy_(bias[:, q0:q0 + rows]).div_(scale)
        if key_valid is not None:
            tile[:, :rows, :n].masked_fill_(~key_valid, MASKED)
        tile[:, :rows, n:] = float("-inf")
        tile[:, rows:] = 0.0
        _tile_view(staged, qt).copy_(tile.view(heads, 2, 4, 2, 8, n_kc, 4, 4, 2))
    return staged


def unstage_bias(staged: torch.Tensor, n: int) -> torch.Tensor:
    """The inverse of ``stage_bias``: ``[H, N, N]`` float32, the values before the slot order."""
    heads, n_qt, n_kc = staged.shape[:3]
    out = torch.empty((heads, n_qt * SM90_QUERY_TILE, n_kc * SM90_KEY_CHUNK), dtype=torch.float32,
                      device=staged.device)
    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        out[:, q0:q0 + SM90_QUERY_TILE].view(heads, 2, 4, 2, 8, n_kc, 4, 4, 2).copy_(_tile_view(staged, qt))
    return out[:, :n, :n].contiguous()


WAIT_BUDGET_NS = 10_000_000    # the replica's default wait budget, 10 ms of %globaltimer
BIAS_SLOTS, BIAS_SLOTS_H = 4, 5    # the bias ring's slots: one for each chunk of a key step, or 5 with change H


def barrier_names(slots: int = BIAS_SLOTS) -> tuple[str, ...]:
    """The mbarriers of the replica and of M2 in the order of their array (_triattn_sm90_cute.py): full and empty for
    each stage of Q, of K and V, then for each of the ``slots`` bias slots."""
    return tuple(f"{ring}[{s}]" for ring, count in (("Q_FULL", 2), ("Q_EMPTY", 2), ("KV_FULL", 2), ("KV_EMPTY", 2),
                                                    ("B_FULL", slots), ("B_EMPTY", slots))
                 for s in range(count))


# The test of the kernel module checks its offsets against these names
REPLICA_BARRIERS = barrier_names()
# A warpgroup's row of the replica's fails: the code of its first failed wait (fail_code), the time, the failing lane
# with its warp's active mask (lane + mask << 32), and the progress words (4 x 16 bits: the key steps that the producer
# and consumers 1 to 3 had finished). The producer's row adds the first split of a producer warp, seen at any probe
# site, with or without a failed wait: the active mask + site << 32 + key step << 40 (site 1 is SPLIT_SITES[0]), then
# the time.
FAIL_FIELDS = 6
REPLICA_WARPGROUPS = 4    # the producer's and the three consumers': row block * 4 + warpgroup of fails
# The producer's split probes in the order of its code: after the fence, then before each of its waits. The TMA
# copies have none: their probes made ptxas spill the 32-register producer
SPLIT_SITES = ("after the fence", "Q_EMPTY wait", "KV_EMPTY wait", "B_EMPTY[0] wait", "B_EMPTY[1] wait",
               "B_EMPTY[2] wait", "B_EMPTY[3] wait")
FENCE_SEMS = ("acq_rel", "relaxed")    # the kernel's fence 1, the design, and 2, a switch for tests
# The bits of the replica's diag argument. The design sets DIAG_LANE0_WAITS (the producer's work over its warps, each
# warp's waits on its lane 0) and DIAG_DRAIN (a block with a failed wait waits DRAIN_NS before it exits, so its copies
# in flight land). The other values are test switches of the fence's root-cause run: without DIAG_LANE0_WAITS, M1's
# producer, whose warp 0 does all of the producer's work and whose whole warp runs the waits, the earlier design (a
# split warp then misreads a parity); the whole fence warp, or M1's whole producer warp, runs the fence's wait; no
# drain
DIAG_LANE0_WAITS, DIAG_WARP_FENCE, DIAG_DRAIN = 1, 2, 4
# who runs the producer's waits: lane 0 of each of the design's warps, or the whole warp of M1's one producer warp
PRODUCER_WAITS = ("lane0", "warp")
FENCE_LOOPS = ("lane0", "warp")    # who runs the fence's wait: lane 0, or the whole warp that runs the fence


def replica_diag(producer_waits: str = "lane0", fence_loop: str = "lane0", drain: bool = True) -> int:
    """The replica's ``diag`` argument; the defaults give the design: the producer's work over its warps, each warp's
    waits on its lane 0, and the drain. ``producer_waits="warp"`` runs M1's producer of one warp, the earlier design."""
    if producer_waits not in PRODUCER_WAITS:
        raise ValueError(f"the producer's waits run on one of {PRODUCER_WAITS}, got {producer_waits!r}")
    if fence_loop not in FENCE_LOOPS:
        raise ValueError(f"the fence's wait runs on one of {FENCE_LOOPS}, got {fence_loop!r}")
    return ((DIAG_LANE0_WAITS if producer_waits == "lane0" else 0) | (DIAG_WARP_FENCE if fence_loop == "warp" else 0)
            | (DIAG_DRAIN if drain else 0))


def kernel_view(t: torch.Tensor) -> torch.Tensor:
    """A by-head view ``[band, H, N, D]`` (``src/ops/triangle.py:168-171``) as the kernel's ``[N, D, band, H]``."""
    return t.permute(2, 3, 0, 1)


def traffic_replica(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, staged: torch.Tensor, out: torch.Tensor, *,
                    order: tuple[int, int] = SM90_ORDER, fence: bool = True, fence_sem: str = "acq_rel",
                    step_cycles: int = 4483, record: bool = False, budget_ns: int = WAIT_BUDGET_NS,
                    producer_waits: str = "lane0", fence_loop: str = "lane0", drain: bool = True) -> dict:
    """M1, the traffic replica of step 1 (``_triattn_sm90_cute.Replica``): it moves the bytes of one band's call and
    does no math. ``q``, ``k``, ``v`` and ``out`` are the by-head views ``[band, H, N, 32]`` in BF16, ``staged`` is
    ``stage_bias``'s tensor. Each consumer spins ``step_cycles`` SM cycles for each key step, a quarter for each chunk
    of 32 keys: ClaudeKit's measured key step is 4,483 cycles at 4,096 tokens and 4,458 at 8,064. The fence loads and
    adds its counters with ``fence_sem``: "acq_rel", the design (acquire loads and a release add), or "relaxed", a
    switch for tests. Each mbarrier wait gives up after ``budget_ns`` of ``%globaltimer``. ``producer_waits``,
    ``fence_loop`` and ``drain`` choose the producer's mode (``replica_diag``). Their defaults run the design: the
    producer's work over its warps, each warp's waits on its lane 0, and a block with a failed wait drains before it
    exits. The other values are test switches of the fence's root-cause run. Returns the status flag (1 when a wait
    passed its budget), the first failed wait of each warpgroup of each block (``fails``, read by
    ``replica_failures``), the fence's timeouts, its counters, and with ``record`` the start of each tile in
    ``%globaltimer`` nanoseconds, ``[waves, blocks]`` (-1 where a block has no tile)."""
    if not torch.cuda.is_available() or q.device.type != "cuda":
        raise RuntimeError("the replica needs a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError(f"the replica needs sm_90a, got {torch.cuda.get_device_capability(q.device)}")
    band, heads, n, dims = q.shape
    if dims != 32 or any(t.dtype != torch.bfloat16 for t in (q, k, v, out)):
        raise NotImplementedError("step 1 takes BF16 q, k, v and out of head size 32 only")
    check_order(*order)
    if fence_sem not in FENCE_SEMS:
        raise ValueError(f"the fence's semantics are one of {FENCE_SEMS}, got {fence_sem!r}")
    if not isinstance(budget_ns, int) or budget_ns < 1:
        raise ValueError(f"the wait budget is a count of nanoseconds above 0, got {budget_ns!r}")
    diag = replica_diag(producer_waits, fence_loop, drain)
    split = producer_waits == "lane0"    # the producer is a build choice (Replica), and diag stays a run-time value
    import cuda.bindings.driver as cuda_driver
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_cute as cute_kernels  # imports cutlass only here

    n_rg, n_qt = tile_counts(n, band)
    tiles = heads * n_rg * n_qt
    waves = -(-tiles // SM90_BLOCKS)
    blocks = min(SM90_BLOCKS, tiles)
    dev = q.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
    starts = torch.full((waves * SM90_BLOCKS,), -1, dtype=torch.int64, device=dev)
    fails = torch.zeros((SM90_BLOCKS * REPLICA_WARPGROUPS, FAIL_FIELDS), dtype=torch.int64, device=dev)
    args = [from_dlpack(t, assumed_align=16) for t in (kernel_view(q), kernel_view(k), kernel_view(v),
                                                      kernel_view(out), staged.view(-1, SLOT_FLOATS))]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, starts, fails)]
    fence_arg = 1 + FENCE_SEMS.index(fence_sem) if fence else 0
    args += [n, band, n_rg, n_qt, tiles, order[0], order[1], fence_arg, step_cycles * SM90_KEY_CHUNK // SM90_KEY_TILE,
             int(record), budget_ns, diag, blocks]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    key = (split,) + tuple((tuple(t.shape), tuple(t.stride())) for t in (q, k, v, out, staged))
    compiled = _COMPILED.get(key)
    if compiled is None:
        import cutlass.cute as cute
        compiled = _COMPILED[key] = cute.compile(cute_kernels.Replica(split), *args, stream)
    compiled(*args, stream)
    status = (fails[:, 0] != 0).any().to(torch.int32).view(1)    # a failed wait always leaves its record
    return {"status": status, "fails": fails, "timeouts": timeouts, "counters": counters,
            "starts": starts.view(waves, SM90_BLOCKS) if record else None}


_COMPILED: dict = {}


def fail_field(slots: int = BIAS_SLOTS) -> int:
    """The barrier field of a failed wait's code: 16 indices for the 16 mbarriers of 4 bias slots, else 32, so the
    18 mbarriers of change H pack without a carry into the phase."""
    return 16 if len(barrier_names(slots)) <= 16 else 32


def fail_code(barrier: int, phase: int, warpgroup: int, tile: int, step: int, slots: int = BIAS_SLOTS) -> int:
    """A failed wait as the replica packs it in one int64, 0 meaning no failure, with ``F = fail_field(slots)``: 1 +
    2 ``barrier`` (the index into ``barrier_names(slots)``) + 2 F ``phase`` + 4 F ``warpgroup`` (0 the producer, 1 to
    3 the consumers) + 16 F ``tile`` (the block's own count, from 0) + 2**20 F ``step`` (the block's key step, from 0,
    over all its tiles). With 4 bias slots: 1 + 2 ``barrier`` + 32 ``phase`` + 64 ``warpgroup`` + 256 ``tile`` + 2**24
    ``step``."""
    field = fail_field(slots)
    if not (0 <= barrier < len(barrier_names(slots)) and phase in (0, 1) and 0 <= warpgroup < 4
            and 0 <= tile < 2 ** 16 and 0 <= step < 2 ** 62 // (2 ** 20 * field)):
        raise ValueError(f"no failed wait packs ({barrier}, {phase}, {warpgroup}, {tile}, {step})")
    return 1 + 2 * barrier + 2 * field * phase + 4 * field * warpgroup + 16 * field * tile + 2 ** 20 * field * step


def replica_splits(fails: torch.Tensor) -> dict[int, dict]:
    """The first split of each block's producer warp, from the producer's row of ``fails``: the probe site by name, the
    active mask of the lanes that reached it (hex), the block's key step, and the ``%globaltimer`` nanoseconds."""
    splits = {}
    for row, fields in enumerate(fails.cpu().tolist()):
        word, when = fields[4], fields[5]
        if row % REPLICA_WARPGROUPS or word == 0:
            continue
        site = (word >> 32) & 0xFF
        splits[row // REPLICA_WARPGROUPS] = {
            "site": SPLIT_SITES[site - 1] if 1 <= site <= len(SPLIT_SITES) else f"site {site}",
            "mask": f"{word & 0xFFFFFFFF:#010x}", "step": word >> 40, "at_ns": when}
    return splits


def replica_failures(fails: torch.Tensor, slots: int = BIAS_SLOTS) -> list[dict]:
    """The replica's ``fails`` ``[blocks x REPLICA_WARPGROUPS, FAIL_FIELDS]`` as one dict for each warpgroup with a
    failed wait, the earliest first: the block, the barrier by name, the phase (parity) it waited for, the warpgroup,
    the block's tile and key step, the ``%globaltimer`` nanoseconds at which it gave up, the lane that kept the record
    and its warp's active mask (hex), the progress words of the producer and consumers 1 to 3 then, and the block's
    first split (``replica_splits``, None without one). A warpgroup keeps its first failure only, so the earliest row
    is the first wait that failed in the call, and the rows after it may follow from it. ``slots`` is the build's
    bias slots, ``band_attention``'s ``bias_slots``, as the codes of change H pack in a wider field (``fail_code``)."""
    names, field = barrier_names(slots), fail_field(slots)
    splits = replica_splits(fails)
    rows = []
    for row, fields in enumerate(fails.cpu().tolist()):
        code, when, lanes, progress = fields[:4]
        if code == 0:
            continue
        code -= 1
        block = row // REPLICA_WARPGROUPS
        rows.append({"block": block, "barrier": names[(code // 2) % field], "phase": (code // (2 * field)) % 2,
                     "warpgroup": (code // (4 * field)) % 4, "tile": (code // (16 * field)) % 2 ** 16,
                     "step": code // (2 ** 20 * field),
                     "gave_up_ns": when, "lane": lanes & 0xFFFFFFFF, "mask": f"{(lanes >> 32) & 0xFFFFFFFF:#010x}",
                     "progress": [(progress >> (16 * w)) & 0xFFFF for w in range(REPLICA_WARPGROUPS)],
                     "split": splits.get(block)})
    return sorted(rows, key=lambda row: (row["gave_up_ns"], row["block"]))


def chunk_key_bits(key_mask: torch.Tensor) -> torch.Tensor:
    """``key_bits`` with 0 words after them up to the kernel's chunks: ``[R, 4 ceil(N / 128)]`` int32, one word for
    each chunk of 32 keys of each key step, so M2 reads a word for every chunk of its last key step."""
    bits = key_bits(key_mask)
    rows, n = key_mask.shape
    n_kc = SM90_KEY_TILE // SM90_KEY_CHUNK * -(-n // SM90_KEY_TILE)
    out = torch.zeros((rows, n_kc), dtype=torch.int32, device=key_mask.device)
    out[:, :bits.shape[1]] = bits
    return out


LOG2E = 1.4426950408889634    # log2(e): M2's softmax runs in base 2, with the scale times LOG2E
# M2's builds (_triattn_sm90_cute.Attention): the design, and the two rows of the producer-speed check (gate 21,
# decision rule 8): "feed", every copy without the consumers' math, and "math", the math without the copies after
# the block's first tile
M2_MODES = ("design", "feed", "math")
# The changes of phase 1 of M2's math (gate 21, "Phase 1 of M2's math"), each a switch that the build fixes
# (_triattn_sm90_cute.Attention), so one commit holds every build: "f", the cleanup; "a", the key mask in the staged
# bias; "b1", the lazy exact running max; "n8", the row sums against a tile of 8 ones in place of 16
M2_PHASE1_CHANGES = ("f", "a", "b1", "n8")
# The changes of phase 2 (gate 21, "Phase 2 of M2's math"), switches of the same kind: "w", each bias slot's release
# after the wait that ends its chunk's Q K^T; "pv", each chunk's P V in flight during the next chunk's softmax; "h", a
# fifth bias slot (bias_ring)
M2_PHASE2_CHANGES = ("w", "pv", "h")
# The changes of phase 3 (gate 21, "The changes of phase 3"): "pf", P V's finish in one test, one vote of a flag of the
# warp for each chunk in place of 4 votes. Its flag lives in change B1's branch and its test in change PV's finish
M2_PHASE3_CHANGES = ("pf",)
# "fd", a diagnostic: after a late fence wait, also count whether the wave was still short at the last poll, the blocks
# it was short by and the wait's nanoseconds (FENCE_DETAIL). The loop is unchanged. Never a speed candidate
M2_CHANGES = M2_PHASE1_CHANGES + M2_PHASE2_CHANGES + M2_PHASE3_CHANGES + ("rm", "fd", "tl", "d35")
FENCE_DEADLINE_TRIAL_NS = 35_000
FENCE_DETAIL = ("late_waits", "late_short_at_last_poll", "late_blocks_missing", "late_wait_ns")
# TL appends these planes to the existing tile-start storage. A wait code is 0 on time, else 1 + missing blocks.
FENCE_TIMELINE = ("signal_ns", "wait_start_ns", "wait_code")


def m2_changes(changes) -> tuple[str, ...]:
    """A build's changes in the order of M2_CHANGES, so two spellings of one build are one build. A name outside
    M2_CHANGES, a name twice or a bare string is refused, and so is change PF without changes B1 and PV, as no row runs
    such a build: PV holds the finish that PF tests, and the bits of PF rest on B1's votes."""
    if isinstance(changes, str):
        raise ValueError(f"M2's changes are a collection of names of {M2_CHANGES}, got the string {changes!r}")
    changes = tuple(changes)
    if any(c not in M2_CHANGES for c in changes) or len(set(changes)) != len(changes):
        raise ValueError(f"M2's changes are distinct names of {M2_CHANGES}, got {changes!r}")
    if "pf" in changes and not {"b1", "pv"} <= set(changes):
        raise ValueError(f"M2's change PF needs changes B1 and PV, got {changes!r}")
    if "rm" in changes and not {"b1", "pv"} <= set(changes):
        raise ValueError(f"M2's change RM needs changes B1 and PV, got {changes!r}")
    if "d35" in changes and {"tl", "rm"}.intersection(changes):
        raise ValueError("M2's change D35 cannot be combined with TL or RM")
    return tuple(c for c in M2_CHANGES if c in changes)


def bias_slots(changes) -> int:
    """The bias ring's slots of a build: BIAS_SLOTS_H with change H, else BIAS_SLOTS."""
    return BIAS_SLOTS_H if "h" in m2_changes(changes) else BIAS_SLOTS


def bias_ring(g: int, c: int, slots: int = BIAS_SLOTS) -> tuple[int, int]:
    """The ring slot and the phase of chunk ``c`` of a block's key step ``g``, counted over all its tiles: chunk ``j =
    4 g + c`` takes slot ``j mod slots`` at phase ``(j div slots) mod 2``, the parity of that slot's ``j div slots``-th
    fill. With 4 slots, slot ``c`` at phase ``g mod 2``, M2's ring. The kernel's ``bias_ring`` takes the same
    arithmetic, term for term, in the producer, the consumers and the feed and math builds."""
    j = g * (SM90_KEY_TILE // SM90_KEY_CHUNK) + c
    q = j // slots
    return j - q * slots, q % 2


# M2's shared memory (_triattn_sm90_cute.Attention, Storage): the mbarriers, the failure records and the progress
# words, then Q, K and V in 2 stages of 3 rows each of 128 x 32 BF16, the tile of ones and the bias ring. The H100
# gives a block at most 227 KiB (the CUDA C++ Programming Guide, compute capability 9.0)
SM90_BLOCK_SMEM = 232_448


def attention_smem_bytes(changes=()) -> int:
    """The bytes of M2's Storage for a build: each field at its alignment, 8 for the barriers and the records, 1,024
    for Q, K, V and the tile of ones, 128 for the bias ring, and the whole padded to 1,024, as CuTe DSL's struct is.
    215,040 for every build of phase 1, and 16 KiB more with change H. The probe's compile records the struct's own
    size for each build, so job C6a compares the two."""
    def align(x, a):
        return -(-x // a) * a

    changes = m2_changes(changes)
    slots, ones = bias_slots(changes), 8 if "n8" in changes else 16
    stage = SM90_QUERY_TILE * 32 * 2 * 2 * SM90_ROW_GROUP    # 2 stages of 3 rows of 128 x 32 BF16, 48 KiB
    off = 8 * len(barrier_names(slots)) + 8 * REPLICA_WARPGROUPS * FAIL_FIELDS + 8    # bars, fails and prog
    for size in (stage, stage, stage, ones * SM90_KEY_CHUNK * 2):    # Q, K, V and the ones
        off = align(off, 1024) + size
    off = align(off, 128) + 4 * SLOT_FLOATS * slots
    return align(off, 1024)


def rank_one(key_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Change A's test, once for each node call: ``(row_valid [R], key_valid [N])`` when the key mask ``[R, N]`` (True:
    the key may be attended) holds ``row_valid[r] & key_valid[k]`` in each entry, else None. ``row_valid`` is the rows
    that attend some key, ``key_valid`` the keys that some row attends. AF3 builds its pair masks so, as the outer
    product of a token mask (``src/models/af3/evoformer.py:79,310``). The test reads the whole mask once, with one
    sync of the host."""
    if key_mask.dtype != torch.bool or key_mask.dim() != 2:
        raise ValueError(f"key_mask is a bool [R, N] tensor, got {key_mask.dtype} {tuple(key_mask.shape)}")
    row_valid, key_valid = key_mask.any(dim=1), key_mask.any(dim=0)
    if torch.equal(key_mask, row_valid[:, None] & key_valid[None, :]):
        return row_valid, key_valid
    return None


def stage_call(bias: torch.Tensor, scale: float, key_mask: torch.Tensor, changes=()) -> dict:
    """M2's staging of one node call: ``staged``, the bias for ``band_attention``, and ``changes``, the changes that
    the call's bands run. With change A, a key mask ``[N, N]`` of rank 1 (``rank_one``, the whole mask of the node
    call, rows by keys) folds into the staged bias, and ``path`` is "fold". Any other mask leaves change A out, and
    ``path`` is "bits", today's key bits. Without change A the key mask is not read."""
    changes = m2_changes(changes)
    fold = rank_one(key_mask) if "a" in changes else None
    if fold is None:
        changes = tuple(c for c in changes if c != "a")
    return {"staged": stage_bias(bias, scale, None if fold is None else fold[1]), "changes": changes,
            "path": "fold" if fold is not None else "bits"}


def row_flags(key_mask: torch.Tensor) -> torch.Tensor:
    """Change A's flags of a band, in place of its key bits: ``[R, 1]`` int32, 1 for a row that attends some key, 0
    for a padded row, from the band's key mask ``[R, N]`` on its device, with no sync. For a mask of rank 1 these are
    ``row_valid`` of the band's rows."""
    if key_mask.dtype != torch.bool or key_mask.dim() != 2:
        raise ValueError(f"key_mask is a bool [R, N] tensor, got {key_mask.dtype} {tuple(key_mask.shape)}")
    return key_mask.any(dim=1).to(torch.int32)[:, None].contiguous()


def band_mask(key_mask: torch.Tensor, changes) -> torch.Tensor:
    """The mask argument of ``band_attention`` for one band of a node call that runs ``changes`` (``stage_call``): the
    row flags with change A, else the key bits of each chunk."""
    return row_flags(key_mask) if "a" in m2_changes(changes) else chunk_key_bits(key_mask)


def attention_key(mode: str, q_in_registers: bool, changes, debug: bool, tensors) -> tuple:
    """The key of one compiled build of M2 in ``_COMPILED``: its mode, its form of Q K^T, its changes, whether it writes
    the scores of a debug tile, and the shape and strides of each tensor argument. Two builds never share a key, so no
    row runs another row's kernel."""
    return (("attention", mode, q_in_registers, m2_changes(changes), debug)
            + tuple((tuple(t.shape), tuple(t.stride())) for t in tensors))


def band_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, staged: torch.Tensor, bits: torch.Tensor,
                   out: torch.Tensor, *, scale: float, mask_mode: str, order: tuple[int, int] = SM90_ORDER,
                   fence: bool = True, record: bool = False, budget_ns: int = WAIT_BUDGET_NS,
                   debug_tile: int | None = None, mode: str = "design", q_in_registers: bool = True,
                   changes: tuple[str, ...] = ()) -> dict:
    """M2, the full kernel of step 1 (``_triattn_sm90_cute.Attention``), on one band: ``out = softmax(scale q k^T +
    bias, masked) v`` for each pair row and head. ``q``, ``k``, ``v`` and ``out`` are the by-head views ``[band, H, N,
    32]`` in BF16, ``staged`` is ``stage_bias(bias, scale)`` with the same ``scale``, and ``bits`` is
    ``chunk_key_bits`` of the band's key mask. With change A, ``staged`` and ``bits`` come from ``stage_call`` and
    ``band_mask``: the mask folded into the staged bias, and one flag for each row. A masked key's score becomes
    -2^30, so a fully masked row takes equal weights over its N keys, as AF3's ``mask_mode="where"`` gives. The kernel
    implements that mode only. The producer, the fence, the wait budget and the records are those of
    ``traffic_replica``'s design. ``debug_tile``, a tile index of ``order_tiles``, makes each consumer write that
    tile's scores, ``bias / scale + q k^T`` before the mask, to ``scores [3, 128, 4 ceil(N / 128) 32]`` float32:
    consumer, query of the tile, key. With change A, the scores hold the folded mask, and a padded row's hold -2^30
    for each key before N. Returns the status flag, the first failed wait of each warpgroup of each block
    (``replica_failures`` reads them, with ``bias_slots``), the fence's timeouts and counters, the starts with
    ``record``, the scores with ``debug_tile``, ``mask_path``: "fold" with change A, else "bits", and ``bias_slots``,
    the slots of the build's bias ring (``bias_slots``). ``mode`` picks the build (M2_MODES): the
    design, or a row of the producer-speed check, whose output is no attention. The "math" build needs the fence off.
    ``q_in_registers=False`` is the SS switch: Q K^T reads Q from shared memory. ``changes`` names the build's
    changes of its build (M2_CHANGES), none by default. Change TL returns ``fence_timeline``, the three
    FENCE_TIMELINE planes [waves, blocks]. Unwritten entries are -1."""
    if mode not in M2_MODES:
        raise ValueError(f"M2's build is one of {M2_MODES}, got {mode!r}")
    changes = m2_changes(changes)
    timeline = "tl" in changes
    diag = replica_diag()
    if timeline and (mode != "design" or not fence or diag & DIAG_WARP_FENCE):
        raise ValueError("M2's fence timeline needs the design's lane-0 fence")
    if "d35" in changes and (mode != "design" or not fence or diag & DIAG_WARP_FENCE):
        raise ValueError("M2's change D35 needs the design's lane-0 fence")
    if mode == "math" and fence:
        raise ValueError("M2's math build runs without the fence: its loaders meet no fence after the first tile")
    if mask_mode != "where":
        raise NotImplementedError(f"M2 implements AF3's mask mode 'where' only, got {mask_mode!r}")
    if not torch.cuda.is_available() or q.device.type != "cuda":
        raise RuntimeError("M2 needs a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError(f"M2 needs sm_90a, got {torch.cuda.get_device_capability(q.device)}")
    band, heads, n, dims = q.shape
    if dims != 32 or any(t.dtype != torch.bfloat16 for t in (q, k, v, out)):
        raise NotImplementedError("step 1 takes BF16 q, k, v and out of head size 32 only")
    check_order(*order)
    n_kc = SM90_KEY_TILE // SM90_KEY_CHUNK * -(-n // SM90_KEY_TILE)
    words = 1 if "a" in changes else n_kc    # change A: one flag for each row (row_flags)
    if bits.dtype != torch.int32 or tuple(bits.shape) != (band, words):
        raise ValueError(f"bits are band_mask's [{band}, {words}] int32, got {bits.dtype} {tuple(bits.shape)}")
    if not isinstance(budget_ns, int) or budget_ns < 1:
        raise ValueError(f"the wait budget is a count of nanoseconds above 0, got {budget_ns!r}")
    n_rg, n_qt = tile_counts(n, band)
    tiles = heads * n_rg * n_qt
    if debug_tile is not None and not 0 <= debug_tile < tiles:
        raise ValueError(f"the debug tile is one of the band's {tiles} tiles, got {debug_tile}")
    import cuda.bindings.driver as cuda_driver
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_cute as cute_kernels  # imports cutlass only here

    waves = -(-tiles // SM90_BLOCKS)
    blocks = min(SM90_BLOCKS, tiles)
    dev = q.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    entries = waves * SM90_BLOCKS
    starts = torch.full((entries * (1 + len(FENCE_TIMELINE) if timeline else 1),), -1,
                        dtype=torch.int64, device=dev)
    fails = torch.zeros((SM90_BLOCKS * REPLICA_WARPGROUPS, FAIL_FIELDS), dtype=torch.int64, device=dev)
    detail = "fd" in changes
    timeouts = torch.zeros((len(FENCE_DETAIL) if detail else 1,), dtype=torch.int32, device=dev)
    # without the switch, a stand-in that the kernel never writes, so a debug build is a build of its own
    scores = (torch.full((SM90_ROW_GROUP, SM90_QUERY_TILE, n_kc * SM90_KEY_CHUNK), float("nan"), device=dev)
              if debug_tile is not None else torch.zeros((1, 1, 1), device=dev))
    tensors = (kernel_view(q), kernel_view(k), kernel_view(v), kernel_view(out), staged.view(-1, SLOT_FLOATS), bits,
               scores)
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, starts, fails)]
    fence_arg = 1 if fence else 0    # the design's acquire loads and release add
    args += [n, band, n_rg, n_qt, tiles, order[0], order[1], fence_arg, scale * LOG2E,
             -1 if debug_tile is None else debug_tile, int(record), budget_ns, diag, blocks]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    debug = debug_tile is not None
    key = attention_key(mode, q_in_registers, changes, debug, tensors)
    compiled = _COMPILED.get(key)
    if compiled is None:
        import cutlass.cute as cute
        compiled = _COMPILED[key] = cute.compile(cute_kernels.Attention(mode, q_in_registers, changes, debug), *args,
                                                 stream)
    compiled(*args, stream)
    status = (fails[:, 0] != 0).any().to(torch.int32).view(1)    # a failed wait always leaves its record
    # timeouts stays one count for every reader. Change FD's further counts come in fence_detail, FENCE_DETAIL order
    return {"status": status, "fails": fails, "timeouts": timeouts[:1], "counters": counters,
            "fence_detail": timeouts if detail else None,
            "fence_timeline": starts[entries:].view(len(FENCE_TIMELINE), waves, SM90_BLOCKS) if timeline else None,
            "starts": (starts[:entries] if timeline else starts).view(waves, SM90_BLOCKS) if record else None,
            "scores": scores if debug_tile is not None else None, "mask_path": "fold" if "a" in changes else "bits",
            "bias_slots": bias_slots(changes)}
