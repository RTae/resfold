"""Guards of the host parts of our Hopper triangle attention (src/kernels/triattn_sm90.py): the schedule's decode
gives each work tile once, in the order of super-tiles with the row group fastest; the fence waits for the right
number of blocks; the key bits keep every key and none past the end; the staged bias keeps each value bit for bit; a
failed wait of the replica decodes to its barrier. On an H100, M1 runs in processes of its own, and its checks
count processes. Each process of the control keeps its row, which names its kind of failure by an exact rule. M2,
the full kernel, runs each case of gate 21's jobs C4b and C4c in a process of its own: its O against the float32
reference within 1.25 times ours, the scores of one tile against torch in the RS and the SS form, and prediction P7's
bits."""

import importlib.util
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from src.kernels import triattn_sm90 as sm90
from src.kernels.constants import SM90_BLOCKS

# corners: a tail of 105 rows and of 1,001 tokens, a band of 37 rows, the profile lengths with full bands
SHAPES = [(1001, 105), (1001, 37), (4096, 128), (8064, 128)]


def expected_order(n_rg, n_qt, heads, sr, sq):
    """The order written another way: sort by head, row block, query block, query tile, then row group."""
    tiles = itertools.product(range(heads), range(n_rg), range(n_qt))
    return sorted(tiles, key=lambda t: (t[0], t[1] // sr, t[2] // sq, t[2], t[1]))


@pytest.mark.parametrize(("n", "band"), [*SHAPES, (3708, 128), (3708, 124), (1872, 128), (1872, 80)])
def test_the_decode_gives_each_tile_once_in_the_order_of_super_tiles(n, band):
    n_rg, n_qt = sm90.tile_counts(n, band)
    assert (n_rg, n_qt) == (-(-band // 3), -(-n // 128))
    for sr, sq in ((19, 6), (14, 8), (11, 10), (1, n_qt)):
        want = expected_order(n_rg, n_qt, 4, sr, sq)
        assert list(sm90.order_tiles(n_rg, n_qt, 4, sr, sq)) == want
        assert [sm90.decode_tile(t, n_rg, n_qt, sr, sq) for t in range(len(want))] == want


def test_query_tile_fastest_is_the_order_one_by_all():
    n_rg, n_qt = sm90.tile_counts(1001, 128)
    first = [sm90.decode_tile(t, n_rg, n_qt, 1, n_qt) for t in range(n_qt + 1)]
    assert first == [(0, 0, qt) for qt in range(n_qt)] + [(0, 1, 0)]


@pytest.mark.parametrize(("n", "band"), SHAPES)
def test_the_fence_of_each_wave_waits_for_its_own_blocks(n, band):
    tiles = 4 * sm90.tile_counts(n, band)[0] * sm90.tile_counts(n, band)[1]
    waves = -(-tiles // SM90_BLOCKS)
    sizes = [sm90.wave_size(w, tiles) for w in range(waves)]
    assert sum(sizes) == tiles and all(size == SM90_BLOCKS for size in sizes[:-1]) and 0 < sizes[-1] <= SM90_BLOCKS
    with pytest.raises(ValueError):
        sm90.wave_size(waves, tiles)


@pytest.mark.parametrize(("n", "band"), [(1001, 105), (1001, 128), (512, 37), (300, 3), (128, 3)])
def test_each_fence_waits_for_the_blocks_that_arrive_at_it(n, band):
    """The kernel's mirror: block b arrives at the fence of wave w when it holds a tile in that wave, so each wave's
    size counts those blocks, the short last wave too. Corners: the tail band (1,120 tiles, a last wave of 94), a full
    band (a last wave of 8), tiles of 4 key steps or fewer, whose blocks arrive at their first step, and fewer tiles
    than blocks."""
    n_rg, n_qt = sm90.tile_counts(n, band)
    tiles = 4 * n_rg * n_qt
    for w in range(-(-tiles // SM90_BLOCKS)):
        arrivals = sum(sm90.block_tiles(b, tiles) > w for b in range(min(SM90_BLOCKS, tiles)))
        assert arrivals == sm90.wave_size(w, tiles), (w, tiles)
    assert sum(sm90.block_tiles(b, tiles) for b in range(SM90_BLOCKS)) == tiles
    assert 0 <= sm90.arrive_step(n) < n_qt and (sm90.arrive_step(n) == 0) == (n_qt <= 4)


def int64(word):
    """A 64-bit word as the kernel's int64 holds it: two's complement, so bit 63 makes it negative."""
    return word - 2 ** 64 if word >= 2 ** 63 else word


def test_a_failed_wait_decodes_to_its_barrier_phase_warpgroup_tile_step_lane_mask_progress_and_split():
    fails = torch.zeros((SM90_BLOCKS * sm90.REPLICA_WARPGROUPS, sm90.FAIL_FIELDS), dtype=torch.int64)
    progress = 28 + (29 << 16) + (29 << 32) + (0xFFFF << 48)    # the producer's word, then consumers 1 to 3
    fails[7 * 4 + 3, :4] = torch.tensor([sm90.fail_code(sm90.REPLICA_BARRIERS.index("KV_FULL[1]"), 1, 3, 9, 77), 2_000,
                                         int64(31 + (0xFFFFFFFF << 32)), int64(progress)])
    fails[113 * 4, :4] = torch.tensor([sm90.fail_code(sm90.REPLICA_BARRIERS.index("B_EMPTY[3]"), 0, 0, 65_535, 2 ** 37),
                                       1_000, 5 + (0x7FFFFFFE << 32), 0])
    after_fence, b_empty_0 = (sm90.SPLIT_SITES.index(site) + 1 for site in ("after the fence", "B_EMPTY[0] wait"))
    fails[113 * 4, 4:] = torch.tensor([0xFFFFFFFE + (after_fence << 32) + (25 << 40), 900])
    fails[50 * 4, 4:] = torch.tensor([0x1 + (b_empty_0 << 32), 300])    # a split in a block without a failed wait
    split_113 = {"site": "after the fence", "mask": "0xfffffffe", "step": 25, "at_ns": 900}
    assert sm90.replica_failures(fails) == [
        {"block": 113, "barrier": "B_EMPTY[3]", "phase": 0, "warpgroup": 0, "tile": 65_535, "step": 2 ** 37,
         "gave_up_ns": 1_000, "lane": 5, "mask": "0x7ffffffe", "progress": [0, 0, 0, 0], "split": split_113},
        {"block": 7, "barrier": "KV_FULL[1]", "phase": 1, "warpgroup": 3, "tile": 9, "step": 77, "gave_up_ns": 2_000,
         "lane": 31, "mask": "0xffffffff", "progress": [28, 29, 29, 0xFFFF], "split": None}]
    assert sm90.replica_splits(fails) == {113: split_113, 50: {"site": "B_EMPTY[0] wait", "mask": "0x00000001",
                                                               "step": 0, "at_ns": 300}}
    assert len(sm90.REPLICA_BARRIERS) == 16 and sm90.replica_failures(torch.zeros_like(fails)) == []
    for bad in ((16, 0, 0, 0, 0), (0, 2, 0, 0, 0), (0, 0, 4, 0, 0), (0, 0, 0, 2 ** 16, 0), (0, 0, 0, 0, -1)):
        with pytest.raises(ValueError):
            sm90.fail_code(*bad)


def test_a_failed_wait_of_change_h_packs_its_18_barriers_without_a_carry_into_the_phase():
    """Change H (gate 21, B7c): 5 bias slots give 18 mbarriers, so barrier 16, B_EMPTY[3], would carry into the
    phase bit of a 4-bit field. Its codes take a field of 32, and the decoder of a build's slots reads each back."""
    names = sm90.barrier_names(sm90.BIAS_SLOTS_H)
    assert len(names) == 18 and names[8:13] == tuple(f"B_FULL[{s}]" for s in range(5))
    assert names[13:] == tuple(f"B_EMPTY[{s}]" for s in range(5)) and sm90.barrier_names() == sm90.REPLICA_BARRIERS
    assert (sm90.fail_field(), sm90.fail_field(sm90.BIAS_SLOTS_H)) == (16, 32)
    fails = torch.zeros((SM90_BLOCKS * sm90.REPLICA_WARPGROUPS, sm90.FAIL_FIELDS), dtype=torch.int64)
    cases = {9: ("B_EMPTY[4]", 1, 2, 65_535, 2 ** 36), 4: ("B_EMPTY[3]", 0, 0, 3, 20), 2: ("B_FULL[4]", 1, 1, 0, 7)}
    for block, (name, phase, warpgroup, tile, step) in cases.items():
        code = sm90.fail_code(names.index(name), phase, warpgroup, tile, step, sm90.BIAS_SLOTS_H)
        fails[block * 4 + warpgroup, :2] = torch.tensor([code, 1_000 + block])
    got = {r["block"]: (r["barrier"], r["phase"], r["warpgroup"], r["tile"], r["step"])
           for r in sm90.replica_failures(fails, sm90.BIAS_SLOTS_H)}
    assert got == cases
    with pytest.raises(ValueError):
        sm90.fail_code(16, 0, 0, 0, 0)    # B_EMPTY[3] of change H is no barrier of 4 slots
    with pytest.raises(ValueError):
        sm90.fail_code(0, 0, 0, 0, 2 ** 37, sm90.BIAS_SLOTS_H)    # the step's field is one bit shorter


def waits_done(completed, parity):
    """mbarrier.try_wait.parity: the phase of that parity has completed, so the barrier's current phase, its count
    of completed phases, has the other parity. A fresh barrier is in phase 0, and a wait for parity 1 passes."""
    return completed % 2 != parity


def play_ring(ring, slots, n_kt):
    """M2's bias ring over a block's two tiles of ``n_kt`` key steps by the rule ``ring(g, c, slots)``: the producer
    fills each slot after a wait for its empty barrier at the opposite parity, as far ahead as its waits let it, and
    the consumers wait for its full barrier at the phase, read it and free it, one chunk at a time. The second tile's
    key steps continue from n_kt, as in the producer and in the math build's ``arrive_bias``. Returns the first fault:
    a fill over a slot that no consumer has read, a read of another chunk's bias, or a wait that never ends."""
    chunks = [4 * g + c for g in range(2 * n_kt) for c in range(4)]
    full, empty, data, filled = [0] * slots, [0] * slots, [None] * slots, 0
    for read, j in enumerate(chunks):
        while filled < len(chunks):
            slot, phase = ring(chunks[filled] // 4, chunks[filled] % 4, slots)
            if not waits_done(empty[slot], phase ^ 1):
                break
            if data[slot] is not None:
                return f"chunk {chunks[filled]} fills slot {slot} over chunk {data[slot]}"
            data[slot], full[slot], filled = chunks[filled], full[slot] + 1, filled + 1
        slot, phase = ring(j // 4, j % 4, slots)
        if not waits_done(full[slot], phase):
            return f"chunk {j} waits for slot {slot} forever"
        if data[slot] != j:
            return f"chunk {j} reads the bias of chunk {data[slot]}"
        data[slot], empty[slot] = None, empty[slot] + 1
    return None


@pytest.mark.parametrize("n_kt", [7, 5])
def test_change_hs_ring_gives_each_chunk_its_own_slot_and_phase_over_two_tiles(n_kt):
    """Change H's rotation (gate 21, B7c): chunk j = 4 g + c of a block's key steps takes slot j mod 5 at phase
    (j div 5) mod 2. Over two tiles every wait ends at its own fill and each chunk reads its own bias, with the
    producer as far ahead as its waits let it. With 4 slots the rule is M2's: slot c at phase g mod 2. M2's rule on 5
    slots, a parity of g % 2, fails the same play. Key steps of 7 and 5 cover a count of chunks that 5 divides and
    one it does not."""
    for c in range(4):
        for g in range(6):
            assert sm90.bias_ring(g, c) == (c, g % 2)
    for slots in (sm90.BIAS_SLOTS, sm90.BIAS_SLOTS_H):
        assert play_ring(sm90.bias_ring, slots, n_kt) is None, slots
    assert play_ring(lambda g, c, slots: ((4 * g + c) % slots, g % 2), sm90.BIAS_SLOTS_H, n_kt) is not None


def test_a_block_of_change_h_fits_the_h100s_shared_memory_with_its_fifth_slot():
    """Change H (gate 21, B7c): M2's Storage takes 215,040 B in every build of phase 1, and change H adds one slot of
    16 KiB, 231,424 B of the H100's 232,448 B for a block."""
    phase1 = [(), ("f",), ("a",), ("b1",), ("f", "a", "b1"), ("f", "a", "b1", "n8")]
    assert {sm90.attention_smem_bytes(changes) for changes in phase1} == {215_040}
    with_h = sm90.attention_smem_bytes(("f", "a", "b1", "n8", "w", "h"))
    assert with_h == 215_040 + sm90.SLOT_FLOATS * 4 == 231_424 <= sm90.SM90_BLOCK_SMEM
    assert sm90.bias_slots(("h",)) == 5 and sm90.bias_slots(("f", "w")) == 4


def test_the_replicas_default_is_lane_0_waits_with_the_drain_and_unknown_switches_are_refused():
    assert sm90.replica_diag() == sm90.DIAG_LANE0_WAITS | sm90.DIAG_DRAIN    # the design
    assert sm90.replica_diag("warp", "lane0", False) == 0    # the earlier design, a test switch
    assert sm90.replica_diag("lane0", "warp", True) == sm90.DIAG_LANE0_WAITS | sm90.DIAG_WARP_FENCE | sm90.DIAG_DRAIN
    assert bin(sm90.replica_diag("lane0", "warp", True)).count("1") == 3    # three bits that do not overlap
    for bad in (("lanes", "lane0"), ("warp", "all")):
        with pytest.raises(ValueError):
            sm90.replica_diag(*bad)


@pytest.mark.skipif(importlib.util.find_spec("cutlass") is None, reason="needs CuTe DSL")
def test_the_kernels_barrier_offsets_follow_the_names_that_decode_a_failure():
    from src.kernels import _triattn_sm90_cute as kern
    for ring in ("Q_FULL", "Q_EMPTY", "KV_FULL", "KV_EMPTY", "B_FULL", "B_EMPTY"):
        assert sm90.REPLICA_BARRIERS.index(f"{ring}[0]") == getattr(kern, ring), ring
    assert len(sm90.REPLICA_BARRIERS) == kern.BARRIERS and kern.FAIL_FIELDS == sm90.FAIL_FIELDS
    assert kern.WARPGROUPS == sm90.REPLICA_WARPGROUPS
    assert sm90.SPLIT_SITES[kern.SITE_KV_WAIT - 1] == "KV_EMPTY wait"
    assert sm90.SPLIT_SITES[kern.SITE_B_WAIT + 3 - 1] == "B_EMPTY[3] wait"


@pytest.mark.parametrize("order", [(0, 6), (19, 0)])
def test_an_empty_super_tile_is_refused(order):
    with pytest.raises(ValueError):
        list(sm90.order_tiles(43, 8, 4, *order))


@pytest.mark.parametrize("n", [1001, 64])
def test_the_key_bits_keep_every_key_and_none_past_the_end(n):
    g = torch.Generator().manual_seed(0)
    mask = torch.rand((5, n), generator=g) < 0.7
    mask[0, 31] = True              # bit 31 makes a negative int32 word
    mask[1] = True                  # a row with every key
    mask[2] = False                 # a fully masked row
    bits = sm90.key_bits(mask)
    assert bits.dtype == torch.int32 and bits.shape == (5, -(-n // 32))
    assert torch.equal(sm90.unpack_key_bits(bits, n), mask)
    assert bits[0, 0] < 0
    assert torch.equal(sm90.unpack_key_bits(bits, bits.shape[1] * 32)[:, n:],
                       torch.zeros((5, bits.shape[1] * 32 - n), dtype=torch.bool))
    # M2 reads one word for each chunk of 32 keys of its last key step: the words past the end are 0
    chunks = sm90.chunk_key_bits(mask)
    assert chunks.shape == (5, 4 * -(-n // 128)) and torch.equal(chunks[:, :bits.shape[1]], bits)
    assert not chunks[:, bits.shape[1]:].any()


@pytest.mark.parametrize("n", [1001, 130])
def test_the_staged_bias_keeps_each_value_bit_for_bit(n):
    g = torch.Generator().manual_seed(0)
    bias = torch.randn((4, n, n), generator=g).to(torch.bfloat16)
    scale = 32 ** -0.5
    staged = sm90.stage_bias(bias, scale)
    n_qt, n_kc = -(-n // 128), 4 * -(-n // 128)
    assert staged.shape == (4, n_qt, n_kc, 8, 128, 4) and staged.dtype == torch.float32
    assert staged[0, 0, 0].numel() * 4 == 16384                 # one slot: 16 KiB
    assert torch.equal(sm90.unstage_bias(staged, n), bias.float() / scale)
    full = sm90.unstage_bias(staged, n_qt * 128)
    assert bool((full[:, :n, n:] == float("-inf")).all()) and bool((full[:, n:] == 0).all())
    # a transposed bias, as the ending node passes it (src/ops/triangle.py:184-185)
    assert torch.equal(sm90.unstage_bias(sm90.stage_bias(bias.transpose(-1, -2), scale), n),
                       bias.transpose(-1, -2).float() / scale)


def test_a_slot_holds_one_query_tile_and_one_chunk_of_keys():
    """Each slot holds the 128 queries of its query tile and the 32 keys of its chunk, whatever their order inside."""
    n = 256
    q = torch.arange(n, dtype=torch.float32)[:, None].expand(n, n)
    k = torch.arange(n, dtype=torch.float32)[None, :].expand(n, n)
    staged_q, staged_k = sm90.stage_bias(q[None], 1.0), sm90.stage_bias(k[None], 1.0)
    for qt, kc in ((0, 0), (1, 5), (1, 7)):
        assert sorted(set(staged_q[0, qt, kc].flatten().tolist())) == list(range(128 * qt, 128 * qt + 128))
        assert sorted(set(staged_k[0, qt, kc].flatten().tolist())) == list(range(32 * kc, 32 * kc + 32))


def test_the_kernels_refuse_tensors_off_a_cuda_device_and_the_host_side_imports_no_cutlass():
    q = torch.zeros((3, 4, 64, 32), dtype=torch.bfloat16)
    staged = sm90.stage_bias(torch.zeros((4, 64, 64)), 1.0)
    with pytest.raises(RuntimeError):
        sm90.traffic_replica(q, q, q, staged, q.clone())
    bits = sm90.chunk_key_bits(torch.ones((3, 64), dtype=torch.bool))
    with pytest.raises(RuntimeError):
        sm90.band_attention(q, q, q, staged, bits, q.clone(), scale=1.0, mask_mode="where")
    with pytest.raises(NotImplementedError):    # OpenFold3's additive mask is no mode of M2
        sm90.band_attention(q, q, q, staged, bits, q.clone(), scale=1.0, mask_mode="additive")
    with pytest.raises(ValueError):    # the math build's loaders meet no fence after the first tile: it would hang
        sm90.band_attention(q, q, q, staged, bits, q.clone(), scale=1.0, mask_mode="where", mode="math", fence=True)
    code = "import sys, src.kernels.triattn_sm90; sys.exit('cutlass' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def test_each_build_of_m2_compiles_under_a_key_of_its_own_and_unknown_changes_are_refused():
    """Gate 21's rows of phase 1 (B6a): M2 today, each change alone, F, A and B1 together, with n8 too, and the feed
    build with F. Phase 2 (B7a to B7c): phase 1's decision row with W, PV or H, with all three, the math build of
    that row and the feed build with F and H. Phase 3 (B8a, B8c): the kept build's math row, and change PF on the kept
    build with its math row. Each takes its own compile key, so no row runs another row's kernel (stop rules 12, 16 and
    20). One build spelt in another order is the same build. Change PF needs changes B1 and PV, and it takes no shared
    memory of its own."""
    q = torch.zeros((3, 4, 64, 32), dtype=torch.bfloat16)
    fab1_n8 = ("f", "a", "b1", "n8")
    rows = [("design", ()), ("design", ("f",)), ("design", ("a",)), ("design", ("b1",)),
            ("design", ("f", "a", "b1")), ("design", fab1_n8), ("feed", ("f",)), ("feed", ()),
            ("design", (*fab1_n8, "w")), ("design", (*fab1_n8, "pv")), ("design", (*fab1_n8, "h")),
            ("design", (*fab1_n8, "w", "pv", "h")), ("math", (*fab1_n8, "w", "pv", "h")), ("feed", ("f", "h")),
            ("math", (*fab1_n8, "pv")), ("design", (*fab1_n8, "pv", "pf")), ("math", (*fab1_n8, "pv", "pf")),
            ("design", (*fab1_n8, "pv", "rm"))]
    keys = {sm90.attention_key(mode, True, changes, debug, (q, q)) for mode, changes in rows for debug in (False, True)}
    assert len(keys) == 2 * len(rows)    # a build that writes the scores of a debug tile is a build of its own
    assert (sm90.attention_key("design", True, ("b1", "f"), False, (q,))
            == sm90.attention_key("design", True, ("f", "b1"), False, (q,)))
    assert sm90.m2_changes(("h", "pv", "w", *fab1_n8)) == (*fab1_n8, "w", "pv", "h")
    compatible = tuple(c for c in sm90.M2_CHANGES if c != "d35")
    assert sm90.m2_changes(reversed(compatible)) == compatible
    for bad in (("f", "f"), ("g",), "fa", ("pf",), ("b1", "pf"), ("pv", "pf")):
        with pytest.raises(ValueError):
            sm90.m2_changes(bad)
    assert sm90.m2_changes(("pf", "pv", "b1")) == ("b1", "pv", "pf")
    assert sm90.attention_smem_bytes((*fab1_n8, "pv", "pf")) == sm90.attention_smem_bytes((*fab1_n8, "pv"))
    assert sm90.bias_slots((*fab1_n8, "pv", "pf")) == sm90.BIAS_SLOTS
    staged = sm90.stage_bias(torch.zeros((4, 64, 64)), 1.0)
    bits = sm90.chunk_key_bits(torch.ones((3, 64), dtype=torch.bool))
    with pytest.raises(ValueError):    # refused before any device check
        sm90.band_attention(q, q, q, staged, bits, q.clone(), scale=1.0, mask_mode="where", changes=("c2",))


def af3_key_mask(n, padded=3, masked_key=None):
    """AF3's swapped key mask of one node call, [N, N]: the outer product of a token mask with the last tokens padded
    (src/models/af3/evoformer.py:79), transposed (src/ops/triangle.py:128-129), with ``masked_key`` masked in every
    row, as job C4c's tail cases do."""
    tokens = torch.ones(n, dtype=torch.bool)
    tokens[n - padded:] = False
    mask = (tokens[:, None] & tokens[None, :]).transpose(0, 1)
    if masked_key is not None:
        mask = mask.clone()
        mask[:, masked_key] = False
    return mask


def test_change_a_folds_only_a_key_mask_of_rank_1_and_any_other_runs_the_key_bits():
    """Change A (gate 21, B6c): the test of rank 1 reads the node call's whole key mask once. AF3's masks pass it,
    with key 200 masked too and with every token padded. One row that differs, as the chain mask of the pTM score
    would, fails it, and that call runs today's key bits: no change A, the bias staged as today."""
    for mask in (af3_key_mask(300), af3_key_mask(300, masked_key=200), torch.zeros((300, 300), dtype=torch.bool)):
        row_valid, key_valid = sm90.rank_one(mask)
        assert torch.equal(mask, row_valid[:, None] & key_valid[None, :])
    mask = af3_key_mask(300, masked_key=200)
    assert sm90.rank_one(mask)[1][200].item() is False and sm90.rank_one(mask)[0][299].item() is False
    odd = mask.clone()
    odd[5, 7] = False    # one row attends a key that the others attend, and it does not
    assert sm90.rank_one(odd) is None
    bias = torch.randn((4, 300, 300), generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    call = sm90.stage_call(bias, 32 ** -0.5, odd, ("f", "a", "b1"))
    assert call["changes"] == ("f", "b1") and call["path"] == "bits"
    assert torch.equal(call["staged"], sm90.stage_bias(bias, 32 ** -0.5))
    assert torch.equal(sm90.band_mask(odd[:128], call["changes"]), sm90.chunk_key_bits(odd[:128]))
    assert sm90.stage_call(bias, 32 ** -0.5, mask, ("a",))["path"] == "fold"
    assert sm90.stage_call(bias, 32 ** -0.5, odd, ("f",))["path"] == "bits"    # without A the mask is not read


@pytest.mark.parametrize("n", [1001, 130])
def test_the_folded_staging_keeps_every_value_off_the_masked_columns_and_minus_2_30_on_them(n):
    """Change A's staging against today's, bit for bit: each column of a key that some row attends keeps
    ``bias / scale``, each masked key before N holds -2^30 in every query before N, keys past N hold -inf and queries
    past N hold 0. A band passes one flag for each row, 0 for a padded row."""
    bias = torch.randn((4, n, n), generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    mask = af3_key_mask(n, masked_key=100)
    call = sm90.stage_call(bias, 32 ** -0.5, mask, ("a", "b1"))
    assert call["changes"] == ("a", "b1") and call["path"] == "fold"
    key_valid = sm90.rank_one(mask)[1]
    n_pad = 128 * -(-n // 128)
    today, folded = (sm90.unstage_bias(staged, n_pad) for staged in (sm90.stage_bias(bias, 32 ** -0.5), call["staged"]))
    assert torch.equal(folded[:, :, :n][:, :, key_valid], today[:, :, :n][:, :, key_valid])
    assert bool((folded[:, :n, :n][:, :, ~key_valid] == sm90.MASKED).all())
    assert torch.equal(folded[:, :, n:], today[:, :, n:]) and torch.equal(folded[:, n:], today[:, n:])
    flags = sm90.band_mask(mask[n - 37:], call["changes"])
    assert flags.dtype == torch.int32 and flags.shape == (37, 1)
    assert flags[:, 0].tolist() == [1] * 34 + [0] * 3


SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_sm90 = pytest.mark.skipif(not SM90 or importlib.util.find_spec("cutlass") is None,
                                reason="needs an sm_90a GPU and CuTe DSL")


PROBE = Path(__file__).resolve().parents[3] / "benchmarks" / "kernels" / "cute_sm90_probe.py"
sys.path.insert(0, str(PROBE.parent))
from cute_sm90_probe import control_kind, cuda_errors  # noqa: E402

REPLICA_PROCESSES = 20    # one-launch processes of the design for each band, with the fence
CONTROL_PROCESSES = 5    # at most, for each band, of the earlier design, which must fail at least once
CONTROL = ("--fence", "1", "--producer-waits", "warp", "--drain", "0")    # the earlier design, the control
CONTROL_ROWS = "control_processes.jsonl"    # in pytest's base folder: the job's $DIR/tmp (triattn_job.sh, --basetemp)
PROCESS_LIMIT_S = 40
def as_text(output):
    """A process's output as text: TimeoutExpired holds bytes or None on POSIX, even with text=True."""
    return output.decode(errors="replace") if isinstance(output, bytes) else output or ""


def probe_process(band, *options, calls=1):
    """One process of the probe's replica-case at 1,001 tokens and 400 cycles: its exit code (None after a hang of
    PROCESS_LIMIT_S), its seconds, its output, and its record, the last line of stdout that is a JSON object (None
    when it wrote none)."""
    command = [sys.executable, "-X", "faulthandler", str(PROBE), "replica-case", "--band", str(band), "--step-cycles",
               "400", "--calls", str(calls), *options]
    start = time.perf_counter()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=PROCESS_LIMIT_S, cwd=PROBE.parents[2])
        code, stdout, stderr = done.returncode, as_text(done.stdout), as_text(done.stderr)
    except subprocess.TimeoutExpired as hang:
        code, stdout, stderr = None, as_text(hang.stdout), as_text(hang.stderr)
    record = None
    lines = [line for line in stdout.splitlines() if line.startswith("{")]
    try:
        record = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:    # a line cut short by the end of the process
        pass
    return {"band": band, "options": list(options), "exit": code, "timed_out": code is None,
            "seconds": round(time.perf_counter() - start, 1), "stdout": stdout, "stderr": stderr,
            "record": record if isinstance(record, dict) else None}


def replica_process(band, *options, calls=1):
    """One process of the probe's replica-case at 1,001 tokens and 400 cycles: (passed, its record as text). A launch
    failure or a hang fails the process. The launches of one process are not independent (the first launch fails or
    the process passes, gate 21), so a check counts processes."""
    run = probe_process(band, *options, calls=calls)
    if run["timed_out"]:
        return False, f"band {band} {options}: no end within {PROCESS_LIMIT_S} s"
    record = run["record"] or {"stdout": run["stdout"][-3000:], "stderr": run["stderr"][-3000:]}
    return bool(record.get("passed")) and run["exit"] == 0, json.dumps(record, default=str)[:6000]


def control_process(rows, process, band):
    """Control process PROCESS on BAND: (passed, its summary line). It appends its row, one JSON line, to ROWS as soon
    as it ends: its exit code, whether it hung, its kind, the CUDA errors of its error output, its error text, its
    record when it wrote one, and the tails of its stderr and, without a record, of its stdout."""
    run = probe_process(band, *CONTROL)
    numbers, line = cuda_errors(run)
    kind = control_kind(run, numbers, line)
    error = None    # the CUDA error's line, else the first line of the record's error, else stderr's last line
    if kind != "pass":
        record_error = str((run["record"] or {}).get("error") or "").partition("\n")[0]
        stderr = [text.strip() for text in run["stderr"].splitlines() if text.strip()]
        error = (line or record_error or (stderr[-1] if stderr else ""))[:300] or None
    row = {"process": process, "band": band, "options": run["options"], "exit": run["exit"],
           "timed_out": run["timed_out"], "seconds": run["seconds"], "kind": kind, "cuda_errors": numbers,
           "error": error, "record": run["record"], "stderr_tail": run["stderr"][-3000:],
           "stdout_tail": None if run["record"] else run["stdout"][-3000:]}
    with rows.open("a") as out:
        out.write(json.dumps(row, default=str) + "\n")
    end = f"no end within {PROCESS_LIMIT_S} s" if run["timed_out"] else f"exit {run['exit']}, {run['seconds']} s"
    said = f"; {error[:200]}" if error else ""
    return kind == "pass", f"control process {process}, band {band}: {kind} ({end}){said}; row in {rows}"


@needs_sm90
def test_the_replica_with_the_fence_passes_every_process_and_the_earlier_design_still_fails_on_cuda(tmp_path_factory,
                                                                                                     capsys):
    """M1 at 1,001 tokens with the design's fence and producer (its work over its warps, lane-0 waits, the drain),
    REPLICA_PROCESSES processes of one launch for each band, band 105 and band 128 in turn: every process passes (no
    wait passes its budget, every entry of O is written, every wave's counter reaches its size, every tile records its
    start). The earlier design, M1's producer of one warp with warp waits and without the drain, runs beside them as a
    control, at most CONTROL_PROCESSES processes for each band, until one fails: if none fails, the fault did not show,
    and the clean processes prove nothing. The check stops at the first failed process of the design. Each control
    process, pass or fail, appends its row to CONTROL_ROWS in pytest's base folder (control_process) and prints its
    summary line past the capture, so the job's log names the kind of each control process on a pass too."""
    rows = tmp_path_factory.getbasetemp() / CONTROL_ROWS
    control, controls = None, 0
    for run in range(REPLICA_PROCESSES):
        for band in (105, 128):
            passed, record = replica_process(band, "--fence", "1")
            assert passed, f"the design failed its process {run + 1} at band {band}: {record}"
            if control is None and run < CONTROL_PROCESSES:
                controls += 1
                passed, summary = control_process(rows, controls, band)
                with capsys.disabled():
                    print(f"\n{summary}", flush=True)
                control = None if passed else summary
    assert control is not None, (f"the earlier design passed all {2 * CONTROL_PROCESSES} control processes: the fault "
                                 f"did not show, so this run cannot clear the design (rows in {rows})")


@needs_sm90
@pytest.mark.parametrize("band", [105, 128])
def test_the_replica_without_the_fence_ends_every_wait_and_writes_every_row_on_cuda(band):
    """M1 at 1,001 tokens without the fence, one process of 5 launches for each band: every launch passes, and every
    wave's counter stays 0."""
    passed, record = replica_process(band, "--fence", "0", calls=5)
    assert passed, record


def test_each_control_process_keeps_its_row_and_reads_as_one_kind(tmp_path, monkeypatch):
    """control_process on fake processes of the probe: each kind by its rule, error 719 by torch's message and by the
    driver's name, a tile and a step of 719 in a failed record that do not read as error 719, and a hang whose partial
    output is bytes. Each row keeps its exit, its kind and its record, each summary line stays one line that the job's
    count of passed and skipped tests does not read, and replica_process's verdict stays exit 0 with a passed record."""
    passed = {"passed": True, "calls": [{"passed": True, "status": 0}]}
    failed = {"passed": False, "calls": [{"passed": False, "failures": [{"barrier": "KV_FULL[1]", "tile": 719,
                                                                         "step": 719}]}]}

    def crashed(error):
        return {"passed": False, "error": error, "traceback": f"Traceback (most recent call last):\n{error}"}

    torch_719 = "RuntimeError: CUDA error: unspecified launch failure\nCUDA kernel errors might be reported later"
    cases = [    # (exit, None for a hang; the record; stderr; the kind)
        (0, passed, "", "pass"),
        (9, crashed(torch_719), "", "cuda-error-719"),
        (-6, None, "DSLCudaRuntimeError: CUDA_ERROR_LAUNCH_FAILED (error code: 719)\nFatal Python error: Aborted",
         "cuda-error-719"),
        (9, crashed("RuntimeError: CUDA error: an illegal memory access was encountered"), "", "cuda-error-700"),
        (9, crashed("DSLCudaRuntimeError: <unknown CUDA error code 999>"), "", "cuda-error-999"),
        (None, None, None, "timeout"),
        (9, failed, "", "wrong-record"),
        (-11, None, "Fatal Python error: Segmentation fault", "nonzero-exit"),
        (9, crashed("ValueError: the wait budget is a count of nanoseconds above 0"), "", "unclassified"),
        (9, crashed("RuntimeError: CUDA error: a fault that no form names"), "", "unclassified"),
        (-6, None, "CUDA error: unspecified launch failure\nCUDA_ERROR_ILLEGAL_ADDRESS", "unclassified")]

    def fake_run(command, outcome, timeout, **_):
        code, stdout, stderr = outcome
        if code is None:
            raise subprocess.TimeoutExpired(command, timeout, output=stdout.encode(), stderr=stderr)
        return subprocess.CompletedProcess(command, code, stdout, stderr)

    rows, summaries = tmp_path / CONTROL_ROWS, []
    for process, (code, record, stderr, kind) in enumerate(cases, 1):
        stdout = f"launch 1 {json.dumps({'status': 0})}\n" + (json.dumps(record) + "\n" if record else "")
        monkeypatch.setattr(subprocess, "run", lambda command, outcome=(code, stdout, stderr), **kw: fake_run(
            command, outcome, **kw))
        ok, summary = control_process(rows, process, 105)
        assert ok == (kind == "pass") == replica_process(105, *CONTROL)[0], kind
        summaries.append(summary)
    kept = [json.loads(line) for line in rows.read_text().splitlines()]
    assert [row["kind"] for row in kept] == [case[-1] for case in cases]
    assert [row["process"] for row in kept] == list(range(1, len(cases) + 1))
    assert kept[0]["record"] == passed and kept[6]["record"] == failed and kept[6]["cuda_errors"] == []
    assert kept[1]["cuda_errors"] == kept[2]["cuda_errors"] == [719] and "launch failure" in kept[1]["error"]
    assert kept[5]["exit"] is None and kept[5]["timed_out"] and "launch 1" in kept[5]["stdout_tail"]
    assert kept[7]["exit"] == -11 and kept[7]["record"] is None and "Segmentation" in kept[7]["error"]
    for summary, row in zip(summaries, kept):
        assert "\n" not in summary and row["kind"] in summary and str(rows) in summary
        assert not re.search(r"[0-9]+ (passed|failed|skipped|errors?)", summary) and not summary.startswith("SKIPPED")


ATTENTION_LIMIT_S = 300    # one case of M2: the imports, two compiles (M2's and our Triton kernel's), the reference
# C4b's band check (gate 21): 512 and 1,001 tokens, the first and the last band, both nodes, 4 heads of 32. The last
# band at 1,001 holds 105 rows. One more case masks key 200 in every row
OUTPUT_CASES = [(n, band, start, node, None) for n, bands in ((512, ((128, 0), (128, 384))),
                                                                (1001, ((128, 0), (105, 896))))
                for band, start in bands for node in ("start", "end")] + [(1001, 105, 896, "start", 200)]
# C4b's score check: the last tile of the band's last row group, with the key tail of 105 keys at 1,001 tokens, and
# a full band at 4,096, both nodes
SCORE_CASES = [(1001, 105, 896, node) for node in ("start", "end")] + [(4096, 128, 0, node) for node in ("start", "end")]


def attention_process(*options, limit=ATTENTION_LIMIT_S):
    """One process of the probe's attention-case (M2): its record with its exit code, or a record that names why the
    process wrote none."""
    command = [sys.executable, "-X", "faulthandler", str(PROBE), "attention-case", *options]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=limit, cwd=PROBE.parents[2])
    except subprocess.TimeoutExpired as hang:
        return {"passed": False, "error": f"no end within {limit} s",
                "stdout": as_text(hang.stdout)[-3000:], "stderr": as_text(hang.stderr)[-3000:]}
    lines = [line for line in as_text(done.stdout).splitlines() if line.startswith("{")]
    try:
        record = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:    # a line cut short by the end of the process
        record = None
    if not isinstance(record, dict):
        return {"passed": False, "exit": done.returncode, "stdout": as_text(done.stdout)[-3000:],
                "stderr": as_text(done.stderr)[-3000:]}
    return {**record, "exit": done.returncode}


@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node", "mask_key"), OUTPUT_CASES)
def test_m2_matches_the_float32_reference_within_ours_and_repeats_its_bits_on_cuda(n, band, start, node, mask_key):
    """M2's O on one band against reference_attention in float32 and against ours on the same BF16 inputs, with 3
    padded tokens and AF3's swapped key mask: its largest difference over the valid rows and queries at most 1.25
    times ours, every value finite, the padded rows too, two calls equal bit for bit and no failed wait."""
    options = ["--n", str(n), "--band", str(band), "--start", str(start), "--node", node]
    record = attention_process(*options, *(["--mask-key", str(mask_key)] if mask_key is not None else []))
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]


@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node"), SCORE_CASES)
def test_m2s_scores_of_one_tile_equal_torch_on_cuda(n, band, start, node):
    """The debug switch's scores of one tile, the staged bias plus q k^T, against torch's float32 result on the same
    BF16 inputs: bit for bit with small integers, within 1e-5 of the sizes of each score's terms with random ones."""
    record = attention_process("--n", str(n), "--band", str(band), "--start", str(start), "--node", node,
                               "--output", "0", "--scores", "1")
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]


@needs_sm90
@pytest.mark.parametrize("mode", ["feed", "math"])
def test_the_builds_of_m2s_speed_check_end_every_wait_on_cuda(mode):
    """The feed and math builds of job D1's rows at 1,001 tokens, two calls of one band: no wait passes its budget."""
    record = attention_process("--mode", mode)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]


# ------------------------------------------------------------------ job C4c (gate 21, "The checks of M2")

BITS_LIMIT_S = 600    # P7's case compiles M2 four times, and job C5b's case 6 to 10 times
# P7's bits: 1,001 and 4,096 tokens, both nodes, a band of 128 rows
BITS_CASES = [(n, node) for n in (1001, 4096) for node in ("start", "end")]
# The tails and the masks: the last band at 512 tokens (128 rows, so its last row group repeats a row) and a last band
# of 37 rows at 1,001 (the key tail, two repeated rows), with the padded rows and key 200 masked, both nodes
TAIL_CASES = [(n, band, start, node) for n, band, start in ((512, 128, 384), (1001, 37, 964))
              for node in ("start", "end")]


@needs_sm90
@pytest.mark.parametrize(("n", "node"), BITS_CASES)
def test_m2s_bits_stay_across_orders_the_fence_bands_and_stagings_on_cuda(n, node):
    """Prediction P7: one band's O stays the same, bit for bit, in a second call, in the orders (1, all) and
    (19, 6), without the fence, in bands of 64 and of 37 rows, and with the bias staged again. RS against SS is
    recorded only."""
    record = attention_process("--n", str(n), "--band", "128", "--node", node, "--bits", "1", limit=BITS_LIMIT_S)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]


# Job C5b (gate 21, decision rule 10): P7's 4 cases, the first band of 128 rows, and C4c's 4 tail cases with key 200
# masked. pytest -k same_bits_as_m2 runs these alone (triattn_job.sh, TRIATTN_PYTEST_K). Each case writes its record,
# with the row of each build, to attention_<n>_<band>_<start>_<node>.json in its tmp_path. In the job that is
# $DIR/tmp/test_each_build_of_phase_1_kee<i>/ (triattn_job.sh, --basetemp): pytest cuts the test's name to 30
# characters and numbers the folders in the order that the cases run, so the file's name names the case
PHASE1_CASES = [(n, 128, 0, node, None) for n, node in BITS_CASES] + [(*case, 200) for case in TAIL_CASES]


@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node", "mask_key"), PHASE1_CASES)
def test_each_build_of_phase_1_keeps_the_same_bits_as_m2_on_cuda(n, band, start, node, mask_key, tmp_path):
    """Stop rule 12 of gate 21: in one process, sm90-f, sm90-a, sm90-b1 and sm90-fab1 give sm90's O bit for bit, each
    staged its own way, with a kernel of its own and no failed wait. On P7's cases, sm90-fab1 also keeps its own bits
    in P7's variants. sm90-fab1-n8's bits are recorded, with the count of differing elements and their largest
    difference in BF16 ulps, in the case's file, which decision rule 10 and P30 read."""
    tag = f"{n}_{band}_{start}_{node}"
    options = ["--n", str(n), "--band", str(band), "--start", str(start), "--node", node, "--builds-bits", "1",
               "--out", str(tmp_path), "--tag", tag]
    if mask_key is not None:
        options += ["--mask-key", str(mask_key)]
    record = attention_process(*options, limit=BITS_LIMIT_S)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
    written = json.loads((tmp_path / f"attention_{tag}.json").read_text())
    assert written["builds"]["rows"] == record["builds"]["rows"], f"the rows of {tag} are not in {tmp_path}"


# Job C6b (gate 21, decision rule 11, stop rule 16): the 8 cases of job C5b for the builds of phase 2. pytest -k
# phase_2 runs these and the speed check's waits alone. Each case writes its record, with the row of each build, to
# attention_<n>_<band>_<start>_<node>.json in its tmp_path, as job C5b's cases do
@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node", "mask_key"), PHASE1_CASES)
def test_each_build_of_phase_2_keeps_m2s_bits_on_cuda(n, band, start, node, mask_key, tmp_path):
    """Stop rule 16 of gate 21: in one process, sm90-fab1-n8-w, -pv, -h and -wpvh give sm90's O bit for bit, each
    staged its own way, with a kernel of its own, the fold in every call and no failed wait. On P7's cases,
    sm90-fab1-n8-wpvh also keeps its own bits in P7's variants."""
    tag = f"{n}_{band}_{start}_{node}"
    options = ["--n", str(n), "--band", str(band), "--start", str(start), "--node", node, "--builds-bits", "2",
               "--out", str(tmp_path), "--tag", tag]
    if mask_key is not None:
        options += ["--mask-key", str(mask_key)]
    record = attention_process(*options, limit=BITS_LIMIT_S)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
    written = json.loads((tmp_path / f"attention_{tag}.json").read_text())
    assert written["builds"]["rows"] == record["builds"]["rows"], f"the rows of {tag} are not in {tmp_path}"


@needs_sm90
@pytest.mark.parametrize(("mode", "changes"), [("feed", "f,h"), ("math", "f,a,b1,n8,w,pv,h")])
def test_the_speed_check_builds_of_phase_2_end_every_wait_on_cuda(mode, changes):
    """Stop rule 16: the speed check's builds of decision rule 11, sm90-feed-fh and sm90-math-fab1-n8-wpvh, at 1,001
    tokens, two calls of one band: no wait passes its budget, as the feed and math builds take change H's ring."""
    record = attention_process("--mode", mode, "--changes", changes)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
    assert record["changes"] == changes.split(","), record


# Job C7c (gate 21, decision rule 12, stop rule 20): the 8 cases of job C5b for the builds of phase 3. pytest -k
# phase_3 runs these and the waits of the math row of phase 3 alone. Each case writes its record, with the row of each
# build, to attention_<n>_<band>_<start>_<node>.json in its tmp_path, as job C6b's cases do
@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node", "mask_key"), PHASE1_CASES)
def test_each_build_of_phase_3_keeps_m2s_bits_on_cuda(n, band, start, node, mask_key, tmp_path):
    """Stop rule 20 of gate 21: in one process, sm90-fab1-n8-pv-pf gives sm90's O bit for bit, staged its own way, with
    a kernel of its own, the fold in every call and no failed wait. On P7's cases, it also keeps its own bits in P7's
    variants. A difference is a fault: change PF runs the same multiplies on the same values in the same order."""
    tag = f"{n}_{band}_{start}_{node}"
    options = ["--n", str(n), "--band", str(band), "--start", str(start), "--node", node, "--builds-bits", "3",
               "--out", str(tmp_path), "--tag", tag]
    if mask_key is not None:
        options += ["--mask-key", str(mask_key)]
    record = attention_process(*options, limit=BITS_LIMIT_S)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
    written = json.loads((tmp_path / f"attention_{tag}.json").read_text())
    assert written["builds"]["rows"] == record["builds"]["rows"], f"the rows of {tag} are not in {tmp_path}"


@needs_sm90
def test_the_math_row_of_phase_3_ends_every_wait_on_cuda():
    """Stop rule 20: the math row of change PF, sm90-math-fab1-n8-pv-pf, at 1,001 tokens, two calls of one band: no
    wait passes its budget."""
    changes = "f,a,b1,n8,pv,pf"
    record = attention_process("--mode", "math", "--changes", changes)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
    assert record["changes"] == changes.split(","), record


# Job C7b (gate 21, phase 3): pytest -k kept_build runs this test alone, before job E5's rows
@needs_sm90
def test_the_math_row_of_the_kept_build_ends_every_wait_on_cuda():
    """Rule 8's math row of the kept build, sm90-math-fab1-n8-pv, at 1,001 tokens, two calls of one band: no wait passes
    its budget, as the math build keeps P V in flight without the bytes that the producer no longer copies."""
    changes = "f,a,b1,n8,pv"
    record = attention_process("--mode", "math", "--changes", changes)
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
    assert record["changes"] == changes.split(","), record


@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node"), TAIL_CASES)
def test_m2_keeps_the_tails_and_the_masks_within_ours_on_cuda(n, band, start, node):
    """The band check of job C4b on the tails: the last row group with its repeated rows, the key tail, the fully
    masked padded rows and key 200 masked in every row, both nodes."""
    record = attention_process("--n", str(n), "--band", str(band), "--start", str(start), "--node", node,
                               "--mask-key", "200")
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]


@needs_sm90
@pytest.mark.parametrize(("n", "band", "start", "node"), SCORE_CASES)
def test_m2s_scores_of_one_tile_in_the_ss_form_equal_torch_on_cuda(n, band, start, node):
    """The score check of job C4b with the SS switch (gate 21, B4c): Q K^T reads Q from shared memory."""
    record = attention_process("--n", str(n), "--band", str(band), "--start", str(start), "--node", node,
                               "--output", "0", "--scores", "1", "--q-source", "shared")
    assert record["passed"] and record["exit"] == 0, json.dumps(record, default=str)[:6000]
