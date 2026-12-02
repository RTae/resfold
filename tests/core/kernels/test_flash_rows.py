"""The rows kernel of the flash attention: ``_flash_fwd_rows`` of ``src/kernels/_flash_triton.py`` (gate 39).

One program serves R consecutive batch entries, a row block, which share one bias tile. The decode ``_program_rows``
runs ``_program_tile``'s order over the row blocks. The CPU tests run the kernel's own decode as Python and check that
it covers every tile once, with only the last row block short. They load the launch with a stand-in Triton and check
its keywords and its refusals. The CUDA tests compare each variant of TRIANGLE_ATTENTION_TILES that runs the rows
kernel with today's kernel, alone and in both nodes of triangle attention in each model's conventions, one test for
each variant. The bit promise (decision 21 a, 2026-11-09 15:33) covers the lengths that are a multiple of 16, the only
lengths that AF3 runs: there a choosable variant gives today's bits. Elsewhere, and for TIMED_ONLY at every length, the
output keeps the rounding bound of ``test_launch_order.py`` (ROUNDING_STEPS). A variant that the card cannot launch
skips with the reason NO_LAUNCH. One more test reads the registers and the spills of each compiled variant
(``rows_kernel_registers.jsonl`` in the GPU test job's log folder or in pytest's base folder, the job's ``$DIR/tmp``),
and fails only when every choosable variant spills at a multiple of 16 or does not launch."""

import ast
import contextlib
import copy
import json
import math
import os
from pathlib import Path

import pytest
import torch

from src.kernels.constants import (
    ADDITIVE_MASK_VALUE,
    FLASH_BLOCK_K,
    QUERY_BLOCK_ROWS,
    TRIANGLE_ATTENTION_BATCH_GROUP,
    TRIANGLE_ATTENTION_TILE,
    TRIANGLE_ATTENTION_TILES,
    TRITON_DIVISIBILITY,
)
from tests.core.kernels.test_launch_order import (
    FLASH_TRITON,
    ROUNDING_STEPS,
    _cuda_inputs,
    _functions,
    _pair_case,
    assert_within_the_bound,
    bf16_steps,
    cuda,
    grouped_tile,
    load_with_stand_in,
    tile_run,
)

# The variants that run the rows kernel, by their names in TRIANGLE_ATTENTION_TILES
VARIANTS = {name: tile for name, tile in TRIANGLE_ATTENTION_TILES.items() if "rows" in tile}
# The variant with no bit claim, a timed comparison only that is never the card's tile (decision 22 a, 2026-11-09
# 15:33): on the H100 its compiled kernel adds the bias in a fused multiply-add, so its bits differ at every length. The
# others, CHOOSABLE, can be the card's tile. triattn_bench.py, triattn_job.sh and triattn_bundle.sh copy this list.
TIMED_ONLY = ("128x64s2w8",)
CHOOSABLE = tuple(name for name in VARIANTS if name not in TIMED_ONLY)


def bit_promise(variant, length):
    """Whether ``variant`` promises today's bits at ``length`` tokens: a choosable variant at a multiple of
    TRITON_DIVISIBILITY, the only lengths that AF3 runs (decision 21 a). Triton compiles another kernel at other
    lengths, which keeps a row's sum in another layout. Elsewhere the variant keeps the rounding bound."""
    return variant in CHOOSABLE and length % TRITON_DIVISIBILITY == 0


def test_the_bit_promise_holds_for_the_choosable_variants_at_multiples_of_16_only():
    assert set(TIMED_ONLY) < set(VARIANTS) and CHOOSABLE
    assert [bit_promise("128x64s2w8r2", n) for n in (1024, 1040, 1000, 1001)] == [True, True, False, False]
    assert not any(bit_promise("128x64s2w8", n) for n in (1024, 1040, 1000))
    assert not bit_promise(TRIANGLE_ATTENTION_TILE, 1024)   # today's tile is the reference, not a variant


def assert_todays(got, want, promise, where):
    """Today's bits where the variant promises them, else ROUNDING_STEPS BF16 steps of today's output at most."""
    if promise:
        assert torch.equal(got, want), where
    else:
        steps = bf16_steps(got, want)
        assert steps <= ROUNDING_STEPS, (*where, steps)


class _AsPython(ast.NodeTransformer):
    """Triton's integer operations as Python's: ``x.to(dtype)`` becomes ``x``, and ``tl.program_id(i)`` becomes
    ``PID[i]``, the program's place on the grid, which the caller sets. ``//`` and ``%`` agree on the integers of the
    decode, which are 0 or more."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            return node.func.value
        if isinstance(node.func, ast.Attribute) and node.func.attr == "program_id":
            return ast.Subscript(ast.Name("PID", ast.Load()), node.args[0], ast.Load())
        return node


def rows_decode():
    """The kernel's own ``_program_rows`` and ``_program_tile``, both orders, run as Python: (program ids, H, B, G, TQ,
    BLOCK_Q, R, GROUPED) -> (query block, first batch entry, count of entries, head)."""
    functions = _functions(FLASH_TRITON)
    namespace = {"tl": type("tl", (), dict(cdiv=staticmethod(lambda a, b: -(-a // b)), minimum=staticmethod(min),
                                            int64=None, constexpr=None))}
    for name in ("_program_tile", "_program_rows"):
        node = _AsPython().visit(copy.deepcopy(functions[name]))
        node.decorator_list = []
        exec(compile(ast.fix_missing_locations(ast.Module([node], [])), str(FLASH_TRITON), "exec"), namespace)

    def decode(pids, *args):
        namespace["PID"] = pids
        return namespace["_program_rows"](*args)

    return decode


def grid_of(heads, batch, tq, block_q, rows, grouped):
    """Each program's ids on the launch's grid: one axis in the grouped order, (query blocks, row blocks x heads) in
    today's."""
    blocks, nq = -(-batch // rows), -(-tq // block_q)
    if grouped:
        return [(pid,) for pid in range(heads * blocks * nq)]
    return [(q, bh) for bh in range(blocks * heads) for q in range(nq)]


# batch, heads, tokens, query block, rows, group: a 128-row band in rows of 3 (43 row blocks, the last of 2 entries,
# and a short last group of 3 row blocks), the tail band of 105 rows in rows of 2, and rows of 1, today's tiles
DECODE_SHAPES = {
    "band of 128 in rows of 3": (128, 4, 1001, 64, 3, 8),
    "tail band of 105 in rows of 2": (105, 4, 1000, 128, 2, 8),
    "band of 128 in rows of 1": (128, 4, 300, 128, 1, 8),
}


@pytest.mark.parametrize("grouped", [pytest.param(True, id="grouped"), pytest.param(False, id="today")])
@pytest.mark.parametrize("shape", list(DECODE_SHAPES))
def test_the_rows_decode_covers_every_tile_once_with_only_the_last_row_block_short(shape, grouped):
    batch, heads, tq, block_q, rows, group = DECODE_SHAPES[shape]
    decode, blocks, nq = rows_decode(), -(-batch // rows), -(-tq // block_q)
    programs = [decode(pids, heads, batch, group, tq, block_q, rows, grouped)
                for pids in grid_of(heads, batch, tq, block_q, rows, grouped)]
    tiles = [(q, b0 + r, h) for q, b0, count, h in programs for r in range(count)]
    assert len(set(tiles)) == len(tiles) == heads * batch * nq   # every tile once
    assert all(0 <= q < nq and 0 <= b < batch and 0 <= h < heads for q, b, h in tiles)
    short = {(b0, count) for _, b0, count, _ in programs if count != rows}
    last = batch - (blocks - 1) * rows
    assert all(b0 % rows == 0 for _, b0, _, _ in programs)
    assert short == ({((blocks - 1) * rows, last)} if last != rows else set())   # only the last row block is short
    if grouped:   # the order is _program_tile's grouped order over the row blocks
        mirror = [grouped_tile(pid, blocks, heads, nq, group) for pid in range(len(programs))]
        assert [(q, b0 // rows, h) for q, b0, _, h in programs] == mirror


def test_a_band_of_128_rows_in_rows_of_3_ends_in_one_program_of_2_entries_for_each_head_and_query_block():
    decode = rows_decode()
    programs = [decode((pid,), 4, 128, TRIANGLE_ATTENTION_BATCH_GROUP, 1001, 64, 3, True) for pid in range(4 * 43 * 16)]
    counts = {}
    for _, b0, count, _ in programs:
        counts[count] = counts.get(count, 0) + 1
    assert counts == {3: 4 * 42 * 16, 2: 4 * 16}
    assert {b0 for _, b0, count, _ in programs if count == 2} == {126}


# The launch, loaded with a stand-in Triton
def _cpu_case(batch=6, heads=2, length=8, dim=4, dtype=torch.bfloat16):
    q, k, v = (torch.zeros(batch, heads, length, dim, dtype=dtype) for _ in range(3))
    bias = torch.zeros(1, heads, length, length, dtype=dtype).expand(batch, -1, -1, -1)
    return q, k, v, bias, torch.ones(batch, length) > 0


def _cpu_launch(module, q, k, v, bias, mask, **keywords):
    return module.launch(q, k, v, bias, mask, 0.5, False, float(ADDITIVE_MASK_VALUE), keywords.pop("block_q", 4),
                         FLASH_BLOCK_K, **keywords)


@pytest.mark.parametrize(("batch", "rows", "group", "grid"), [
    pytest.param(6, 3, None, (2, 2 * 2), id="today-6-in-rows-of-3"),
    pytest.param(7, 2, 8, (2 * 4 * 2,), id="grouped-7-in-rows-of-2"),
    pytest.param(1, 3, 8, (2 * 1 * 2,), id="grouped-1-in-rows-of-3"),
])
def test_the_launch_runs_the_rows_kernel_on_row_blocks_with_the_bias_of_one_entry(monkeypatch, batch, rows, group,
                                                                                    grid):
    module = load_with_stand_in(monkeypatch)
    q, k, v, bias, mask = _cpu_case(batch=batch, length=8)
    if batch == 1:   # a one-row band: expand keeps the batch stride of a size-1 axis, and the launch takes it
        bias = bias[:1].clone()
        assert bias.stride(0) != 0
    _cpu_launch(module, q, k, v, bias, mask, block_q=4, rows=rows, batch_group=group)
    _cpu_launch(module, q, k, v, bias, mask, block_q=4, batch_group=group)
    (launch,), (today,) = module._flash_fwd_rows.launches, module._flash_fwd.launches
    (got_grid, args, kwargs) = launch
    assert got_grid == grid
    assert kwargs["R"] == rows and kwargs["BLOCK_Q"] == 4 and kwargs["GROUPED"] == (group is not None)
    # the rows kernel takes the bias's head, query and key strides, and no batch stride
    assert len(args) == len(today[1]) - 1 and args[6 + 12:6 + 15] == bias.stride()[1:]
    assert args[-2:] == (batch, group or 1)


@pytest.mark.parametrize(("change", "error", "fragment"), [
    pytest.param(dict(dtype=torch.float32), NotImplementedError, "16-bit", id="float32"),
    pytest.param(dict(bias="per entry"), NotImplementedError, "batch stride", id="bias-per-entry"),
    pytest.param(dict(bias=None), NotImplementedError, "bias", id="no-bias"),
    pytest.param(dict(rows=4), ValueError, "rows", id="rows-4"),
    pytest.param(dict(rows=True), ValueError, "rows", id="rows-true"),
])
def test_the_launch_refuses_what_the_rows_kernel_does_not_run(monkeypatch, change, error, fragment):
    module = load_with_stand_in(monkeypatch)
    q, k, v, bias, mask = _cpu_case(dtype=change.get("dtype", torch.bfloat16))
    if "bias" in change:
        bias = None if change["bias"] is None else bias.clone()
    with pytest.raises(error, match=fragment):
        _cpu_launch(module, q, k, v, bias, mask, rows=change.get("rows", 2))
    assert module._flash_fwd_rows.launches == [] and module._flash_fwd.launches == []


class _Recorder:
    """A stand-in for the Triton module of triton_launcher: it records the query block and the keywords of a launch."""

    def __init__(self):
        self.calls = []

    def launch(self, q, k, v, bias, key_mask, scale, additive, mask_value, block_q, block_k, **kwargs):
        self.calls.append(dict(kwargs, block_q=block_q))
        return torch.zeros_like(q)


def test_flash_attention_passes_the_rows_and_the_query_block_to_the_launch(monkeypatch):
    import src.kernels.flash_attention as flash

    recorder = _Recorder()
    monkeypatch.setattr(flash, "triton_launcher", lambda name, q: recorder)
    q, k, v, bias, mask = _cpu_case()
    flash.flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode="where", backend="triton")
    flash.flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode="where", backend="triton", block_q=128, rows=2)
    assert [(call["block_q"], call["rows"]) for call in recorder.calls] == [(QUERY_BLOCK_ROWS, None), (128, 2)]


# CUDA: each variant against today's kernel, bit for bit where it promises the bits. Each variant is its own test, and
# its id names the variant, so a variant that fails or does not launch on a card leaves the gate alone there, and the
# kernel job goes on with the rest (gate 39, rule 2, decision 21 a; triattn_bench.py left reads the ids).
REGISTERS = "rows_kernel_registers.jsonl"


def _registers_file(tmp_path_factory):
    """The register records: in the folder that SF_VALIDATE_ROOT names,
    else in pytest's base folder, the job's $DIR/tmp (triattn_job.sh, --basetemp)."""
    root = os.environ.get("SF_VALIDATE_ROOT")
    folder = Path(root) if root else tmp_path_factory.getbasetemp()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / REGISTERS


def _recording(launched):
    """A stand-in for launch_kernel that keeps each kernel and its compiled kernel, for the kernel's name, registers
    and spills."""

    def launch(kernel, grid, device, /, *args, **kwargs):
        with torch.cuda.device(device):
            launched.append((kernel, kernel[grid](*args, **kwargs)))

    return launch


def out_of_gate(records):
    """The variants that leave the gate on this card (gate 39, rule 2): each that spills in any case or order at a
    length that is a multiple of TRITON_DIVISIBILITY (decision 21 a), or that the card cannot launch. A record without
    its length stops the reading. triattn_bench.py's spill_left keeps a copy of this rule."""
    left = set()
    for record in records:
        counted = record["n_tokens"] % TRITON_DIVISIBILITY == 0   # KeyError for a record without its length
        if "error" in record or (counted and record["n_spills"]):
            left.add(record["variant"])
    return left


@pytest.mark.parametrize(("records", "left"), [
    pytest.param([dict(variant="a", n_tokens=1024, n_spills=0), dict(variant="a", n_tokens=1040, n_spills=4),
                  dict(variant="b", n_tokens=1024, n_spills=0)], {"b"}, id="one-spill"),
    pytest.param([dict(variant="a", n_tokens=1000, n_spills=12), dict(variant="a", n_tokens=1024, n_spills=0),
                  dict(variant="b", n_tokens=1024, n_spills=2)], {"a"}, id="a-spill-off-the-multiples-of-16"),
    pytest.param([dict(variant="a", n_tokens=1024, n_spills=0),
                  dict(variant="b", n_tokens=1000, error="out of resource: shared memory")], {"a"}, id="no-launch"),
    pytest.param([dict(variant="a", n_tokens=1024, n_spills=8),
                  dict(variant="b", n_tokens=1024, error="out of resource: shared memory")], set(),
                 id="every-variant-out"),
])
def test_a_variant_that_spills_at_a_multiple_of_16_or_does_not_launch_leaves_the_gate(records, left):
    assert {"a", "b"} - out_of_gate(records) == left
    with pytest.raises(KeyError):   # a record without its length
        out_of_gate([dict(variant="a", n_spills=0)])


# The reason of a bits test's skip when the card cannot launch a variant, such as for its shared memory. The stage
# cudatests of triattn_job.sh allows this skip (CUDA_SKIPS), so one such variant does not stop the job (gate 39, rule 2).
NO_LAUNCH = "the card cannot launch this variant: "


@contextlib.contextmanager
def skip_when_out_of_resources(variant, out_of_resources):
    """Skip the test with the reason NO_LAUNCH when the block raises ``out_of_resources``, Triton's OutOfResources in
    the CUDA tests. Any other error, such as a differing bit, fails the test."""
    try:
        yield
    except out_of_resources as error:
        pytest.skip(f"{NO_LAUNCH}{variant}: {' '.join(str(error).split())}")


class _OutOfResources(Exception):
    """A stand-in for Triton's OutOfResources, which the CPU tests cannot import."""


def test_a_variant_that_the_card_cannot_launch_skips_with_one_reason_and_a_differing_bit_still_fails():
    def outcome(error):   # the skip or the error that leaves the block, caught here so that no skip ends this test
        try:
            with skip_when_out_of_resources("128x64s2w8r3", _OutOfResources):
                raise error
        except (pytest.skip.Exception, AssertionError) as raised:
            return raised

    skipped = outcome(_OutOfResources("out of resource: shared memory, Required: 106496,\nHardware limit: 101376"))
    assert isinstance(skipped, pytest.skip.Exception), skipped
    assert skipped.msg.startswith(f"{NO_LAUNCH}128x64s2w8r3: ") and "\n" not in skipped.msg
    assert type(outcome(AssertionError("the bits differ"))) is AssertionError


def _today(module, q, k, v, bias, mask, *, additive, **keywords):
    """One launch of ``module``'s kernel with the flash step's arguments: today's tile, or the keywords of a variant."""
    tile = {"block_q": QUERY_BLOCK_ROWS, **keywords}
    return module.launch(q, k, v, bias, mask, 1.0 / math.sqrt(q.shape[-1]), additive, float(ADDITIVE_MASK_VALUE),
                         tile.pop("block_q"), FLASH_BLOCK_K, **tile)


# name: batch, heads, tokens, head size, mask mode: a full band, a tail band, the template's head size and OpenFold3's
# additive mask, at 1000 to 1040 tokens with masked keys and an entry whose keys are all masked. 1024 and 1040 are
# multiples of 16, where a choosable variant promises today's bits. 1000 is not, so there it keeps the rounding bound.
ROWS_CASES = {
    "band-1024": (128, 4, 1024, 32, "where"),
    "tail-band-1000": (37, 4, 1000, 32, "where"),
    "template-1040": (37, 4, 1040, 16, "where"),
    "additive-1000": (105, 4, 1000, 32, "additive"),
}


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case", list(ROWS_CASES))
def test_the_rows_kernel_gives_todays_bits_where_it_promises_them_and_the_bound_elsewhere(monkeypatch, case, variant):
    from triton.runtime.errors import OutOfResources

    from src.kernels import _flash_triton

    batch, heads, length, dim, mask_mode = ROWS_CASES[case]
    q, k, v, bias, mask = _cuda_inputs(batch, heads, length, dim, torch.bfloat16, True, seed=length + dim)
    additive = mask_mode == "additive"
    want = _today(_flash_triton, q, k, v, bias, mask, additive=additive)
    launched = []
    monkeypatch.setattr(_flash_triton, "launch_kernel", _recording(launched))
    with skip_when_out_of_resources(variant, OutOfResources):   # only the variant's launches may skip
        for group in (None, TRIANGLE_ATTENTION_BATCH_GROUP):
            got = [_today(_flash_triton, q, k, v, bias, mask, additive=additive, batch_group=group,
                          **VARIANTS[variant]) for _ in range(2)]
            assert torch.equal(got[1], got[0]), (case, variant, group)   # a repeat gives the same bits
            assert_todays(got[0], want, bit_promise(variant, length), (case, variant, group))
    assert [kernel for kernel, _ in launched] == [_flash_triton._flash_fwd_rows] * 4   # the rows kernel ran


@pytest.mark.cuda
@cuda
def test_some_choosable_variant_of_the_rows_kernel_spills_no_register(monkeypatch, tmp_path_factory):
    """Each variant in each case and order, launched once: its length, registers, spills and shared memory, or the
    launch's refusal, go to the record before any check. A variant that spills at a multiple of 16, or that this card
    cannot launch, leaves the gate on this card (gate 39, rule 2). So the check fails only when every choosable variant
    does."""
    from triton.runtime.errors import OutOfResources

    from src.kernels import _flash_triton

    launched, records = [], []
    monkeypatch.setattr(_flash_triton, "launch_kernel", _recording(launched))
    try:   # the records reach the file before any error or check
        for case, (batch, heads, length, dim, mask_mode) in ROWS_CASES.items():
            q, k, v, bias, mask = _cuda_inputs(batch, heads, length, dim, torch.bfloat16, True, seed=length + dim)
            for name, tile in VARIANTS.items():
                for group in (None, TRIANGLE_ATTENTION_BATCH_GROUP):
                    record = dict(variant=name, case=case, n_tokens=length, group=group,
                                  gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"))
                    before = len(launched)
                    try:
                        _today(_flash_triton, q, k, v, bias, mask, additive=mask_mode == "additive",
                               batch_group=group, **tile)
                    except OutOfResources as error:
                        records.append(dict(record, error=str(error)))
                        continue
                    # a launch that did not reach launch_kernel records None, which the check below refuses
                    compiled = launched[-1][1] if len(launched) > before else None
                    records.append(dict(record, n_regs=getattr(compiled, "n_regs", None),
                                        n_spills=getattr(compiled, "n_spills", None),
                                        shared=getattr(getattr(compiled, "metadata", None), "shared", None)))
    finally:
        with open(_registers_file(tmp_path_factory), "a") as out:
            out.writelines(json.dumps(record) + "\n" for record in records)
    ran = [record for record in records if "error" not in record]
    assert all(isinstance(record[key], int) for record in ran for key in ("n_regs", "n_spills")), ran   # the metadata
    assert set(CHOOSABLE) - out_of_gate(records), records   # a choosable variant launches with no spill at 1024, 1040


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize(("transpose", "n", "convention"), [
    pytest.param(False, 1024, "AF3", id="AF3-starting-1024"),
    pytest.param(True, 1040, "AF3", id="AF3-ending-1040"),
    pytest.param(True, 300, "OpenFold3", id="OpenFold3-ending-300"),
    pytest.param(False, 1001, "Boltz-2", id="Boltz-2-starting-1001"),
    pytest.param(True, 1001, "Boltz-2", id="Boltz-2-ending-1001"),
])
def test_the_rows_kernel_keeps_the_bits_or_the_bound_in_both_nodes_of_triangle_attention(monkeypatch, transpose, n,
                                                                                         convention, variant):
    from triton.runtime.errors import OutOfResources

    # Bands of 128 rows: 1024 tokens fill 8 bands, and 1040, 300 and 1001 tokens end with a tail band of 16, 44 and 105
    # rows. In rows of 3, a band of 128 rows ends in a row block of 2 entries, and the tail bands in one of 1, 2 and 3.
    # AF3 runs at multiples of 16 only, where a choosable variant promises today's bits. At 300 and 1001 it keeps the
    # bound.
    act, mask, w = _pair_case(n, torch.bfloat16, seed=n)
    today = tile_run(monkeypatch, act, mask, w, TRIANGLE_ATTENTION_TILE, transpose=transpose, convention=convention)
    assert not torch.equal(today[0], act)   # the call changed the grid, so the match is no empty check
    with skip_when_out_of_resources(variant, OutOfResources):   # only the variant's launches may skip
        runs = [tile_run(monkeypatch, act, mask, w, variant, transpose=transpose, convention=convention)
                for _ in range(2)]
    assert torch.equal(runs[1][0], runs[0][0]), (convention, variant)   # a repeat gives the same bits
    if bit_promise(variant, n):
        assert torch.equal(runs[0][0], today[0]), (convention, variant)
    else:
        assert_within_the_bound(monkeypatch, act, mask, w, runs[0], today, (convention, variant), transpose=transpose,
                                convention=convention)
    bands, tile = -(-n // 128), VARIANTS[variant]
    assert [call[:2] for call in today[1]] == [(None, None)] * bands
    assert [call[:2] for run in runs for call in run[1]] == [(tile["rows"], tile["block_q"])] * 2 * bands
