"""The launch order of the flash kernel: today's order and the grouped order.

The grouped order (``batch_group``) changes only which program computes which tile: the head slowest, then groups of
G batch entries, then the query blocks, then the batch entries of the group (``_program_tile`` of
``src/kernels/_flash_triton.py``). The CPU tests run the kernel's own decode as Python and check that it covers every
tile once, and they load the launch with a stand-in Triton that records the grid and the arguments. Only the CUDA
tests hold the kernel to the frozen copy of today's kernel (``flash_kernel_frozen.py``). They compare outputs bit for
bit: the new code in both orders against the frozen kernel, and both nodes of triangle
attention, the new default and the control, in each model's conventions at two lengths with a tail band and masked
keys. A CUDA test also runs triangle attention with each other flash tile, against the default tile's flash outputs
under gate 39's rounding bound (``bf16_steps``, which a CPU test checks)."""

import ast
import copy
import gc
import importlib
import importlib.util
import math
import sys
import textwrap
import types
from types import SimpleNamespace

import pytest
import torch

import src.ops.triangle as triangle_ops
from src.kernels.constants import (
    ADDITIVE_MASK_VALUE,
    FLASH_BLOCK_K,
    FLASH_NUM_STAGES,
    FLASH_NUM_WARPS,
    QUERY_BLOCK_ROWS,
    RTX_4090_SHARED_MEMORY,
    TRIANGLE_ATTENTION_BATCH_GROUP,
    TRIANGLE_ATTENTION_TILE,
    TRIANGLE_ATTENTION_TILES,
)
from src.kernels.flash_attention import flash_attention
from src.ops.weights import TriangleAttentionWeights
from tests.conftest import REPO

FLASH_TRITON = REPO / "src" / "kernels" / "_flash_triton.py"
FROZEN = REPO / "tests" / "core" / "kernels" / "flash_kernel_frozen.py"


def _functions(path):
    tree = ast.parse(path.read_text())
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _order_switch():
    """The two branches of ``if GROUPED`` in ``_program_tile``: the grouped order's and today's."""
    (switch,) = [node for node in _functions(FLASH_TRITON)["_program_tile"].body if isinstance(node, ast.If)]
    assert ast.dump(switch.test) == ast.dump(ast.Name("GROUPED", ast.Load()))
    return switch.body, switch.orelse


class _AsPython(ast.NodeTransformer):
    """Triton's integer operations as Python's: ``x.to(dtype)`` becomes ``x``, and ``tl.program_id(0)`` becomes the
    argument ``program_id_0``. ``//`` and ``%`` agree on the integers of the decode, which are 0 or more."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            return node.func.value
        if ast.dump(node) == ast.dump(ast.parse("tl.program_id(0)", mode="eval").body):
            return ast.Name("program_id_0", ast.Load())
        assert not (isinstance(node.func, ast.Attribute) and node.func.attr == "program_id"), ast.unparse(node)
        return node


def kernel_decode():
    """The grouped branch of the kernel's own decode, run as Python: (pid, B, G, TQ, BLOCK_Q) -> (query block, batch
    entry, head)."""
    grouped, _ = _order_switch()
    body = "\n".join(ast.unparse(_AsPython().visit(copy.deepcopy(node))) for node in grouped)
    source = ("def decode(program_id_0, B, G, TQ, BLOCK_Q):\n" + textwrap.indent(body, "    ")
              + "\n    return pid_q, b, h\n")
    namespace = {"tl": SimpleNamespace(cdiv=lambda a, b: -(-a // b), minimum=min, int64=None)}
    exec(compile(source, str(FLASH_TRITON), "exec"), namespace)
    return namespace["decode"]


def grouped_tile(pid, batch, heads, blocks, group):
    """The hand-written mirror of the grouped order: (query block, batch entry, head) of the program ``pid``."""
    h, rest = divmod(pid, batch * blocks)
    first = rest // (group * blocks) * group
    size = min(batch - first, group)
    rest -= first * blocks
    return rest // size, first + rest % size, h


@pytest.mark.parametrize("shape", [
    pytest.param((128, 4, 8064, 64, 8), id="shape1"),
    pytest.param((105, 4, 1001, 64, 8), id="shape2"),
])
def test_the_kernels_grouped_decode_is_the_mirror_and_covers_every_tile_once(shape):
    batch, heads, tq, block_q, group = shape
    decode, blocks = kernel_decode(), -(-tq // block_q)
    tiles = [decode(pid, batch, group, tq, block_q) for pid in range(heads * batch * blocks)]
    assert tiles == [grouped_tile(pid, batch, heads, blocks, group) for pid in range(len(tiles))]
    assert all(0 <= q < blocks and 0 <= b < batch and 0 <= h < heads for q, b, h in tiles)
    assert len(set(tiles)) == len(tiles) == heads * batch * blocks


# The launch, loaded with a stand-in Triton, so it runs on a CPU without Triton
class _Kernel:
    """A stand-in for a ``triton.jit`` function: it records each launch."""

    def __init__(self, fn, options):
        self.fn, self.options, self.launches = fn, options, []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append((grid, args, kwargs))


@pytest.fixture
def launcher(monkeypatch):
    """``src/kernels/_flash_triton.py`` loaded with a stand-in Triton: its kernels record their launches."""
    return load_with_stand_in(monkeypatch)


def load_with_stand_in(monkeypatch):
    """``src/kernels/_flash_triton.py`` loaded with a stand-in Triton, for the fixture ``launcher`` of each module."""
    tl = types.ModuleType("triton.language")
    tl.constexpr = lambda value=None: value
    triton = types.ModuleType("triton")
    triton.language, triton.cdiv = tl, lambda a, b: -(-a // b)
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    triton.jit = lambda fn=None, **options: _Kernel(fn, options) if fn else (lambda f: _Kernel(f, options))
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    spec = importlib.util.spec_from_file_location("_flash_triton_stand_in", FLASH_TRITON)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cpu_inputs(batch, heads, length, dim):
    q, k, v = (torch.zeros(batch, heads, length, dim) for _ in range(3))
    return q, k, v, torch.zeros(1, heads, length, length).expand(batch, -1, -1, -1), torch.ones(batch, length) > 0


class _RecordingLauncher:
    """A stand-in for the Triton module of triton_launcher: it records the keywords of each launch."""

    def __init__(self):
        self.calls = []

    def launch(self, q, *args, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros_like(q)


def test_flash_attention_passes_the_launch_order_to_the_launch(monkeypatch):
    import src.kernels.flash_attention as flash

    recorder = _RecordingLauncher()
    monkeypatch.setattr(flash, "triton_launcher", lambda name, q: recorder)
    q, k, v, bias, mask = _cpu_inputs(2, 2, 8, 4)
    flash.flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode="where", backend="triton")
    flash.flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode="where", backend="triton", batch_group=8)
    assert [call["batch_group"] for call in recorder.calls] == [None, 8]


# CUDA: the bits of every order against the frozen kernel
_TRITON = importlib.util.find_spec("triton") is not None
cuda = pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()), reason="needs CUDA and Triton: the bits of "
                                                                               "the launch order show on a GPU only")


def _launch(module, q, k, v, bias, mask, *, additive, allow_tf32=False, out=None, **order):
    """One launch of ``module``'s kernel with the production tile and the flash step's arguments."""
    return module.launch(q, k, v, bias, mask, 1.0 / math.sqrt(q.shape[-1]), additive, float(ADDITIVE_MASK_VALUE),
                         QUERY_BLOCK_ROWS, FLASH_BLOCK_K, out=out, num_warps=FLASH_NUM_WARPS,
                         num_stages=FLASH_NUM_STAGES, allow_tf32=allow_tf32, **order)


# name: batch, heads, tokens, head size, dtype, mask mode, TF32, bias shared by the batch
KERNEL_CASES = {
    "triangle": (128, 4, 1024, 32, torch.bfloat16, "where", False, True),
    "tail band": (37, 4, 1000, 32, torch.bfloat16, "where", False, True),
    "template": (37, 4, 1040, 16, torch.bfloat16, "where", False, True),
    "triangle float32": (37, 4, 1000, 32, torch.float32, "where", False, True),
    "diffusion tf32": (5, 16, 1000, 48, torch.float32, "additive", True, True),
    "diffusion ieee": (5, 16, 1024, 48, torch.float32, "additive", False, True),
    "single": (1, 16, 1000, 24, torch.float32, "where", False, True),
    "bias per entry": (5, 4, 1000, 32, torch.bfloat16, "where", False, False),
}


def _cuda_inputs(batch, heads, length, dim, dtype, shared_bias, seed=0):
    """Strided q, k and v as triangle attention makes them (``src/ops/triangle.py:168-171``), a bias, and AF3's
    column-major key mask with random masked keys and one batch entry whose keys are all masked."""
    g = torch.Generator().manual_seed(seed)

    def by_head():
        return torch.randn(batch, length, heads, dim, generator=g).to("cuda", dtype).permute(0, 2, 1, 3)

    q, k, v = by_head(), by_head(), by_head()
    bias = torch.randn(1 if shared_bias else batch, heads, length, length, generator=g).to("cuda", dtype)
    mask = torch.rand(length, batch, generator=g) > 0.25
    mask[0] = True
    mask[:, -1] = False
    return q, k, v, bias.expand(batch, -1, -1, -1), mask.to("cuda").t()


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("case", [
    pytest.param("triangle", id="triangle"),
    pytest.param("tail band", id="tail band"),
    pytest.param("template", id="template"),
    pytest.param("triangle float32", id="triangle float32"),
    pytest.param("diffusion tf32", id="diffusion tf32"),
    pytest.param("diffusion ieee", id="diffusion ieee"),
])
def test_both_orders_give_the_frozen_kernels_bits(monkeypatch, case):
    from src.kernels import _flash_triton
    from tests.core.kernels import flash_kernel_frozen as frozen

    batch, heads, length, dim, dtype, mask_mode, tf32, shared_bias = KERNEL_CASES[case]
    q, k, v, bias, mask = _cuda_inputs(batch, heads, length, dim, dtype, shared_bias, seed=length + dim)
    assert not q.is_contiguous()
    assert batch == 1 or ((bias.stride(0) == 0) == shared_bias and not mask.is_contiguous())
    options = dict(additive=mask_mode == "additive", allow_tf32=tf32)
    want = _launch(frozen, q, k, v, bias, mask, **options)
    assert torch.equal(_launch(frozen, q, k, v, bias, mask, **options), want), "the frozen kernel is not deterministic"
    compiled = []

    def recording(kernel, grid, device, /, *args, **kwargs):
        with torch.cuda.device(device):
            compiled.append(kernel[grid](*args, **kwargs))

    monkeypatch.setattr(_flash_triton, "launch_kernel", recording)
    groups = (None, 1, 3, 4, 8, 16, 32, batch, batch + 3)   # every group of the sweep, a short batch and a long group
    for group in groups:
        for _ in range(2):   # each order twice: a repeat gives the same bits
            got = _launch(_flash_triton, q, k, v, bias, mask, batch_group=group, **options)
            assert torch.equal(got, want), (case, group)
    shared = {group: kernel.metadata.shared for group, kernel in zip(groups, compiled[::2])}
    assert all(size <= shared[None] for size in shared.values()), shared   # the grouped order adds no buffer
    if dtype == torch.float32:
        assert max(shared.values()) <= RTX_4090_SHARED_MEMORY, shared
    got = flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode=mask_mode, backend="triton",
                          allow_tf32=tf32, batch_group=TRIANGLE_ATTENTION_BATCH_GROUP)
    assert torch.equal(got, want)


def _pair_case(n, dtype, seed):
    """A pair grid of the trunk's 128 channels, a pair mask with masked keys and 3 padded tokens, and random weights
    of 4 heads of size 32, all on the GPU."""
    g = torch.Generator().manual_seed(seed)
    c, heads, dim = 128, 4, 32

    def matrix(rows, cols):
        return (torch.randn(rows, cols, generator=g) * 0.1).cuda()

    act = (torch.randn(n, n, c, generator=g) + 0.5).to("cuda", dtype)
    mask = (torch.rand(n, n, generator=g) > 0.2).float()
    mask.fill_diagonal_(1.0)
    mask[n - 3:], mask[:, n - 3:] = 0.0, 0.0
    w = TriangleAttentionWeights((1.0 + 0.1 * torch.randn(c, generator=g)).cuda(),
                                 (0.1 * torch.randn(c, generator=g)).cuda(), matrix(c, heads),
                                 q=matrix(c, heads * dim), k=matrix(c, heads * dim), v=matrix(c, heads * dim),
                                 gate=matrix(c, heads * dim), output=matrix(heads * dim, c), num_heads=heads)
    return act, mask.cuda(), w


def _frozen_flash(q, k, v, *, bias, key_mask, mask_mode, backend, out, batch_group):
    """The flash step of ``TriangleAttentionBands.update`` with the frozen kernel, which knows one order: it drops the
    keyword ``batch_group``."""
    from tests.core.kernels import flash_kernel_frozen as frozen

    assert backend == "triton"
    return _launch(frozen, q, k, v, bias, key_mask, additive=mask_mode == "additive", out=out)


# Each model's conventions of triangle attention (src/stacks/conventions.py): AF3's, OpenFold3 v0.5.0's, and those of
# Boltz-2 and OpenDDE, whose ending node reads the transposed bias (src/models/boltz2/trunk.py:57-58)
CONVENTIONS = {
    "AF3": dict(key_mask_swapped=True, bias_from_untransposed=True, mask_mode="where", fast_variance=True),
    "OpenFold3": dict(key_mask_swapped=False, bias_from_untransposed=True, mask_mode="additive", fast_variance=False),
    "Boltz-2": dict(key_mask_swapped=False, bias_from_untransposed=False, mask_mode="additive", fast_variance=False),
}


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize(("transpose", "n", "dtype", "convention"), [
    pytest.param(False, 300, torch.bfloat16, "AF3", id="AF3-starting-300"),
    pytest.param(True, 1001, torch.bfloat16, "AF3", id="AF3-ending-1001"),
    pytest.param(True, 300, torch.float32, "AF3", id="AF3-ending-300-float32"),
    pytest.param(True, 300, torch.float32, "OpenFold3", id="OpenFold3-ending-300-float32"),
    pytest.param(False, 1001, torch.bfloat16, "Boltz-2", id="Boltz-2-starting-1001"),
    pytest.param(True, 1001, torch.bfloat16, "Boltz-2", id="Boltz-2-ending-1001"),
    pytest.param(True, 300, torch.float32, "Boltz-2", id="Boltz-2-ending-300-float32"),
])
def test_both_nodes_of_triangle_attention_keep_the_bits_and_the_peaks(monkeypatch, n, dtype, transpose, convention):
    # Bands of 128 rows: 300 tokens end with a tail band of 44 rows, 1001 tokens with one of 105. Each peak is the call's
    # allocated peak above the memory before it. The default runs with no keyword, the switch as the module sets it.
    default = triangle_ops.attention_batch_group
    assert default == TRIANGLE_ATTENTION_BATCH_GROUP   # a leaked control would make the default's check an empty one
    act, mask, w = _pair_case(n, dtype, seed=n)
    # Every grid before the first call: a clone between the calls would take another free block before each call.
    grids = {name: act.clone() for name in ("frozen", "control", "grouped", "default")}
    peaks, steps = {}, {}

    def grouped_flash(*args, batch_group, **kwargs):   # the grouped order alone, on today's mask
        return flash_attention(*args, **kwargs, batch_group=TRIANGLE_ATTENTION_BATCH_GROUP)

    def spied(name, flash):
        def step(*args, key_mask, batch_group, **kwargs):
            steps.setdefault(name, set()).add((batch_group, key_mask.dtype))
            return flash(*args, key_mask=key_mask, batch_group=batch_group, **kwargs)

        return step

    for name, flash, switch in (("frozen", _frozen_flash, None), ("control", flash_attention, None),
                                ("grouped", grouped_flash, None), ("default", flash_attention, default)):
        monkeypatch.setattr(triangle_ops, "flash_attention", spied(name, flash))
        monkeypatch.setattr(triangle_ops, "attention_batch_group", switch)
        # PyTorch's default allocator counts a reused block whole when 1 MiB or less of it stays free (should_split in
        # c10/cuda/CUDACachingAllocator.cpp). Free what earlier tests left and give every free segment back, so that
        # each call starts from the same free blocks and two peaks differ only by the tensors of the code.
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        triangle_ops.triangle_attention(grids[name], mask, w, transpose=transpose, band_rows=128, backend="triton",
                                        **CONVENTIONS[convention])
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - base
    assert steps["default"] == {(TRIANGLE_ATTENTION_BATCH_GROUP, torch.uint8)}, steps
    assert steps["control"] == {(None, torch.bool)}, steps
    assert not torch.equal(grids["frozen"], act)   # the call changed the grid, so the match is no empty check
    for name in ("control", "grouped", "default"):
        assert torch.equal(grids[name], grids["frozen"]), name
    assert peaks["grouped"] == peaks["control"] > 0, peaks   # the grouped order keeps the peak to the byte
    # the band copies go. Only an unswapped mask adds one N x N byte copy, the column copy of the ending node
    assert peaks["default"] <= peaks["control"] + (0 if CONVENTIONS[convention]["key_mask_swapped"] else n * n), peaks


# Gate 39's bound for a flash tile without a bit promise (decision 21 a, 2026-11-09 15:33): each flash output differs
# from the default tile's by at most ROUNDING_STEPS BF16 steps, each step taken at the largest |output| of the default's
# vector, one query of one head. A row sum or a score that rounds in another order moves an output by far less than such
# a step. On the H100 the largest absolute difference of a flash output was 1.221e-4 or 2.441e-4 (gate 39, Check A),
# which recorded no difference in steps of its own vector. A wrong mask or bias moves an output by many steps.
ROUNDING_STEPS = 1


def bf16_steps(got, want):
    """The largest difference of ``got`` from ``want`` in BF16 steps, each step at the largest |``want``| of its vector
    on the last axis. A vector whose ``want`` is all zeros takes no difference, and a NaN gives NaN."""
    got, want = got.float(), want.float()
    top = want.abs().amax(dim=-1, keepdim=True)
    step = torch.ldexp(torch.ones_like(top), torch.frexp(top).exponent - 8)   # BF16 keeps 8 significant bits
    diff = (got - want).abs()
    return torch.where(diff == 0, 0.0, diff / torch.where(top > 0, step, 0.0)).max().item()


def test_the_bound_counts_bf16_steps_at_the_largest_output_of_each_vector():
    want = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]], dtype=torch.bfloat16)
    one = want.clone()
    one[0, 1] += 2 ** -7   # one step at 1.0, the vector's largest output, on an output of 0.5
    one[0, 2] = 2 ** -7
    assert bf16_steps(want, want) == 0 and bf16_steps(one, want) == ROUNDING_STEPS
    two = want.clone()
    two[0, 1] += 2 ** -6
    assert bf16_steps(two, want) == 2 * ROUNDING_STEPS
    tiny = want.clone()
    tiny[1, 0] = 2 ** -40   # a vector of zeros takes no difference
    assert bf16_steps(tiny, want) == math.inf
    assert math.isnan(bf16_steps(torch.full_like(want, math.nan), want))


def tile_run(monkeypatch, act, mask, w, tile, *, transpose, convention):
    """One call of triangle attention on a copy of ``act`` with the flash tile ``tile``: the grid, and the rows, the
    query block and a copy of the output of each flash call, in order."""
    calls = []

    def spied(*args, out, **kwargs):   # the real flash step, so that two spies never nest
        flash_attention(*args, out=out, **kwargs)
        calls.append((kwargs.get("rows"), kwargs.get("block_q"), out.clone()))

    monkeypatch.setattr(triangle_ops, "flash_attention", spied)
    monkeypatch.setattr(triangle_ops, "attention_tile", tile)
    grid = act.clone()
    triangle_ops.triangle_attention(grid, mask, w, transpose=transpose, band_rows=128, backend="triton",
                                    **CONVENTIONS[convention])
    torch.cuda.synchronize()
    return grid, calls


def replayed_grid(monkeypatch, act, mask, w, outputs, *, transpose, convention):
    """One call of triangle attention with the default tile, whose flash calls write ``outputs`` in order in place of
    the kernel. The grid of a tile equals it bit for bit when the tile changes the grid through its outputs alone."""
    taken = iter(outputs)

    def replay(*args, out, **kwargs):
        out.copy_(next(taken))

    monkeypatch.setattr(triangle_ops, "flash_attention", replay)
    monkeypatch.setattr(triangle_ops, "attention_tile", TRIANGLE_ATTENTION_TILE)
    grid = act.clone()
    triangle_ops.triangle_attention(grid, mask, w, transpose=transpose, band_rows=128, backend="triton",
                                    **CONVENTIONS[convention])
    torch.cuda.synchronize()
    assert next(taken, None) is None   # one output for each flash call
    return grid


def assert_within_the_bound(monkeypatch, act, mask, w, run, today, where, *, transpose, convention):
    """Gate 39's bound on the run ``run`` of a tile against ``today``, the default tile's (``tile_run``): each flash
    output within ROUNDING_STEPS of today's, and the grid changed through those outputs alone. The grid itself takes
    no tolerance, as its residual sum cancels near zero."""
    (grid, calls), (_, today_calls) = run, today
    assert len(calls) == len(today_calls) > 0, where
    steps = max(bf16_steps(call[2], want[2]) for call, want in zip(calls, today_calls))
    assert steps <= ROUNDING_STEPS, (where, steps)
    outputs = [call[2] for call in calls]
    assert torch.equal(replayed_grid(monkeypatch, act, mask, w, outputs, transpose=transpose, convention=convention),
                       grid), where


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("tile", [tile for tile in TRIANGLE_ATTENTION_TILES if tile != TRIANGLE_ATTENTION_TILE])
@pytest.mark.parametrize(("transpose", "n"), [pytest.param(False, 300, id="starting-300"),
                                              pytest.param(True, 1001, id="ending-1001")])
def test_the_other_flash_tile_runs_triangle_attention_in_bf16(monkeypatch, transpose, n, tile):
    # Each tile must launch inside the operation and keep gate 39's bound against the default tile at these lengths,
    # which are not a multiple of 16. No rule promises the default's bits here (src/ops/triangle.py, attention_tile).
    # One test for each tile, so the id of a failed test names its variant (triattn_bench.py left).
    act, mask, w = _pair_case(n, torch.bfloat16, seed=n)
    today = tile_run(monkeypatch, act, mask, w, TRIANGLE_ATTENTION_TILE, transpose=transpose, convention="AF3")
    assert not torch.equal(today[0], act)   # no empty check
    run = tile_run(monkeypatch, act, mask, w, tile, transpose=transpose, convention="AF3")
    assert_within_the_bound(monkeypatch, act, mask, w, run, today, tile, transpose=transpose, convention="AF3")
