"""Change PF of gate 21 keeps M2's bits: the source of ``softmax_chunk``, ``lazy_max_update`` and ``softmax_finish``
(src/kernels/_triattn_sm90_cute.py), run on the CPU with a warp's registers in tensors and the DSL's calls in stand-ins.
So these tests read the kernel's own statements, with no compile and no CUDA. One warp's threads hold their values as
the kernel's ``write_scores`` lays them out, a vote is one Python truth for the whole warp, and a stand-in of P V and
the row sums runs where the kernel issues them, so a lost or repeated multiply changes the bits. Only the job C7c of
the gate compares the GPU's bits. The places where PF could move a value, each with its guard here:

* a write of alpha without the flag, in change B1's branch or in the branch without it: both branches run here;
* a multiply that a warp misses or repeats, or alpha that stays after its multiplies: the bits of O and the row sums;
* P written only with the flag: the bits of P after each chunk;
* a flag or an alpha that stays set between chunks and tiles: read after each finish, and the tiles run in turn.
"""

import ast
import importlib.util
import sys
import types
from unittest import mock

import pytest
import torch

import src.kernels.constants  # noqa: F401    # imported here, so the stand-ins' patch of sys.modules keeps them
import src.kernels.triattn_sm90  # noqa: F401
from tests.conftest import REPO

sys.path.insert(0, str(REPO / "benchmarks" / "kernels"))
import triattn_sm90_emulate as emulate  # noqa: E402

KERNEL = REPO / "src" / "kernels" / "_triattn_sm90_cute.py"
THREADS, ONES_N, SCALE_LOG2 = 32, 8, 32 ** -0.5 * emulate.LOG2E
F32 = torch.float32


class Registers:
    """A register tensor of one warp: ``shape`` for each of its 32 threads, which read and write it together."""

    def __init__(self, shape, dtype=F32):
        self.values = torch.zeros((THREADS, *shape), dtype=dtype)

    def __getitem__(self, index):
        return self.values[(slice(None), *(index if isinstance(index, tuple) else (index,)))]

    def __setitem__(self, index, value):
        self.values[(slice(None), *(index if isinstance(index, tuple) else (index,)))] = value

    def fill(self, value):
        self.values[...] = value


class FlagThatStaysClear(Registers):
    """A fault: a flag that no write sets, as a path that writes alpha without it."""

    def __setitem__(self, index, value):
        pass


class AlphaThatStays(Registers):
    """A fault: an alpha_run that keeps its values after its multiplies, as a finish without its fill."""

    def fill(self, value):
        pass


class Votes:
    """The stand-in of ``cute.arch.vote_any_sync``: one truth for the warp, counted."""

    def __init__(self):
        self.count = 0

    def __call__(self, test):
        self.count += 1
        return bool(test.any())


class Float32:
    inf = float("inf")

    def __new__(cls, value):
        return torch.as_tensor(value, dtype=F32)


def stand_ins(votes):
    """The modules that the kernel's source imports, with the DSL's calls of its softmax in plain torch."""
    cutlass = mock.MagicMock(name="cutlass")
    cutlass.const_expr = bool
    cutlass.range_constexpr = range
    cutlass.Float32 = Float32
    cutlass.Int32 = lambda value: torch.as_tensor(value, dtype=torch.int32)
    cutlass.BFloat16 = lambda value: value.to(torch.bfloat16)
    cutlass.select_ = lambda test, a, b: torch.where(test, torch.as_tensor(a, dtype=F32), torch.as_tensor(b, dtype=F32))
    cute = cutlass.cute
    cute.jit = cute.kernel = lambda fn: fn
    cute.arch.vote_any_sync = votes
    cute.arch.fmax = torch.fmax
    # the 4 threads of a row: thread t holds row t // 4
    cute.arch.warp_reduction_max = lambda x, threads_in_group: (
        x.view(-1, threads_in_group).amax(1).repeat_interleave(threads_in_group))
    cute.math.exp2 = lambda x, fastmath: emulate._exp2(x)
    dsl = types.SimpleNamespace(T=mock.MagicMock(), dsl_user_op=lambda fn: fn)
    return {"cuda": mock.MagicMock(), "cuda.bindings": mock.MagicMock(), "cuda.bindings.driver": mock.MagicMock(),
            "cutlass": cutlass, "cutlass.cute": cute, "cutlass.cute.nvgpu": cute.nvgpu, "cutlass.utils": cutlass.utils,
            "cutlass.utils.hopper_helpers": cutlass.utils.hopper_helpers, "cutlass._mlir": cutlass._mlir,
            "cutlass._mlir.dialects": cutlass._mlir.dialects, "cutlass.cutlass_dsl": dsl}


@pytest.fixture(scope="module")
def kernel():
    """The kernel's source under the stand-ins, in a module of its own, so a real CuTe DSL stays as it is."""
    votes = Votes()
    with mock.patch.dict(sys.modules, stand_ins(votes)):
        spec = importlib.util.spec_from_file_location("triattn_sm90_cute_on_the_cpu", KERNEL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    module.votes = votes
    return module


def thread_scores(scores, w4, c):
    """The S of chunk ``c`` for warp ``w4`` from ``scores [128, keys]``: ``[threads, 16, 2, 1]``, as ``write_scores``
    reads a thread's values: value v of half h2 at query 64 h2 + 16 w4 + 8 ((v // 2) % 2) + lr and key 32 c + 8 (v // 4)
    + 2 lc + v % 2 of the thread's lr and lc."""
    t, v, h2 = torch.meshgrid(torch.arange(THREADS), torch.arange(16), torch.arange(2), indexing="ij")
    query = 64 * h2 + 16 * w4 + 8 * ((v // 2) % 2) + t // 4
    key = 32 * c + 8 * (v // 4) + 2 * (t % 4) + v % 2
    return scores[query, key][..., None]


def p_v(acc_o, acc_l, p):
    """The stand-in of P V and the row sums of one chunk: each row's O and sums add its P, so the order of the
    multiplies and of P's writes shows in the bits, as in the wgmma."""
    for v in range(16):
        for h2 in range(2):
            acc_o[v, h2, 0] = acc_o[v, h2, 0] + p[v % 8, h2, v // 8].float() * (1 + v)
    for v in range(ONES_N // 2):
        for h2 in range(2):
            row = sum(p[u, h2, kb].float() for u in range(8) for kb in range(2) if (u // 2) % 2 == (v // 2) % 2)
            acc_l[v, h2, 0] = acc_l[v, h2, 0] + row


def warp_run(kernel, tiles, w4, *, one_test, lazy_max=True, alpha_cls=Registers, flag_cls=Registers):
    """Warp ``w4`` over ``tiles``, each ``[128, keys]`` scores of one tile, in the order of ``consume`` with change PV:
    Q K^T done, the chunk's softmax, the wait that ends P V of the chunk before, then the finish. With ``one_test``,
    change PF, set once before the first tile. Returns each tile's O and row sums, P after each chunk, the votes of each
    finish, the chunks with the flag set, and whether alpha and the flag were clear after each finish."""
    acc_s, acc_o, acc_l = Registers((16, 2, 1)), Registers((16, 2, 1)), Registers((ONES_N // 2, 2, 1))
    p = Registers((8, 2, 2), torch.bfloat16)
    m_run, neg_run, alpha_run = Registers((4,)), Registers((4,)) if lazy_max else None, alpha_cls((4,))
    grew = None
    if one_test:
        grew = flag_cls((1,), torch.int32)
        alpha_run.values[...] = 1.0
        grew.values[...] = 0
    rec = {"sums": [], "o": [], "p": [], "finish_votes": [], "flagged": 0, "clear": True}
    for scores in tiles:
        acc_o.fill(0.0)
        acc_l.fill(0.0)
        m_run.fill(-float("inf"))
        if lazy_max:
            neg_run.fill(0.0)
        for c in range(scores.shape[1] // 32):
            acc_s.values = thread_scores(scores, w4, c)
            kernel.softmax_chunk(acc_s, p, acc_o, acc_l, m_run, None, None, SCALE_LOG2, ONES_N, lazy_max, neg_run,
                                 True, alpha_run, grew)
            if c > 0:
                p_v(acc_o, acc_l, p)
            rec["flagged"] += int(one_test and bool(grew.values.any()))
            before = kernel.votes.count
            kernel.softmax_finish(acc_s, p, acc_o, acc_l, alpha_run, ONES_N, grew)
            rec["finish_votes"].append(kernel.votes.count - before)
            rec["p"].append(p.values.clone())
            if one_test:
                rec["clear"] = rec["clear"] and bool((alpha_run.values == 1.0).all() and (grew.values == 0).all())
        p_v(acc_o, acc_l, p)
        rec["o"].append(acc_o.values.clone())
        rec["sums"].append(acc_l.values.clone())
    return rec


def same_bits(a, b):
    return all(torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(a, b))


def case_scores(n, start=0):
    """The arguments of ``m2`` for one row of the probe's seeded case, and its S ``[H, N, keys]``: row 0 attends its
    keys but the 3 padded ones, and the last row is padded, so -2^30 fills it."""
    q, k, v, bias, key_mask = emulate.inputs(n, 1, start, "start", None, 0)
    args = (q.float(), k.float(), v.float(), bias.float(), key_mask, emulate.DIMS ** -0.5)
    return args, emulate.scores(q.float(), k.float(), bias.float(), key_mask, emulate.DIMS ** -0.5)[0]


def tiles_of(head_scores):
    """``[N, keys]`` by tile of 128 queries."""
    return [head_scores[qt:qt + 128] for qt in range(0, head_scores.shape[0], 128)]


@pytest.mark.parametrize("start", [0, 511], ids=["a valid row", "a padded row"])
@pytest.mark.parametrize("lazy_max", [True, False], ids=["with B1", "without B1"])
def test_change_pf_keeps_the_bits_of_o_the_row_sums_and_p_in_the_kernels_own_source(kernel, lazy_max, start):
    """Both branches that write alpha set the flag, so a warp without it runs no multiply and loses none. O, the row
    sums and P after each chunk keep the bits of change PV alone, over tiles in turn with one set of change PF's state,
    from the running max of -inf, past the masked keys. After each finish alpha holds 1 and the flag is clear. A finish
    takes one vote without the flag and five with it, in place of four."""
    tiles = tiles_of(case_scores(512, start)[1][0])
    for w4 in (0, 3):
        pv = warp_run(kernel, tiles, w4, one_test=False, lazy_max=lazy_max)
        pf = warp_run(kernel, tiles, w4, one_test=True, lazy_max=lazy_max)
        assert same_bits(pf["o"], pv["o"]) and same_bits(pf["sums"], pv["sums"])
        assert all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(pf["p"], pv["p"]))
        assert pf["clear"]
        assert set(pv["finish_votes"]) == {4}
        assert 0 < pf["flagged"] and pf["finish_votes"].count(5) == pf["flagged"]
        assert set(pf["finish_votes"]) <= {1, 5}


@pytest.mark.parametrize("kwargs", [{"flag_cls": FlagThatStaysClear}, {"alpha_cls": AlphaThatStays}],
                         ids=["a write of alpha without the flag", "alpha that stays after its multiplies"])
def test_a_fault_of_the_flag_or_the_fill_shows_in_the_bits(kernel, kwargs):
    """The guard above reads these faults: each gives other bits than change PV alone."""
    tiles = tiles_of(case_scores(512)[1][0])
    pv = warp_run(kernel, tiles, 0, one_test=False)
    bad = warp_run(kernel, tiles, 0, one_test=True, **kwargs)
    assert not same_bits(bad["o"], pv["o"]) or not same_bits(bad["sums"], pv["sums"])


def test_the_flag_of_the_source_fires_on_the_emulators_pattern(kernel):
    """The kernel's flag and the emulator's count of each warp and chunk read one fire pattern, on one row of the
    probe's case: the source's chunks with the flag, over its 4 heads, equal ``m2``'s ``flagged``. The emulator's arm
    keeps today's bits with no stale alpha."""
    n = 512
    args, scores = case_scores(n)
    stats = {}
    today = emulate.m2(*args, threshold=0.0)[1]
    arm = emulate.m2(*args, threshold=0.0, changes=("b1", "pf"), stats=stats)[1]
    assert torch.equal(today.view(torch.int32), arm.view(torch.int32)) and stats["stale"] == 0
    assert stats["flags"] == emulate.HEADS * (n // 128) * 4 * (n // 32)    # heads x tiles x warps x chunks of one row
    flagged = sum(warp_run(kernel, [tile], w4, one_test=True)["flagged"]
                  for head in range(emulate.HEADS) for tile in tiles_of(scores[head]) for w4 in range(4))
    assert flagged == stats["flagged"] and 0 < flagged <= stats["flags"]


def test_change_pf_sets_its_state_once_before_the_first_tile():
    """``warp_run`` sets alpha and the flag itself, and every slot normally grows in a tile's first chunk, so neither the
    tests above nor the GPU's bits show a missing fill. So this reads the source of ``consume``: with change PF, alpha
    takes 1 and the flag 0 before the loop of the tiles, and no read of an unset register reaches ptxas."""
    consume = next(node for node in ast.parse(KERNEL.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name == "consume")
    switch = next(i for i, node in enumerate(consume.body) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "cutlass.const_expr(one_test)")
    tiles = next(i for i, node in enumerate(consume.body) if isinstance(node, ast.For)
                 and ast.unparse(node.iter).startswith("cutlass.range(mine"))
    assert switch < tiles
    set_once = [ast.unparse(node) for node in consume.body[switch].body]
    assert "alpha_run.fill(1.0)" in set_once and "grew[0] = cutlass.Int32(0)" in set_once
