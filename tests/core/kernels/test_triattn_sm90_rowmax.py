"""CPU execution of the kernel statements, not a CuTe compile or GPU validity check."""

from unittest import mock

import pytest
import torch

from src.kernels.triattn_sm90 import MASKED, m2_changes
from tests.core.kernels import test_triattn_sm90_finish_bits as bits


@pytest.fixture
def kernel():
    module = bits.kernel.__wrapped__()
    module.cute.make_rmem_tensor = lambda shape, dtype: bits.Registers(shape)
    module.cutlass.min = torch.minimum
    return module


@pytest.mark.parametrize("changes", [("rm",), ("b1", "rm"), ("pv", "rm"), ("b1", "pv", "rm", "rm")])
def test_rm_rejects_unstudied_builds(changes):
    with pytest.raises(ValueError):
        m2_changes(changes)


def test_rm_canonicalization_keeps_control():
    control = ("f", "a", "b1", "n8", "pv")
    assert m2_changes(control) == control
    assert m2_changes((*reversed(control), "rm")) == (*control, "rm")
    assert m2_changes(()) == ()


def run(kernel, n, case, fold, rowmax_first):
    generator = torch.Generator().manual_seed(921)
    scores = torch.randn((128, -(-n // 32) * 32), generator=generator) * 13
    if case == "extremes":
        scores *= 1e30
        scores[::2] *= -1
    scores[:, n:] = -float("inf")
    lc = torch.arange(bits.THREADS) % 4
    # Every seventh key is masked, including bit 31 in some chunks.
    masks = [sum(1 << k for k in range(32) if (32 * c + k) % 7 != 3 and 32 * c + k < n)
             for c in range(scores.shape[1] // 32)]
    if case == "allmasked":
        masks = [0] * len(masks)
    if fold:
        for c, word in enumerate(masks):
            for k in range(32):
                if not word & (1 << k):
                    scores[:, 32 * c + k] = torch.minimum(scores[:, 32 * c + k], torch.tensor(MASKED))
    s, o, sums = bits.Registers((16, 2, 1)), bits.Registers((16, 2, 1)), bits.Registers((4, 2, 1))
    p = bits.Registers((8, 2, 2), torch.bfloat16)
    m, neg, alpha = (bits.Registers((4,)) for _ in range(3))
    m.fill(-float("inf"))
    events, snapshots = [], []
    inside_update = False
    original_update = kernel.lazy_max_update
    original_exp2 = kernel.cute.math.exp2

    def exp2(value, *, fastmath):
        events.append(("exp", value.clone()))
        return original_exp2(value, fastmath=fastmath)

    def fmax(a, b):
        result = torch.fmax(a, b)
        if not inside_update:
            events.append(("local", a.clone(), b.clone(), result.clone()))
        return result

    def update(*args):
        nonlocal inside_update
        events.append(("update", args[5], args[4].clone()))
        inside_update = True
        try:
            return original_update(*args)
        finally:
            inside_update = False

    with (mock.patch.object(kernel.cute.arch, "fmax", fmax),
          mock.patch.object(kernel, "lazy_max_update", update),
          mock.patch.object(kernel.cute.math, "exp2", exp2)):
        for c, word in enumerate(masks):
            begin = len(events)
            s.values = bits.thread_scores(scores, 0, c)
            kernel.softmax_chunk(s, p, o, sums, m, word, lc, bits.SCALE_LOG2, bits.ONES_N, True, neg,
                                 fold, alpha, None, rowmax_first)
            chunk_events = events[begin:]
            schedule = [event[0] for event in chunk_events if event[0] != "exp"]
            if rowmax_first:
                assert schedule == ["local"] * 28 + ["update"] * 4
                assert all(event[0] == "local" for event in chunk_events[:28])
            else:
                assert schedule == (["local"] * 7 + ["update"]) * 4
            if c:
                bits.p_v(o, sums, p)
            kernel.softmax_finish(s, p, o, sums, alpha, bits.ONES_N)
            snapshots.extend(register.values.clone() for register in (s, p, o, sums, m, neg, alpha))
        bits.p_v(o, sums, p)
        snapshots.extend(register.values.clone() for register in (o, sums))
    return snapshots, events


@pytest.mark.parametrize("fold", [False, True], ids=["key-bits", "folded-mask"])
@pytest.mark.parametrize("n,case", [(1, "ordinary"), (35, "ordinary"), (128, "ordinary"),
                                    (65, "allmasked"), (96, "extremes")],
                         ids=["smallest", "tail", "ordinary", "allmasked", "finite-extremes"])
def test_rm_preserves_per_row_fmax_order_updates_and_finish_bits(kernel, n, case, fold):
    control, old_events = run(kernel, n, case, fold, False)
    candidate, new_events = run(kernel, n, case, fold, True)
    assert len(control) == len(candidate)
    for old, new in zip(control, candidate, strict=True):
        dtype = torch.int16 if old.dtype == torch.bfloat16 else torch.int32
        assert torch.equal(old.view(dtype), new.view(dtype))
    # Global interleaving changes, but every row's fmax operands and lazy update inputs stay identical.
    for kind in ("local", "update", "exp"):
        old = [event[1:] for event in old_events if event[0] == kind]
        new = [event[1:] for event in new_events if event[0] == kind]
        assert len(old) == len(new)
        for before, after in zip(old, new, strict=True):
            for a, b in zip(before, after, strict=True):
                if isinstance(a, torch.Tensor):
                    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
                else:
                    assert a == b
