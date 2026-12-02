"""CPU execution of ``fence_wait``'s statements under stand-ins, not a CuTe compile or GPU validity check."""

from unittest import mock

import pytest
import torch

from src.kernels.constants import SM90_BLOCKS
from src.kernels.triattn_sm90 import (
    DIAG_WARP_FENCE,
    FENCE_DEADLINE_TRIAL_NS,
    FENCE_DETAIL,
    FENCE_TIMELINE,
    M2_CHANGES,
    band_attention,
    m2_changes,
)
from tests.core.kernels import test_triattn_sm90_finish_bits as bits

TIMEOUT = 20_000


class Memory:
    """``iterator + k`` addresses of one counter array."""

    def __init__(self, size):
        self.values = [0] * size
        self.iterator = Pointer(self, 0)


class Pointer:
    def __init__(self, memory, offset):
        self.memory, self.offset = memory, offset

    def __add__(self, k):
        return Pointer(self.memory, self.offset + int(k))


def run(kernel, arrivals, *, size, detail, timeout_steps=None, timeline=None, block=0, d35=False, tick_ns=None):
    """One ``fence_wait`` before tile 1. ``arrivals[k]`` is the wave's counter at the k-th load. The clock advances
    one tick per poll. Unless a tick size is given, ``timeout_steps`` ticks cross the default deadline."""
    if tick_ns is None:
        tick_ns = TIMEOUT // timeout_steps + 1
    counters, timeouts = Memory(1), Memory(len(FENCE_DETAIL) if detail else 1)
    loads, clock, events = iter(arrivals), [0], []

    def load(ptr, fence):
        value = next(loads)
        events.append(("load", value))
        return torch.tensor(value, dtype=torch.int32)

    def timer():
        clock[0] += tick_ns
        return torch.tensor(clock[0], dtype=torch.int64)

    def add(ptr, value, sem, scope):
        ptr.memory.values[ptr.offset] += int(value)
        events.append(("add", ptr.offset, int(value)))

    with mock.patch.object(kernel, "counter_load", load), mock.patch.object(kernel, "global_timer", timer), \
            mock.patch.object(kernel, "nanosleep", lambda ns: events.append(("sleep",))), \
            mock.patch.object(kernel.cute.arch, "atomic_add", add), \
            mock.patch.object(kernel.cutlass, "Int64", lambda v: torch.as_tensor(v, dtype=torch.int64)):
        if d35:
            kernel.fence_wait(counters, timeouts, 1, size, 1, detail, timeline, block, d35=True)
        else:
            kernel.fence_wait(counters, timeouts, 1, size, 1, detail, timeline, block)
    return timeouts.values, events


@pytest.fixture(scope="module")
def kernel():
    module = bits.kernel.__wrapped__()
    module.cutlass.Int32 = lambda value: torch.as_tensor(value, dtype=torch.int32)
    module.cutlass.const_expr = bool
    return module


CASES = {
    "on time": ([3, 5, 7, 8], 8, 1000),
    "short at last poll": ([1, 2, 3, 4, 5, 6], 8, 4),
    "complete when late": ([1, 2, 3, 8], 8, 3),
    "tail wave": ([0, 2], 2, 1000),
}


@pytest.mark.parametrize("name", CASES)
def test_detail_build_polls_and_counts_like_the_control(kernel, name):
    arrivals, size, steps = CASES[name]
    control, control_events = run(kernel, arrivals, size=size, detail=False, timeout_steps=steps)
    detail, detail_events = run(kernel, arrivals, size=size, detail=True, timeout_steps=steps)
    polls = [e for e in control_events if e[0] != "add"]
    assert [e for e in detail_events if e[0] != "add"] == polls
    assert detail[0] == control[0]
    assert [e for e in detail_events if e[0] == "add"][:1] == [e for e in control_events if e[0] == "add"]


def test_detail_splits_still_short_from_complete_but_late(kernel):
    short, short_events = run(kernel, *CASES["short at last poll"][:1], size=8, detail=True, timeout_steps=4)
    late, _ = run(kernel, *CASES["complete when late"][:1], size=8, detail=True, timeout_steps=3)
    on_time, _ = run(kernel, *CASES["on time"][:1], size=8, detail=True, timeout_steps=1000)
    last_seen = [e[1] for e in short_events if e[0] == "load"][-1]
    assert last_seen < 8 and short[:3] == [1, 1, 8 - last_seen] and short[3] > TIMEOUT
    assert late[:3] == [1, 0, 0] and late[3] > TIMEOUT
    assert on_time == [0, 0, 0, 0]


def test_fd_is_a_registered_diagnostic_change_and_canonical():
    assert "fd" in M2_CHANGES
    control = ("f", "a", "b1", "n8", "pv")
    assert m2_changes(("fd", *control)) == (*control, "fd")
    with pytest.raises(ValueError):
        m2_changes(("fd", "fd"))


def test_d35_wait_continues_past_control_deadline_and_keeps_one_counter(kernel):
    assert FENCE_DEADLINE_TRIAL_NS == 35_000
    # The fifth poll exceeds 20 us, the seventh is exactly 35 us, and the eighth exceeds it.
    short = [0] * 9
    control, control_events = run(kernel, short, size=8, detail=False, tick_ns=5_000)
    trial, trial_events = run(kernel, short, size=8, detail=False, tick_ns=5_000, d35=True)
    assert control == trial == [1]
    assert control_events == [("load", 0)] + [("sleep",), ("load", 0)] * 5 + [("add", 0, 1)]
    assert trial_events == [("load", 0)] + [("sleep",), ("load", 0)] * 8 + [("add", 0, 1)]
    trial, events = run(kernel, [0] * 7 + [8], size=8, detail=False, tick_ns=5_000, d35=True)
    assert trial == [0]
    assert events[-1] == ("load", 8)


@pytest.mark.parametrize("arrivals,expected", [
    ([0] * 7 + [8], [0, 0, 0, 0]),             # Complete at exactly 35 us.
    ([0] * 8 + [5], [1, 1, 3, 45_000]),        # Still short at the first poll past 35 us.
    ([0] * 8 + [8], [1, 0, 0, 45_000]),        # Complete at the first poll past 35 us, but late.
])
def test_d35_detail_preserves_polls_and_classifies_last_poll(kernel, arrivals, expected):
    # The first late poll is at 40 us. FD samples elapsed time once more after the loop.
    control, control_events = run(kernel, arrivals, size=8, detail=False, tick_ns=5_000, d35=True)
    detail, detail_events = run(kernel, arrivals, size=8, detail=True, tick_ns=5_000, d35=True)
    polls = [("load", arrivals[0])]
    for seen in arrivals[1:]:
        polls.extend([("sleep",), ("load", seen)])
    assert control == expected[:1]
    assert detail == expected
    assert control_events == polls + ([("add", 0, 1)] if expected[0] else [])
    assert detail_events == polls + [("add", i, value) for i, value in enumerate(expected) if value]


def test_d35_accepts_fd_in_canonical_order():
    control = ("f", "a", "b1", "n8", "pv")
    assert m2_changes(("d35", *control)) == (*control, "d35")
    assert m2_changes(("d35", *control, "fd")) == (*control, "fd", "d35")


@pytest.mark.parametrize("other", ["tl", "rm"])
def test_d35_rejects_other_trials(other):
    control = ("f", "a", "b1", "n8", "pv")
    with pytest.raises(ValueError, match="D35"):
        m2_changes((*control, "d35", other))


@pytest.mark.parametrize("mode,fence,diag", [("feed", True, 0), ("math", False, 0), ("design", False, 0),
                                            ("design", True, DIAG_WARP_FENCE)])
@pytest.mark.parametrize("changes", [("d35",), ("d35", "fd")])
def test_d35_needs_design_lane0_fence(mode, fence, diag, changes):
    with mock.patch("src.kernels.triattn_sm90.replica_diag", return_value=diag), \
            pytest.raises(ValueError, match="D35.*lane-0 fence"):
        band_attention(None, None, None, None, None, None, scale=1.0, mask_mode="where", changes=changes,
                       mode=mode, fence=fence)


@pytest.mark.parametrize("name,code", [("on time", 0), ("short at last poll", 4), ("complete when late", 1)])
def test_timeline_records_original_wait_start_and_last_poll_state_without_changing_polls(kernel, name, code):
    arrivals, size, steps = CASES[name]
    entries, block = 2 * SM90_BLOCKS, 3
    trace = torch.full(((1 + len(FENCE_TIMELINE)) * entries,), -1, dtype=torch.int64)
    control = run(kernel, arrivals, size=size, detail=False, timeout_steps=steps)
    traced = run(kernel, arrivals, size=size, detail=False, timeout_steps=steps, timeline=trace, block=block)
    assert traced == control
    slot = SM90_BLOCKS + block
    expected = torch.full_like(trace, -1)
    expected[2 * entries + slot] = TIMEOUT // steps + 1
    expected[3 * entries + slot] = code
    assert torch.equal(trace, expected)


def test_timeline_samples_at_signal_without_changing_the_release_add(kernel):
    entries, wave, block = 2 * SM90_BLOCKS, 1, 7
    trace = torch.full(((1 + len(FENCE_TIMELINE)) * entries,), -1, dtype=torch.int64)
    counters = Memory(2)
    slot = entries + wave * SM90_BLOCKS + block

    def add(ptr, value, sem, scope):
        assert int(trace[slot]) == 123_456
        assert (ptr.memory, ptr.offset, int(value), sem, scope) == (counters, wave, 1, "release", "gpu")

    with mock.patch.object(kernel, "global_timer", lambda: 123_456), \
            mock.patch.object(kernel.cute.arch, "atomic_add", side_effect=add) as increment:
        kernel.fence_arrive(counters, wave, 1, trace, block)
    increment.assert_called_once()
    expected = torch.full_like(trace, -1)
    expected[slot] = 123_456
    assert torch.equal(trace, expected)
