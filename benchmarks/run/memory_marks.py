"""Record AF3 confidence-stage allocator counters without synchronization or peak resets.

STAGES identifies wrapped calls; page-lock marks cover HostGrid and HostSlabs, not other host views.
Marks keep nesting, block, Unix clock, allocation count and allocated/reserved/outside bytes.
Counter failures and wrapped exceptions are recorded without replacing the original failure.
Wrappers retain neither arguments nor results and restore the production functions on exit.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import time

PHASE = "confidence"
BLOCK = "pairformer_block"
# (module, attribute, stage, the detail of a call or None): the functions of the module docstring, in its order
STAGES = (
    ("src.runtime.host_grid", "HostGrid.pin", "page_lock", None),
    ("src.runtime.host_grid", "HostSlabs.pin", "page_lock", lambda args, kwargs: "slabs"),
    ("src.stacks.host", "_pairformer_iteration", BLOCK, None),
    ("src.stacks.host", "triangle_multiplication", "triangle_multiplication",
     lambda args, kwargs: "outgoing" if kwargs.get("outgoing") else "incoming"),
    ("src.stacks.host", "triangle_attention", "triangle_attention",
     lambda args, kwargs: "ending" if kwargs.get("transpose") else "starting"),
    ("src.stacks.host", "pair_transition", "pair_transition", None),
    ("src.runtime.pair_stream", "pair_logits", "pair_logits", None),
    ("src.stacks.gpu", "single_attention", "single_attention", None),
    ("src.stacks.gpu", "transition", "single_transition", None),
    ("src.models.af3.heads", "_row_outputs_to_host", "heads_first_loop", None),
    ("src.models.af3.heads", "_pde_by_rows", "pde", None),
    ("src.models.af3.heads", "_to_host", "pde_copy", None),
    ("src.models.af3.heads", "_distogram_from_host", "distogram", None),
)
MARKED = "_sf_memory_marked"   # a wrapper keeps the function that it wraps here
GIB = 2**30


def unix_us():
    """Unix time in microseconds, the clock of the allocator trace's ``time_us`` (``official_model.unix_us``)."""
    return time.time_ns() // 1000


def counters():
    """The mark's counters: host reads of the caching allocator and of the driver, with no synchronize."""
    import torch

    stats = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    reserved = stats.get("reserved_bytes.all.current", 0)
    return {"allocations": stats.get("allocation.all.allocated", 0),
            "allocated_bytes": stats.get("allocated_bytes.all.current", 0),
            "allocated_peak_bytes": stats.get("allocated_bytes.all.peak", 0), "reserved_bytes": reserved,
            "num_alloc_retries": stats.get("num_alloc_retries", 0), "free_bytes": free, "total_bytes": total,
            "outside_bytes": total - free - reserved}


def _gib(row, key):
    return f"{row[key] / GIB:.4f}" if row.get(key) is not None else "-"


def flushed(line):
    """Print ``line`` and flush stdout at once: a log that buffers stdout would move it after later stderr lines."""
    print(line, flush=True)


class Recorder:
    """Appends the marks to ``rows`` and gives one line for each to ``emit``."""

    def __init__(self, rows, emit=flushed):
        self.rows, self.emit = rows, emit
        self.depth, self.block, self.blocks = 0, None, 0

    def mark(self, stage, edge, *, detail=None, error=None, **extra):
        row = {"index": len(self.rows), "stage": stage, "edge": edge, "detail": detail, "block": self.block,
               "depth": self.depth, "time_us": unix_us()}
        try:
            row.update(counters())
        except Exception as exc:   # a failed CUDA context refuses the read; the mark must not fail the run
            row["read_error"] = f"{type(exc).__name__}: {exc}"
        if error is not None:
            row["error"] = error
        row.update(extra)
        self.rows.append(row)
        seconds = (row["time_us"] - self.rows[0]["time_us"]) / 1e6
        name = " ".join(str(part) for part in (stage, detail, row["block"] and f"block {row['block']}") if part)
        self.emit(f"stage mark {row['index']:3d} {edge:5s} {name}: {seconds:.3f} s, allocations "
                  f"{row.get('allocations', '-')}, {_gib(row, 'allocated_bytes')} GiB allocated, "
                  f"{_gib(row, 'allocated_peak_bytes')} GiB peak, {_gib(row, 'reserved_bytes')} GiB reserved, "
                  f"{_gib(row, 'outside_bytes')} GiB outside, {row.get('num_alloc_retries', '-')} retries"
                  + (f", {error}" if error else "") + (f", {row['read_error']}" if "read_error" in row else ""))
        return row

    def enter(self, stage, detail):
        self.depth += 1
        if stage == BLOCK:
            self.blocks += 1
            self.block = self.blocks
        self.mark(stage, "start", detail=detail)

    def leave(self, stage, detail, error, extra):
        try:
            self.mark(stage, "end", detail=detail, error=error, **extra)
        finally:
            if stage == BLOCK:
                self.block = None
            self.depth -= 1


def _page_lock_extra(grid):
    return {"grid_bytes": getattr(grid, "nbytes", None), "register_s": getattr(grid, "register_s", None)}


def _wrap(fn, stage, detail, recorder):
    @functools.wraps(fn)
    def marked(*args, **kwargs):
        name = detail(args, kwargs) if detail is not None else None
        recorder.enter(stage, name)
        error = None
        try:
            return fn(*args, **kwargs)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            recorder.leave(stage, name, error, _page_lock_extra(args[0]) if stage == "page_lock" and args else {})
    setattr(marked, MARKED, fn)
    return marked


def _owner(module, attribute):
    """The object that holds ``attribute`` (a module, or a class for ``Class.method``) and the attribute's name."""
    owner = importlib.import_module(module)
    *path, name = attribute.split(".")
    for part in path:
        owner = getattr(owner, part)
    return owner, name


def install(recorder):
    """Wrap each function of :data:`STAGES` with ``recorder``'s marks, and return the function that restores them."""
    saved = []
    try:
        for module, attribute, stage, detail in STAGES:
            owner, name = _owner(module, attribute)
            fn = getattr(owner, name)
            if hasattr(fn, MARKED):
                raise RuntimeError(f"{module}.{attribute} is marked already")
            saved.append((owner, name, fn))
            setattr(owner, name, _wrap(fn, stage, detail, recorder))
    except BaseException:
        for owner, name, fn in reversed(saved):
            setattr(owner, name, fn)
        raise

    def restore():
        for owner, name, fn in reversed(saved):
            setattr(owner, name, fn)
    return restore


@contextlib.contextmanager
def marks(rows, emit=flushed):
    """The marks of the phase into the list ``rows``: its start mark, the stages' marks inside the block and its end
    mark, then the functions as they were. ``rows`` None marks nothing."""
    if rows is None:
        yield
        return
    recorder = Recorder(rows, emit)
    restore = install(recorder)
    error = None
    try:
        recorder.mark(PHASE, "start")
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        try:
            recorder.mark(PHASE, "end", error=error)
        finally:
            restore()
