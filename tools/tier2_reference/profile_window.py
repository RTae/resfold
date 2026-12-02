"""The profile window of the speed gate (gate 13): operation marks, and one forward under PyTorch's profiler.

``mark(family, tensor)`` opens the range ``sf::<family>:<dtype>``. The dtype is that of the first tensor argument of
the marked call: ``float32``, ``bfloat16`` or ``float16``. ``phase(name)`` opens the range ``sf::phase:<name>``. With
no profiler running, a range records nothing. Each range is a function-scope range
(``torch._C._profiler._RecordFunctionFast``), not a user-scope range (``torch.profiler.record_function``). A
function-scope range pushes the CPU-op correlation. So the profiler links a kernel launched directly inside it, as
each Triton launch is, to the range. A user-scope range pushes the user correlation only, and such a kernel links to
no CPU event. Open every range of a window with ``mark`` or ``phase``. ``profile_window(fn, out_dir=, label=)`` runs
``fn()`` once under
``torch.profiler.profile``, with the CPU activity and, when CUDA is available, the CUDA activity. It records no stack,
no shapes and no memory, and it exports no trace. It writes two tables and returns the status record of the window:

- ``profile_<label>_kernels.tsv``: ``kernel``, ``phase``, ``range``, ``calls``, ``gpu_us``. Each kernel joins the
  innermost ``sf::`` range around the CPU event that launched it: an operation, or a range itself for a kernel
  launched directly inside it. The profiler links the two through the launch's correlation and lists the kernel under
  that CPU event. A kernel with no such range, or with no CPU event, has the range ``none``.
- ``profile_<label>_ranges.tsv``: ``range``, ``phase``, ``calls``, ``gpu_us``, ``cpu_us``. ``gpu_us`` holds every
  kernel launched inside the range, those of nested ranges included, so a phase range holds its family ranges.
  ``cpu_us`` is the host time between the range's start and end.
- ``phase``, in both tables: the outermost ``sf::phase:`` range around the row's kernel or range, or ``none``
  outside every phase. A phase range is its own phase. Each row holds the work of one phase. So the confidence stacks, which
  run the trunk's families, keep rows of their own, and a reader can scale the trunk's rows by the trunk passes. The
  sum of a kernel's or a range's rows over the phases gives its totals for the window.

The profiler can also list a range as a device-side annotation with the range's name, as it does for a user-scope
range. The tables leave out every event and every kernel entry with the name of a range, so no range counts twice.
Without the CUDA activity the
tables hold zero GPU time. The module is plain Python on torch, so that both BioIR's environment (PyTorch 2.12) and
StreamFold's (2.14) import it. It reads only ``name``, ``device_type``, ``kernels``, ``cpu_parent`` and
``time_range`` of the profiler's events.
"""

import csv
from collections import defaultdict
from pathlib import Path

import torch
from torch.autograd import DeviceType

PREFIX = "sf::"
PHASE = f"{PREFIX}phase:"
NONE = "none"   # the range of a kernel outside every sf:: range, and the phase of a row outside every phase
KERNEL_COLUMNS = ("kernel", "phase", "range", "calls", "gpu_us")
RANGE_COLUMNS = ("range", "phase", "calls", "gpu_us", "cpu_us")


def range_name(family, tensor) -> str:
    """``sf::<family>:<dtype>``, with the dtype of ``tensor``, or ``none`` without one."""
    dtype = NONE if tensor is None else str(tensor.dtype).removeprefix("torch.")
    return f"{PREFIX}{family}:{dtype}"


def _scope(name):
    """A context manager: the function-scope range ``name`` (the module docstring)."""
    return torch._C._profiler._RecordFunctionFast(name)


def mark(family, tensor):
    """A context manager: the range ``sf::<family>:<dtype>`` (``range_name``)."""
    return _scope(range_name(family, tensor))


def phase(name):
    """A context manager: the range ``sf::phase:<name>``."""
    return _scope(f"{PHASE}{name}")


def _annotation(event) -> bool:
    return event.name.startswith(PREFIX) or bool(getattr(event, "is_user_annotation", False))


def _ranges_around(event) -> list:
    """The names of the ``sf::`` ranges around ``event`` and of ``event`` itself, innermost first."""
    names = []
    while event is not None:
        if event.name.startswith(PREFIX):
            names.append(event.name)
        event = event.cpu_parent
    return names


def _phase(names) -> str:
    """The outermost ``sf::phase:`` range of ``names`` (innermost first), or ``none``."""
    return next((name for name in reversed(names) if name.startswith(PHASE)), NONE)


def tables(events):
    """The kernel rows and the range rows of the profiler's events, each sorted by GPU time, longest first. A range
    takes the phase of its own event (``_phase`` of the ranges at and outside it), so its calls, its host time and the
    kernels inside it share one row."""
    cpu = [e for e in events if e.device_type == DeviceType.CPU and not e.is_async]
    annotations = {e.name for e in events if _annotation(e)}
    kernels = defaultdict(lambda: [0, 0.0])   # (kernel, range, phase) -> [calls, gpu_us]
    ranges = defaultdict(lambda: [0, 0.0, 0.0])   # (range, phase) -> [calls, gpu_us, cpu_us]
    linked = defaultdict(lambda: [0, 0.0])   # kernel -> [calls, gpu_us] listed under a CPU event
    for e in cpu:
        around = _ranges_around(e)
        if e.name.startswith(PREFIX):
            ranges[(e.name, _phase(around))][0] += 1
            ranges[(e.name, _phase(around))][2] += e.time_range.end - e.time_range.start
        found = [k for k in e.kernels if k.name not in annotations]
        if not found:
            continue
        inner = around[0] if around else NONE
        keys = {(name, _phase(around[i:])) for i, name in enumerate(around)}
        for k in found:
            for row in (kernels[(k.name, inner, _phase(around))], linked[k.name]):
                row[0] += 1
                row[1] += k.duration
            for key in keys:
                ranges[key][1] += k.duration
    device = defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.device_type == DeviceType.CUDA and e.name not in annotations:
            device[e.name][0] += 1
            device[e.name][1] += e.time_range.end - e.time_range.start
    for name, (calls, us) in device.items():   # a device event with no CPU event joins no range
        if calls > linked[name][0]:
            kernels[(name, NONE, NONE)][0] += calls - linked[name][0]
            kernels[(name, NONE, NONE)][1] += us - linked[name][1]
    kernel_rows = sorted(((k, p, r, calls, us) for (k, r, p), (calls, us) in kernels.items()), key=lambda row: -row[4])
    range_rows = sorted(((r, p, calls, gpu, cpu_us) for (r, p), (calls, gpu, cpu_us) in ranges.items()),
                        key=lambda row: (-row[3], row[0], row[1]))
    return kernel_rows, range_rows


def _write(path, columns, rows):
    """A tab-separated table, with every microsecond column (``*_us``) to the nanosecond."""
    times = [column.endswith("_us") for column in columns]
    with open(path, "w", newline="") as handle:
        out = csv.writer(handle, delimiter="\t", lineterminator="\n")
        out.writerow(columns)
        out.writerows([f"{value:.3f}" if time else value for value, time in zip(row, times)] for row in rows)


def profile_window(fn, *, out_dir, label) -> dict:
    """Run ``fn()`` once under the profiler, write the two tables to ``out_dir`` and return the window's record."""
    from torch.profiler import ProfilerActivity, profile

    cuda = torch.cuda.is_available()
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with profile(activities=activities, record_shapes=False, with_stack=False, profile_memory=False) as prof:
        fn()
        if cuda:
            torch.cuda.synchronize()
    kernel_rows, range_rows = tables(prof.events())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kernels_tsv, ranges_tsv = (out_dir / f"profile_{label}_{kind}.tsv" for kind in ("kernels", "ranges"))
    _write(kernels_tsv, KERNEL_COLUMNS, kernel_rows)
    _write(ranges_tsv, RANGE_COLUMNS, range_rows)
    return {"kernels_tsv": str(kernels_tsv), "ranges_tsv": str(ranges_tsv), "torch_version": torch.__version__,
            "activities": ["cpu", "cuda"] if cuda else ["cpu"], "gpu_us": sum(row[4] for row in kernel_rows)}
