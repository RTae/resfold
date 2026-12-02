"""CUDA forward counters shared by the three native Tier 2 lite adapters."""

import time

from gate_status import ceiling_rules, classify, memory_stats_or_none

GIB = 2**30


class Measurement:
    """Measure one cold forward and, with warmup, SF_TIMED_FORWARDS warm forwards (default 1) on the same model."""

    def __init__(self, warmup=False):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Tier 2 lite measurement requires CUDA")
        self.torch = torch
        self.warmup, self.timed_forwards = warmup, switches()["timed_forwards"]
        self.runs = []
        self.error = None
        self.metadata = {}
        self.stage = "model forward"

    def run(self, call, coordinates, prepare=None, recorder=None):
        torch = self.torch
        result = None
        for _ in range(1 + self.timed_forwards if self.warmup else 1):
            # The native programs remove input fields. Restore them before the measured region,
            # without retaining the first prediction or a second copy of GPU features.
            result = None
            tensors = None
            if prepare is not None:
                prepare()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            if recorder is not None:
                recorder.begin()
            started = time.perf_counter()
            entry = {}
            try:
                result = call()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                if recorder is not None:
                    entry["phases"] = recorder.collect(elapsed)
                entry["allocated_peak_gib"] = torch.cuda.max_memory_allocated() / GIB
                entry["reserved_peak_gib"] = torch.cuda.max_memory_reserved() / GIB
                tensors = coordinates(result)
                if torch.is_tensor(tensors):
                    tensors = (tensors,)
                if not isinstance(tensors, (tuple, list)) or not tensors:
                    raise ValueError("native forward produced no coordinate tensors")
                if any(not torch.is_tensor(tensor) or tensor.numel() == 0 for tensor in tensors):
                    raise ValueError("native forward produced empty or invalid coordinate tensors")
                if not all(bool(torch.isfinite(tensor.detach().cpu()).all().item()) for tensor in tensors):
                    raise ValueError("native forward produced non-finite coordinates")
                entry.update(execute_s=elapsed, coords_finite=True)
            except BaseException as exc:
                failure_class, line = classify(exc, ceiling_rules())
                self.error = dict(status="oom" if failure_class in ("framework_oom", "outside_allocator")
                                  else "error", failure_class=failure_class, first_error_line=line,
                                  stage=self.stage, coords_finite=False)
                raise
            finally:
                if "allocated_peak_gib" not in entry:
                    entry["allocated_peak_gib"] = torch.cuda.max_memory_allocated() / GIB
                    entry["reserved_peak_gib"] = torch.cuda.max_memory_reserved() / GIB
                self.runs.append(entry)
        return result

    def status(self):
        complete = len(self.runs) == (1 + self.timed_forwards if self.warmup else 1) and all(
            run.get("coords_finite") is True for run in self.runs)
        first = self.runs[0] if self.runs else {}
        warm = self.runs[1] if self.warmup and len(self.runs) > 1 else (self.runs[-1] if self.runs else {})
        out = dict(status="fit" if complete else "error", failure_class=None if complete else "other",
                   stage=self.stage, first_error_line=None if complete else "native forward did not finish",
                   coords_finite=complete,
                   memory_counter="PyTorch CUDA caching allocator",
                   memory_interval="maximum across native model forward peaks, excluding input restoration and coordinate checks",
                   allocated_peak_gib=max((run["allocated_peak_gib"] for run in self.runs), default=None),
                   reserved_peak_gib=max((run["reserved_peak_gib"] for run in self.runs), default=None),
                   first_forward_s=first.get("execute_s"), execute_s=warm.get("execute_s"),
                   first_forward_allocated_gib=first.get("allocated_peak_gib"),
                   first_forward_reserved_gib=first.get("reserved_peak_gib"),
                   execute_seconds=[run.get("execute_s") for run in self.runs],
                   forwards=self.runs, memory_stats=memory_stats_or_none())
        if self.error:
            out.update(self.error)
        return out


MEMORY_CLASSES = ("framework_oom", "outside_allocator")


class Swallowed:
    """Record the errors that a native module catches, prints and replaces with zeros.

    All three Boltz-2 programs catch every error of their predicted TM-score block, print it as
    "Error in compute_ptms: ..." and give zero scores instead:

    - benchmarks-models/boltz2/src/boltz/model/modules/confidencev2.py:478-493
    - benchmarks-models/lmi4boltz/src/boltz/model/modules/confidencev2.py:529-544, which also copies its inputs back to the GPU there
    - benchmarks-models/bioir/bionemo_ir/_torch/modules/boltz/confidence.py:145-155

    A memory failure there would leave a forward that looks like a fit. ``print`` stands in for the module's print,
    and check() raises the failure again after the forward, so the record shows a memory failure. A record keeps
    the error's class and its first line only, never the exception, which would hold its frames and their tensors.
    """

    PREFIX = "Error in compute_ptms: "

    def __init__(self):
        self.errors = []

    def print(self, *args, **kwargs):
        import builtins

        text = " ".join(str(arg) for arg in args)
        if text.startswith(self.PREFIX):
            line = (text[len(self.PREFIX):].strip().splitlines() or [""])[0][:1000]
            failure_class = ceiling_rules().classify_line(line, "pytorch")
            self.errors.append(dict(function="compute_ptms", failure_class=failure_class, first_error_line=line))
        builtins.print(*args, **kwargs)

    def check(self):
        """Raise the first memory failure that the native code replaced. Return the other replaced errors."""
        errors, self.errors = self.errors, []
        memory = [error for error in errors if error["failure_class"] in MEMORY_CLASSES]
        if memory:
            import torch

            message = (f"{memory[0]['function']} failed and the native code replaced its outputs: "
                       f"{memory[0]['first_error_line']}")
            raise (torch.OutOfMemoryError if memory[0]["failure_class"] == "framework_oom" else RuntimeError)(message)
        return errors


# Optional phase events come from BioIR's adapter (tools/bioir_reference/phases.py).
# SF_TIMED_FORWARDS=K runs K timed warm forwards after the cold one with --warmup. execute_s stays forward 1, the first
# warm forward, and forwards and execute_seconds list every forward, so K = 1 keeps every field of the status.
PHASE_EVENTS = "SF_PHASE_EVENTS"
TIMED_FORWARDS = "SF_TIMED_FORWARDS"
# SF_PROFILE_WINDOW=1 makes BioIR's adapter fold once more after the measured forwards, under PyTorch's profiler
# (tools/bioir_reference/adapter.py, profile_window_status). That forward is not one of the measured forwards.
PROFILE_WINDOW = "SF_PROFILE_WINDOW"
# SF_PHASE_EVENTS=smoke is the bit check of the smoke S0 (the gate's stop rule 2). It needs SF_TIMED_FORWARDS=2, so the
# process folds a cold forward and two warm ones, and only the last carries the phase events
# (tools/bioir_reference/adapter.py, SmokeEvents). Each forward keeps its own coordinates.
SMOKE = "smoke"
SMOKE_TIMED_FORWARDS = 2


def switches(environ=None):
    """The gate's switches in ``environ`` (default os.environ). A value outside the contract raises ValueError."""
    import os
    import re

    environ = os.environ if environ is None else environ
    events = environ.get(PHASE_EVENTS)
    if events not in (None, "1", SMOKE):
        raise ValueError(f"{PHASE_EVENTS}={events!r}: set it to 1 or {SMOKE}, or leave it unset")
    timed = environ.get(TIMED_FORWARDS, "1")
    if not re.fullmatch(r"[0-9]+", timed) or int(timed) < 1:
        raise ValueError(f"{TIMED_FORWARDS}={timed!r}: a whole number of 1 or more, or unset for 1")
    if events == SMOKE and int(timed) != SMOKE_TIMED_FORWARDS:
        raise ValueError(f"{PHASE_EVENTS}={SMOKE} folds a cold forward and two warm ones: set "
                         f"{TIMED_FORWARDS}={SMOKE_TIMED_FORWARDS}, not {timed!r}")
    window = environ.get(PROFILE_WINDOW)
    if window not in (None, "1"):
        raise ValueError(f"{PROFILE_WINDOW}={window!r}: set it to 1 or leave it unset")
    return {"phase_events": events in ("1", SMOKE), "phase_events_smoke": events == SMOKE, "timed_forwards": int(timed),
            "profile_window": window == "1"}


# A bad value stops the process with exit code 2 before CUDA starts. The runner imports this module before its try
# block (tools/tier2_reference/runner.py:130), which would turn any later exit into an error status.
try:
    switches()
except ValueError as exc:
    import sys

    print(f"FAIL: {exc}", file=sys.stderr, flush=True)
    raise SystemExit(2) from None
