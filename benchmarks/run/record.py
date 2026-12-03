#!/usr/bin/env python3
"""Validate, write and convert benchmark measurement records."""

from __future__ import annotations

import argparse
import datetime
import functools
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
# Every path to another script, relative to the checkout. A move of a script changes this one table.
SCRIPTS = {"failure_rules": "benchmarks/run/failure_rules.py", "node_cards": "benchmarks/cluster/node_cards.py",
           "hashing": "tools/hashing.py"}
FORMAT = 1
RECORD = "record.json"
GROUPS = ("run", "configuration", "input", "outcome", "provenance", "values")
STATUSES = ("fit", "oom", "host_oom", "time_limit", "cancelled", "error", "nonfinite", "refused", "bits_differ",
            "skipped", "host_memory")   # host_memory: a length or a job refused before it starts (host_memory.py)
WITH_VALUES = ("fit", "bits_differ")       # the statuses whose record may hold values
EXIT_CODES = {"fit": 0, "skipped": 0, "oom": 3, "host_oom": 3, "nonfinite": 4, "refused": 5, "bits_differ": 6,
              "host_memory": 7}
PROFILERS = ("none", "nsys", "ncu")
METRICS = {"peak_memory": ("GiB",), "time": ("s",), "same_bits": ("arrays", "1"), "ceiling": ("tokens",),
           "kernel_time": ("ns",)}
PROFILED_OUT = ("peak_memory", "time")     # the metrics that a profiled run must not hold

# The counters, by name. The name is what a ratio compares, so each one is fixed here and never written free.
TORCH_ALLOCATED = "torch.cuda.max_memory_allocated"
TORCH_RESERVED = "torch.cuda.max_memory_reserved"
TORCH_RESIDENT = "torch.cuda.memory_allocated"
XLA_IN_USE = "XLA peak_bytes_in_use"
XLA_POOL = "XLA allocator pool"
WALL_CLOCK = "time.perf_counter around synchronized work"
SAME_BITS = "compare_outputs.compare"
COUNTERS = {
    TORCH_ALLOCATED: "PyTorch's peak of allocated memory since its last reset_peak_memory_stats",
    TORCH_RESERVED: "PyTorch's peak of reserved memory since its last reset_peak_memory_stats",
    TORCH_RESIDENT: "PyTorch's allocated memory at one moment",
    XLA_IN_USE: "XLA's peak of memory in use, which never resets in a process (official_af3_memory.py:1549)",
    XLA_POOL: "the bytes of XLA's allocator pool, from the key that reserved_source names "
              "(official_af3_memory.py:1253-1259)",
    WALL_CLOCK: "seconds between two reads of time.perf_counter, each after the device finished its work",
    SAME_BITS: "arrays whose dtype, shape and bytes match (benchmarks/accuracy/compare_outputs.py:25-56)",
    "nsys kernel record": "kernel durations of an Nsight Systems trace, at the card's own clocks",
    "ncu gpu__time_duration.sum": "kernel durations of Nsight Compute, at its locked base clock",
    "length search": "the bracket [fit, fail) of the probe and check records of one search",
}

# The scope of each runner's counters: when the counter reset and what the number spans.
SCOPES = {
    "official_model": {
        "memory": "reset after a synchronize at each phase start; the forward's peak is its largest phase peak "
                  "(benchmarks/run/official_model.py:374-376,392-396)",
        "time": "the whole forward, its phases each ending with a synchronize (benchmarks/run/official_model.py:687-697)",
        "resident": "allocated before the timed forward (benchmarks/run/official_model.py:692)",
    },
    "boltz2_model": {
        "memory": "reset after a synchronize at each phase start; the forward's peak is its largest phase peak "
                  "(benchmarks/run/boltz2_model.py:192-197,212-222)",
        "time": "the whole fold, its phases each ending with a synchronize (benchmarks/run/boltz2_model.py:237-244)",
    },
    "native-runner": {
        "memory": "reset after a synchronize before each forward (tools/tier2_reference/measurement.py:35-48)",
        "time": "one native forward, read after a synchronize (tools/tier2_reference/measurement.py:39-44)",
    },
    "official-af3": {
        "memory": "never reset in the process; the peak up to the end of the named execution "
                  "(benchmarks/fuse/official_af3_memory.py:1549)",
        "pool": "the pool at the end of the run (benchmarks/fuse/official_af3_memory.py:1253-1259)",
        "time": "one execution of the compiled program, without compilation "
                "(benchmarks/fuse/official_af3_memory.py:1621-1641)",
        "compile": "XLA's compilation of the program (benchmarks/fuse/official_af3_memory.py:1458-1468)",
    },
}
# The timing scope of a time value: what its seconds hold. A ratio joins two times of one scope only
# (benchmarks/collect.py). Our cold forward holds the Triton compilation and the CUDA graph capture
# (benchmarks/run/official_model.py:50-53), and a native PyTorch program's first forward holds its own lazy set-up.
# Official AF3 compiles before its first execution, so its cold value holds no compilation, which it times apart.
COLD_WITH_COMPILE = "cold forward with compilation"
COLD_WITHOUT_COMPILE = "cold forward without compilation"
WARM = "warm forward"
COMPILATION = "compilation"
TIMINGS = (COLD_WITH_COMPILE, COLD_WITHOUT_COMPILE, WARM, COMPILATION)
MEMORY_CLASSES = ("framework_oom", "outside_allocator")   # gate_status.py's memory classes (ceiling_probe.py:209)
# A failed page-lock of host memory also says "out of memory" (src/runtime/host_grid.py:359-362), and the classifier
# names it outside_allocator. It is a failure of host memory, so it gets the class page_lock and bounds no ceiling.
PAGE_LOCK_RE = re.compile(r"(cudaHostRegister|cudaHostAlloc|cudaMallocHost)\b.*out of memory")
PAGE_LOCK = "page_lock"
NONFINITE = "non-finite"                                  # in every driver's line for bad coordinates


class RecordError(ValueError):
    """A value or a record that breaks a rule of the format."""


def script(key):
    """The absolute path of a script of :data:`SCRIPTS`."""
    return REPO / SCRIPTS[key]


@functools.lru_cache(maxsize=None)
def load_script(key):
    """A script of :data:`SCRIPTS` as a module, loaded once by its path."""
    spec = importlib.util.spec_from_file_location(f"record_{key}", script(key))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def value(metric, quantity, number, unit, counter, *, forward=None, phase=None, scope=None, reference_run_id=None,
          timing=None):
    """One value of a record. Raises RecordError for a metric, unit or counter outside the tables, a bad number, or a
    time without its timing scope of :data:`TIMINGS`."""
    if not counter:
        raise RecordError(f"{metric} {quantity}: a value needs its counter")
    if counter not in COUNTERS:
        raise RecordError(f"{metric} {quantity}: {counter!r} is not a counter of record.COUNTERS")
    if metric not in METRICS:
        raise RecordError(f"{metric!r} is not a metric of record.METRICS")
    if unit not in METRICS[metric]:
        raise RecordError(f"{metric} {quantity}: the unit is one of {METRICS[metric]}, not {unit!r}")
    if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
        raise RecordError(f"{metric} {quantity}: {number!r} is not a finite number")
    if metric == "time" and timing not in TIMINGS:
        raise RecordError(f"time {quantity}: the timing scope is one of {', '.join(TIMINGS)}, not {timing!r}")
    return {"forward": forward, "metric": metric, "quantity": quantity, "phase": phase, "value": number,
            "unit": unit, "counter": counter, "scope": scope, "reference_run_id": reference_run_id, "timing": timing}


def check(record):
    """Raise RecordError unless ``record`` keeps every rule of the module docstring."""
    missing = [group for group in GROUPS if group not in record]
    if missing:
        raise RecordError(f"the record has no {', '.join(missing)}")
    status = record["outcome"].get("status")
    if status not in STATUSES:
        raise RecordError(f"status {status!r} is not one of {', '.join(STATUSES)}")
    profiled = record["run"].get("profiled", "none")
    if profiled not in PROFILERS:
        raise RecordError(f"profiled {profiled!r} is not one of {', '.join(PROFILERS)}")
    values = record["values"]
    if values and status not in WITH_VALUES:
        raise RecordError(f"a run with status {status} holds no value")
    for item in values:
        value(item.get("metric"), item.get("quantity"), item.get("value"), item.get("unit"), item.get("counter"),
              timing=item.get("timing"))
        if profiled != "none" and item["metric"] in PROFILED_OUT:
            raise RecordError(f"a run under {profiled} holds no {item['metric']} value")


def write(record, folder, *, replace=False):
    """Check ``record`` and write it to ``folder/record.json``. An existing record stays unless ``replace``."""
    check(record)
    path = Path(folder) / RECORD
    if path.exists() and not replace:
        raise RecordError(f"{path} exists: a record stands for one run")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def read(path):
    """The record at ``path``, a record file or its folder."""
    path = Path(path)
    return json.loads((path / RECORD if path.is_dir() else path).read_text())


def empty():
    """A record with every group and no field."""
    return {"format": FORMAT, **{group: ({} if group != "values" else []) for group in GROUPS}}


# ---- the outcome --------------------------------------------------------------------------------------------------

def host_memory_line(line):
    """True when ``line`` is a failure of PyTorch's host allocator, by the ceiling gate's own pattern."""
    return bool(line) and bool(load_script("failure_rules").TORCH_HOST_ALLOC_RE.search(line))


def outcome(status, *, ended=None):
    """The record's outcome of a runner's status file ``status`` (None when the runner wrote none).

    ``ended`` names an end that the caller saw itself and the runner could not write: ``time_limit``, ``cancelled``,
    ``host_oom`` (the kernel's OOM killer) or ``error``. It wins over the status file.
    """
    status = status or {}
    line = status.get("first_error_line")
    stage = status.get("stage") if "failure_stage" not in status else status.get("failure_stage")
    result = {"status": None, "failure_class": status.get("failure_class"), "failure_phase": stage,
              "failure_line": line, "coords_finite": status.get("coords_finite")}
    state, failure = status.get("status"), status.get("failure_class")
    if ended is not None:
        result.update(status=ended, failure_class=failure or ended)
    elif not status:
        result.update(status="error", failure_class="other", failure_line="the runner wrote no status file")
    elif state == "refused":
        result["status"] = "refused"
    elif state == "fit":
        # official AF3 writes fit whatever its coordinates (official_af3_memory.py:25-27)
        result["status"] = "nonfinite" if status.get("coords_finite") is False else "fit"
    elif NONFINITE in (line or "") or (state == "error" and status.get("coords_finite") is False and not line):
        # boltz2_model.py --batch writes no line for bad coordinates (benchmarks/run/boltz2_model.py:486-492), and
        # the native runner raises a ValueError that names them (tools/tier2_reference/measurement.py:56-57)
        result["status"] = "nonfinite"
    elif PAGE_LOCK_RE.search(line or ""):
        result.update(status="host_oom", failure_class=PAGE_LOCK)
    elif failure in MEMORY_CLASSES:
        result["status"] = "host_oom" if host_memory_line(line) else "oom"
    elif failure in ("time_limit", "cancelled"):
        result["status"] = failure
    else:
        result["status"] = "error"
    return result


# ---- the converters -------------------------------------------------------------------------------------------------

def _gib_values(out, forward, allocated, reserved, scope, phase=None):
    if allocated is not None:
        out.append(value("peak_memory", "allocated_peak", allocated, "GiB", TORCH_ALLOCATED, forward=forward,
                         phase=phase, scope=scope))
    if reserved is not None:
        out.append(value("peak_memory", "reserved_peak", reserved, "GiB", TORCH_RESERVED, forward=forward,
                         phase=phase, scope=scope))


def _seconds(out, forward, seconds, scope, phase=None, quantity="seconds", cold=COLD_WITH_COMPILE):
    """A time value, whose timing scope follows its forward: ``cold`` for the cold one, else a warm forward."""
    if seconds is not None:
        timing = COMPILATION if quantity == "compile_seconds" else cold if forward == "cold" else WARM
        out.append(value("time", quantity, seconds, "s", WALL_CLOCK, forward=forward, phase=phase, scope=scope,
                         timing=timing))


def streamfold_values(status, driver):
    """The values of a status file of ``official_model.py`` or of ``boltz2_model.py --batch`` (``driver``).

    The top-level numbers belong to the timed forward. It is the warm forward when a first forward ran, and the cold
    one otherwise, as with ``--no-warmup``. ``official_model.py`` names the first forward in ``warmup``
    (benchmarks/run/official_model.py:688), also in a status from before ``first_forward_s`` existed.
    ``boltz2_model.py`` writes ``first_forward_s`` only after a first forward (benchmarks/run/boltz2_model.py:418-424).
    ``timed_forwards``, the list of ``SF_TIMED_FORWARDS``, adds the later warm forwards as ``warm2``, ``warm3`` and so
    on.
    """
    scope = SCOPES[driver]
    warm = status["warmup"] if "warmup" in status else status.get("first_forward_s") is not None
    timed = "warm" if warm else "cold"
    out = []
    _gib_values(out, timed, status.get("allocated_peak_gib"), status.get("reserved_peak_gib"), scope["memory"])
    _seconds(out, timed, status.get("execute_s"), scope["time"])
    if "phase_allocated_gib" in status:       # official_model.py
        allocated, reserved = status["phase_allocated_gib"], status.get("phase_reserved_gib") or {}
    else:                                     # boltz2_model.py: {phase: {seconds, allocated_gib, reserved_gib}}
        rows = status.get("phases") or {}
        allocated = {k: row.get("allocated_gib") for k, row in rows.items()}
        reserved = {k: row.get("reserved_gib") for k, row in rows.items()}
    for phase in allocated:
        _gib_values(out, timed, allocated[phase], reserved.get(phase), scope["memory"], phase=phase)
    for phase, seconds in (status.get("phase_seconds") or {}).items():
        _seconds(out, timed, seconds, scope["time"], phase=phase)
    if status.get("resident_gib") is not None:
        out.append(value("peak_memory", "resident", status["resident_gib"], "GiB", TORCH_RESIDENT, forward=timed,
                         scope=scope["resident"]))
    if warm:
        _gib_values(out, "cold", status.get("first_forward_allocated_gib"), status.get("first_forward_reserved_gib"),
                    scope["memory"])
        _seconds(out, "cold", status.get("first_forward_s"), scope["time"])
        for phase, seconds in (status.get("first_forward_phase_seconds") or {}).items():
            _seconds(out, "cold", seconds, scope["time"], phase=phase)
    for k, row in enumerate((status.get("timed_forwards") or [])[1:], 2):
        _seconds(out, f"{timed}{k}", row.get("seconds"), scope["time"])
        for phase, seconds in (row.get("phase_seconds") or {}).items():
            _seconds(out, f"{timed}{k}", seconds, scope["time"], phase=phase)
    return out


# The phase peaks of a run that failed (failure_values). Each value's scope ends with one of the first two, so its row
# says whether its phase finished before the failure or failed. The third ends the scope of a value from the run's log.
FINISHED_BEFORE_FAILURE = "a phase that finished before the run failed"
FAILED_UP_TO_FAILURE = "the phase that failed, from its start to the failure, without the request that failed"
FROM_LOG = "read from the run's log at its printed digits (benchmarks/run/official_model.py:752-755)"
# official_model.py's lines at a failure: the failed phase, then one line for each finished phase
# (benchmarks/run/official_model.py:604-607)
FAILED_LINE = re.compile(r"^FAILED in phase (.+): (\S+) GiB peak allocated, (\S+) GiB peak reserved since the phase "
                         r"start$", re.M)
FINISHED_LINE = re.compile(r"^  finished (\S+)\s+[\d.]+ s\s+([\d.]+)\s+([\d.]+)$")


def failed_forward(stage, warmup):
    """The forward of a failure's ``stage``, named as :func:`streamfold_values` names it: the first forward is cold,
    the timed one warm after a first forward and cold without one, and timed forward k adds k. None when ``warmup`` is
    not known or the stage names another forward."""
    label = stage.rpartition(" ")[0]
    if label == "warmup":
        return "cold"
    if warmup is None:
        return None
    timed = "warm" if warmup else "cold"
    if label == "":
        return timed
    found = re.fullmatch(r"timed forward (\d+)", label)
    return f"{timed}{found.group(1)}" if found else None


def _gib_or_none(text):
    return None if text == "None" else float(text)


def failure_values(status, driver, *, log=None, warmup=None):
    """The phase peaks of a run of ``official_model.py`` that failed, for the collector's rows, as a run that did not
    fit holds no value (:func:`check`). Each scope says whether its phase finished before the failure
    (:data:`FINISHED_BEFORE_FAILURE`) or failed (:data:`FAILED_UP_TO_FAILURE`). A status with ``failed_phase`` names
    the peaks (benchmarks/run/official_model.py:614-619). An older status names none, so they come from the driver's
    lines in ``log``, the text of the run's log, and its scope says so (:data:`FROM_LOG`). ``warmup`` says whether a
    first forward ran, when the status does not. No value spans the whole forward, as its largest peak up to the
    failure is not the forward's need. Empty for another driver, or when neither the status nor the log names peaks."""
    if driver != "official_model" or not status or status.get("status") in WITH_VALUES:
        return []
    stage, source = status.get("stage") or "", ""
    if "failed_phase" in status:
        reserved = status.get("finished_phase_reserved_gib") or {}
        finished = [(name, allocated, reserved.get(name))
                    for name, allocated in (status.get("finished_phase_allocated_gib") or {}).items()]
        failed = (status["failed_phase"], status.get("failed_phase_allocated_gib"),
                  status.get("failed_phase_reserved_gib"))
    else:
        found = list(FAILED_LINE.finditer(log or ""))
        if not found or found[-1].group(1) != stage:   # no failure in the log, or the log of another run
            return []
        finished = []
        for line in log[found[-1].end():].splitlines()[1:]:
            row = FINISHED_LINE.match(line)
            if row is None:
                break
            finished.append((row.group(1), float(row.group(2)), float(row.group(3))))
        failed = (stage.rpartition(" ")[2], _gib_or_none(found[-1].group(2)), _gib_or_none(found[-1].group(3)))
        source = f"; {FROM_LOG}"
    scope = SCOPES[driver]["memory"]
    forward = failed_forward(stage, status.get("warmup", warmup))
    out = []
    for name, allocated, reserved_gib in finished:
        _gib_values(out, forward, allocated, reserved_gib, f"{scope}; {FINISHED_BEFORE_FAILURE}{source}", phase=name)
    _gib_values(out, forward, failed[1], failed[2], f"{scope}; {FAILED_UP_TO_FAILURE}{source}", phase=failed[0])
    return out


def native_values(status, driver="native-runner"):
    """The values of a status file of ``tools/tier2_reference/runner.py``: one row of ``forwards`` per forward. With
    ``--warmup`` the first is cold and the later ones warm, and without it the one forward is cold
    (``tools/tier2_reference/measurement.py:27``)."""
    scope = SCOPES[driver]
    out = []
    for k, row in enumerate(status.get("forwards") or []):
        forward = "cold" if k == 0 else ("warm" if k == 1 else f"warm{k}")
        _gib_values(out, forward, row.get("allocated_peak_gib"), row.get("reserved_peak_gib"), scope["memory"])
        _seconds(out, forward, row.get("execute_s"), scope["time"])
    return out


def official_af3_values(status):
    """The values of a status file of ``official_af3_memory.py full``. Its peak never resets, so the in-use peak of
    the first execution is ``cold`` and the run's peak, after every execution, is ``process``. Each execution's
    seconds come from ``execute_seconds``: the first is cold, the later ones warm. Compilation has its own value."""
    scope = SCOPES["official-af3"]
    out = []
    if status.get("first_execution_allocated_peak_gib") is not None:
        out.append(value("peak_memory", "xla_in_use_peak", status["first_execution_allocated_peak_gib"], "GiB",
                         XLA_IN_USE, forward="cold", scope=scope["memory"]))
    if status.get("allocated_peak_gib") is not None:
        out.append(value("peak_memory", "xla_in_use_peak", status["allocated_peak_gib"], "GiB", XLA_IN_USE,
                         forward="process", scope=scope["memory"]))
    if status.get("reserved_peak_gib") is not None:
        out.append(value("peak_memory", "xla_pool", status["reserved_peak_gib"], "GiB", XLA_POOL, forward="process",
                         scope=f"{scope['pool']}, key {status.get('reserved_source')}"))
    _seconds(out, None, status.get("compile_s"), scope["compile"], quantity="compile_seconds")
    executions = status.get("execute_seconds") or ([status["execute_s"]] if status.get("execute_s") else [])
    for k, seconds in enumerate(executions):
        _seconds(out, "cold" if k == 0 else ("warm" if k == 1 else f"warm{k}"), seconds, scope["time"],
                 cold=COLD_WITHOUT_COMPILE)
    return out


CONVERTERS = {
    "official_model": lambda status: streamfold_values(status, "official_model"),
    "boltz2_model": lambda status: streamfold_values(status, "boltz2_model"),
    "native-runner": native_values,
    "official-af3": official_af3_values,
}
# The input facts that a converter reads from its runner's status, as (status key, input key): the AF3 driver's token
# count without padding, and the bucket that ran, padding included (benchmarks/run/official_model.py:80-81).
STATUS_INPUT = {"official_model": (("tokens", "tokens"), ("run_bucket", "run_bucket"), ("run_bucket", "padded_tokens"))}


def build(fmt, status, *, ended=None, profiled="none", groups=None):
    """A record from a runner's status file. ``fmt`` is a key of :data:`CONVERTERS`. ``groups`` fills the other
    groups, such as ``{"run": {...}, "configuration": {...}}``. A run that did not fit keeps no value, and a profiled
    run keeps no time and no peak."""
    record = empty()
    for group, fields in (groups or {}).items():
        record[group].update(fields)
    record["run"]["profiled"] = profiled
    record["outcome"] = outcome(status, ended=ended)
    record["runner_status"] = status
    for key, field in STATUS_INPUT.get(fmt, ()):   # the input that ran, over what the input group expected
        if (status or {}).get(key) is not None:
            record["input"][field] = status[key]
    if record["outcome"]["status"] == "oom":   # the reading that judges a co-tenant, and where it came from
        record["outcome"]["cotenant_gib"], record["outcome"]["cotenant_source"] = cotenant_reading(record)
    if record["outcome"]["status"] in WITH_VALUES:
        values = CONVERTERS[fmt](status)
        record["values"] = [v for v in values if profiled == "none" or v["metric"] not in PROFILED_OUT]
    return record


def exit_code(record):
    """The exit code of a record: 0 fit or skipped, 3 memory, 4 coordinates, 5 refused, 6 bits, 7 host memory, 1 else."""
    return EXIT_CODES.get(record["outcome"]["status"], 1)


# PyTorch's out-of-memory message: the card's total, its free memory and the failed process's memory, each in the
# units of c10's format_size. Other processes' lines may stand between the second and the third.
OOM_MEMORY = re.compile(r"total capacity of ([\d.]+) (bytes|KiB|MiB|GiB) of which ([\d.]+) (bytes|KiB|MiB|GiB) is "
                        r"free\..*?this process has ([\d.]+) (bytes|KiB|MiB|GiB) memory in use", re.S)
GIB_OF = {"bytes": 2.0 ** -30, "KiB": 2.0 ** -20, "MiB": 2.0 ** -10, "GiB": 1.0}


def foreign_at_failure(line):
    """The GiB on the card outside the failed process as PyTorch's out-of-memory message ran: the total less the free
    memory less that process's. None when ``line`` holds no such message."""
    found = OOM_MEMORY.search(line or "")
    if found is None:
        return None
    total, free, ours = (float(found.group(i)) * GIB_OF[found.group(i + 1)] for i in (1, 3, 5))
    return max(total - free - ours, 0.0)


def cotenant_reading(record):
    """The GiB outside our processes that judges a failure, and its source. ``message``: the out-of-memory message of
    the failure line (:func:`foreign_at_failure`). ``samples``: the run's largest sample (:class:`LinkSampler`), which
    misses a co-tenant of the last LINK_PERIOD_S seconds. (None, None) when neither holds a number."""
    found = foreign_at_failure((record.get("outcome") or {}).get("failure_line"))
    if found is not None:
        return round(found, 3), "message"
    found = (record.get("provenance") or {}).get("foreign_memory_max_gib")
    return (found, "samples") if isinstance(found, (int, float)) else (None, None)


def beside_cotenant(record):
    """True when the card held more than COTENANT_GIB outside our processes as the run failed."""
    found, _ = cotenant_reading(record)
    return found is not None and found > COTENANT_GIB


# ---- the run of one runner, and its provenance ----------------------------------------------------------------------

LINK_PERIOD_S = 10.0   # the seconds between two readings of the PCIe link and the card's memory
TERM_GRACE_S = 60.0    # the seconds that a runner gets to end after SIGTERM, before SIGKILL
# More memory than this on the card outside our processes names a co-tenant, beside which a GPU out-of-memory error
# bounds no ceiling (gate 22, decision rule 8).
COTENANT_GIB = 1.0


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _output(cmd, timeout=30):
    """The stripped output of ``cmd``, or None when it cannot run or fails."""
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_state():
    """The checkout's commit, with ``-dirty`` when a tracked file differs, and the count of changed tracked files."""
    described = _output(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=9"])
    changed = _output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])
    return {"commit": described, "dirty_files": None if changed is None else len(changed.splitlines())}


def visible_card():
    """The nvidia-smi name of the card that CUDA uses first, or None when it is not certain.

    The card guard exports that card's bus as SF_CARD_BUS (benchmarks/cluster/card_guard.sh:125-130,276). A UUID in
    CUDA_VISIBLE_DEVICES names one card. An index names the same card in nvidia-smi's list only under
    CUDA_DEVICE_ORDER=PCI_BUS_ID, as nvidia-smi numbers the cards in PCI order and CUDA by default does not. A machine
    with one card leaves no doubt.
    """
    if os.environ.get("SF_CARD_BUS"):
        return os.environ["SF_CARD_BUS"]
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if first.startswith(("GPU-", "MIG-")):
        return first
    if first.isdigit() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return first
    cards = _output(["nvidia-smi", "-L"])
    return "0" if cards is not None and len(cards.splitlines()) == 1 else None


def card_identity(card=None):
    """The name, UUID, PCI bus and driver of ``card`` from nvidia-smi, as tools/tier2_reference/runner.py:90-101 reads
    them. Empty without nvidia-smi, or when :func:`visible_card` is not certain of the card."""
    if shutil.which("nvidia-smi") is None:
        return {}
    card = card or visible_card()
    if card is None:
        return {}
    text = _output(["nvidia-smi", f"--id={card}",
                    "--query-gpu=name,uuid,pci.bus_id,driver_version", "--format=csv,noheader"])
    values = [v.strip() for v in (text or "").split(",")]
    return dict(zip(("gpu", "gpu_uuid", "pci_bus", "driver"), values)) if len(values) == 4 else {}


NO_CUDA = "no CUDA device is visible: run it on a GPU node, inside a Slurm job"


def cuda_visible():
    """Whether this process sees a CUDA device: nvidia-smi lists a GPU, and CUDA_VISIBLE_DEVICES does not hide them
    all. A login node has no GPU, so a run there refuses without naming any node."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return False
    listed = _output(["nvidia-smi", "-L"]) if shutil.which("nvidia-smi") else None
    return any(line.startswith("GPU") for line in (listed or "").splitlines())


def card_of_record(node, bus):
    """True when the node and the bus are a row of ``benchmarks/cluster/README.md`` whose roles hold ``time``."""
    if not node or not bus:
        return None
    return any("time" in row["roles"].split(",") for row in load_script("node_cards").rows_of_bus(node, bus))


def other_jobs_of_ours():
    """The IDs of our other running Slurm jobs on this node, from squeue, as benchmarks/fuse/tier1_timing.sh:145-151
    reads them. None outside a Slurm job or without squeue."""
    job, node = os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")
    if not job or not node or shutil.which("squeue") is None:
        return None
    text = _output(["squeue", "-a", "-h", "-u", os.environ.get("USER", ""), "-w", node, "-t", "RUNNING", "-o", "%i"])
    return None if text is None else sorted(i for i in text.split() if i != job)


def provenance(card=None):
    """The job, the node, the card and the checkout of this process, read now."""
    identity = card_identity(card)
    node = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    return {"job": os.environ.get("SLURM_JOB_ID"), "node": node, **identity,
            "card_of_record": card_of_record(node, identity.get("pci_bus")), **git_state(),
            "other_jobs_of_ours_start": other_jobs_of_ours()}


def process_tree(*roots):
    """The IDs of ``roots`` and of every process below them, from ps. Only the roots when ps gives no table."""
    children = {}
    for line in (_output(["ps", "-A", "-o", "pid=,ppid="]) or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, todo = set(roots), list(roots)
    while todo:
        for child in children.get(todo.pop(), ()):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


class LinkSampler(threading.Thread):
    """Read one card every LINK_PERIOD_S seconds, as the NVML sampler of official_af3_memory.py:1066-1091 reads it: the
    PCIe link generation and width, the memory in use and the compute processes. It reads nothing without nvidia-smi.

    The memory in use less that of our processes, this one and every process below it, is a co-tenant's. One call
    reads the memory in use, and a call before it and one after it read the processes. The larger of our two
    readings counts, so memory that our process takes or frees between the calls never reads as a co-tenant's. A
    sample in which nvidia-smi gives no number for one of our processes reads no co-tenant."""

    def __init__(self, card, child=None):
        super().__init__(daemon=True)
        self.card, self.samples, self.done = card, [], threading.Event()
        self.roots = (os.getpid(),) + ((child,) if child else ())
        self.foreign_gib, self.foreign_pids = [], set()

    def processes(self):
        """{process ID: MiB, or None without a number} of the card's compute processes, or None when the call fails."""
        text = _output(["nvidia-smi", f"--id={self.card}", "--format=csv,noheader,nounits",
                        "--query-compute-apps=pid,used_memory"])
        if text is None:
            return None
        found = {}
        for line in text.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit():
                found[int(parts[0])] = int(parts[1]) if parts[1].isdigit() else None
        return found

    def read_once(self):
        before = self.processes()
        text = _output(["nvidia-smi", f"--id={self.card}", "--format=csv,noheader,nounits",
                        "--query-gpu=pcie.link.gen.current,pcie.link.width.current,memory.used"])
        after = self.processes()
        parts = [p.strip() for p in (text or "").split(",")]
        if len(parts) == 3 and all(p.isdigit() for p in parts[:2]):
            self.samples.append([int(parts[0]), int(parts[1])])
        if len(parts) != 3 or not parts[2].isdigit() or before is None or after is None:
            return
        ours = process_tree(*self.roots)
        self.foreign_pids.update(pid for pid in (*before, *after) if pid not in ours)
        mine = [[mib for pid, mib in listed.items() if pid in ours] for listed in (before, after)]
        if any(None in values for values in mine):
            return
        self.foreign_gib.append(max(int(parts[2]) - max(sum(values) for values in mine), 0) / 1024)

    def run(self):
        if not self.card or shutil.which("nvidia-smi") is None:
            return
        while not self.done.is_set():
            self.read_once()
            self.done.wait(LINK_PERIOD_S)

    def summary(self):
        memory = {"memory_samples": len(self.foreign_gib),
                  "foreign_memory_max_gib": round(max(self.foreign_gib), 3) if self.foreign_gib else None,
                  "foreign_pids": sorted(self.foreign_pids)}
        if not self.samples:
            return {"link_samples": 0, "link_max_gen": None, "link_min_gen": None, "link_min_width": None, **memory}
        return {"link_samples": len(self.samples), "link_max_gen": max(s[0] for s in self.samples),
                "link_min_gen": min(s[0] for s in self.samples), "link_min_width": min(s[1] for s in self.samples),
                **memory}


def run_child(cmd, *, env=None, log=None, timeout=None, card=None):
    """Run ``cmd`` to its end and say how it ended, as a runner cannot write its own end after a kill.

    ``ended`` is ``time_limit`` when ``timeout`` seconds passed, the class of ``failure_rules.sigterm_class`` when a
    SIGTERM reached this process (Slurm's time limit or a cancel), ``host_oom`` when the child died of SIGKILL while
    the cgroup's OOM kill counter rose (``failure_rules.oom_kill_count``), and None otherwise.
    """
    probe = load_script("failure_rules")
    slurm_end, kills_before = probe.slurm_end_epoch(), probe.oom_kill_count()
    started, ended, terms = utc_now(), None, []
    with open(log, "ab") if log else open(os.devnull, "wb") as handle:
        proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        sampler = LinkSampler(card, child=proc.pid)
        sampler.start()
        previous = None
        if threading.current_thread() is threading.main_thread():
            def on_term(signum, frame):
                terms.append(time.time())
                proc.send_signal(signal.SIGTERM)
            previous = signal.signal(signal.SIGTERM, on_term)
        deadline = None if timeout is None else time.monotonic() + timeout
        stop_at = None
        try:
            while True:
                try:
                    returncode = proc.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    if deadline is not None and now > deadline and stop_at is None:
                        ended, stop_at = "time_limit", now + TERM_GRACE_S
                        proc.terminate()
                    if terms and stop_at is None:
                        stop_at = now + TERM_GRACE_S
                    if stop_at is not None and now > stop_at:
                        proc.kill()
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
            sampler.done.set()
            sampler.join(LINK_PERIOD_S)   # its last reading, so the summary holds it
    if terms:
        ended = probe.sigterm_class(terms[0], slurm_end)
    elif ended is None and returncode == -signal.SIGKILL:
        kills_after = probe.oom_kill_count()
        if kills_before is not None and kills_after is not None and kills_after > kills_before:
            ended = "host_oom"
    return {"returncode": returncode, "ended": ended, "run_start": started, "run_end": utc_now(),
            **sampler.summary()}


def tool_version(tool):
    """The last line of ``TOOL --version``, or None."""
    text = _output([tool, "--version"]) if tool else None
    return text.splitlines()[-1] if text else None


def input_group(path, key, *, crop=None):
    """The input group of a record. ``path`` is a prepared folder of ``benchmarks/inputs/prepare_inputs.sh`` or a batch
    file. ``key`` picks the facts of one program from the folder's ``manifest.json``: ``af3`` or ``boltz2``.

    ``padded_tokens`` is the token count that the program ran, padding included: the AF3 batch's bucket, which
    official AF3 runs, and the token count for Boltz-2, which has no buckets. Our AF3 driver pads a bucket above 5,120
    to the next multiple of 128 (benchmarks/run/official_model.py:228-237), and streamfold run then records the bucket
    that ran. A ratio joins two runs of one padded count only (benchmarks/collect.py).

    A batch file gets ``batch_sha256``, the SHA-256 of the file, as a manifest names its batch
    (benchmarks/inputs/crop_input.py), so a record names its input without a manifest. Its ``tokens`` come from the
    AF3 driver's status (:data:`STATUS_INPUT`), whose ``num_tokens`` is the input bucket and ``tokens`` the count.
    The manifest's ``fold_input_sha256`` also identifies a common source when native formats do not share a batch."""
    path = Path(path)
    if path.is_file():
        return {"input": path.name, "input_kind": "synthetic", "batch_file": str(path), "batch_sha256": file_sha256(path)}
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    facts = manifest.get(key, {})
    name = (path.parent.parent.name + f"/n{crop}") if crop is not None else path.name
    return {"input": name, "input_kind": "crop" if crop is not None else "complex", "folder": str(path),
            "tokens": facts.get("tokens"), "run_bucket": facts.get("run_bucket"), "atoms": facts.get("atoms"),
            "msa_rows": facts.get("msa_rows"), "batch_sha256": facts.get("sha256"),
            "fold_input_sha256": manifest.get("fold_input_sha256"), "ccd_sha256": manifest.get("ccd_sha256"),
            "padded_tokens": facts.get("run_bucket") if key == "af3" else facts.get("tokens")}


def file_sha256(path):
    """The SHA-256 of the file at ``path``, from the shared helper ``tools/hashing.py``."""
    return load_script("hashing").sha256(path)


def run_id(order):
    return f"{os.environ.get('SLURM_JOB_ID') or 'local'}:{order if order is not None else 0}"


def compile_cache_empty(folder):
    """Whether a compile cache folder is empty, so the run's first forward is cold. None when no folder is named."""
    if not folder:
        return None
    return not Path(folder).is_dir() or not any(Path(folder).iterdir())


def measure(cmd, *, fmt, out, env=None, timeout=None, profiled="none", tool=None, groups=None, cache=None):
    """Run one runner as a child, then build its record from ``OUT/status.json``: the provenance before and after the
    run, how the run ended (:func:`run_child`) and the outcome and values (:func:`build`). A failed child changes an
    otherwise-fit status to error. ``cache`` is the run's own compile cache, read before the run: a cold value is
    accepted only when it was empty. The caller writes the record."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    if status_path.exists():
        status_path.unlink()   # a file left by an earlier try must not stand for this run
    groups = {group: dict(fields) for group, fields in (groups or {}).items()}
    run = groups.setdefault("run", {})
    run.update(run_id=run_id(run.get("order_in_job")), command=[str(c) for c in cmd], log="run.log")
    found = provenance()
    profiler = (shutil.which(tool) or str(Path(tool).resolve())) if tool and profiled != "none" else None
    found.update(tool_path=profiler, tool_version=tool_version(profiler) if profiler else None,
                 compile_cache_empty=compile_cache_empty(cache), compile_cache=str(cache) if cache else None)
    ended = run_child(cmd, env=env, log=out / "run.log", timeout=timeout, card=found.get("pci_bus"))
    found.update({k: v for k, v in ended.items() if k != "ended"}, other_jobs_of_ours_end=other_jobs_of_ours())
    groups["provenance"] = {**found, **groups.get("provenance", {})}
    status = json.loads(status_path.read_text()) if status_path.is_file() else None
    child_end = ended["ended"]
    if child_end is None and ended["returncode"] != 0 and outcome(status)["status"] == "fit":
        child_end = "error"
    return build(fmt, status, ended=child_end, profiled=profiled, groups=groups)


def refusal(reason, groups=None):
    """The record of a run that its command declined before any runner started."""
    rec = build("official_model", None, groups=groups)
    rec["outcome"] = {"status": "refused", "failure_class": "refused", "failure_phase": "arguments",
                      "failure_line": reason}
    return rec


# ---- the command line -----------------------------------------------------------------------------------------------

def parse_sets(items):
    """``GROUP.KEY=VALUE`` items as groups. A VALUE that reads as JSON keeps its type, else it stays a string."""
    groups = {}
    for item in items or ():
        key, sep, text = item.partition("=")
        group, dot, name = key.partition(".")
        if not sep or not dot or group not in GROUPS or group == "values":
            raise SystemExit(f"--set takes GROUP.KEY=VALUE with a group of {', '.join(GROUPS[:-1])}, not {item!r}")
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = text
        groups.setdefault(group, {})[name] = parsed
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a runner and write its record, write a record from a status "
                                     "file or a refusal, or read one field of a JSON file.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "run CMD after --, then write OUT/record.json from OUT/status.json"),
                       ("convert", "write OUT/record.json from a runner's status file"),
                       ("refuse", "write OUT/record.json of a run declined before it started, and exit 5")):
        one = sub.add_parser(name, help=text)
        one.add_argument("--out", type=Path, required=True)
        one.add_argument("--set", action="append", metavar="GROUP.KEY=VALUE")
        one.add_argument("--input", type=Path, help="the prepared folder or the batch file, for the input group")
        one.add_argument("--input-key", choices=("af3", "boltz2"), help="the program facts of the folder's manifest")
        one.add_argument("--crop", type=int)
        if name == "refuse":
            one.add_argument("--reason", required=True)
            continue
        one.add_argument("--format", required=True, choices=sorted(CONVERTERS))
        one.add_argument("--profiled", choices=PROFILERS, default="none")
        if name == "convert":
            one.add_argument("--status", type=Path, required=True, help="the runner's status file; missing is a crash")
            one.add_argument("--ended", choices=("time_limit", "cancelled", "host_oom", "error"),
                             help="an end that the caller saw and the runner could not write")
        else:
            one.add_argument("--timeout", type=float, help="seconds before the run ends as a time limit")
            one.add_argument("--tool", help="the profiler, for its version")
            one.add_argument("--cache", help="the run's own compile cache, which must be empty for a cold value")
            one.add_argument("cmd", nargs=argparse.REMAINDER, help="-- and the runner's command")
    status = sub.add_parser("status", help="print the outcome status of a record, or 'missing'")
    status.add_argument("record", type=Path)
    status.add_argument("--cotenant", action="store_true",
                        help="print oom_cotenant for a GPU out-of-memory error beside a co-tenant (beside_cotenant)")
    get = sub.add_parser("get", help="print one field of a JSON file, such as af3.run_bucket, or nothing")
    get.add_argument("file", type=Path)
    get.add_argument("key")
    sub.add_parser("time-left", help="print the whole seconds left in this Slurm job, or nothing outside a job "
                   "(failure_rules.slurm_end_epoch)")
    args = parser.parse_args(argv)
    if args.command == "time-left":
        end = load_script("failure_rules").slurm_end_epoch()
        if end is not None:
            print(int(end - time.time()))
        return 0
    if args.command == "status":
        try:
            found = read(args.record)
            state = found["outcome"]["status"]
        except (OSError, ValueError, KeyError):
            print("missing")
            return 0
        if args.cotenant and state == "oom":   # the search's log names the source that judged the co-tenant
            gib, source = cotenant_reading(found)
            print(f"record.py: {args.record}: {gib} GiB outside our processes, from the {source or 'no reading'}",
                  file=sys.stderr)
        print("oom_cotenant" if args.cotenant and state == "oom" and beside_cotenant(found) else state)
        return 0
    if args.command == "get":
        try:
            found = json.loads(args.file.read_text())
            for part in args.key.split("."):
                found = found[part]
        except (OSError, ValueError, KeyError, TypeError):
            return 1
        print(found if not isinstance(found, (dict, list)) else json.dumps(found))
        return 0
    if (args.out / RECORD).exists():
        parser.error(f"{args.out} holds a record already: a record stands for one run")
    groups = parse_sets(args.set)
    if args.input is not None:
        groups["input"] = {**input_group(args.input, args.input_key, crop=args.crop), **groups.get("input", {})}
    if args.command == "refuse":
        record = refusal(args.reason, groups)
    elif args.command == "convert":
        found = json.loads(args.status.read_text()) if args.status.is_file() else None
        record = build(args.format, found, ended=args.ended, profiled=args.profiled, groups=groups)
    else:
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not cmd:
            parser.error("run needs the runner's command after --")
        if cuda_visible():
            record = measure(cmd, fmt=args.format, out=args.out, timeout=args.timeout, profiled=args.profiled,
                             tool=args.tool, groups=groups, cache=args.cache)
        else:
            record = refusal(NO_CUDA, groups)
    print(f"record {write(record, args.out)}: {record['outcome']['status']}"
          + (f" ({record['outcome'].get('failure_line')})" if record["outcome"]["status"] != "fit" else ""))
    return exit_code(record)


if __name__ == "__main__":
    sys.exit(main())
