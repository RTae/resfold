"""Fit the memory tables used by AF3's automatic mode selection.

The calibration protocol separates GPU, allocator, sample count and rung.
Relative least squares fits reserved and allocated need above residency at four or more lengths.
The resolver uses the larger fit; offload need also respects the trunk's fitted peak.
Rows without measured residency retain the recorded linear residency model and source label.

See README.md for collection, supplied calibration CSVs and output options.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# The checkout's package, for a Python without it installed: the allocator module needs the standard library only.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())))
from src.runtime.allocator import EXPANDABLE_SEGMENTS, PYTORCH_DEFAULT, allocator_name, selecting

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
DATA = REPO / "benchmarks" / "figures" / "data" / "streamfold"
DATA_FILES = ("ceiling_probes_triton.csv", "ceiling_probes_lifetime_fixes.csv", "ceiling_probes_offload.csv",
               "benchmark_runs_timing_20260926.csv", "cache_release_n4096.csv",
               "offload_host_memory_whole_run_h100.csv")
GIB = 2**30
FORMAT_VERSION = 3                 # 3: each table names its allocator
PAIR_BYTES = 128 * 2               # one BF16 pair entry of 128 channels
RESIDENT_A, RESIDENT_B = 1.068, 6.5e-5
MIN_LENGTHS = 4                    # three coefficients and one degree of freedom
RUNGS = ("store", "store+offload-diffusion", "recompute", "recompute+offload-diffusion")
BASE = {"store+offload-diffusion": "store", "recompute+offload-diffusion": "recompute"}
MODES = ("store", "recompute")
RECOMPUTE_BAND = 256
PHASES = ("trunk", "diffusion", "confidence")
# The settings of every table: src.models.af3.modes.PROTOCOL, which the resolver compares a run with.
# Each table also names its allocator, and the resolver takes only a table of the run's allocator.
PROTOCOL = {"kernels": "triton", "precision": "official", "band_rows": 128, "cuda_graph": True,
            "release_cache": True}
PROTOCOL_NOTE = (f"3 trunk passes; store runs one triangle-multiplication band, recompute bands of {RECOMPUTE_BAND} "
                 f"rows; each table names its allocator: {EXPANDABLE_SEGMENTS} "
                 f"({selecting(EXPANDABLE_SEGMENTS)}, the default of official_model.py and fold_target.py) "
                 f"or {PYTORCH_DEFAULT} ({selecting(PYTORCH_DEFAULT)}, PyTorch's default allocator)")
FALLBACK_GPU = "H100 PCIe"
# The gate's configuration IDs (benchmarks/fuse/ceiling_probe.py) and the rung each one runs. The records keep the old
# IDs, which collect maps to the new ones (configuration_ids.py). S-recompute-triton is S-recompute on the Triton contraction, which does
# not change the peak. S-recompute-exact runs one band and is no rung of the ladder. Nor is S-recompute-offload-whole,
# which runs the whole-run offload (--offload-whole) and so holds less memory than its rung recompute+offload-diffusion.
ARM_RUNGS = {"S": "store", "S-offload-diffusion": "store+offload-diffusion", "S-recompute": "recompute",
             "S-recompute-triton": "recompute", "S-recompute-offload-diffusion": "recompute+offload-diffusion",
             # the IDs of the offload list (benchmarks/fuse/ceiling_probe.py RETIRED)
             "S-offload-pair-diffusion": "store+offload-diffusion",
             "S-recompute-offload-pair-diffusion": "recompute+offload-diffusion"}
RUNG_ARMS = {"store": "S", "store+offload-diffusion": "S-offload-pair-diffusion", "recompute": "S-recompute",
             "recompute+offload-diffusion": "S-recompute-offload-pair-diffusion"}
# ID suffixes that keep the calibration protocol. +expandable names the allocator, which the table key holds.
# Every other suffix (+nograph, +no-release-cache, ...) leaves the protocol.
# Offload runs from commits c848668 to 9a6842b copied the pair to pinned host memory in unmarked folders (only
# offload_pinned=True in their status.json marks them). Pinned and pageable copies give the same device peaks
# (offload_host_memory_whole_run_h100.csv), so both keep the protocol. "pinned" guards a suffix no script writes.
SAME_PROTOCOL = {"", "200steps", "pinned"}
ALLOCATOR_SUFFIX = {EXPANDABLE_SEGMENTS: "expandable"}   # the ID suffix and folder suffix of an allocator
COLUMNS = ("arm", "rung", "samples", "allocator", "tokens", "steps", "status", "allocated_peak_gib", "reserved_peak_gib",
           "resident_gib", "resident_source", "peak_phase", *(f"{p}_reserved_gib" for p in PHASES), "job", "commit",
           "gpu", "torch")
RUN_DIR = re.compile(r"^(?P<arm>.+?)(?P<expandable>-expandable)?(?P<nograph>-nograph)?(?P<pinned>-pinned)?"
                     r"(?:-samples(?P<samples>\d+))?_n(?P<n>\d+)_s(?P<steps>\d+)_j(?P<job>[^/]+)$")


def resident_formula(tokens: int) -> float:
    return RESIDENT_A + RESIDENT_B * tokens


def allocator_suffix(allocator: str) -> str:
    """The ID suffix of a non-default allocator: ``expandable`` for expandable segments."""
    return ALLOCATOR_SUFFIX.get(allocator, allocator)


def gpu_name(name: str | None) -> str | None:
    if not name:
        return None
    return re.sub(r"^NVIDIA\s+", "", name.strip())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


# ------------------------------------------------------------------ collect


def command_flags(command: str) -> dict:
    """The flags of the ``official_model.py`` line of a command: ``{"--band": "128", "--cuda-graph": True}``."""
    lines = [line for line in command.splitlines() if "official_model.py" in line] or command.splitlines()
    tokens = " ".join(lines[-1:]).split()
    flags = {}
    for i, token in enumerate(tokens):
        if token.startswith("--"):
            following = tokens[i + 1] if i + 1 < len(tokens) else None
            flags[token] = following if following is not None and not following.startswith("--") else True
    return flags


def protocol_ok(flags: dict | None, status: dict | None = None) -> bool:
    """Whether a run kept the calibration protocol. ``flags`` is None when the run recorded no command.

    ``official_model.py`` defaults to the Triton kernels and bands of 128 rows, so a missing flag keeps them.
    A run with the whole-run offload holds less memory than its rung, so it leaves the protocol. Runs from before
    2026-09-29 record it as ``stream`` and ``--stream``, later runs as ``offload_whole`` and ``--offload-whole``, and
    the runs of the offload list as ``sampler_bands``, a pinned pair item or the sampler's bands, and their flags.
    ``pair:diffusion`` is the diffusion offload of a rung, which keeps the protocol.
    """
    if (status or {}).get("cuda_graph") is False or any((status or {}).get(k)
                                                        for k in ("offload_whole", "stream", "sampler_bands")):
        return False
    if flags is None:
        return True
    return (flags.get("--kernels", "triton") == "triton" and flags.get("--band", "128") == "128"
            and "--fp32" not in flags and "--no-release-cache" not in flags and "--cuda-graph" in flags
            and "--offload-whole" not in flags and "--stream" not in flags and "--sampler-bands" not in flags   # old spelling, kept for the check across the rename
            and flags.get("--offload", True) in (True, "none", "pair:diffusion"))


def rung_of(mode: str | None, band, offload: bool) -> str | None:
    """The rung of a run in ``mode`` with triangle-multiplication ``band`` (None: one band), or None."""
    if mode not in MODES:
        return None
    if (mode == "recompute" and band != RECOMPUTE_BAND) or (mode == "store" and band is not None):
        return None
    return mode + ("+offload-diffusion" if offload else "")


def status_rung(status: dict, command: str) -> str | None:
    """The rung of one sf_ceiling.sh run, or None for a run outside the calibration protocol."""
    if status.get("mode") in MODES:
        mode = status["mode"]
    elif "lean" in status:
        mode = "recompute" if status["lean"] else "store"
    else:
        return None
    if not protocol_ok(command_flags(command) if command else None, status):
        return None
    return rung_of(mode, status.get("trimul_band"), bool(status.get("offload_pair")))


def flags_rung(flags: dict) -> str | None:
    """The rung of an ``official_model.py`` command line, for data files that record the flags only.

    Command lines from before 2026-09-27 carry the removed flags ``--lean`` (recompute mode, one band unless
    ``--trimul-band`` names one) and ``--offload-pair``, and those from before 2026-09-29 carry ``--offload`` alone.
    Both mean ``--offload-diffusion``, as ``--offload pair:diffusion`` does in a command of the offload list.
    """
    if "--lean" in flags:
        mode, band = "recompute", flags.get("--trimul-band", "0")
    else:
        mode = flags.get("--mode", "store")
        band = flags.get("--trimul-band", str(RECOMPUTE_BAND) if mode == "recompute" else "0")
    if not protocol_ok(flags):
        return None
    before = ("--offload-diffusion", "--offload-pair")   # old spelling, kept for the check across the rename
    offload = any(flag in flags for flag in before) or flags.get("--offload") in (True, "pair:diffusion")
    return rung_of(mode, None if str(band) == "0" else int(band), offload)


def collect_run(folder: Path) -> dict | None:
    match = RUN_DIR.match(folder.name)
    status_path = folder / "status.json"
    if not match or not status_path.is_file():
        return None
    try:
        status = json.loads(status_path.read_text())
    except ValueError:
        return None
    command = (folder / "command.txt").read_text() if (folder / "command.txt").is_file() else ""
    commit = next((line.split(None, 1)[1] for line in command.splitlines() if line.startswith("commit ")), None)
    # command.txt records PYTORCH_CUDA_ALLOC_CONF too, but an empty value meant PyTorch's default allocator
    # before official_model.py set expandable segments by default, so only the folder name is read.
    allocator = status.get("allocator") or (EXPANDABLE_SEGMENTS if match["expandable"] else PYTORCH_DEFAULT)
    gpu = status.get("gpu")
    log = folder / "probe.log"
    if gpu is None and log.is_file():
        found = re.search(r"^gpu (.+?)  N=", log.read_text(errors="replace"), re.M)
        gpu = found.group(1) if found else None
    arm = match["arm"]
    variants = [v for v, on in ((allocator_suffix(allocator), allocator != PYTORCH_DEFAULT),
                                ("nograph", match["nograph"]), ("pinned", match["pinned"])) if on]
    tokens = status.get("num_tokens") or int(match["n"])
    resident = status.get("resident_gib")
    phases = status.get("phase_reserved_gib") or {}
    return dict(
        arm="+".join([arm, *variants]), rung=status_rung(status, command),
        samples=status.get("samples") or int(match["samples"] or 1), allocator=allocator, tokens=int(tokens),
        steps=status.get("steps") or int(match["steps"]), status=status.get("status"),
        allocated_peak_gib=status.get("allocated_peak_gib"), reserved_peak_gib=status.get("reserved_peak_gib"),
        resident_gib=resident, resident_source="measured" if resident is not None else None,
        peak_phase=status.get("peak_phase"), **{f"{p}_reserved_gib": phases.get(p) for p in PHASES},
        job=match["job"], commit=commit, gpu=gpu_name(gpu), torch=status.get("torch"))


def collect(root: Path) -> list[dict]:
    rows = []
    for status_path in sorted(root.glob("*/*/status.json")):
        row = collect_run(status_path.parent)
        if row is not None:
            rows.append(row)
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write the collected rows under the configuration IDs of the offload list."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import configuration_ids  # benchmarks/run/configuration_ids.py: the records keep their old IDs

    rows = configuration_ids.map_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in COLUMNS})


# ------------------------------------------------------------------ read


def _float(value) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def normalize(raw: dict, source: str, gpu_if_missing: str | None) -> dict:
    """One row of any known data file as a row of :data:`COLUMNS` plus its file."""
    if "host_memory" in raw and "settings" in raw:        # offload_host_memory_whole_run_h100.csv
        flags = command_flags(raw["settings"].split(",")[0])
        rung = flags_rung(flags)
        row = dict(arm=RUNG_ARMS.get(rung, "unknown"), rung=rung, samples=1, tokens=int(raw["tokens"]),
                   steps=flags.get("--steps"), status=raw["status"], allocated_peak_gib=raw.get("allocated_peak_gib"),
                   reserved_peak_gib=raw.get("reserved_peak_gib"), job=raw.get("job"), commit=raw.get("commit"),
                   gpu=raw.get("gpu"))
    elif "tokens" in raw:                                  # a collect CSV
        row = {key: raw.get(key) or None for key in COLUMNS}
        row["tokens"], row["samples"] = int(raw["tokens"]), int(raw.get("samples") or 1)
    elif "cache_release" in raw:                          # cache_release_n4096.csv
        arm = {"lean": "S-recompute", "fast": "S"}.get(raw["mode"], raw["mode"])
        if raw["cache_release"] != "on":
            arm += "+no-release-cache"
        row = dict(arm=arm, samples=int(raw.get("samples") or 1), tokens=int(raw["N"]), steps=raw.get("steps"),
                   status="fit", allocated_peak_gib=raw.get("allocated_peak_gib"),
                   reserved_peak_gib=raw.get("reserved_peak_gib"), peak_phase=raw.get("peak_phase"),
                   job=raw.get("job"), commit=raw.get("commit"), gpu=raw.get("gpu"))
    elif "reserved or pool GiB" in raw:                   # the ceiling gate's probe rows
        row = dict(arm=raw["arm"], samples=1, tokens=int(raw["N"]),
                   steps=200 if raw["arm"].endswith("+200steps") else 20, status=raw["status"],
                   allocated_peak_gib=raw.get("allocated or in-use peak GiB"),
                   reserved_peak_gib=raw.get("reserved or pool GiB"), peak_phase=raw.get("phase of peak"),
                   job=raw.get("job"), commit=raw.get("commit"))
    elif "reserved_peak_gib" in raw:                      # the benchmark gate's rows
        row = dict(arm=raw["arm"], samples=1, tokens=int(raw["N"]), steps=raw.get("steps"), status=raw["status"],
                   allocated_peak_gib=raw.get("allocated_peak_gib"), reserved_peak_gib=raw.get("reserved_peak_gib"),
                   peak_phase=raw.get("peak_phase"), job=raw.get("job"), commit=raw.get("commit"),
                   allocator=raw.get("allocator"))
    else:
        raise SystemExit(f"{source}: unknown columns {sorted(raw)}")
    base, *variants = row["arm"].split("+")
    if "rung" not in row:                                 # a supplied CSV names the configuration ID only
        row["rung"] = ARM_RUNGS.get(base)
    if not row.get("allocator"):                          # a file from before the allocator column
        expandable = allocator_suffix(EXPANDABLE_SEGMENTS) in variants
        row["allocator"] = EXPANDABLE_SEGMENTS if expandable else PYTORCH_DEFAULT
    own = allocator_suffix(row["allocator"])
    if any(v not in SAME_PROTOCOL and v != own for v in variants):
        row["rung"] = None                                # no CUDA graph, a control, or another allocator's ID
    row["gpu"] = gpu_name(row.get("gpu")) or gpu_if_missing
    for key in ("allocated_peak_gib", "reserved_peak_gib", "resident_gib", *(f"{p}_reserved_gib" for p in PHASES)):
        row[key] = _float(row.get(key))
    if row["resident_gib"] is None:
        row["resident_gib"], row["resident_source"] = resident_formula(row["tokens"]), "formula"
    row["resident_source"] = row.get("resident_source") or "measured"
    row["steps"] = int(row["steps"]) if row.get("steps") not in (None, "") else None
    row["file"] = source
    return row


def read_rows(paths, gpu_if_missing: str | None) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, newline="") as handle:
            for raw in csv.DictReader(handle):
                rows.append(normalize(raw, _display(path), gpu_if_missing))
    return rows


def _display(path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _job_key(job) -> tuple:
    try:
        return (1, int(job))
    except (TypeError, ValueError):
        return (0, str(job))


def _latest(rows, key) -> dict[tuple, list[dict]]:
    """``rows`` grouped by ``key(row)[:-1]``, one row per ``key(row)``: the latest job, then the fewest steps."""
    best: dict[tuple, dict] = {}
    for row in rows:
        k = key(row)
        if k not in best or (_job_key(row["job"]), -(row["steps"] or 0)) > (
                _job_key(best[k]["job"]), -(best[k]["steps"] or 0)):
            best[k] = row
    grouped = defaultdict(list)
    for k, row in sorted(best.items(), key=lambda item: tuple(str(x) for x in item[0][:-1]) + (item[0][-1],)):
        grouped[k[:-1]].append(row)
    return grouped


def fit_rows(rows: list[dict]) -> dict[tuple[str, int, str, str], list[dict]]:
    """The rows per ``(gpu, samples, allocator, rung)``: finished, in protocol, one per length, the latest
    job."""
    usable = [r for r in rows if r["status"] == "fit" and r["rung"] in RUNGS and r["reserved_peak_gib"] is not None]
    return _latest(usable, lambda r: (r["gpu"], r["samples"], r["allocator"], r["rung"], r["tokens"]))


def trunk_rows(rows: list[dict]) -> dict[tuple[str, int, str, str], list[dict]]:
    """The rows with a trunk-phase peak per ``(gpu, samples, allocator, mode)``: a base rung and its
    offload rung share the trunk, so both count."""
    usable = [r for r in rows if r["status"] == "fit" and r["rung"] in RUNGS and r.get("trunk_reserved_gib") is not None]
    return _latest(usable, lambda r: (r["gpu"], r["samples"], r["allocator"], r["rung"].split("+")[0], r["tokens"]))


# ------------------------------------------------------------------ fit


def need_gib(row: dict) -> float:
    return row["reserved_peak_gib"] - row["resident_gib"]


def allocated_need_gib(row: dict) -> float | None:
    return None if row["allocated_peak_gib"] is None else row["allocated_peak_gib"] - row["resident_gib"]


def trunk_need_gib(row: dict) -> float:
    return row["trunk_reserved_gib"] - row["resident_gib"]


def relative_fit(tokens, needs) -> tuple[float, float, float]:
    """``(a, b, c)`` of ``need = a + b*N + c*N**2`` minimizing the sum of squared relative residuals."""
    x = np.asarray(tokens, dtype=np.float64) / 1000.0     # thousands of tokens keep the columns comparable
    y = np.asarray(needs, dtype=np.float64)
    design = np.stack([np.ones_like(x), x, x * x], axis=1) / y[:, None]
    coef, *_ = np.linalg.lstsq(design, np.ones_like(y), rcond=None)
    return float(coef[0]), float(coef[1]) / 1e3, float(coef[2]) / 1e6


def quadratic(tokens, needs) -> dict:
    a, b, c = relative_fit(tokens, needs)
    return {"a": a, "b": b, "c": c, "bytes_per_token_pair": round(c * GIB, 1)}


def predict(entry: dict, tokens: int) -> float:
    return entry["a"] + entry["b"] * tokens + entry["c"] * tokens * tokens


def derived_need(entry: dict, base: dict, tokens: int) -> float:
    """An offload rung's need: the largest of the base fits less the pair and the trunk-phase fit
    (``rung_need_gib`` in ``src/models/af3/modes.py``)."""
    pair = entry["pair_bytes_per_token_pair"] * tokens * tokens / GIB
    terms = [predict(base[kind], tokens) - pair for kind in ("reserved", "allocated") if base.get(kind)]
    if entry.get("trunk"):
        terms.append(predict(entry["trunk"], tokens))
    return max(terms)


def _residual(predicted: float | None, measured: float | None) -> tuple[float | None, float | None]:
    if predicted is None or measured is None:
        return None, None
    return round(predicted, 6), round(predicted / measured - 1, 6)


def row_record(row: dict, predicted: float | None = None, allocated: float | None = None) -> dict:
    """A row as the JSON records it. ``predicted`` and ``allocated`` are the fits' values at its length."""
    out = {key: row.get(key) for key in ("arm", "tokens", "steps", "reserved_peak_gib", "allocated_peak_gib",
                                         "resident_gib", "resident_source", "job", "commit", "gpu", "allocator",
                                         "file")}
    out["need_gib"] = round(need_gib(row), 6)
    out["predicted_gib"], out["rel_residual"] = _residual(predicted, need_gib(row))
    if allocated is not None:
        measured = allocated_need_gib(row)
        out["allocated_need_gib"] = None if measured is None else round(measured, 6)
        out["allocated_predicted_gib"], out["allocated_rel_residual"] = _residual(allocated, measured)
    return out


def _max_abs(values) -> float | None:
    values = [abs(v) for v in values if v is not None]
    return max(values) if values else None


def base_entry(rows: list[dict]) -> dict:
    """The fits of the store or the recompute rung: reserved and allocated need."""
    tokens = [r["tokens"] for r in rows]
    reserved = quadratic(tokens, [need_gib(r) for r in rows])
    with_allocated = [r for r in rows if r["allocated_peak_gib"] is not None]
    allocated = None
    if len({r["tokens"] for r in with_allocated}) >= MIN_LENGTHS:
        allocated = quadratic([r["tokens"] for r in with_allocated], [allocated_need_gib(r) for r in with_allocated])
    records = [row_record(r, predict(reserved, r["tokens"]),
                          predict(allocated, r["tokens"]) if allocated else None) for r in rows]
    reserved["max_rel_residual"] = _max_abs(r["rel_residual"] for r in records)
    if allocated:
        allocated["max_rel_residual"] = _max_abs(r.get("allocated_rel_residual") for r in records)
    return {"source": f"fit to {len(rows)} runs", "reserved": reserved, "allocated": allocated,
            "largest_calibrated_n": max(tokens), "rows": records}


def offload_entry(rung: str, base_name: str, base: dict, trunk: list[dict], own: list[dict]) -> dict:
    """An offload rung: its base rung less the pair, the trunk-phase fit when four lengths have one, and
    its own rows as checks."""
    entry = {"base": base_name, "pair_bytes_per_token_pair": PAIR_BYTES,
             "source": f"the larger of {base_name} less the BF16 pair ({PAIR_BYTES} bytes per token pair) and the "
                       "trunk phase"}
    lengths = {r["tokens"] for r in trunk}
    if len(lengths) >= MIN_LENGTHS:
        fit = quadratic([r["tokens"] for r in trunk], [trunk_need_gib(r) for r in trunk])
        records = []
        for r in trunk:
            record = {key: r.get(key) for key in ("arm", "tokens", "trunk_reserved_gib", "resident_gib", "job",
                                                  "commit", "gpu", "allocator", "file")}
            record["trunk_need_gib"] = round(trunk_need_gib(r), 6)
            record["predicted_gib"], record["rel_residual"] = _residual(predict(fit, r["tokens"]), trunk_need_gib(r))
            records.append(record)
        entry["trunk"] = {**fit, "source": f"fit to the trunk phase of {len(trunk)} {base_name} and {rung} runs",
                          "max_rel_residual": _max_abs(r["rel_residual"] for r in records), "rows": records}
    else:
        entry["trunk"] = None
        entry["trunk_note"] = (f"missing: {len(lengths)} lengths record a trunk-phase peak (phase_reserved_gib), "
                               f"fewer than {MIN_LENGTHS}. The need is {base_name} less the pair alone, which runs "
                               "low where the trunk sets the reserved peak")
    # Check rows extend the calibrated range only when the trunk term exists: without it they show the
    # model running low, so the 5% extrapolation margin must stay on above the base rung's lengths.
    entry["largest_calibrated_n"] = (max([base["largest_calibrated_n"], *(r["tokens"] for r in own)])
                                     if entry["trunk"] is not None else base["largest_calibrated_n"])
    entry["check_rows"] = [row_record(r, derived_need(entry, base, r["tokens"])) for r in own]
    entry["max_rel_residual_check"] = _max_abs(r["rel_residual"] for r in entry["check_rows"])
    return entry


def table_id(gpu: str, samples: int, allocator: str, rungs: dict) -> str:
    rows = [(rung, r["tokens"], r["job"], r["commit"], r["need_gib"], r.get("allocated_need_gib"))
            for rung, entry in rungs.items() for r in entry.get("rows", [])]
    rows += [(rung, r["tokens"], r["job"], r["commit"], r["trunk_need_gib"])
             for rung, entry in rungs.items() for r in (entry.get("trunk") or {}).get("rows", [])]
    digest = hashlib.sha256(json.dumps([gpu, samples, allocator, rows], sort_keys=True,
                                       default=str).encode()).hexdigest()[:8]
    tag = PYTORCH_DEFAULT if allocator == PYTORCH_DEFAULT else slug(allocator_suffix(allocator))
    return f"af3-{slug(gpu)}-s{samples}-{tag}-{digest}"


def build_tables(rows: list[dict], torch_version: str | None = None) -> tuple[list[dict], list[str]]:
    """One table per GPU, sample count and allocator, and a message for each that gets none."""
    grouped, trunk = fit_rows(rows), trunk_rows(rows)
    tables, messages = [], []
    keys = sorted({key[:3] for key in grouped}, key=lambda k: (str(k[0]), k[1], str(k[2])))
    for gpu, samples, allocator in keys:
        rungs = {}
        for mode in MODES:
            mode_rows = grouped.get((gpu, samples, allocator, mode), [])
            lengths = {r["tokens"] for r in mode_rows}
            if len(lengths) < MIN_LENGTHS:
                messages.append(f"{gpu}, {samples} samples, {allocator}: {mode} has {len(lengths)} lengths, fewer "
                                f"than {MIN_LENGTHS}; no table")
                rungs = None
                break
            rungs[mode] = base_entry(mode_rows)
        if rungs is None:
            continue
        for rung, base_name in BASE.items():
            rungs[rung] = offload_entry(rung, base_name, rungs[base_name],
                                        trunk.get((gpu, samples, allocator, base_name), []),
                                        grouped.get((gpu, samples, allocator, rung), []))
        rungs = {rung: rungs[rung] for rung in RUNGS}
        used = [r for key, rs in grouped.items() if key[:3] == (gpu, samples, allocator) for r in rs]
        versions = sorted({r["torch"] for r in used if r.get("torch")})
        tables.append({"gpu": gpu, "samples": samples, "allocator": allocator,
                       "calibration_id": table_id(gpu, samples, allocator, rungs),
                       "torch": ", ".join(versions) if versions else (torch_version or "not recorded in the rows"),
                       "sources": sorted({r["file"] for r in used}), "rungs": rungs})
    return tables, messages


def calibration_id(tables: list[dict]) -> str:
    gpus = "+".join(sorted({slug(t["gpu"]) for t in tables}))
    samples = "-".join(str(s) for s in sorted({int(t["samples"]) for t in tables}))
    digest = hashlib.sha256(json.dumps(sorted(t["calibration_id"] for t in tables)).encode()).hexdigest()[:8]
    return f"af3-{gpus}-s{samples}-{digest}"


def fit(paths, *, gpu_if_missing: str | None, torch_version: str | None, note: str | None, argv,
        fallback_gpu: str = FALLBACK_GPU) -> dict:
    rows = read_rows(paths, gpu_if_missing)
    tables, messages = build_tables(rows, torch_version)
    for message in messages:
        print(f"WARNING: {message}")
    if not tables:
        raise SystemExit("no GPU, sample count and allocator has enough fit rows for a table")
    for allocator in sorted({t["allocator"] for t in tables}):
        if not any(t["gpu"] == fallback_gpu and t["allocator"] == allocator for t in tables):
            print(f"WARNING: no {allocator} table for the fallback GPU {fallback_gpu}; a GPU without its own "
                  f"{allocator} table gets none")
    for allocator in (EXPANDABLE_SEGMENTS, PYTORCH_DEFAULT):
        if not any(t["allocator"] == allocator for t in tables):
            print(f"WARNING: no table for {allocator_name(allocator)} ({allocator}); --mode auto refuses a run "
                  "with it")
    return {
        "format_version": FORMAT_VERSION,
        "model": "af3",
        "calibration_id": calibration_id(tables),
        "note": note,
        "created_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "command": "python benchmarks/run/fit_memory_model.py " + shlex.join(argv),
        "need": "reserved_peak_gib - resident_gib and allocated_peak_gib - resident_gib, each a + b*N + c*N**2 GiB "
                "for N the padded token count; a rung needs the larger. An offload rung (base) needs the larger "
                "of its base rung's need less the pair and its trunk-phase fit (trunk)",
        "protocol": PROTOCOL,
        "protocol_note": PROTOCOL_NOTE,
        "resident": f"measured before the forward, or {RESIDENT_A} + {RESIDENT_B} * N GiB where a row has none "
                    "(resident_source formula)",
        "fallback_gpu": fallback_gpu,
        "gpus": sorted({t["gpu"] for t in tables}),
        "allocators": sorted({t["allocator"] for t in tables}),
        "sources": sorted({r["file"] for r in rows}),
        "tables": tables,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_collect = sub.add_parser("collect", help="one CSV row per sf_ceiling.sh run folder")
    p_collect.add_argument("root", help="the output root of sf_ceiling.sh ($SF_CEILING_OUT)")
    p_collect.add_argument("--out", required=True, help="the CSV to write")
    p_fit = sub.add_parser("fit", help="fit memory_model.json from collected or supplied calibration CSVs")
    p_fit.add_argument("csv", nargs="*", help="collected or supplied calibration CSVs")
    p_fit.add_argument("--vault", action="store_true",
                       help=f"add {', '.join(DATA_FILES)} from {DATA} (historical option name)")
    p_fit.add_argument("--out", required=True, help="the JSON to write, src/models/af3/memory_model.json")
    p_fit.add_argument("--gpu-if-missing", default="H100 PCIe",
                       help="the GPU of rows whose file names none (default: H100 PCIe; the gate's StreamFold "
                       "configurations and sf_benchmark_gate.sh run on the H100 of fuse1)")
    p_fit.add_argument("--fallback-gpu", default=FALLBACK_GPU,
                       help=f"the GPU whose tables serve a GPU without its own (default: {FALLBACK_GPU})")
    p_fit.add_argument("--torch", help="the torch version of the runs, for tables whose rows do not record it")
    p_fit.add_argument("--note", help="a sentence for the JSON, for example what the tables do not cover yet")
    args = parser.parse_args(argv)
    if args.command == "collect":
        rows = collect(Path(args.root))
        write_rows(Path(args.out), rows)
        print(f"{len(rows)} runs, {sum(r['status'] == 'fit' and r['rung'] is not None for r in rows)} fit rows "
              f"with a rung, in {args.out}")
        return 0
    paths = list(args.csv) + ([str(DATA / name) for name in DATA_FILES] if args.vault else [])
    if not paths:
        parser.error("fit needs a CSV or --vault")
    model = fit(paths, gpu_if_missing=args.gpu_if_missing, torch_version=args.torch, note=args.note, argv=argv,
                fallback_gpu=args.fallback_gpu)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2) + "\n")
    print(f"calibration {model['calibration_id']} from {len(model['sources'])} files, written to {out}")
    for table in model["tables"]:
        print(f"table {table['calibration_id']}: {table['gpu']}, {table['samples']} samples, {table['allocator']}")
        for rung, entry in table["rungs"].items():
            if "base" in entry:
                trunk = "trunk term fitted" if entry["trunk"] else "no trunk term"
                residual = entry["max_rel_residual_check"]
                print(f"  {rung:27s} {entry['source'].split(' (')[0]}, {trunk}; {len(entry['check_rows'])} check rows, "
                      f"max |residual| {'-' if residual is None else f'{100 * residual:.2f}%'}; largest N "
                      f"{entry['largest_calibrated_n']}")
                continue
            res, alloc = entry["reserved"], entry["allocated"]
            print(f"  {rung:27s} reserved a {res['a']:+.4f} b {res['b']:.5e} c {res['c']:.5e} "
                  f"({res['bytes_per_token_pair']:.0f} B/pair, max |residual| {100 * res['max_rel_residual']:.2f}%)"
                  + ("" if alloc is None else f"; allocated {alloc['bytes_per_token_pair']:.0f} B/pair, max |residual| "
                     f"{100 * alloc['max_rel_residual']:.2f}%")
                  + f"; {len(entry['rows'])} rows, largest N {entry['largest_calibrated_n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
