#!/usr/bin/env python3
"""Refuse a length or job before its AF3 host-memory need exceeds available memory.

The length model follows offload shapes and lifetimes, using the runtime's host margin.
MemAvailable includes reclaimable cache, not cgroup headroom.
The job check uses three readings before refusal and falls back to Slurm only without MemAvailable.
Unsupported runners and absent platform counters remain the runner's responsibility.

See README.md for the check/free commands, environment overrides and exit codes.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
if str(REPO) not in sys.path:   # src.runtime.constants imports nothing
    sys.path.insert(0, str(REPO))
from src.runtime.constants import GIB, HOST_MARGIN_FRACTION, HOST_MARGIN_MIN_GIB, KIB  # noqa: E402

MEMINFO = Path("/proc/meminfo")
STATUS = "host_memory"
MIB = 2**20
FREE_MEM = re.compile(r"\bFreeMem=(\d+)\b")   # scontrol show node's free host memory, in MiB
READINGS, READ_WAIT_S = 3, 20.0   # a stop needs three readings below the floor, about 20 s apart
LAST_OFFICIAL_BUCKET, RUN_BUCKET_MULTIPLE = 5120, 128   # src/models/af3/buckets.py:24,33

# AF3's host shapes. streamfold run runs the official precision with the Triton kernels (streamfold_run.py:324), so
# the trunk pair is BF16 (benchmarks/run/official_model.py:702-704, src/models/af3/config.py:72). It stays BF16 between the
# passes and after the trunk (src/models/af3/fast_trunk.py:230,237, src/models/af3/model.py:181-183).
PAIR_BYTES = 2
PAIR_CHANNELS = 128        # src/models/af3/config.py:20
TEMPLATE_CHANNELS = 64     # the template activations of AF3's weights (src/models/af3/templates.py:200-202)
LOGIT_SLICES = 24 * 16     # the token transformer's 24 blocks of 16 heads (src/models/af3/diffusion.py:98, config.py:45)
OUTPUT_GRIDS = 4           # the PAE, both TM-adjusted PAEs and the PDE, [N, N] float32 for each sample
CACHE_BYTES = {"float32": 4, "bf16": 2}   # --diffusion-cache


def load(name):
    """A script of benchmarks/run/ by its path: the front's modules import no torch."""
    spec = importlib.util.spec_from_file_location(f"host_memory_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def af3_host_bytes(offload, n: int, *, samples: int, diffusion_cache: str) -> dict[str, int]:
    """The host bytes that AF3 holds in each phase of a run of ``n`` tokens with the checked ``offload`` list
    (``src/models/af3/residency.py:96-116``):

    - the pair, ``N * N * 128`` BF16: the trunk's grid with the pair in the trunk (``src/models/af3/model.py:161``,
      kept at 174), the grid of the pair after the trunk otherwise (``src/runtime/memory.py:65,94``), or the ordinary
      host copy of ``pair:diffusion``, which goes back before the confidence phase (``src/runtime/memory.py:44,111-125``);
    - the template grid, ``N * N * 64`` BF16, in the trunk with the pair there (``model.py:156-158``, closed at 176-177);
    - store mode's pair logits, ``384 * N * N`` in the cache's dtype, in the diffusion phase
      (``src/models/af3/diffusion.py:799-801``, closed at 1277);
    - the confidence pair, ``N * N * 128`` BF16, with the pair in the trunk (``model.py:397-399``, closed at 404-406);
    - with the pair in page-locked host memory, the four ``[N, N]`` float32 outputs of each sample in host memory
      (``src/models/af3/heads.py:350-352,355-363,389,578``), twice: ``stack_samples`` copies them while the outputs of
      each sample still live (``model.py:402-403,196``).
    """
    grid = n * n
    pair = grid * PAIR_CHANNELS * PAIR_BYTES
    phases = offload.phases("pair")
    pinned, trunk = bool(phases) and phases != ("diffusion",), "trunk" in phases
    logits = LOGIT_SLICES * grid * CACHE_BYTES[diffusion_cache] if offload.has("logits:diffusion") else 0
    outputs = 2 * samples * OUTPUT_GRIDS * grid * 4
    return {"trunk": pair + grid * TEMPLATE_CHANNELS * PAIR_BYTES if trunk else 0,
            "diffusion": (pair if phases else 0) + logits,
            "confidence": pair + (pair if trunk else 0) + outputs if pinned else 0}


def host_need(phase_bytes: dict[str, int]) -> tuple[int, str]:
    """The need, the bytes of the phase that holds the most, and that phase."""
    phase = max(phase_bytes, key=phase_bytes.get)
    return phase_bytes[phase], phase


def margin_bytes(need: int) -> int:
    """The host memory kept free beside the need: 4 GiB or 10% of the need, as ``src/runtime/modes.py:99-105``."""
    return int(max(HOST_MARGIN_MIN_GIB * GIB, HOST_MARGIN_FRACTION * need))


def run_tokens(length: int, bucket: int | None = None) -> int:
    """The tokens that AF3 runs for a length: its bucket, padded above 5,120 to a multiple of 128."""
    tokens = bucket or length
    return tokens if tokens <= LAST_OFFICIAL_BUCKET else -(-tokens // RUN_BUCKET_MULTIPLE) * RUN_BUCKET_MULTIPLE


def meminfo_path() -> Path:
    return Path(os.environ.get("SF_MEMINFO") or MEMINFO)


def meminfo(path: str | Path | None = None) -> dict[str, int]:
    """The fields of ``/proc/meminfo`` (or of SF_MEMINFO's file) in bytes, from one read of the file. A line that does
    not parse is left out, and a file that cannot be read gives none."""
    try:
        text = Path(path or meminfo_path()).read_text()
    except OSError:
        return {}
    fields = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        words = value.split()
        try:
            fields.setdefault(name, int(words[0]) * (KIB if len(words) < 2 or words[1] == "kB" else 1))
        except (ValueError, IndexError):
            continue
    return fields


def meminfo_bytes(field: str, path: str | Path | None = None) -> int | None:
    """The ``field`` of ``/proc/meminfo`` (or of SF_MEMINFO's file) in bytes, or None where it cannot be read."""
    return meminfo(path).get(field)


def mem_available(path: str | Path | None = None) -> int | None:
    """MemAvailable of ``/proc/meminfo`` (or of SF_MEMINFO's file) in bytes, or None where it cannot be read."""
    return meminfo_bytes("MemAvailable", path)


def scontrol_free(node: str) -> tuple[int | None, str | None]:
    """FreeMem of ``scontrol show node NODE`` in bytes, or None and why there is none."""
    try:
        done = subprocess.run(["scontrol", "show", "node", node], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"scontrol did not run ({type(exc).__name__})"
    found = FREE_MEM.search(done.stdout) if done.returncode == 0 else None
    if found is None:
        return None, f"scontrol show node {node} gave no FreeMem number (exit {done.returncode})"
    return int(found.group(1)) * MIB, None


def gib(n_bytes: int) -> str:
    return f"{n_bytes / GIB:.1f} GiB"


def check(length: int, runner: list[str]) -> int:
    """Check one length of ``runner``, the words of ``streamfold run`` with the length's options and its ``--out``."""
    if runner[:2] != ["streamfold", "run"]:
        print(f"host memory: no check for the runner {' '.join(runner[:2])}: it is not streamfold run")
        return 0
    front = load("streamfold_run")
    try:
        args = front.build_parser().parse_args(runner[2:])
    except SystemExit:
        print("host memory: no check, as the runner's options do not parse: streamfold run refuses them itself")
        return 0
    if args.model != "af3":
        print(f"host memory: no check for --model {args.model}: this script has no host model for it")
        return 0
    try:
        offload = front.offload_of(args)
    except front.Refused as exc:
        print(f"host memory: no check, as streamfold run refuses the offload list itself ({exc})")
        return 0
    bucket = None
    if not args.input.is_file():   # a prepared folder's manifest names its bucket; a batch file is not read here
        try:
            bucket = front.resolve_input(args)[1].get("run_bucket")
        except front.Refused:
            pass
    tokens = run_tokens(args.crop or length, bucket)
    phases = af3_host_bytes(offload, tokens, samples=args.samples, diffusion_cache=args.diffusion_cache)
    need, phase = host_need(phases)
    margin, available = margin_bytes(need), mem_available()
    said = f"the host need of {gib(need)} in the {phase} phase at {tokens} tokens plus its margin of {gib(margin)}"
    if available is None:
        print(f"host memory: no MemAvailable to compare with {said}: the check refuses nothing")
        return 0
    if available >= need + margin:
        print(f"host memory: MemAvailable {gib(available)} holds {said}")
        return 0
    run = {"runner": "streamfold run", "driver": front.SCRIPTS[args.model], "search": args.search,
           "repeat": args.repeat, "order_in_job": args.order, "host_check": "benchmarks/run/host_memory.py"}
    groups = {"run": run, "configuration": {"program": "ours", "model": args.model, "mode": args.mode},
              "input": {"input": str(args.input), "crop": args.crop}}
    try:   # the groups of the run's own record, where its front can make them (streamfold_run.main)
        groups["input"] = front.resolve_input(args)[1]
        groups["configuration"] = front.configuration(args, front.weights_of(args))
    except front.Refused:
        pass
    record = front.record
    rec = record.refusal(f"MemAvailable {gib(available)} is below {said}", groups)
    rec["outcome"].update(status=STATUS, failure_class=STATUS, failure_phase="start")
    rec["outcome"][STATUS] = {"need_bytes": need, "phase": phase, "phase_bytes": phases, "margin_bytes": margin,
                              "available_bytes": available, "tokens": tokens,
                              "meminfo": str(os.environ.get("SF_MEMINFO") or MEMINFO)}
    rec["provenance"] = {"job": os.environ.get("SLURM_JOB_ID"),
                         "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(), **record.git_state(),
                         "other_jobs_of_ours_start": record.other_jobs_of_ours()}
    return front.finish(rec, args.out)


def node_available(node: str) -> tuple[int | None, int | None, str]:
    """One reading of the node's available host memory in bytes, MemFree of the same read as context, and the source of
    the first: MemAvailable of /proc/meminfo, else FreeMem of scontrol show node. MemFree is None where the file names
    none. The available bytes are None when neither source gives a number, and the source then says why."""
    fields = meminfo()
    available, mem_free = fields.get("MemAvailable"), fields.get("MemFree")
    if available is not None:
        return available, mem_free, f"MemAvailable of {meminfo_path()}"
    available, why = scontrol_free(node)
    if available is not None:
        return available, mem_free, (f"FreeMem of scontrol show node {node}, slurmd's MemFree, without the file cache, "
                                     f"as {meminfo_path()} gives no MemAvailable")
    return None, mem_free, f"{meminfo_path()} gives no MemAvailable, and {why}"


def listed(readings: list[int | None]) -> str:
    return ", ".join("none" if b is None else f"{b / GIB:.2f}" for b in readings)


def free(min_gib: float, node: str, out: Path) -> int:
    """The start check of a job on ``node``: a record in ``out`` and exit 7 when each of :data:`READINGS` readings of
    its available host memory is below ``min_gib``, or gives no number."""
    floor, said = int(min_gib * GIB), f"--min-host-free {min_gib:g} GiB"
    wait = float(os.environ.get("SF_HOST_FREE_WAIT", READ_WAIT_S))
    readings, mem_free = [], []
    for k in range(READINGS):
        if k:
            time.sleep(wait)
        available, free_bytes, source = node_available(node)
        readings.append(available)
        mem_free.append(free_bytes)
        if available is not None and available >= floor:
            print(f"host memory: available host memory {available / GIB:.2f} GiB ({source}) holds {said}"
                  + (f", at reading {k + 1}" if k else "") + f", with MemFree {listed([free_bytes])} GiB")
            return 0
    reason = (f"available host memory {available / GIB:.2f} GiB ({source}) is below {said}" if available is not None
              else f"no available host memory to compare with {said}: {source}")
    reason += f", in {READINGS} readings {wait:g} s apart ({listed(readings)} GiB, MemFree {listed(mem_free)} GiB)"
    record = load("record")
    rec = record.refusal(reason, {"run": {"runner": "benchmarks/measure_all.sh",
                                          "host_check": "benchmarks/run/host_memory.py free"}})
    rec["outcome"].update(status=STATUS, failure_class=STATUS, failure_phase="start")
    rec["outcome"][STATUS] = {"available_bytes": available, "readings_bytes": readings,
                              "mem_free_readings_bytes": mem_free, "reading_wait_s": wait, "min_available_bytes": floor,
                              "source": source, "node": node}
    rec["provenance"] = {"job": os.environ.get("SLURM_JOB_ID"), "node": node, **record.git_state(),
                         "other_jobs_of_ours_start": record.other_jobs_of_ours()}
    folder, k = out, 1
    while (folder / record.RECORD).exists():   # a requeued job keeps its ID, and each stop keeps its record
        k += 1
        folder = out.with_name(f"{out.name}-{k}")
    path = record.write(rec, folder)
    print(f"host memory: stop before the first run: {reason}; record {path}", file=sys.stderr)
    return record.exit_code(rec)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Refuse one length of a length search whose host need plus its "
                                     "margin is more than MemAvailable, or a job whose node has too little available "
                                     "host memory.")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("check", help="check one length before it starts; exit 7 and a record when it is refused")
    one.add_argument("--length", type=int, required=True, help="the search's length, for a batch file of no manifest")
    one.add_argument("runner", nargs=argparse.REMAINDER, help="-- and the runner's words with the length's options")
    job = sub.add_parser("free", help="check a job's node before its first run; exit 7 and a record when it is refused")
    job.add_argument("--min-gib", type=float, required=True,
                     help="the available host memory (MemAvailable) that the job needs, in GiB")
    job.add_argument("--node", required=True, help="the node, for scontrol show node")
    job.add_argument("--out", type=Path, required=True, help="the folder of the record of a stop")
    args = parser.parse_args(argv)
    if args.command == "free":
        return free(args.min_gib, args.node, args.out)
    runner = args.runner[1:] if args.runner[:1] == ["--"] else args.runner
    if not runner:
        parser.error("check needs the runner's words after --")
    return check(args.length, runner)


if __name__ == "__main__":
    sys.exit(main())
