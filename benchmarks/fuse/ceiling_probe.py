#!/usr/bin/env python3
"""Search one configuration's length ceiling with an isolated process per probe.

ARMS defines settings and labels; retired IDs resolve through RETIRED.
Only memory failures bound the bracket. Keep 200-step confirmations and
expandable-allocator reruns separate from search probes. Cold time includes
compilation, warm time is the next forward in the same process, and neither
includes weight loading. Records name inputs, counters, settings and card.
Commands, input preparation and environment options are in README.md.
"""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

GIB = 2**30

# The lengths of gate §1. Official AF3's buckets, so no configuration pays for padding, then steps of 512.
BUCKETS = (1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)
STEP_ABOVE = 512
GRID = 64                       # bisection midpoints sit on multiples of 64
BRACKET = 128                   # stop rule 3
MAX_LEN = 16384                 # a guard for the configurations that the gate leaves open
UNIFIED_ARMS = ("E", "E-docker", "T1-E-docker")  # stop rule 5 covers every unified-memory configuration
EXPANDABLE_GIB = 2.0            # stop rule 4
CONTROL_N = 1024
CONTROL_TOLERANCE = 0.001       # stop rule 7
CONFIRM_STEPS = 200
EXIT_CONTROL_FAILED = 4         # a control missed note 1's peak, or ran out of memory
EXIT_SIGTERM = 5
EXIT_CONTROL_NOT_EVALUATED = 6  # a control gave no peak: not run, a time limit, or a crash
EXIT_NOT_ALL_FIT = 7            # --require-fit: a probe of the job did not fit; --require-allocated: did not hold
# Slurm sends SIGTERM at the job's end time. A SIGTERM more than this many seconds before the end time that the
# driver read at its start is a cancel, not a time limit (job 13922: scancel after 212 s was recorded as time_limit).
SIGTERM_TIME_LIMIT_SLACK_S = 120.0

MEMORY_CLASSES = ("framework_oom", "outside_allocator")

# The phases of the whole-run offload, in order (OFFLOAD_WHOLE_PHASES of src/models/af3/modes.py). The driver
# needs only the standard library, so it keeps an independent copy.
OFFLOAD_WHOLE_PHASES = ("diffusion", "confidence", "template", "trunk", "chained")

# The columns of gate §3 table 3, in its order, then the GPU (stop rule 6 of benchmark v2, added 2026-09-28),
# then the card, the node, the input and the cold time (the measurement-consistency audit, added 2026-10-02).
CSV_COLUMNS = ("arm", "N", "status", "failure class", "allocated or in-use peak GiB",
               "reserved or pool GiB", "phase of peak", "compile s", "execute s", "job", "commit", "gpu",
               "gpu uuid", "pci bus", "node", "driver", "input", "batch sha256", "cold s")

# The official AF3 settings that a T configuration's "config" sets (official_af3_memory.py _MEMORY_OVERRIDES)
PAIR_TRANSITION = "global_config.pair_transition_shard_spec"      # model_config.py:37-40
PAIR_ATTENTION = "global_config.pair_attention_chunk_size"        # model_config.py:36
OUTER_PRODUCT = "evoformer.msa_stack.outer_product_mean.chunk_size"  # modules.py:347

ARMS = {  # the configurations by ID; "program" names each one in the printed lines and the summary
    "C": dict(program="official AF3 without the Docker XLA flag", kind="official", profile="comparison",
              recycles=2, samples=1, steps=20, memory="matched", control_gib=4.9593,
              predicted="[4096, 4608)"),
    "D": dict(program="official AF3 at DeepMind's defaults", kind="official", profile="official",
              recycles=10, samples=5, steps=200, memory="docker", control_gib=None,
              predicted="fits 5120"),
    "E": dict(program="official AF3 with unified memory, without the Docker XLA flag", kind="official",
              profile="comparison", recycles=2, samples=1, steps=20, memory="unified", control_gib=None,
              predicted="beyond C"),
    # added after job 8268: C with the Docker XLA flag fit 5120, where C failed
    "C-docker": dict(program="official AF3 with the Docker XLA flag", kind="official",
                     profile="comparison", recycles=2, samples=1, steps=20, memory="docker",
                     control_gib=None, predicted="fits 5120 (job 8268)"),
    "E-docker": dict(program="official AF3 with unified memory and the Docker XLA flag", kind="official",
                     profile="comparison", recycles=2, samples=1, steps=20, memory="unified-docker",
                     control_gib=None, predicted="beyond 6400"),
    # StreamFold gate §1. Its control is a time (9.42 s at 200 steps, an earlier H100 run), which a probe
    # without warm-up cannot reproduce, so sf_benchmark_gate.sh checks it, and these configurations have none.
    # mode is official_model.py's --mode. trimul_band 0 asks for one band of triangle multiplication.
    "S": dict(program="StreamFold store mode", kind="streamfold", profile="comparison",
              recycles=2, samples=1, steps=20, mode="store", control_gib=None,
              predicted="none written"),
    "S-recompute": dict(program="StreamFold recompute mode", kind="streamfold", profile="comparison",
                        recycles=2, samples=1, steps=20, mode="recompute", trimul_band=256, control_gib=None,
                        predicted="fits 7168, fails before 7680"),
    # Added 2026-09-25: the trunk pair in ordinary host memory while the sampler runs (--offload-diffusion).
    "S-offload-diffusion": dict(program="StreamFold store mode with the diffusion offload", kind="streamfold",
                                profile="comparison", recycles=2, samples=1, steps=20, mode="store",
                                offload_diffusion=True, control_gib=None, predicted="fits 5632, fails before 6144"),
    "S-recompute-offload-diffusion": dict(program="StreamFold recompute mode with the diffusion offload",
                                          kind="streamfold", profile="comparison", recycles=2, samples=1, steps=20,
                                          mode="recompute", trimul_band=256, offload_diffusion=True, control_gib=None,
                                          predicted="fits 8448, fails before 9472"),
    # Added 2026-09-26: recompute mode without triangle-multiplication bands. Its matrix products keep the
    # shapes of store mode, but its contraction key pins cuBLAS and store mode runs the Triton default.
    # Its outputs equal store mode's only when store mode also runs --trimul-contraction cublas.
    "S-recompute-exact": dict(program="StreamFold recompute mode in one band on cuBLAS",
                              kind="streamfold", profile="comparison", recycles=2, samples=1, steps=20,
                              mode="recompute", trimul_band=0, contraction="cublas", control_gib=None,
                              predicted="fits 7424, fails before 8064"),
    # Added 2026-09-29: S-recompute-offload-diffusion with the whole-run offload (--offload-whole), all five steps of
    # the bands-with-offload gate. The pair grid stays in host memory for the whole run, and the trunk moves it
    # through the GPU in chained round trips. The gate predicted that diffusion binds at 11,300 to 11,900 tokens on
    # the H100 with expandable segments. The probes measured [11392, 11520), bound by the diffusion cache build.
    "S-recompute-offload-whole": dict(program="StreamFold recompute mode with the whole-run offload",
                                      kind="streamfold", profile="comparison", recycles=2, samples=1, steps=20,
                                      mode="recompute", trimul_band=256, offload_diffusion=True, offload_whole=True,
                                      control_gib=None,
                                      predicted="11,300 to 11,900 with expandable segments, bound by diffusion"),
    # Added 2026-10-20 for the speed gate: S-recompute with only the diffusion phase of the whole-run offload, which
    # bands the sampler's pair tensors on the GPU. Without offload_diffusion the trunk pair never leaves the GPU.
    # offload_whole_phases fixes its phases, so a run never names them (parse_args refuses another set).
    "S-recompute-sampler-bands": dict(program="StreamFold recompute mode with the whole-run offload's banding step "
                                              "alone: the denoiser's pair logits and the atom encoder's pair "
                                              "conditioning in bands, no host memory",
                                      kind="streamfold", profile="comparison", recycles=2, samples=1, steps=20,
                                      mode="recompute", trimul_band=256, offload_whole=True,
                                      offload_whole_phases=("diffusion",), control_gib=None,
                                      predicted="none written"),
    # Added 2026-10-02: store mode with the whole-run offload (gate 08, archived). trunk_trimul_band is
    # the band of triangle multiplication when the phases hold the trunk, as modes.py's mode_request asks. Without
    # the trunk phase it runs one band, store mode's own. The gate predicts the largest fit at 6400 to 6656 tokens
    # (P2), bound by the diffusion phase.
    "S-offload-whole": dict(program="StreamFold store mode with the whole-run offload", kind="streamfold",
                            profile="comparison", recycles=2, samples=1, steps=20, mode="store",
                            trunk_trimul_band=256, offload_whole=True, control_gib=None,
                            predicted="6400 to 6656 with expandable segments, bound by diffusion"),
    # Added 2026-09-28 for the benchmark v2 gate: tuned official AF3. The memory settings of C-docker, and
    # "config", official AF3's own shard and chunk settings (official_af3_memory.py --config-overrides).
    # official AF3's peak at 5376 is the diffusion head's pair conditioning (ceiling_probes.csv, phase of
    # peak), which none of these settings shards. So the prediction is C-docker's bracket.
    "T1-docker": dict(program="official AF3 with DeepMind's A100 40GB shards and the Docker XLA flag",
                      kind="official", profile="comparison", recycles=2, samples=1, steps=20,
                      memory="docker", config={PAIR_TRANSITION: [[2048, None], [3072, 1024], [None, 512]]},
                      control_gib=None, predicted="C-docker's [5376, 5504)"),
    "T2-docker": dict(program="official AF3 with smaller shards and chunks at every length and the Docker "
                      "XLA flag", kind="official", profile="comparison", recycles=2, samples=1, steps=20,
                      memory="docker", config={PAIR_TRANSITION: [[None, 256]], PAIR_ATTENTION: [[None, 32]],
                                               OUTER_PRODUCT: 32},
                      control_gib=None, predicted="C-docker's [5376, 5504)"),
    "T3-docker": dict(program="official AF3 with shards and chunks of one row and the Docker XLA flag",
                      kind="official", profile="comparison", recycles=2, samples=1, steps=20,
                      memory="docker", config={PAIR_TRANSITION: [[None, 1]], PAIR_ATTENTION: [[None, 1]],
                                               OUTER_PRODUCT: 1},
                      control_gib=None, predicted="C-docker's [5376, 5504)"),
    "T1-E-docker": dict(program="official AF3 with DeepMind's A100 40GB setup: its shards, unified memory "
                        "and the Docker XLA flag", kind="official", profile="comparison", recycles=2,
                        samples=1, steps=20, memory="unified-docker-deepmind",
                        config={PAIR_TRANSITION: [[2048, None], [3072, 1024], [None, 512]]},
                        control_gib=None, predicted="4352 on an A100 40GB (docs/performance.md:209-210)"),
    # auto runs the last rung the host allows when none is predicted to fit (modes.py:17-23), so its search
    # ends at a memory failure like S-recompute's; a refusal means that no table covers the run
    "S-auto": dict(program="StreamFold --mode auto", kind="streamfold", profile="comparison",
                   recycles=2, samples=1, steps=20, mode="auto", control_gib=None,
                   predicted="the largest bracket of its rungs"),
    "LMI4Boltz": dict(program="LMI4Boltz with released Boltz-2 weights", kind="rival",
                     native_program="lmi4boltz", profile="tier2", recycles=3, samples=5, steps=200,
                     control_gib=None, predicted="longest of the three Tier 2 lite programs"),
    # A native arm with a model token limit may also set native_interval_ends and native_max_tokens. The search then
    # checks each fixed-setting interval from the longest down (run_search), a fit at the limit ends it without a
    # memory failure, and parse_args refuses longer lengths. OpenDDE-S and OpenDDE-S-recompute set native_max_tokens
    # (3840).
    "Boltz2-cueq": dict(program="Boltz-2 with cuEquivariance", kind="rival",
                       native_program="boltz2", profile="tier2", recycles=3, samples=5, steps=200,
                       control_gib=None, predicted="fits the 1024- and 2048-token time inputs"),
}


def rival_python(spec, a):
    if spec.get("python"):
        return spec["python"]
    root = Path(a.rival_venvs)
    if root == Path("/mnt/fuse4_data/tae/venvs") and spec["native_program"] in ("lmi4boltz", "megafold"):
        root /= "bench_v2"   # these environments are not part of the fuse layout move
    return str(root / spec["native_program"] / "bin/python")


# The memory settings of the official configurations, gate §1. The driver removes every other XLA_* and
# TF_* variable before it applies one of these.
MEMORY_ENV = {
    # job 8028, note 1's harness settings. XLA then caps its pool at 75% of the card.
    "note1": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
    # DeepMind's documented setting (docs/performance.md:317-326, docker/Dockerfile:93-96)
    "matched": {"XLA_PYTHON_CLIENT_PREALLOCATE": "true", "XLA_CLIENT_MEM_FRACTION": "0.95"},
    "docker": {"XLA_PYTHON_CLIENT_PREALLOCATE": "true", "XLA_CLIENT_MEM_FRACTION": "0.95",
               "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false"},
    # E with the Docker flag, and a pool of 6 times the card, larger than DeepMind's 3.2, so that time binds
    # before the pool. fuse1 has 1 TB of host memory.
    "unified-docker": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TF_FORCE_UNIFIED_MEMORY": "true",
                       "XLA_CLIENT_MEM_FRACTION": "6.0",
                       "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false"},
    "unified": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TF_FORCE_UNIFIED_MEMORY": "true",
                "XLA_CLIENT_MEM_FRACTION": "3.2"},
    # DeepMind's unified memory (docs/performance.md:341-345) with its Docker flag (docker/Dockerfile:93),
    # the A100 40GB setup of docs/performance.md:207-234
    "unified-docker-deepmind": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TF_FORCE_UNIFIED_MEMORY": "true",
                                "XLA_CLIENT_MEM_FRACTION": "3.2",
                                "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false"},
}

# Seconds for one process, used only to decide whether a probe still fits in the job. The
# scaled part is the forward at N=1024 and 20 steps (gate §2 anchors) and grows as N^3. The
# overhead covers start-up, model build, and XLA compilation (94 s in job 8028). D's anchor
# is DeepMind's 1,416 s at 5,120 tokens (docs/performance.md:194-203) scaled back to 1024. The
# official 200-step factor comes from note 1 at N=1024: 7.2 -> 12.8 s (job 8028). After each fit the
# driver rescales from the measured time instead.
TIMING = {
    "C": dict(scaled_s=7.2, overhead_s=150.0, confirm_factor=1.8),
    "D": dict(scaled_s=1416.0 / 125.0, overhead_s=600.0, confirm_factor=1.0),
    "E": dict(scaled_s=7.2, overhead_s=150.0, confirm_factor=1.8),
    "C-docker": dict(scaled_s=447.7 / 125.0, overhead_s=150.0, confirm_factor=1.8),
    "E-docker": dict(scaled_s=7.2, overhead_s=150.0, confirm_factor=1.8),
    # an earlier H100 run at N=1024: 9.42 s (store mode) and 14.36 s (recompute mode) for 3 passes and
    # 200 steps, with warm-up. A probe has none, so the overhead covers the weights and the Triton cache.
    "S": dict(scaled_s=4.0, overhead_s=90.0, confirm_factor=2.4),
    "S-recompute": dict(scaled_s=5.0, overhead_s=90.0, confirm_factor=2.9),
    "S-offload-diffusion": dict(scaled_s=4.0, overhead_s=90.0, confirm_factor=2.4),
    "S-recompute-offload-diffusion": dict(scaled_s=5.0, overhead_s=90.0, confirm_factor=2.9),
    "S-recompute-exact": dict(scaled_s=5.0, overhead_s=90.0, confirm_factor=2.9),
    # the gate predicts a diffusion phase up to 1.21 times as long: every block projects its own logits
    "S-recompute-offload-whole": dict(scaled_s=6.0, overhead_s=90.0, confirm_factor=2.9),
    # the same diffusion phase, which S-recompute-offload-whole's extra time comes from
    "S-recompute-sampler-bands": dict(scaled_s=6.0, overhead_s=90.0, confirm_factor=2.9),
    # store mode's anchor with the whole-run trunk, which took 662.1 s against 616.0 s with the diffusion offload at
    # 6144 tokens and 20 steps on the gen-5 card (timing_offload_across_n_h100.csv), and a margin
    "S-offload-whole": dict(scaled_s=4.5, overhead_s=90.0, confirm_factor=2.4),
    # the T configurations start from C-docker's anchor. T3 loops over every row, so its first probes may
    # run longer; the driver rescales from its first fit.
    "T1-docker": dict(scaled_s=447.7 / 125.0, overhead_s=150.0, confirm_factor=1.8),
    "T2-docker": dict(scaled_s=447.7 / 125.0, overhead_s=150.0, confirm_factor=1.8),
    "T3-docker": dict(scaled_s=447.7 / 125.0, overhead_s=150.0, confirm_factor=1.8),
    "T1-E-docker": dict(scaled_s=7.2, overhead_s=150.0, confirm_factor=1.8),
    "S-auto": dict(scaled_s=5.0, overhead_s=90.0, confirm_factor=2.9),
    # Conservative launch-budget priors only, not measured native-program times.
    # Each program's first finished probe replaces the prior with its actual time.
    # BioIR-Boltz2's prior sits with its arm at the end of the module.
    "LMI4Boltz": dict(scaled_s=60.0, overhead_s=300.0, confirm_factor=1.0),
    "Boltz2-cueq": dict(scaled_s=60.0, overhead_s=300.0, confirm_factor=1.0),
}
PREPARE_S = {"comparison": 90.0, "official": 600.0, "fold_input": 0.0, "tier2": 0.0}

# The log fallback repeats each harness's own classifier, so a class does not depend on whether
# the harness or the driver read the message. PyTorch: StreamFold's gate_status.classify, which
# calls classify_line itself. XLA: _classify_failure and _OUTSIDE_ALLOCATOR_MARKERS in
# official_af3_memory.py. A bare cuBLAS or cuDNN status, such as EXECUTION_FAILED, is no ceiling.
KERNEL_LIMIT_RE = re.compile(r"shared memory|out of resource", re.I)
TORCH_FRAMEWORK_RE = re.compile(r"Tried to allocate|CUDA out of memory|OutOfMemoryError", re.I)
TORCH_OUTSIDE_RE = re.compile(r"out of memory|cudaMalloc|alloc_failed"
                              r"|cublas(Lt)?Create\(|cusolver(Dn|Sp)Create\(", re.I)
XLA_FRAMEWORK_RE = re.compile(r"Out of memory while trying to allocate"
                              r"|Failed to allocate request for", re.I)
XLA_OUTSIDE_RE = re.compile(r"blas support|cublas handle|cublas_status_alloc_failed|cudnn handle"
                            r"|cusolver|create cufft|instantiate command buffer"
                            r"|cuda_error_out_of_memory|cudamalloc|cublas.*(alloc|memory)"
                            r"|(alloc|memory).*cublas", re.I)
XLA_GENERIC_RE = re.compile(r"RESOURCE_EXHAUSTED|out of memory", re.I)
ERROR_LINE_RE = re.compile(r"^\S*(Error|Exception)\b|RESOURCE_EXHAUSTED|out of memory|Check failed"
                           r"|CUDA_ERROR_", re.I)
RNBA_RE = re.compile(r"([\d.]+)\s*(GiB|MiB|KiB|B)\s+is reserved by PyTorch but unallocated")
UNIT = {"GiB": GIB, "MiB": 2**20, "KiB": 2**10, "B": 1}


class Terminated(Exception):
    """Slurm sent SIGTERM: at the job's time limit, or earlier for scancel (sigterm_class tells them apart)."""


def _on_sigterm(signum, frame):
    # Slurm signals every process of the job, and the job script forwards a second SIGTERM.
    # Only the first may interrupt the driver, or the second breaks the writing of the record.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise Terminated()


def classify_line(line, kind):
    """Stop rule 1 from an error line: inside the framework allocator, outside it, or neither.

    kind is "streamfold" or "official", a configuration's kind, and picks the rules of that harness.
    StreamFold runs in PyTorch, so it gets the PyTorch rules, which gate_status.py asks for as "pytorch".
    """
    if not line:
        return "other"
    if kind in ("pytorch", "streamfold", "rival"):
        if TORCH_FRAMEWORK_RE.search(line):
            return "framework_oom"
        if KERNEL_LIMIT_RE.search(line):
            return "other"                   # a Triton kernel limit, not a memory ceiling
        return "outside_allocator" if TORCH_OUTSIDE_RE.search(line) else "other"
    if XLA_FRAMEWORK_RE.search(line):
        return "framework_oom"
    if KERNEL_LIMIT_RE.search(line):
        return "other"
    if XLA_OUTSIDE_RE.search(line):
        return "outside_allocator"
    return "framework_oom" if XLA_GENERIC_RE.search(line) else "other"


def last_error_line(log_path):
    """The last line of a log that looks like the error that ended the process."""
    try:
        lines = Path(log_path).read_text(errors="replace").splitlines()[-400:]
    except OSError:
        return None
    for line in reversed(lines):
        if ERROR_LINE_RE.search(line):
            return line.strip()[:1000]
    return None


def parse_slurm_duration(text):
    """Seconds in a Slurm duration such as 1-02:03:04, 02:03:04 or 03:04, else None."""
    text = (text or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def slurm_end_epoch():
    """The job's end time as Unix seconds, from SLURM_JOB_END_TIME or squeue, else None."""
    end = os.environ.get("SLURM_JOB_END_TIME", "")
    if end.isdigit():
        return float(end)
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not shutil.which("squeue"):
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    left = parse_slurm_duration(out)
    return time.time() + left if left is not None else None


def sigterm_class(now, slurm_end, slack_s=SIGTERM_TIME_LIMIT_SLACK_S):
    """The failure class of a probe that Slurm's SIGTERM ended at Unix time ``now``.

    ``slurm_end`` is the job's end time from :func:`slurm_end_epoch`, read when the driver started. A signal more
    than ``slack_s`` before it is "cancelled": scancel, a preemption or a node shutdown, none of which is the time
    limit. Otherwise, and when the end time is unknown, the class is "time_limit". Neither counts as a ceiling.
    """
    if slurm_end is not None and now < slurm_end - slack_s:
        return "cancelled"
    return "time_limit"


def git_rev(repo, short=True):
    cmd = ["git", "-C", str(repo), "rev-parse"] + (["--short"] if short else []) + ["HEAD"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def git_describe(repo):
    """The commit with "-dirty" when tracked files differ from it (stop rule 6)."""
    cmd = ["git", "-C", str(repo), "describe", "--always", "--dirty", "--abbrev=7"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


IDENTITY = ("gpu", "gpu_uuid", "pci_bus", "driver")


def gpu_identity():
    """The job's card from nvidia-smi, the card guard's card (card_id) or else the first GPU: its name, UUID, PCI bus
    and driver, each None when unknown, and the node (stop rule 6 of benchmark v2 and the audit of 2026-10-02)."""
    ident = dict.fromkeys(IDENTITY)
    ident["node"] = os.uname().nodename.split(".")[0]
    if not shutil.which("nvidia-smi"):
        return ident
    try:
        out = subprocess.run(["nvidia-smi", *card_id(), "--query-gpu=name,uuid,pci.bus_id,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ident
    rows = [line.strip() for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else []
    fields = [x.strip() for x in rows[0].split(",")] if rows else []
    if len(fields) == len(IDENTITY):
        ident.update(zip(IDENTITY, fields))
    return ident


_SHA256 = {}     # (path, size) -> digest: one read per batch file and job


def file_sha256(path):
    """The SHA-256 of a file, read once per path and size, or None when it cannot be read."""
    try:
        key = (str(path), Path(path).stat().st_size)
    except OSError:
        return None
    if key not in _SHA256:
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    digest.update(block)
        except OSError:
            return None
        _SHA256[key] = digest.hexdigest()
    return _SHA256[key]


def oom_kill_count():
    """The kernel's oom_kill counter of this process's memory cgroup, else None.

    A probe inherits the driver's cgroup, and the counter is hierarchical, so it rises when the
    kernel's OOM killer ends a probe for lack of host memory. cgroup v2 keeps it in memory.events,
    v1 in memory.oom_control.
    """
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        hid, controllers, path = (line.split(":", 2) + ["", ""])[:3]
        if "memory" in controllers.split(","):
            f = Path("/sys/fs/cgroup/memory") / path.lstrip("/") / "memory.oom_control"
        elif hid == "0" and not controllers:
            f = Path("/sys/fs/cgroup") / path.lstrip("/") / "memory.events"
        else:
            continue
        try:
            m = re.search(r"^oom_kill (\d+)$", f.read_text(), re.M)
        except OSError:
            continue
        if m:
            return int(m.group(1))
    return None


def midpoint(lo, hi):
    """The multiple of 64 strictly inside (lo, hi) nearest its middle, the lower one on a tie."""
    grid = range((lo // GRID + 1) * GRID, hi, GRID)
    if not grid:
        return (lo + hi) // 2
    return min(grid, key=lambda m: (abs(2 * m - lo - hi), m))


def fmt(x, digits):
    return "" if x is None else f"{x:.{digits}f}"


class Runner:
    """Launches probes, keeps the records, and writes the CSV and the summary."""

    def __init__(self, a):
        self.a = a
        self.spec = ARMS[a.arm]
        self.timing = TIMING[a.arm]
        self.dry = a.dry_run
        self.virtual_now = 0.0
        self.started = self.now()
        self.job = os.environ.get("SLURM_JOB_ID") or ("dry-run" if self.dry else "none")
        self.commit = git_describe(a.code_repo) or "unknown"
        # it names the input caches, which the official harness prepares for both kinds
        self.af3_revision = git_rev(a.af3_repo, short=False) or a.af3_revision
        deadlines = []
        if a.time_budget_s:
            deadlines.append(self.started + a.time_budget_s)
        # the job's own end time, kept apart from the budget: sigterm_class compares a SIGTERM with it
        self.slurm_end = None if self.dry else slurm_end_epoch()
        if self.slurm_end is not None:
            deadlines.append(self.slurm_end)
        self.deadline = min(deadlines) if deadlines else None
        self.records = []
        self.observed = {}        # steps -> (N, wall s, execute s) of the latest fit at those steps
        self.result = {}
        # The settings of every probe: the configuration's own, or the Tier 1 flags. Each flag that differs
        # from the configuration's value extends the label, so its rows and folders never mix with the
        # configuration's own. Without the flags the label is the ID.
        spec = self.spec
        self.settings = dict(profile=spec["profile"], samples=spec["samples"],
                             recycles=spec["recycles"], steps=spec["steps"])
        suffix = ""
        if a.feature_profile is not None and a.feature_profile != self.settings["profile"]:
            self.settings["profile"] = a.feature_profile
            suffix += f"-{a.feature_profile}"
        for key in ("samples", "recycles", "steps"):
            value = getattr(a, key)
            if value is not None and value != self.settings[key]:
                self.settings[key] = value
                suffix += f"-{key}{value}"
        # a configuration's offload list, whose run ID is its ID; the retired configurations of the whole-run offload's
        # flags, which alone had phases, never run (parse_args)
        self.phases = ()
        if spec.get("offload"):
            self.settings["offload"] = spec["offload"]
        self.expandable = a.allocator == "expandable"
        if self.expandable:
            suffix += "-expandable"
        if a.warmup:
            suffix += "-warm"
        if a.fresh_caches:
            suffix += "-fresh"
        self.input_name = "synthetic"
        if a.batch_file:
            # a real complex, featurised once by prep_target.py (decision D1 of benchmark v2)
            self.settings["profile"] = "fold_input"
            self.input_name = a.input_name
            suffix += f"-{a.input_name}"
        self.label = a.arm + suffix + memory_only_suffix(a)
        self.identity = dict.fromkeys(IDENTITY + ("node",)) if self.dry else gpu_identity()
        self.gpu = self.identity["gpu"]
        self.arm_dir = Path(a.run_root) / self.label
        if not self.dry:
            self.arm_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.arm_dir / f"summary_{'control' if a.control else 'search'}" \
                                           f"_j{self.job}.json"

    # clock and budget

    def now(self):
        return self.virtual_now if self.dry else time.time()

    def remaining(self):
        """Seconds left for probes, after the safety margin, or None without a limit."""
        if self.deadline is None:
            return None
        return self.deadline - self.now() - self.a.margin_s

    def split(self, observed):
        """(fixed s, scaled s at its N, its N) from a measured fit: wall = fixed + execute."""
        n0, wall0, exec0 = observed
        if exec0 is not None and 0 < exec0 <= wall0:
            # start-up, parameter load and compilation barely grow with N, so allow 25%
            return 1.25 * (wall0 - exec0), exec0, n0
        return self.timing["overhead_s"], max(wall0 - self.timing["overhead_s"], 0.25 * wall0), n0

    def expected_s(self, n, steps):
        """Expected (fixed, scaled) seconds of one probe process, for the launch decision only."""
        t = self.timing
        if steps in self.observed:
            fixed, scaled0, n0 = self.split(self.observed[steps])
            return fixed, scaled0 * (n / n0) ** 3
        fixed, scaled = t["overhead_s"], t["scaled_s"] * (n / 1024) ** 3 * self.a.timing_factor
        if steps != self.settings["steps"]:
            if self.settings["steps"] in self.observed:
                fixed, scaled0, n0 = self.split(self.observed[self.settings["steps"]])
                scaled = scaled0 * (n / n0) ** 3
            scaled *= t["confirm_factor"]
        return fixed, scaled

    # one probe

    def probe(self, n, steps=None, variant="", memory=None, skip=None):
        """Run one length in its own process and return its record.

        skip, when given, records the probe as not_run with that reason and launches nothing.
        """
        a, spec = self.a, self.spec
        steps = steps or self.settings["steps"]
        memory = memory or spec.get("memory")
        label = self.label + (f"+{variant}" if variant else "")
        rec = dict(arm=label, N=n, steps=steps, variant=variant, memory=memory,
                   status=None, failure_class=None, stage=None, first_error_line=None,
                   allocated_peak_gib=None, reserved_peak_gib=None, coords_finite=None,
                   peak_phase=None, compile_s=None, execute_s=None, wall_s=None,
                   exit_code=None, outcome=None, job=self.job, commit=self.commit, gpu=self.gpu,
                   gpu_uuid=self.identity["gpu_uuid"], pci_bus=self.identity["pci_bus"], node=self.identity["node"],
                   driver=self.identity["driver"], input=self.input_name, batch_sha256=None, cold_s=None,
                   started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), dir=None)
        if spec.get("config"):
            rec["config_overrides"] = spec["config"]
        if spec["kind"] == "official":
            rec["memory_env"] = MEMORY_ENV[memory]     # the XLA pool: 0.95 of the card, or 3.2 or 6 times it
        tag = f"{self.label}{'-' + variant if variant else ''}_n{n}_s{steps}_j{self.job}"
        pdir = self.arm_dir / tag

        fixed, scaled = self.expected_s(n, steps)
        expected = fixed + scaled
        rec["expected_execute_s"] = round(scaled, 1)
        cache = self.batch_cache(n)
        if not self.dry and not a.no_prepare and not (cache.exists() and cache.stat().st_size > 0):
            expected += PREPARE_S[self.settings["profile"]]
        rec["expected_s"] = round(expected, 1)

        left = self.remaining()
        if skip is not None or (left is not None and expected > left):
            rec.update(status="not_run", outcome="not_run", first_error_line=skip or
                       f"expected {expected:.0f} s, {max(left, 0):.0f} s left")
            return self.finish(rec)
        # a unified-memory probe may use the rest of the job (stop rule 5 of benchmark v2)
        timeout = left
        if a.probe_timeout_s is not None:
            timeout = a.probe_timeout_s if timeout is None else min(timeout, a.probe_timeout_s)
        rec["timeout_s"] = None if timeout is None else round(timeout, 1)
        rec["timeout_is_rule5"] = a.arm in UNIFIED_ARMS

        if self.dry:
            self.fake(rec, timeout)
            return self.finish(rec)

        pdir.mkdir(parents=True, exist_ok=True)
        rec["dir"] = str(pdir)
        t0, step = time.time(), ["prepare"]
        try:
            self.launch(rec, n, steps, variant, memory, pdir, cache, timeout, step)
        except Terminated:
            # Slurm's time limit, or scancel. run() has already sent SIGKILL to the probe
            # without waiting, so the row is written well before Slurm's KillWait runs out. A
            # probe that finished before the signal keeps its own outcome.
            if rec["outcome"] is None:
                cls = sigterm_class(time.time(), self.slurm_end)
                why = "the job reached its time limit" if cls == "time_limit" else \
                    "the job was cancelled before its time limit"
                rec.update(status="error", failure_class=cls, outcome="stop",
                           stage="prepare" if step[0] == "prepare" else None,
                           wall_s=round(time.time() - t0, 1),
                           first_error_line=f"SIGTERM from Slurm during the {step[0]}; {why}")
                killed_fields(rec, read_json(pdir / "status.json"))
            self.finish(rec)
            raise
        return self.finish(rec)

    def launch(self, rec, n, steps, variant, memory, pdir, cache, timeout, step):
        """Prepare, run and read one probe into rec. step[0] names the part in flight."""
        a, spec = self.a, self.spec
        if not self.prepare(n, cache, rec):
            return
        rec["batch_sha256"] = file_sha256(cache)      # the bytes both programs read (stop rule 6)
        step[0] = "probe"
        status_path = pdir / "status.json"
        status_path.unlink(missing_ok=True)       # the status file is trusted even after a kill
        cmd, cwd, env = self.command(n, steps, variant, memory, pdir, status_path, cache)
        (pdir / "command.json").write_text(json.dumps(dict(
            cmd=cmd, cwd=str(cwd),
            env={k: env.get(k) for k in sorted(env) if k.startswith(
                ("XLA_", "TF_", "JAX_", "PYTORCH_", "CUDA_", "OMP_", "TMPDIR", "XDG_"))}),
            indent=2) + "\n")
        log_path = pdir / "probe.log"
        oom0 = oom_kill_count()
        rc, wall, timed_out, rss_kib = self.run(cmd, cwd, env, log_path, timeout)
        oom1 = oom_kill_count()
        rss_bytes = rss_kib * (1 if sys.platform == "darwin" else 1024) if rss_kib else None
        rec.update(exit_code=rc, wall_s=round(wall, 1),
                   host_max_rss_gib=round(rss_bytes / GIB, 3) if rss_bytes else None,
                   host_oom_kills=None if oom0 is None or oom1 is None else oom1 - oom0)
        self.read_status(rec, status_path, log_path, rc, timed_out, timeout)
        step[0] = "record reading"
        if spec["kind"] in ("streamfold", "rival"):
            if a.fresh_caches and not a.keep_caches:
                shutil.rmtree(pdir / "cache", ignore_errors=True)
        else:
            self.read_full_json(rec, pdir)
            self.read_live_range(rec, pdir, n)
            if not a.keep_caches:
                for sub in ("cache", "tmp"):
                    shutil.rmtree(pdir / sub, ignore_errors=True)
        cold_and_warm(rec, spec["kind"], a.warmup)

    def batch_cache(self, n):
        if self.a.batch_file:
            return Path(self.a.batch_file)
        if self.spec["kind"] == "rival":
            program = self.spec.get("input_program", self.spec["native_program"])
            # the file of tools/tier2_reference/inputs.py (input_path): a Boltz YAML, or OpenFold3's query JSON
            return Path(self.a.inputs_dir) / program / f"n{n}" / self.spec.get("input_file", "input.yaml")
        rev = (self.af3_revision or self.a.af3_revision)[:12]
        return Path(self.a.inputs_dir) / f"query_only_{self.settings['profile']}_n{n}_{rev}.pkl.zst"

    def prepare(self, n, cache, rec):
        """Build the input cache on the CPU (gate §2 item 3). False when it failed."""
        if self.spec["kind"] == "rival":
            if cache.is_file() and cache.stat().st_size > 0:
                return True
            rec.update(status="error", stage="prepare", failure_class="other", outcome="stop",
                       first_error_line=f"missing converted Tier 1 input {cache}; run "
                                        "tools/tier2_reference/inputs.py before the GPU queue")
            return False
        if cache.exists() and cache.stat().st_size > 0:
            return True
        a, profile = self.a, self.settings["profile"]
        if a.batch_file:
            rec.update(status="error", stage="prepare", failure_class="other", outcome="stop",
                       first_error_line=f"no batch file {cache}: the driver never featurises a fold input; "
                                        "the Tier 1 inputs job does, once, on fuse1 "
                                        "(benchmarks/fuse/prep_tier1_inputs_20261002.sh)")
            return False
        if a.no_prepare:
            rec.update(status="error", stage="prepare", failure_class="other", outcome="stop",
                       first_error_line=f"no input cache {cache}: --no-prepare forbids building it in the job; "
                                        "the Tier 1 inputs are featurised once, on fuse1")
            return False
        cache.parent.mkdir(parents=True, exist_ok=True)
        log_path = self.arm_dir / "prepare" / f"{profile}_n{n}_j{self.job}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("XLA_", "TF_"))}
        env["JAX_PLATFORMS"] = "cpu"
        harness = Path(a.code_repo) / "benchmarks/fuse/official_af3_memory.py"
        cmd = [a.af3_python, str(harness), "prepare", "--batch-cache", str(cache),
               "--af3-revision", self.af3_revision, "--seq-len", str(n),
               "--feature-profile", profile, "--seed", "1"]
        # C and E share the comparison caches and may run at the same time. The harness writes
        # <cache>.tmp before it renames (prepare_batch in official_af3_memory.py), so only two
        # writers of the same cache collide. A lock per cache leaves other prepares free to run.
        with open(cache.with_name(cache.name + ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cache.exists() and cache.stat().st_size > 0:
                return True
            print(f"      prepare {profile} N={n} on the CPU -> {cache}", flush=True)
            rc, wall, timed_out, _ = self.run(cmd, a.code_repo, env, log_path, self.remaining())
        rec["prepare_s"] = round(wall, 1)
        if rc == 0 and cache.exists() and cache.stat().st_size > 0:
            return True
        rec.update(status="error", stage="prepare", exit_code=rc,
                   failure_class="time_limit" if timed_out else "other",
                   first_error_line=last_error_line(log_path) or f"prepare exited {rc}")
        rec["outcome"] = "stop"
        return False

    def command(self, n, steps, variant, memory, pdir, status_path, cache):
        """The probe's command, working directory, and environment, as note 1 ran them."""
        a, spec = self.a, self.spec
        fuse_dir = Path(a.code_repo) / "benchmarks/fuse"
        if spec["kind"] == "rival":
            program = spec["native_program"]
            env = dict(os.environ)
            # Native allocator defaults belong to the program, not StreamFold's policy.
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            env.pop("PYTORCH_ALLOC_CONF", None)
            if a.fresh_caches:
                self.fresh_cache_env(env, pdir)
            cmd = [rival_python(spec, a),
                   str(Path(a.code_repo) / (spec.get("entry") or f"tools/{program}_reference/model.py")),
                   *spec.get("entry_args", ()), "--input-file", str(cache), "--output-dir", str(pdir / "output"),
                   *rival_assets(spec, a, pdir), "--seed", "1",
                   "--samples", str(self.settings["samples"]), "--recycles", str(self.settings["recycles"]),
                   "--steps", str(steps), "--status-json", str(status_path)]
            if a.warmup:
                cmd.append("--warmup")
            return cmd, a.code_repo, native_allocator(env, self.expandable)
        if spec["kind"] == "streamfold":
            sf_repo = Path(a.code_repo)
            env = dict(os.environ)
            # The default allocator, named: official_model.py sets expandable segments when the variable is
            # unset (since 2026-09-28), and the gate's StreamFold configurations keep their protocol.
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
            if variant == "expandable" or self.expandable:
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            # the venv installs streamfold in editable mode from /home, so name the checkout
            env["PYTHONPATH"] = os.pathsep.join(
                x for x in (str(sf_repo), env.get("PYTHONPATH")) if x)
            cmd = [a.streamfold_python, str(sf_repo / "benchmarks/run/official_model.py"),
                   "--batch", str(cache), "--kernels", "triton", "--band", "128",
                   "--recycles", str(self.settings["recycles"]), "--samples", str(self.settings["samples"]),
                   "--steps", str(steps), "--cuda-graph", "--no-warmup",
                   "--status-json", str(status_path)]
            cmd += ["--mode", spec["mode"]]
            band = spec.get("trimul_band")
            if band is not None:
                cmd += ["--trimul-band", str(band)]
            if spec.get("contraction"):
                cmd += ["--trimul-contraction", spec["contraction"]]
            cmd += offload_flags(spec)   # the list, one word, and its settings that are not the default
            if a.exact_bucket:
                cmd += ["--exact-bucket"]
            if not a.random_weights:
                cmd += ["--weights", str(Path(a.model_dir) / "af3.bin.zst")]
            if a.warmup:
                cmd.remove("--no-warmup")     # time the second forward of the process (official_model.py)
            if a.fresh_caches:
                self.fresh_cache_env(env, pdir)
            return ablation_command(cmd, spec), sf_repo, env

        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("XLA_", "TF_")) and k != "JAX_PLATFORMS"}
        env.update(MEMORY_ENV[memory])
        flags = [env.get("XLA_FLAGS", "")]
        if not a.no_xla_dump:
            flags += [f"--xla_dump_to={pdir / 'dump'}", "--xla_dump_hlo_as_text",
                      "--xla_dump_hlo_module_re=jit_apply_fn"]
        env["XLA_FLAGS"] = " ".join(f for f in flags if f)
        # a fresh compilation cache per run: a cache hit skips compilation and writes no dump
        for key, sub in (("JAX_COMPILATION_CACHE_DIR", "cache/jax"),
                         ("CUDA_CACHE_PATH", "cache/cuda"),
                         ("XDG_CACHE_HOME", "cache/xdg"), ("TMPDIR", "tmp")):
            (pdir / sub).mkdir(parents=True, exist_ok=True)
            env[key] = str(pdir / sub)
        cmd = [a.af3_python, str(fuse_dir / "official_af3_memory.py"), "full",
               "--batch-cache", str(cache), "--output-json", str(pdir / "full.json"),
               "--af3-revision", self.af3_revision, "--seq-len", str(n),
               "--samples", str(self.settings["samples"]), "--steps", str(steps),
               "--recycles", str(self.settings["recycles"]), "--feature-profile", self.settings["profile"],
               "--flash-attention", "triton", "--no-hbm-sampler",
               "--seed", "1", "--parameter-seed", "20260921", "--status-json", str(status_path)]
        if not a.random_weights:
            cmd += ["--model-dir", a.model_dir]
        if spec.get("config"):
            # official AF3's own shard and chunk settings, set before the model is built
            cmd += ["--config-overrides", json.dumps(spec["config"], separators=(",", ":"))]
        if a.allow_non_h100:
            cmd += ["--allow-non-h100"]
        if a.warmup:
            cmd += ["--executions", "2"]      # the second execution of the compiled program is the warm run
        if a.fresh_caches:
            self.fresh_cache_env(env, pdir)
        return cmd + memory_only_args(a) + host_check_args(env), a.code_repo, env

    @staticmethod
    def fresh_cache_env(env, pdir):
        """--fresh-caches: empty compile caches under the probe's folder, so the first run of the process is cold."""
        for key, sub in (("TRITON_CACHE_DIR", "cache/triton"), ("CUDA_CACHE_PATH", "cache/cuda"),
                         ("TORCHINDUCTOR_CACHE_DIR", "cache/inductor"), ("XDG_CACHE_HOME", "cache/xdg")):
            (pdir / sub).mkdir(parents=True, exist_ok=True)
            env[key] = str(pdir / sub)

    def run(self, cmd, cwd, env, log_path, timeout):
        """Run one process in its own session.

        Returns the exit code, the wall seconds, whether the timeout killed it, and its peak
        RSS as ru_maxrss reports it (KiB on Linux, bytes on macOS).
        """
        started = time.time()
        with open(log_path, "w") as log:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            timed_out, rc, rss = False, None, None
            try:
                while True:
                    # wait4 gives this child's own peak RSS, the host memory it used
                    pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                    if pid:
                        rc, rss = os.waitstatus_to_exitcode(status), usage.ru_maxrss
                        proc.returncode = rc
                        break
                    if timeout is not None and time.time() - started > timeout:
                        timed_out = True
                        rc = self.kill(proc)
                        break
                    time.sleep(1.0)
            except Terminated:
                # no wait here: the caller writes the time_limit or cancelled row first, inside KillWait
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
        return rc, time.time() - started, timed_out, rss

    @staticmethod
    def kill(proc):
        # short waits, so the driver finishes inside Slurm's default KillWait of 30 s
        for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
            try:
                return proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
        return None

    def read_status(self, rec, status_path, log_path, rc, timed_out, timeout):
        """Fill the record from the status file, the exit code, and the log (stop rules 1, 2)."""
        try:
            st = json.loads(Path(status_path).read_text())
        except (OSError, ValueError):
            st = None
        rec["status_file"] = st is not None
        if st:
            for key in ("status", "failure_class", "stage", "first_error_line",
                        "allocated_peak_gib", "reserved_peak_gib", "coords_finite", "peak_phase",
                        "compile_s", "execute_s"):
                rec[key] = st.get(key)
            # the first run of the process and the later ones: StreamFold's first forward, official AF3's executions
            for key in ("first_forward_s", "first_forward_allocated_gib", "first_forward_reserved_gib",
                        "warm_execute_s", "execute_seconds", "first_execution_allocated_peak_gib"):
                if st.get(key) is not None:
                    rec[key] = st[key]
            rec["memory_stats"] = st.get("memory_stats")
            progress_fields(rec, st)
            if self.spec["kind"] == "rival":
                rec["native_status"] = st
                for key in IDENTITY:
                    if st.get(key) is not None:
                        rec[key] = st[key]
            if rec.get("gpu") is None and st.get("gpu"):
                rec["gpu"] = st["gpu"]            # StreamFold's status names its device
        written = st is not None and st.get("status") in ("fit", "oom", "error", "refused", "allocated")
        if timed_out:
            if not written:
                rec.update(status="error", failure_class="time_limit",
                           first_error_line=f"killed after {timeout:.0f} s by the driver's timeout")
                rec["outcome"] = "stop"
                return
            # The harness wrote its outcome before the kill, so the outcome stands.
            rec["killed_by_timeout"] = True
        if written and st["status"] == "refused":
            # StreamFold's --mode auto declined to run (gate_status.py, EXIT_REFUSED), or the host check of an official
            # unified run (host_check_args). No model ran, so a refusal bounds no ceiling. It stops the search.
            rec.update(status="refused", failure_class="refused")
            rec["outcome"] = "stop"
            return
        if written and st["status"] == "allocated":
            return held_outcome(rec, st, rc)
        if written and st["status"] == "fit":
            # the forward finished before the file was written, so a crash while the process
            # tears down afterwards does not undo the fit. It is recorded, not hidden.
            if rc != 0:
                rec["exit_code_note"] = f"status fit, but the process exited {rc}"
            if st.get("coords_finite") is not True:
                # stop rule 2: a forward that ends with non-finite coordinates does not fit
                rec.update(status="error", failure_class="other", nonfinite=True,
                           first_error_line=f"coords_finite={st.get('coords_finite')} "
                                            f"(stop rule 2)")
                rec["outcome"] = "stop"
            else:
                rec["outcome"] = "fit"
            return
        if st is not None and st.get("failure_class"):
            rec["class_source"] = "status file" + ("" if rc == 3 else f", exit code {rc}")
        elif rc == 0:
            rec.update(status="error", failure_class="other",
                       first_error_line="exit 0 without a fit status file")
            rec["outcome"] = "stop"
            return
        elif rc == -signal.SIGKILL and rec.get("host_oom_kills"):
            # The kernel's OOM killer ended the probe for lack of host memory, which leaves no error line. Its class
            # follows the one host memory rule, host_memory_class at the end of the module, as a host allocator error.
            cls = host_memory_class(self.spec["kind"])
            rec.update(status="oom" if cls in MEMORY_CLASSES else "error", failure_class=cls, stage=None,
                       host_oom=True, class_source="cgroup oom_kill counter", first_error_line="host memory: kernel "
                       f"OOM kill (SIGKILL, oom_kill counter rose by {rec['host_oom_kills']})")
        else:
            # a crash the harness did not classify. Stop rule 1 says to read the log, with the
            # classifier of the harness that wrote it.
            line = (st or {}).get("first_error_line") or last_error_line(log_path)
            cls = classify_line(line, self.spec["kind"])
            rec.update(first_error_line=line or f"exit code {rc}", failure_class=cls,
                       status="oom" if cls in MEMORY_CLASSES else "error",
                       class_source="log", stage=rec.get("stage"))
        rec["outcome"] = "memory" if rec.get("failure_class") in MEMORY_CLASSES else "stop"

    @staticmethod
    def read_full_json(rec, pdir):
        """Fall back on the official harness's output JSON for a fit."""
        try:
            out = json.loads((pdir / "full.json").read_text())
        except (OSError, ValueError):
            return
        timing = out.get("timing_seconds") or {}
        after = (out.get("device_memory_stats") or {}).get("after_execution") or {}
        if rec.get("compile_s") is None:
            rec["compile_s"] = timing.get("compile")
        if rec.get("execute_s") is None:
            rec["execute_s"] = timing.get("execute")
        executions = timing.get("executions") or []
        if rec.get("execute_seconds") is None and executions:
            rec["execute_seconds"] = executions
        if rec.get("warm_execute_s") is None and len(executions) > 1:
            rec["warm_execute_s"] = executions[1]
        if rec.get("allocated_peak_gib") is None and "peak_bytes_in_use" in after:
            rec["allocated_peak_gib"] = after["peak_bytes_in_use"] / GIB
        if rec.get("reserved_peak_gib") is None:
            limit = after.get("bytes_limit", after.get("pool_bytes"))
            rec["reserved_peak_gib"] = None if limit is None else limit / GIB
        # what the harness received, what the built config held, and the shard sizes of the traced model
        for key in ("config_overrides", "memory_config", "traced_shards"):
            if out.get(key) is not None:
                rec[key] = out[key]
        if rec.get("gpu") is None:
            rec["gpu"] = (out.get("device") or {}).get("device_kind")   # JAX's name of the device

    def read_live_range(self, rec, pdir, n):
        """Name the official peak phase from XLA's buffer plan (gate §2).

        official_af3_live_range.py reads the dump. The plan exists once compilation finished,
        so a probe that failed while executing still gets its planned peak and phase.
        """
        dump = pdir / "dump"
        if self.a.no_xla_dump or not dump.is_dir() or not any(dump.iterdir()):
            return
        parser = Path(self.a.code_repo) / "benchmarks/fuse/official_af3_live_range.py"
        cmd = [sys.executable, str(parser), "--dump", str(dump), "--out-dir", str(pdir),
               "--tag", f"n{n}"]
        if (pdir / "full.json").exists():
            cmd += ["--full-json", str(pdir / "full.json")]
        left = self.remaining()
        if left is not None and left < 60:
            # the parse is not counted in any probe estimate, so it must not eat the margin
            rec["live_range_error"] = "no time"
            return
        rc, _, _, _ = self.run(cmd, self.a.code_repo, dict(os.environ), pdir / "live_range.log",
                               left)
        try:
            lr = json.loads((pdir / f"live_range_n{n}.json").read_text())
        except (OSError, ValueError):
            rec["live_range_error"] = f"parser exited {rc}"
            return
        rec["planned_peak_gib"] = lr.get("peak", {}).get("gib")
        # each phase's planned peak and the loops with their trips, where a shard setting shows
        rec["planned_band_peak_gib"] = lr.get("band_peak_gib")
        rec["planned_loop_trips"] = lr.get("loop_trips")
        if rec.get("peak_phase") is None:
            rec["peak_phase"] = lr.get("peak", {}).get("band")

    def fake(self, rec, timeout):
        """A probe without a GPU, for --dry-run: fit at or below --fake-ceiling."""
        a, n = self.a, rec["N"]
        # the model's own overhead, not its 25% allowance, or the fixed part compounds
        duration = self.timing["overhead_s"] + rec["expected_execute_s"]
        fits = n <= a.fake_ceiling
        if a.fake_slow_above is not None and n > a.fake_slow_above:
            duration = 5 * 3600.0
        elif not fits:
            duration *= 0.4                               # an OOM ends the process early
        base = self.spec["control_gib"] or 5.0
        if timeout is not None and duration > timeout:
            self.virtual_now += timeout
            rec.update(status="error", failure_class="time_limit", wall_s=round(timeout, 1),
                       first_error_line=f"killed after {timeout:.0f} s by the driver's timeout",
                       outcome="stop")
            return
        self.virtual_now += duration
        rec["wall_s"] = round(duration, 1)
        if fits and a.stop_after_allocation:
            rec.update(progress_stage="executing", plan_in_use=True)    # the fake watcher saw the plan in use
            return held_outcome(rec, dict(held_s=a.stop_after_allocation), 0)
        if fits:
            rec.update(status="fit", allocated_peak_gib=round(base * (n / 1024) ** 2, 4),
                       execute_s=rec["expected_execute_s"],
                       reserved_peak_gib=round(base * (n / 1024) ** 2 * 1.05, 4),
                       coords_finite=True, peak_phase="fake", outcome="fit")
        else:
            rec.update(status="oom", failure_class="framework_oom", stage="measured",
                       first_error_line=f"CUDA out of memory. Tried to allocate 2.00 GiB. Of the "
                                        f"allocated memory 70.00 GiB is allocated by PyTorch, and "
                                        f"{a.fake_rnba_gib:.2f} GiB is reserved by PyTorch but "
                                        f"unallocated.", outcome="memory")

    def finish(self, rec):
        if rec["outcome"] == "fit" and rec.get("wall_s"):
            self.observed[rec["steps"]] = (rec["N"], rec["wall_s"], rec.get("execute_s"))
        self.records.append(rec)
        self.append_csv(rec)
        self.write_summary()
        elapsed = self.now() - self.started
        peak = rec.get("allocated_peak_gib")
        extra = f"  peak {peak:.4f} GiB" if peak is not None else ""
        if rec.get("reserved_peak_gib") is not None:
            extra += f"  reserved {rec['reserved_peak_gib']:.4f} GiB"
        if rec.get("wall_s") is not None:
            extra += f"  wall {rec['wall_s']:.0f} s"
        cls = f" {rec['failure_class']}" if rec.get("failure_class") else ""
        print(f"[{len(self.records):2d}] {rec['arm']:<14s} N={rec['N']:<5d} "
              f"steps={rec['steps']:<3d} {rec['status']}{cls}{extra}  "
              f"(t+{elapsed / 60:.1f} min)", flush=True)
        if rec["outcome"] not in ("fit", "not_run") and rec.get("first_error_line"):
            print(f"      {rec['first_error_line'][:300]}", flush=True)
        return rec

    def append_csv(self, rec):
        row = csv_row(rec)
        for path in self.csv_paths():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            # every configuration's job appends to the same file, so hold a lock while writing
            with open(path, "a", newline="") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.seek(0, os.SEEK_END)
                w = csv.writer(f)
                if f.tell() == 0:
                    w.writerow(CSV_COLUMNS)
                w.writerow(row)
                f.flush()
                fcntl.flock(f, fcntl.LOCK_UN)

    def csv_paths(self):
        """The CSV files that get each row: --csv, and <run-root>/ceiling_probes.csv outside a dry run."""
        paths = [self.a.csv] if self.a.csv else []
        if not self.dry:
            paths.append(str(Path(self.a.run_root) / "ceiling_probes.csv"))
        # --csv may name the run-root file itself, which must get the row once
        return list(dict.fromkeys(os.path.abspath(p) for p in paths))

    def check_csv_columns(self):
        """None, or why a CSV cannot take this driver's rows: it holds other columns, such as the layout
        without "gpu" from before 2026-09-28. Checked before the first probe, so no GPU time is spent."""
        for path in self.csv_paths():
            try:
                with open(path, newline="") as f:
                    header = next(csv.reader(f), None)
            except OSError:
                continue                          # no file yet: the first row writes the header
            if header is not None and tuple(header) != CSV_COLUMNS:
                return (f"{path} holds the columns {header}, not {list(CSV_COLUMNS)}. Name a new --csv or "
                        f"--run-root, so that no file mixes the two layouts")
        return None

    def write_summary(self):
        a = self.a
        payload = dict(
            arm=a.arm, program=self.spec["program"], mode="control" if a.control else "search",
            label=self.label, settings=self.settings, config_overrides=self.spec.get("config"),
            input=self.input_name, batch_file=a.batch_file, identity=self.identity,
            memory_env=MEMORY_ENV[self.spec["memory"]] if self.spec["kind"] == "official" else None,
            gpu=self.gpu, job=self.job, commit=self.commit, af3_revision=self.af3_revision,
            weights=(rival_weights(self.spec, a)
                     if self.spec["kind"] == "rival" else None if a.random_weights else a.model_dir),
            dry_run=self.dry, deadline_utc=None if self.deadline is None or self.dry else
            dt.datetime.fromtimestamp(self.deadline, dt.timezone.utc).isoformat(),
            predicted=self.spec["predicted"], result=self.result, probes=self.records)
        if self.dry and not a.run_root_given:
            return
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        tmp.replace(self.summary_path)


def csv_row(rec):
    """A probe record as one row of CSV_COLUMNS. tier1_queues.py collect writes the same rows."""
    return [rec["arm"], rec["N"], rec["status"], rec.get("failure_class") or "",
            fmt(rec.get("allocated_peak_gib"), 4), fmt(rec.get("reserved_peak_gib"), 4),
            rec.get("peak_phase") or "", fmt(rec.get("compile_s"), 1),
            fmt(rec.get("execute_s"), 1), rec["job"], rec["commit"], rec.get("gpu") or "",
            rec.get("gpu_uuid") or "", rec.get("pci_bus") or "", rec.get("node") or "", rec.get("driver") or "",
            rec.get("input") or "", rec.get("batch_sha256") or "", fmt(rec.get("cold_s"), 1)]


def cold_and_warm(rec, kind, warmup):
    """Put the cold and the warm time of a probe into its record (decision D3 of benchmark v2).

    cold_s is the first run of the process with its compilation: official AF3's compile_s plus its first
    execution, or StreamFold's first forward. execute_s becomes the timed run: with --warmup the second run of the
    process (official AF3's warm_execute_s, None when the job ended before it), else the first.
    """
    if kind == "official":
        first = rec.get("execute_s")
        rec["first_execute_s"] = first
        compile_s = rec.get("compile_s")
        rec["cold_s"] = None if first is None or compile_s is None else compile_s + first
        if warmup:
            rec["execute_s"] = rec.get("warm_execute_s")
    else:
        rec["cold_s"] = rec.get("first_forward_s") if warmup else rec.get("execute_s")


def rule5_reason(n, rec=None):
    return (f"stop rule 5: N={n} did not finish within the job's limit, a time limit of unified memory and "
            f"not a memory result{plan_text(rec)}")


def stop_reason(rec, arm):
    n = rec["N"]
    if rec["outcome"] == "not_run":
        return f"time budget: N={n} not run ({rec['first_error_line']})"
    if rec["outcome"] == "allocated":
        return held_reason(rec)
    cls = rec.get("failure_class")
    if cls == "time_limit":
        if arm in UNIFIED_ARMS:
            return rule5_reason(n, rec)
        return f"time limit at N={n}, which never counts as a ceiling (stop rule 1){plan_text(rec)}"
    if cls == "cancelled":
        return (f"the job was cancelled at N={n} before its time limit, which never counts as a ceiling"
                f"{plan_text(rec)}")
    if rec.get("nonfinite"):
        return f"non-finite coordinates at N={n} (stop rule 2)"
    if rec.get("host_oom"):
        return f"host memory ran out at N={n}, a kernel OOM kill and not a GPU ceiling{plan_text(rec)}"
    if cls == "refused":
        return f"the probe refused to run N={n}, which never counts as a ceiling: {rec.get('first_error_line')}"
    return f"unclassified failure at N={n}: {rec.get('first_error_line')}"


def reserved_not_allocated_gib(rec):
    """Reserved but unallocated GiB at the failure, and where the number came from."""
    text = rec.get("first_error_line") or ""
    if rec.get("dir") and not RNBA_RE.search(text):
        try:
            text = (Path(rec["dir"]) / "probe.log").read_text(errors="replace")
        except OSError:
            pass
    hits = RNBA_RE.findall(text)
    if hits:
        value, unit = hits[-1]
        return float(value) * UNIT[unit] / GIB, "PyTorch OOM message"
    stats = rec.get("memory_stats") or {}
    res, alloc = stats.get("reserved_bytes.all.current"), stats.get("allocated_bytes.all.current")
    if res is not None and alloc is not None:
        # read after the exception unwound the forward, so freed blocks inflate it
        return (res - alloc) / GIB, "memory_stats after the failure"
    return None, None


def ladder(a):
    if a.lengths:
        seq = sorted({int(x) for x in a.lengths.split(",")})
    else:
        seq, n = list(BUCKETS), BUCKETS[-1] + STEP_ABOVE
        while n <= a.max_len:
            seq.append(n)
            n += STEP_ABOVE
    return [n for n in seq if a.start_len <= n <= a.max_len]


def control_check(rec, expected):
    """Stop rule 7 for one N=1024 record: (match, relative difference, Table 1 cell).

    An out-of-memory failure at 1024 is a real control failure, because note 1 fit there. match
    is None when the probe gave no peak to compare: not run, a time limit, or a crash.
    """
    got, out = rec.get("allocated_peak_gib"), rec["outcome"]
    if out == "fit" and got is not None:
        rel = abs(got - expected) / expected
        ok = rel <= CONTROL_TOLERANCE
        return ok, rel, "yes" if ok else "NO"
    if out == "memory":
        return False, None, f"NO ({rec.get('failure_class')})"
    if out == "not_run":
        return None, None, "not run"
    line = "fit without a peak reading" if out == "fit" else rec.get("first_error_line")
    return None, None, "error: " + str(line or rec.get("status")).replace("|", "/")[:120]


def control_exit(matches):
    """4 when a control missed note 1's peak, 6 when one gave no peak to compare, else 0."""
    if False in matches:
        return EXIT_CONTROL_FAILED
    return EXIT_CONTROL_NOT_EVALUATED if None in matches else 0


def run_control(r):
    """Stop rule 7: rerun N=1024 and compare the peak with note 1 within 0.1%."""
    a, spec = r.a, r.spec
    runs = [("note1mem", "note1"), ("", spec["memory"])] if a.arm == "C" else [("", None)]
    rows = []
    for variant, memory in runs:
        rec = r.probe(CONTROL_N, variant=variant, memory=memory)
        ok, rel, cell = control_check(rec, spec["control_gib"])
        rows.append(dict(arm=rec["arm"], expected_gib=spec["control_gib"],
                         measured_gib=rec.get("allocated_peak_gib"),
                         reserved_gib=rec.get("reserved_peak_gib"),
                         relative_difference=rel, match=ok, cell=cell, job=rec["job"]))
    matches = [row["match"] for row in rows]
    r.result.update(control=rows, control_passed=True if all(m is True for m in matches) else
                    (False if False in matches else None))
    r.write_summary()
    print("\nTable 1 rows:")
    for row in rows:
        print(f"| {spec['program']} ({row['arm']}) | {row['expected_gib']:.4f} | {fmt(row['measured_gib'], 4)} | "
              f"{fmt(row['reserved_gib'], 4)} | {row['cell']} | {row['job']} |")
    return control_exit(matches)


def confirmation_cell(rec):
    """Table 2's "confirmed at 200 steps?" cell. Only a memory failure or stop rule 2 says no."""
    out = rec["outcome"]
    if out == "fit":
        return "yes"
    if out in ("not_run", "allocated"):
        return {"not_run": "not run", "allocated": "held"}[out]
    if out == "memory":
        return f"no ({rec.get('failure_class')})"
    if rec.get("nonfinite"):
        return "no (non-finite coordinates)"
    if rec.get("failure_class") == "time_limit":
        return "time limit"
    if rec.get("failure_class") == "cancelled":
        return "cancelled"
    if rec.get("failure_class") == "refused":
        return "refused"
    return "error"


def _run_search_interval(r):
    a, spec = r.a, r.spec
    lo, hi, first_fail, stop = a.known_fit, a.known_fail, None, None
    checked_control, control_matches = False, []
    if lo is None or hi is None:
        for n in ladder(a):
            if (lo is not None and n <= lo) or (hi is not None and n >= hi):
                continue
            rec = r.probe(n)
            if n == CONTROL_N and control_applies(r):
                ok, rel, cell = control_check(rec, spec["control_gib"])
                checked_control = ok is not None
                control_matches.append(ok)
                r.result["control_check"] = dict(expected_gib=spec["control_gib"],
                                                 measured_gib=rec.get("allocated_peak_gib"),
                                                 relative_difference=rel, match=ok, cell=cell)
                if ok is False:
                    stop = f"control failed at N={n} (stop rule 7), search not continued"
                    break
                # match None: no peak to compare, and the record's own stop reason follows
            if rec["outcome"] == "fit":
                lo = n
                continue
            if rec["outcome"] == "memory":
                hi, first_fail = n, rec
                break
            stop = stop_reason(rec, a.arm)
            break
        else:
            if hi is None:
                stop = (f"reached the native model limit {a.native_max_tokens} without a memory failure"
                        if a.native_max_tokens and lo == a.native_max_tokens else
                        f"reached the largest tested length {lo} without a failure")

    # stop rule 4: a first failure with much reserved but unallocated memory is rerun once. A search that
    # already runs expandable segments has nothing to rerun.
    if first_fail is not None and spec["kind"] == "streamfold" and not r.expandable:
        gib, source = reserved_not_allocated_gib(first_fail)
        r.result["first_failure_reserved_not_allocated"] = dict(gib=gib, source=source)
        if gib is not None and gib > EXPANDABLE_GIB:
            rec = r.probe(first_fail["N"], variant="expandable")
            r.result["expandable_rerun"] = dict(N=rec["N"], status=rec["status"],
                                                failure_class=rec.get("failure_class"),
                                                allocated_peak_gib=rec.get("allocated_peak_gib"))

    if stop is None and lo is not None and hi is not None:
        while hi - lo > BRACKET:
            mid = midpoint(lo, hi)
            rec = r.probe(mid)
            if rec["outcome"] == "fit":
                lo = mid
            elif rec["outcome"] == "memory":
                hi = mid
            else:
                stop = stop_reason(rec, a.arm)
                break

    smallest = min((x for x in r.records if x["outcome"] == "memory" and not x["variant"]),
                   key=lambda x: x["N"], default=None)
    confirmed = None
    if lo is not None and r.settings["steps"] != CONFIRM_STEPS and not a.no_confirm \
            and not (stop or "").startswith("control failed"):
        skip = None
        left = r.remaining()
        if a.arm in UNIFIED_ARMS and left is not None:
            # a confirmation that cannot finish in the rest of the job is not started (stop rule 5)
            est = sum(r.expected_s(lo, CONFIRM_STEPS))
            if est > left:
                skip = f"expected {est / 3600:.1f} h exceeds the {max(left, 0) / 3600:.1f} h left (stop rule 5)"
        rec = r.probe(lo, steps=CONFIRM_STEPS, variant=f"{CONFIRM_STEPS}steps", skip=skip)
        confirmed = "not run (exceeds the job's time, stop rule 5)" if skip else confirmation_cell(rec)
    width = None if lo is None or hi is None else hi - lo
    r.result.update(largest_fit=lo, smallest_failure=hi, bracket_width=width,
                    failure_class=smallest.get("failure_class") if smallest else None,
                    confirmed_200_steps=confirmed, stop_reason=stop,
                    control_checked=checked_control, probes_launched=sum(
                        1 for x in r.records if x["outcome"] != "not_run"))
    r.write_summary()

    print(f"\nconfiguration {r.label}: {spec['program']}")
    print(f"bracket     : [{lo}, {hi})" + (f", {width} tokens wide" if width else ""))
    print(f"stop reason : {stop or ('bracket within 128 tokens (stop rule 3)' if lo is not None else 'out of memory at its only length')}")
    print(f"Table 2 row : | {spec['program']} ({r.label}) | {lo if lo is not None else ''} | "
          f"{hi if hi is not None else ''} | {r.result['failure_class'] or ''} | "
          f"{confirmed or ('n/a' if r.settings['steps'] == CONFIRM_STEPS else '')} | "
          f"{spec['predicted']} | {r.job} |")
    if spec["kind"] == "rival" and any(rec["outcome"] in ("stop", "not_run") for rec in r.records):
        return 1
    return control_exit(control_matches)


def run_search(r):
    """Search changing native policies from the longest fixed-setting interval down."""
    original = r.a
    ends = r.spec.get("native_interval_ends")
    if not ends or original.lengths or original.known_fit is not None or original.known_fail is not None:
        return _run_search_interval(r)
    boundaries = sorted({*ends, original.max_len})
    start = original.start_len
    intervals = []
    for end in boundaries:
        end = min(end, original.max_len)
        if start <= end:
            intervals.append((start, end))
        start = max(original.start_len, end + BRACKET)
    searched = []
    rc = 0
    try:
        for start, end in reversed(intervals):
            r.a = argparse.Namespace(**vars(original))
            r.a.start_len, r.a.max_len = start, end
            # Include each policy boundary, even when it is not an AF3 bucket.
            points = {start, end, *ladder(r.a)}
            r.a.lengths = ",".join(map(str, sorted(points)))
            rc = _run_search_interval(r)
            searched.append(dict(start=start, end=end, largest_fit=r.result["largest_fit"],
                                 smallest_failure=r.result["smallest_failure"]))
            if rc or r.result["largest_fit"] is not None:
                break
    finally:
        r.a = original
    lo = r.result.get("largest_fit")
    above = min((rec for rec in r.records if rec["outcome"] == "memory"
                 and (lo is None or rec["N"] > lo)), key=lambda rec: rec["N"], default=None)
    hi = above["N"] if above is not None else None
    r.result.update(largest_fit=lo, smallest_failure=hi,
                    bracket_width=hi - lo if lo is not None and hi is not None else None,
                    failure_class=above.get("failure_class") if above else None,
                    native_setting_intervals=searched)
    if not rc and hi is not None and lo is not None:
        r.result["stop_reason"] = None
    r.write_summary()
    print(f"native policy search: [{lo}, {hi}), {len(searched)} fixed-setting intervals searched")
    return rc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=sorted(ARMS), metavar="ID", help="the configuration: "
                   + "; ".join(f"{k} {v['program']}" for k, v in ARMS.items()))
    p.add_argument("--control", action="store_true", help="run N=1024 only and compare the peak with note 1 "
                   "(stop rule 7); C runs it under note 1's memory settings and under its own")
    p.add_argument("--code-repo", default="/home/tae/boltz-cp")
    p.add_argument("--af3-repo", help="default: <code-repo>/benchmarks-models/alphafold3")
    p.add_argument("--af3-python", help="default: <af3-repo>/.venv/bin/python")
    p.add_argument("--streamfold-python", default="/home/tae/boltz-cp/.venv/bin/python",
                   help="the StreamFold venv of benchmarks/cluster/gpu_env.sh")
    p.add_argument("--model-dir", default="/mnt/fuse4_data/tae/weights/af3",
                   help="DeepMind's released weights for the official configurations")
    p.add_argument("--rival-venvs", default="/mnt/fuse4_data/tae/venvs",
                   help="Tier 2: one installed environment per native program")
    p.add_argument("--rival-weights", default="/mnt/fuse4_data/tae/weights/programs",
                   help="Tier 2: released checkpoints in one folder per native program")
    p.add_argument("--random-weights", action="store_true",
                   help="official and StreamFold configurations: use random parameters, as note 1 did")
    p.add_argument("--af3-revision", default="c0f97eda2f1f482fd94d3a38bece18c7069b4a5c",
                   help="used only when git cannot read the AF3 checkout")
    p.add_argument("--inputs-dir", default="/mnt/fuse4_data/tae/alphafold3-memory/inputs")
    p.add_argument("--run-root", help="default: /mnt/fuse4_data/tae/run/ceiling_<YYYYMMDD>")
    p.add_argument("--csv", help="default: <code-repo>/benchmarks/figures/data/profiling/"
                                 "ceiling_probes.csv; a dry run writes none unless given. An "
                                 "empty string writes only <run-root>/ceiling_probes.csv, which "
                                 "keeps a cluster checkout clean for git pull")
    p.add_argument("--lengths", help="comma-separated lengths replacing the gate's list")
    p.add_argument("--start-len", type=int, default=0, help="skip listed lengths below this")
    p.add_argument("--max-len", type=int, default=MAX_LEN, help=f"the longest length of the ladder (default {MAX_LEN})")
    p.add_argument("--known-fit", type=int, help="a length known to fit, from an earlier job")
    p.add_argument("--known-fail", type=int, help="a length known to fail in memory; with "
                                                  "--known-fit the job only bisects")
    p.add_argument("--time-budget-s", type=float,
                   help="seconds this driver may use; the Slurm end time also applies")
    p.add_argument("--margin-s", type=float, default=240.0,
                   help="seconds kept free at the end of the job for the last records")
    p.add_argument("--probe-timeout-s", type=float, help="an extra cap on each probe")
    p.add_argument("--no-confirm", action="store_true", help="skip the 200-step confirmation")
    p.add_argument("--skip-control-check", action="store_true",
                   help="do not stop the search when its N=1024 probe misses note 1's peak")
    p.add_argument("--no-xla-dump", action="store_true",
                   help="official configurations: no buffer-plan dump, so no peak phase")
    p.add_argument("--no-prepare", action="store_true",
                   help="stop a probe whose input cache is missing instead of building it on the job's CPU "
                        "(benchmark v2 Tier 1: every input is featurised once, on fuse1)")
    p.add_argument("--keep-caches", action="store_true",
                   help="official configurations: keep each probe's compilation cache")
    p.add_argument("--feature-profile", choices=("comparison", "official"),
                   help="official and StreamFold configurations: the input padding for every probe instead of "
                        "the configuration's own. official is the stock featuriser's (16384 MSA rows, 4 "
                        "template slots), the benchmark v2 Tier 1 inputs; point --inputs-dir at them")
    p.add_argument("--batch-file", help="a real complex: the batch that prep_target.py featurise wrote "
                                        "(<name>_seed-1_batch.pkl.zst), run at its bucket, the one --lengths N")
    p.add_argument("--input-name", help="with --batch-file: the complex's name for the label and the records")
    p.add_argument("--exact-bucket", action="store_true",
                   help="StreamFold configurations: run a bucket above 5120 at its own size, without the padding "
                        "to a multiple of 128 (official_model.py --exact-bucket)")
    p.add_argument("--samples", type=int, help="official, StreamFold and Tier 2 configurations: diffusion samples")
    p.add_argument("--recycles", type=int, help="official and StreamFold configurations: extra trunk passes")
    p.add_argument("--steps", type=int, help="official and StreamFold configurations: diffusion steps of "
                                             "every probe; 200 leaves nothing to confirm")
    p.add_argument("--allocator", choices=("default", "expandable"),
                   help="StreamFold configurations: PyTorch's default allocator, the configurations' own, or "
                        "expandable segments, StreamFold's own default since 2026-09-28")
    p.add_argument("--warmup", action="store_true",
                   help="run the model twice in one process and time both: StreamFold's second forward and official "
                        "AF3's second execution of its compiled program are the warm run, and the first run of the "
                        "process with its compilation is the cold run (decision D3 of benchmark v2)")
    p.add_argument("--fresh-caches", action="store_true",
                   help="empty Triton, CUDA, TorchInductor and XDG caches for each probe, so the first run of the "
                        "process is cold for both programs")
    p.add_argument("--allow-non-h100", action="store_true",
                   help="official configurations: let official_af3_memory.py run on a GPU other than an H100")
    p.add_argument("--timing-factor", type=float, default=1.0,
                   help="multiplies the prior time of one probe until the first fit gives a measured one, "
                        "for settings slower than the configuration's own")
    p.add_argument("--dry-run", action="store_true", help="fake probes, no GPU, no processes")
    p.add_argument("--fake-ceiling", type=int, help="dry run: the largest length that fits")
    p.add_argument("--fake-slow-above", type=int,
                   help="dry run: probes above this length run 5 h, to exercise the time limits")
    p.add_argument("--fake-rnba-gib", type=float, default=0.5,
                   help="dry run: reserved but unallocated GiB at a fake OOM (stop rule 4)")
    p.add_argument("--require-fit", action="store_true",
                   help=f"exit {EXIT_NOT_ALL_FIT} unless every probe of the job fit, so the next length of a chain "
                        "waits for it (the throttle's @await; stop rule 5 of benchmark v2)")
    p.add_argument("--stop-after-allocation", type=float, default=None, metavar="S",
                   help="official configurations: a memory-only run, which ends S s after its plan is in use "
                        "(B2 of benchmark v2 gate part 8). Its record reads allocated, a fit in no path")
    p.add_argument("--require-allocated", action="store_true",
                   help=f"with --stop-after-allocation: exit {EXIT_NOT_ALL_FIT} unless every probe of the job held "
                        "its plan, status allocated with the plan in use (the smoke line of gate part 8)")
    a = p.parse_args()

    code = Path(a.code_repo)
    a.af3_repo = a.af3_repo or str(code / "benchmarks-models/alphafold3")
    a.af3_python = a.af3_python or str(Path(a.af3_repo) / ".venv/bin/python")
    # a dry run writes a summary only under a --run-root given on purpose
    a.run_root_given = a.run_root is not None
    if a.run_root is None:
        a.run_root = ("dry-run" if a.dry_run else
                      f"/mnt/fuse4_data/tae/run/ceiling_{dt.date.today():%Y%m%d}")
    if a.csv is None and not a.dry_run:
        a.csv = str(code / "benchmarks/figures/data/profiling/ceiling_probes.csv")
    if a.dry_run and a.fake_ceiling is None:
        p.error("--dry-run needs --fake-ceiling")
    if a.control and ARMS[a.arm]["control_gib"] is None:
        p.error(f"configuration {a.arm} ({ARMS[a.arm]['program']}) has no peak control (stop rule 7): it "
                "uses other settings than note 1, or, for StreamFold, sf_benchmark_gate.sh checks a time")
    if a.known_fit is not None and a.known_fail is not None and a.known_fit >= a.known_fail:
        p.error("--known-fit must be below --known-fail")
    kind = ARMS[a.arm]["kind"]
    if a.exact_bucket and kind != "streamfold":
        p.error("--exact-bucket applies to the StreamFold configurations")
    if kind == "rival" and (a.batch_file or a.feature_profile or a.random_weights):
        p.error("Tier 2 reads converted inputs via --inputs-dir, with native features and released weights")
    a.native_max_tokens = ARMS[a.arm].get("native_max_tokens")
    if a.native_max_tokens:
        requested = [a.start_len, a.known_fit, a.known_fail]
        if a.lengths:
            requested.extend(int(length) for length in a.lengths.split(","))
        if any(length is not None and length > a.native_max_tokens for length in requested):
            p.error(f"{ARMS[a.arm]['program']} supports at most {a.native_max_tokens} tokens")
        a.max_len = min(a.max_len, a.native_max_tokens)
    tier1 = [f for f, v in (("--feature-profile", a.feature_profile), ("--samples", a.samples),
                            ("--recycles", a.recycles), ("--steps", a.steps), ("--allocator", a.allocator))
             if v is not None]
    if a.allocator is not None and kind != "streamfold" and (kind, a.allocator) != ("rival", "expandable"):
        p.error("--allocator applies to the StreamFold configurations, and expandable also to the native ones")
    if a.allow_non_h100 and kind != "official":
        p.error("--allow-non-h100 applies to the official configurations only")
    if tier1 and a.control:
        p.error("a control reproduces note 1's settings, so it takes none of " + ", ".join(tier1))
    for name in ("samples", "steps"):
        if getattr(a, name) is not None and getattr(a, name) < 1:
            p.error(f"--{name} must be positive")
    if a.recycles is not None and a.recycles < 0:
        p.error("--recycles must be nonnegative")
    if a.timing_factor <= 0:
        p.error("--timing-factor must be positive")
    if a.require_fit and a.control:
        p.error("--require-fit applies to a search; a control has its own exit codes")
    if (a.batch_file is None) != (a.input_name is None):
        p.error("--batch-file and --input-name go together")
    if a.batch_file is not None:
        if a.control or a.feature_profile is not None:
            p.error("--batch-file names its own input, so it takes no --control and no --feature-profile")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.input_name):
            p.error("--input-name is a short name such as 7suc")
        if not a.lengths or len({x.strip() for x in a.lengths.split(",")}) != 1:
            p.error("--batch-file runs one batch at its bucket: give exactly one --lengths N")
    memory_only_checks(p, a)
    return a


def main():
    a = parse_args()
    signal.signal(signal.SIGTERM, _on_sigterm)
    r = Runner(a)
    spec = r.spec
    print(f"configuration {a.arm}: {spec['program']}, {'control' if a.control else 'ceiling search'}, "
          f"job {r.job}, commit {r.commit}")
    if spec["kind"] == "official":
        print(f"af3 {r.af3_revision}, weights "
              f"{'random' if a.random_weights else a.model_dir}, memory {spec['memory']}: "
              f"{MEMORY_ENV[spec['memory']]}")
        if spec.get("config"):
            print(f"model config overrides: {json.dumps(spec['config'])}")
    elif spec["kind"] == "streamfold":
        print(f"streamfold {a.streamfold_python}, weights "
              f"{'random' if a.random_weights else a.model_dir}, input caches of af3 "
              f"{r.af3_revision}, mode {spec['mode']}")
    if r.label != a.arm:
        print(f"label {r.label}: settings {r.settings}, allocator "
              f"{'expandable segments' if r.expandable else 'the configuration default'}")
    if not a.dry_run:
        ident = r.identity
        print(f"gpu {r.gpu or 'unknown to nvidia-smi; each probe records its own'}, uuid {ident['gpu_uuid']}, "
              f"bus {ident['pci_bus']}, node {ident['node']}, driver {ident['driver']}")
    bad_csv = r.check_csv_columns()
    if bad_csv:
        print(f"FAIL: {bad_csv}", flush=True)
        return 2
    left = r.remaining()
    print(f"time left for probes: {'unlimited' if left is None else f'{left / 60:.1f} min'}; "
          f"raw output {r.arm_dir}" +
          ("" if a.dry_run else f"; csv {a.csv or 'run root only'}"), flush=True)
    try:
        if a.control:
            return run_control(r)
        rc = run_search(r)
        if a.require_fit and rc == 0 and not (r.records and all(x["outcome"] == "fit" for x in r.records)):
            print(f"--require-fit: not every probe fit, exit {EXIT_NOT_ALL_FIT}", flush=True)
            return EXIT_NOT_ALL_FIT
        if a.require_allocated and rc == 0 and not all_held(r.records):
            print(f"--require-allocated: not every probe held its plan in use, exit {EXIT_NOT_ALL_FIT}", flush=True)
            return EXIT_NOT_ALL_FIT
        return rc
    except Terminated:
        cls = sigterm_class(time.time(), r.slurm_end)
        r.result["stop_reason"] = f"SIGTERM from Slurm ({cls}); the probe in flight was killed"
        if cls == "time_limit" and a.arm in UNIFIED_ARMS and r.records:
            r.result["stop_reason"] += "; " + rule5_reason(r.records[-1]["N"], r.records[-1])
        r.write_summary()
        print(f"SIGTERM: stopped; the probe in flight was killed and recorded as {cls}", flush=True)
        return EXIT_SIGTERM


# BioIR Boltz-2 reads the native Boltz-2 input, runs in its own environment through tools/bioir_reference/gpu.py and
# checks the released checkpoint against its asset manifest.
ARMS["BioIR-Boltz2"] = dict(program="BioIR Boltz-2 with released Boltz-2 weights", kind="rival",
                            native_program="bioir-boltz2", input_program="boltz2", profile="tier2", recycles=3,
                            samples=5, steps=200, control_gib=None, predicted="a largest fit of 3328 to 4096",
                            python="/mnt/fuse4_data/tae/venvs/bioir-two-models-20261005-v011/bin/python",
                            entry="tools/bioir_reference/gpu.py",
                            asset_manifest="tools/bioir_reference/assets_fuse_boltz2.json")
TIMING["BioIR-Boltz2"] = dict(scaled_s=60.0, overhead_s=300.0, confirm_factor=1.0)


def rival_assets(spec, a, pdir):
    """The checkpoint arguments of a Tier 2 probe: a native program's weights folder, or BioIR's asset manifest and
    its one cache folder. BioIR keeps every cache in the probe's own folder with --fresh-caches, else in the job's
    (TIER2_JOB_CACHE, which benchmarks/tier2/ceiling.sh sets)."""
    if not spec.get("asset_manifest"):
        return ["--weights-dir", str(Path(a.rival_weights) / spec["native_program"])]
    cache = pdir / "cache" if a.fresh_caches else os.environ.get("TIER2_JOB_CACHE") or pdir / "cache"
    return ["--asset-manifest", str(Path(a.code_repo) / spec["asset_manifest"]), "--cache-root", str(cache)]


def rival_weights(spec, a):
    """The weights that a Tier 2 summary names: the asset manifest of BioIR, else the weights folder."""
    if spec.get("asset_manifest"):
        return str(Path(a.code_repo) / spec["asset_manifest"])
    return str(Path(a.rival_weights) / spec["native_program"])


# The part "OpenFold3 preview2 and the BioIR CUDA graph" of the same gate (added 2026-10-06). entry_args come first
# after the entry, and input_file names the converted input of tools/tier2_reference/inputs.py (input_path).
# BioIR Boltz-2 with BioIR's default CUDA graph of its diffusion module, for one time job at 1024 tokens.
ARMS["BioIR-Boltz2-graph"] = dict(ARMS["BioIR-Boltz2"], program="BioIR Boltz-2 with its default CUDA graph",
                                  entry_args=("--cuda-graph",),
                                  predicted="a warm forward 1.0 to 1.5 times faster than without the graph at 1024")
TIMING["BioIR-Boltz2-graph"] = dict(TIMING["BioIR-Boltz2"])
# BioIR OpenFold3 preview2 and its control, native OpenFold3 0.4.3 with the same checkpoint. Both read one OpenFold3
# query JSON and one asset manifest, with the checkpoint and the chemical component file.
OPENFOLD3_P2_ASSETS = "tools/bioir_reference/assets_fuse_openfold3_preview2.json"
ARMS["BioIR-OF3p2"] = dict(program="BioIR OpenFold3 preview2 with released preview2 weights", kind="rival",
                           native_program="bioir-openfold3-preview2", input_program="openfold3-p2",
                           input_file="query.json", profile="tier2", recycles=3, samples=5, steps=200,
                           control_gib=None, predicted="a largest fit of 1.05 to 1.6 times the control's",
                           python=ARMS["BioIR-Boltz2"]["python"], entry="tools/bioir_reference/gpu.py",
                           entry_args=("--program", "bioir-openfold3-preview2"), asset_manifest=OPENFOLD3_P2_ASSETS)
TIMING["BioIR-OF3p2"] = dict(TIMING["BioIR-Boltz2"])
ARMS["OF3p2-cueq-ds"] = dict(program="OpenFold3 0.4.3 with cuEquivariance and DeepSpeed attention and released "
                                     "preview2 weights", kind="rival", native_program="openfold3-p2",
                             input_program="openfold3-p2", input_file="query.json", profile="tier2", recycles=3,
                             samples=5, steps=200, control_gib=None, predicted="a largest fit of 2432 to 3584",
                             python="/mnt/fuse4_data/tae/venvs/openfold3-p2-0.4.3/bin/python",
                             entry="tools/openfold3_reference/p2.py", asset_manifest=OPENFOLD3_P2_ASSETS)
# The control keeps float32 tensors and tunes its chunks in its first forward, so its prior is longer
TIMING["OF3p2-cueq-ds"] = dict(scaled_s=150.0, overhead_s=420.0, confirm_factor=1.0)


# The part "MegaFold at Tier 2's settings and LMI4Boltz at 1 sample" of the same gate (added 2026-10-07). MegaFold names
# no released trained checkpoint, so its arm builds MegaFold's own random weights from one seed, the seed of official
# AF3's random parameters above, for length, memory and time only. It runs in its own environment
# (benchmarks/programs/megafold/install.sh), reads its own converted input (tools/tier2_reference/inputs.py, convert_megafold)
# and draws its 5 samples as 5 forwards of one copy, as MegaFold's evaluation does (tools/megafold_reference/adapter.py).
# Its prior: a call of 5 forwards took about 370 s at 1024 tokens in the profiling runs, with 4 to 8 minutes of start-up.
# So a probe at 2560 tokens is expected to take 300 + 400 * 2.5**3 = 6550 s, which a 2-hour time job still starts.
# The diagnostic of that part needs no arm: --samples 1 runs LMI4Boltz and Boltz2-cueq at 1 sample, under labels that
# end in -samples1.
ARMS["MegaFold-random"] = dict(program="MegaFold with random weights", kind="rival", native_program="megafold",
                               input_file="input.json", profile="tier2", recycles=3, samples=5, steps=200,
                               control_gib=None, predicted="[1664, 1792)", weights_seed=20260921)
TIMING["MegaFold-random"] = dict(scaled_s=400.0, overhead_s=300.0, confirm_factor=1.0)
# The probe of MegaFold's command-line batch (owner, 2026-10-07): one forward of a batch of 5 copies, as MegaFold's
# command line folds its samples (benchmarks-models/megafold/megafold/cli.py:337-351). Five copies hold five times each tensor that grows
# with the input, so one probe at 1024 tokens records its predicted failure. It runs under a label of its own, so its
# row never joins the arm's bracket.
ARMS["MegaFold-random-batch5"] = dict(ARMS["MegaFold-random"],
                                      program="MegaFold with random weights, its command line's batch of 5 copies",
                                      entry_args=("--one-batch",), predicted="out of memory at 1024 tokens")
TIMING["MegaFold-random-batch5"] = dict(TIMING["MegaFold-random"])
_released_assets, _released_weights = rival_assets, rival_weights


def rival_assets(spec, a, pdir):  # noqa: F811
    """The weight arguments of a Tier 2 probe: --weights-seed for an arm that builds random weights, else as above."""
    if spec.get("weights_seed") is not None:
        return ["--weights-seed", str(spec["weights_seed"])]
    return _released_assets(spec, a, pdir)


def rival_weights(spec, a):  # noqa: F811
    """The weights that a Tier 2 summary names: the seed of random weights, else as above."""
    if spec.get("weights_seed") is not None:
        return f"random weights from seed {spec['weights_seed']}"
    return _released_weights(spec, a)


# LMI4Boltz with the preprint's chunk flags (the gate's part "MegaFold at Tier 2's settings and LMI4Boltz at 1 sample",
# added 2026-10-08). Its entry adds chunk_size_transition_z 32, chunk_size_tri_attn 64 and triangle_mult_gate_nchunks 4
# to LMI4Boltz's command line and nothing else (tools/lmi4boltz_reference/chunk.py). It runs with --samples 1, under
# the label LMI4Boltz-chunk-samples1, so its rows never join the arm LMI4Boltz.
ARMS["LMI4Boltz-chunk"] = dict(ARMS["LMI4Boltz"], program="LMI4Boltz with the preprint's chunk flags",
                               entry="tools/lmi4boltz_reference/chunk.py",
                               predicted="1.04 to 1.21 times LMI4Boltz's 1-sample fit, failing near 4600 tokens")
TIMING["LMI4Boltz-chunk"] = dict(TIMING["LMI4Boltz"])
# The ports of the benchmark's part 4 load released weights from a folder of their own under the rival weights,
# which an arm names as weights_folder (added 2026-10-11).
_seeded_assets, _seeded_weights = rival_assets, rival_weights


def rival_assets(spec, a, pdir):  # noqa: F811
    """The weight arguments of a Tier 2 probe: a port's weights folder under the rival weights, else as above."""
    if spec.get("weights_folder"):
        return ["--weights-dir", str(Path(a.rival_weights) / spec["weights_folder"])]
    return _seeded_assets(spec, a, pdir)


def rival_weights(spec, a):  # noqa: F811
    """The weights that a Tier 2 summary names: a port's weights folder, else as above."""
    if spec.get("weights_folder"):
        return str(Path(a.rival_weights) / spec["weights_folder"])
    return _seeded_weights(spec, a)


# StreamFold's OpenFold3 port with released preview2 weights, a port of the benchmark's part 4 (ported models against
# their references, added 2026-10-11). It runs in the StreamFold environment of the gate
# scripts, with the job checkout's code first on its path, and StreamFold's default allocator, expandable segments, which the
# driver sets as the launcher unsets the variable (benchmarks/run/openfold3_model.py). It runs the reference's settings,
# 5 samples, 3 recycles and so 4 trunk passes, 200 steps, at the port's native precision. It reads the converted input
# of BioIR OpenFold3 and folds the batch that native OpenFold3 0.4.3 made of it with preview2, which the driver finds in
# OF3_PORT_INPUTS and checks (tools/parity/openfold3/bench_batch.py). Its weights folder is the folder openfold3 of the rival
# weights, which holds of3-p2-155k.pt; rival_assets above passes it to the
# driver. Each run saves the outputs that benchmarks/accuracy/compare_outputs.py compares: store and recompute mode must match
# bit for bit (the gate's stop rule 10). The priors take the H100 smoke's forwards at 1024 tokens, about 110 s in store
# mode and 120 s in recompute mode; they are a launch budget only, which the first finished probe replaces.
OF3_PORT_INPUTS = "/mnt/fuse4_data/tae/bench_v2/openfold3_port_inputs_20261011"
ARMS["OF3p2-S"] = dict(program="StreamFold's OpenFold3 port in store mode, native precision, released preview2 weights",
                       kind="rival", native_program="streamfold-openfold3", input_program="openfold3-p2",
                       input_file="query.json", profile="tier2", recycles=3, samples=5, steps=200, control_gib=None,
                       predicted="a largest fit above BioIR OpenFold3's", python="/home/tae/boltz-cp/.venv/bin/python",
                       entry="benchmarks/run/openfold3_model.py",
                       entry_args=("--mode", "store", "--precision", "native", "--batch-root", OF3_PORT_INPUTS),
                       weights_folder="openfold3")
ARMS["OF3p2-S-recompute"] = dict(
    ARMS["OF3p2-S"], program="StreamFold's OpenFold3 port in recompute mode, native precision, released preview2 "
                             "weights",
    entry_args=("--mode", "recompute", "--precision", "native", "--batch-root", OF3_PORT_INPUTS),
    predicted="a largest fit above the store mode's")
TIMING["OF3p2-S"] = dict(scaled_s=110.0, overhead_s=300.0, confirm_factor=1.0)
TIMING["OF3p2-S-recompute"] = dict(scaled_s=120.0, overhead_s=300.0, confirm_factor=1.0)
# The speed gate's diagnostic arm (gate 13, item 9): the store-mode arm with the trunk stacks in BF16
# (benchmarks/run/openfold3_model.py, RESOLVED_PRECISION). No accuracy test has checked its numerics. Its prior is the
# store mode's, a launch budget only.
ARMS["OF3p2-S-bf16"] = dict(
    ARMS["OF3p2-S"], program="StreamFold's OpenFold3 port in store mode, BF16 trunk stacks, released preview2 weights; "
                             "diagnostic, untested numerics",
    entry_args=("--mode", "store", "--precision", "bf16", "--batch-root", OF3_PORT_INPUTS),
    predicted="a time arm of the speed gate, no length claim")
TIMING["OF3p2-S-bf16"] = dict(TIMING["OF3p2-S"])


# StreamFold's Boltz-2 port with released Boltz-2 weights, a port of the benchmark's part 4 (ported models against their
# references, added 2026-10-11). Each arm runs in the StreamFold environment that the gate scripts use
# (benchmarks/cluster/gpu_env.sh, PY; the --streamfold-python default above), with the job checkout's code first on its
# path, and StreamFold's default allocator, expandable segments, which the driver sets as the launcher unsets the
# variable (benchmarks/run/boltz2_model.py). It runs the reference's settings, 5 samples, 3 recycles and so 4 trunk
# passes, 200 steps (the gate's read-back item 121), at the port's native precision (item 122). It reads the converted
# input of BioIR Boltz-2 and folds the batch that native Boltz-2 v2.2.1 made of it, which the driver finds in
# BOLTZ2_PORT_INPUTS and checks (tools/parity/boltz2/batch.py). Its weights folder is the folder boltz2 of the rival
# weights, which holds the plain state dict of tools/parity/boltz2/state_dict.py. Each run saves the outputs that
# benchmarks/accuracy/compare_outputs.py compares: store and recompute mode must match bit for bit (the gate's stop rule 10). The
# predictions are the gate's P7. The priors are a launch budget only, which the first finished probe replaces.
BOLTZ2_PORT_INPUTS = "/mnt/fuse4_data/tae/inputs/native/boltz2_port_inputs_20261011"
ARMS["Boltz2-S"] = dict(program="StreamFold's Boltz-2 port in store mode, native precision, released Boltz-2 weights",
                        kind="rival", native_program="streamfold-boltz2", input_program="boltz2", profile="tier2",
                        recycles=3, samples=5, steps=200, control_gib=None, predicted="a largest fit of 4608 to 6144",
                        python="/home/tae/boltz-cp/.venv/bin/python", entry="benchmarks/run/boltz2_model.py",
                        entry_args=("--mode", "store", "--precision", "native", "--batch-root", BOLTZ2_PORT_INPUTS),
                        weights_folder="boltz2")
ARMS["Boltz2-S-recompute"] = dict(
    ARMS["Boltz2-S"], program="StreamFold's Boltz-2 port in recompute mode, native precision, released Boltz-2 weights",
    entry_args=("--mode", "recompute", "--precision", "native", "--batch-root", BOLTZ2_PORT_INPUTS),
    predicted="a largest fit of 6656 to 8704")
TIMING["Boltz2-S"] = dict(scaled_s=60.0, overhead_s=300.0, confirm_factor=1.0)
TIMING["Boltz2-S-recompute"] = dict(scaled_s=75.0, overhead_s=300.0, confirm_factor=1.0)
# The speed gate's diagnostic arm (gate 13, item 9): the store-mode arm with float32 products at PyTorch's matmul
# precision "high" (benchmarks/run/boltz2_model.py, --matmul-precision). cuBLAS runs them in TF32, and so does the
# token transformer's pair-bias projection, a Triton kernel that reads the same setting (src/ops/attention.py:96-100).
# Native Boltz-2 sets "highest". No accuracy test has checked its numerics. Its prior is the store mode's, a launch
# budget only.
ARMS["Boltz2-S-tf32"] = dict(
    ARMS["Boltz2-S"], program="StreamFold's Boltz-2 port in store mode, native precision with the cuBLAS float32 "
                              "products and the pair-bias projection in TF32, released Boltz-2 weights; diagnostic, "
                              "untested numerics",
    entry_args=("--mode", "store", "--precision", "native", "--matmul-precision", "high", "--batch-root",
                BOLTZ2_PORT_INPUTS),
    predicted="a time arm of the speed gate, no length claim")
TIMING["Boltz2-S-tf32"] = dict(TIMING["Boltz2-S"])


# StreamFold's OpenDDE port with released OpenDDE 1.2.0 weights, a port of the benchmark's part 4 (ported models against
# their references, added 2026-10-12). It follows the Boltz-2 and OpenFold3 ports' arms: the StreamFold environment of the
# gate scripts, the job checkout's code first on its path, and StreamFold's default allocator, expandable segments,
# which the driver sets as the launcher unsets the variable (benchmarks/run/opendde_model.py). It runs the reference's
# settings, 5 samples, 9 recycles and so 10 trunk passes, 200 steps, at the port's native precision. It reads the
# converted input of native OpenDDE (OpenDDE-cueq) and folds the batch that native 1.2.0 made of it, which the driver
# finds in OPENDDE_PORT_INPUTS and checks (tools/parity/opendde/batch.py); that folder holds the batches of 1024, 1536
# and 2048 tokens. Its weights folder is the folder opendde of the rival weights, the native arm's, which holds
# checkpoint/opendde.pt and SHA256SUMS; rival_assets above passes it to the driver, as it does for the other
# ports. Each run saves the outputs that benchmarks/accuracy/compare_outputs.py compares: store and recompute
# mode must match bit for bit (the gate's stop rule 10). The predictions are the gate's P7. The priors take the H100
# smoke's cold forwards at 1024 tokens, about 245 s in store mode and 265 s in recompute mode; they are a launch
# budget only, which the first finished probe replaces. Native 1.2.0 runs its diffusion in BF16 above 3840 residue
# tokens, which the port's native precision refuses (src/models/opendde/model.py, check_diffusion; the driver then
# writes status refused and exits 5). So native_max_tokens caps both arms at 3840: parse_args refuses a longer length
# and lowers --max-len to it. 3840 is no rung of the ladder, so a search that fits at every rung ends at 3584.
OPENDDE_PORT_INPUTS = "/mnt/fuse4_data/tae/bench_v2/opendde_port_inputs_ffb2cc6b"
ARMS["OpenDDE-S"] = dict(program="StreamFold's OpenDDE port in store mode, native precision, released OpenDDE weights",
                         kind="rival", native_program="streamfold-opendde", input_program="opendde",
                         input_file="input.json", profile="tier2", recycles=9, samples=5, steps=200, control_gib=None,
                         predicted="a largest fit of 1280 to 2560", python="/home/tae/boltz-cp/.venv/bin/python",
                         entry="benchmarks/run/opendde_model.py",
                         entry_args=("--mode", "store", "--precision", "native", "--batch-root", OPENDDE_PORT_INPUTS),
                         weights_folder="opendde", native_max_tokens=3840)
ARMS["OpenDDE-S-recompute"] = dict(
    ARMS["OpenDDE-S"], program="StreamFold's OpenDDE port in recompute mode, native precision, released OpenDDE "
                               "weights",
    entry_args=("--mode", "recompute", "--precision", "native", "--batch-root", OPENDDE_PORT_INPUTS),
    predicted="a largest fit of 1792 to 3200")
TIMING["OpenDDE-S"] = dict(scaled_s=245.0, overhead_s=300.0, confirm_factor=1.0)
TIMING["OpenDDE-S-recompute"] = dict(scaled_s=265.0, overhead_s=300.0, confirm_factor=1.0)


# Native OpenDDE 1.2.0 with its released weights, a reference program of the benchmark's part 4 (ported models against
# their references, added 2026-10-11). It runs in its own environment (benchmarks/programs/opendde/install.sh), reads
# its own converted input (tools/tier2_reference/inputs.py, convert_opendde) and runs 1.2.0's defaults: 5 samples,
# 200 steps and 10 trunk passes, which the runner's 9 recycles give (tools/opendde_reference/adapter.py). It must run
# cuEquivariance's triangle kernels in every forward. Its weights folder is <rival weights>/opendde. Its prior is a
# launch budget only, which the first finished probe replaces (:372-373).
ARMS["OpenDDE-cueq"] = dict(program="native OpenDDE 1.2.0 with released weights", kind="rival",
                            native_program="opendde", input_program="opendde", input_file="input.json",
                            profile="tier2", recycles=9, samples=5, steps=200, control_gib=None,
                            predicted="a largest fit of 1216 to 2752",
                            python="/mnt/fuse4_data/tae/venvs/opendde-1.2.0/bin/python")
TIMING["OpenDDE-cueq"] = dict(scaled_s=400.0, overhead_s=300.0, confirm_factor=1.0)


def control_applies(r):
    """Stop rule 7 for this run: the arm has a stored control peak, no --skip-control-check, and the run uses the
    settings that measured it (added 2026-10-14). The feature profile, the samples, the trunk passes and the steps
    each move the peak, so a Tier 1 time line of arm C (5 samples, 11 passes, 200 steps) has no peak to compare with."""
    spec = r.spec
    return (bool(spec["control_gib"]) and not r.a.skip_control_check
            and all(r.settings[key] == spec[key] for key in ("profile", "samples", "recycles", "steps")))


# The speed ablation of store mode, row S8 of the gap gate (decision 176, added 2026-10-14). Each arm is store mode with
# one setting changed, for the time lines at 2048 and 4096 tokens, and its command is store mode's with one flag changed
# (ablation_command, called where the command is built). S-torch-kernels runs FastPolicy's PyTorch reference kernels in
# place of the Triton kernels (official_model.py --kernels torch), with the same bands and a BF16 pair. Its triangle
# multiplication then runs in one band over the whole grid, so the arm changes memory as well as the kernels.
# S-no-graph drops --cuda-graph, the CUDA graph of the denoiser call. S-band64, S-band256 and S-band512 run --band, the
# rows of FastPolicy.band_rows, in place of 128; store mode keeps triangle multiplication in one band. The priors are
# store mode's, and S-torch-kernels takes 6 times its scaled part, the gate's upper bound (P8a). They are launch
# budgets only, which the first finished probe replaces.
ARMS["S-torch-kernels"] = dict(ARMS["S"], program="StreamFold store mode with the PyTorch reference kernels",
                               kernels="torch", predicted="a warm time of 2.0 to 6.0 times store mode's at 2048")
ARMS["S-no-graph"] = dict(ARMS["S"], program="StreamFold store mode without the CUDA graph of the denoiser call",
                          cuda_graph=False, predicted="a warm time of 1.00 to 1.05 times store mode's at 2048")
for _rows in (64, 256, 512):
    ARMS[f"S-band{_rows}"] = dict(ARMS["S"], program=f"StreamFold store mode in bands of {_rows} rows", band=_rows,
                                  predicted="a warm time of 0.97 to 1.05 times store mode's")
    TIMING[f"S-band{_rows}"] = dict(TIMING["S"])
TIMING["S-torch-kernels"] = dict(TIMING["S"], scaled_s=6 * TIMING["S"]["scaled_s"])
TIMING["S-no-graph"] = dict(TIMING["S"])


def ablation_command(cmd, spec):
    """Store mode's command with the kernels, the band and the CUDA graph of an S8 arm. An arm that sets none of
    them keeps its command."""
    cmd = list(cmd)
    cmd[cmd.index("--kernels") + 1] = spec.get("kernels", "triton")
    cmd[cmd.index("--band") + 1] = str(spec.get("band", 128))
    if spec.get("cuda_graph") is False:
        cmd.remove("--cuda-graph")
    return cmd


def native_allocator(env, expandable):
    """A native program's environment with expandable segments under --allocator expandable (row S12 of the gap gate,
    added 2026-10-14). The command pops both allocator variables first, so without the flag the program keeps its
    own default. PyTorch reads the same variable in every native program."""
    if expandable:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return env


# The progress record of benchmark v2 gate part 8 (B1, added 2026-10-15). official_af3_memory.py writes status "running"
# after compilation, and its watcher rewrites it every 5 s while the first execution runs: stage "compiled", then
# "executing" once XLA's current in-use reaches the compiled plan less 1%. A probe that a time limit, a cancel or a
# kernel OOM kill ends keeps that record, so its stop reason says whether the plan was in use. CSV_COLUMNS stays as it
# is, as check_csv_columns refuses a CSV of another layout; the record and the summary carry these keys.

PROGRESS_KEYS = ("progress_stage", "plan_in_use", "executing_since_s", "in_use_at_executing_gib", "in_use_max_gib",
                 "plan_gib", "cap_gib")


def read_json(path):
    """A JSON file, or None when it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def progress_fields(rec, st):
    """Copy the progress of an official run from its status file into the record. A status without one leaves the
    record as it is."""
    progress = (st or {}).get("progress")
    if not progress:
        return

    def gib(value):
        return None if value is None else round(value / GIB, 4)
    rec.update(progress_stage=progress.get("stage"), plan_in_use=progress.get("plan_in_use"),
               executing_since_s=progress.get("executing_since_s"),
               in_use_at_executing_gib=gib(progress.get("in_use_at_executing_bytes")),
               in_use_max_gib=gib(progress.get("in_use_max_bytes")), plan_gib=gib(progress.get("plan_bytes")),
               cap_gib=gib((st.get("memory_stats") or {}).get("bytes_limit")))


def killed_fields(rec, st):
    """The record of a probe that a SIGTERM ended: the compile time of the running record (B1), then its progress."""
    if (st or {}).get("compile_s") is not None:
        rec["compile_s"] = st["compile_s"]
    progress_fields(rec, st)


def plan_text(rec):
    """The words of a stop reason on the plan of an official run: in use, not yet in use, or no progress record."""
    if rec is None or (rec.get("progress_stage") is None and "memory_env" not in rec):
        return ""
    if rec.get("plan_in_use"):
        return (f"; its plan was in use (in-use {rec['in_use_at_executing_gib']:.2f} GiB of the plan's "
                f"{rec['plan_gib']:.2f} GiB, {rec['executing_since_s']:.0f} s into the execution)")
    if rec.get("progress_stage") == "compiled":
        if rec.get("plan_in_use") is None:
            return "; compiled, and XLA gave no plan to compare the in-use with"
        return "; its plan was not in use (stage compiled)"
    return "; no progress record: start-up or compilation"


# Memory-only runs of benchmark v2 gate part 8 (B2, added 2026-10-15). --stop-after-allocation S makes
# official_af3_memory.py write status "allocated" S s after its plan is in use, and exit 0. The record's outcome is
# "allocated": a memory result that counts as a fit in no search, ceiling, 200-step or --require-fit path. So the
# search stops at it as at any other stop, without a bracket, and --require-fit exits 7. The label ends in -alloc<S>,
# so memory-only folders and rows never mix with folds.


def memory_only_suffix(a):
    """The label suffix of a memory-only run, such as -alloc600, or ""."""
    s = a.stop_after_allocation
    return "" if s is None else f"-alloc{int(s) if float(s).is_integer() else s}"


def memory_only_args(a):
    """The harness arguments of a memory-only run of an official configuration."""
    s = a.stop_after_allocation
    return [] if s is None else ["--stop-after-allocation", f"{int(s) if float(s).is_integer() else s}"]


def memory_only_checks(p, a):
    if a.require_allocated and (a.stop_after_allocation is None or a.require_fit):
        p.error("--require-allocated needs --stop-after-allocation, and a held plan fails --require-fit")
    if a.stop_after_allocation is None:
        return
    if a.stop_after_allocation <= 0:
        p.error("--stop-after-allocation must be positive")
    if ARMS[a.arm]["kind"] != "official":
        p.error("--stop-after-allocation applies to the official configurations only")
    if a.warmup or a.control:
        p.error("--stop-after-allocation ends the first execution: it takes no --warmup and no --control")


def held_outcome(rec, st, rc):
    """Record an "allocated" status: the plan was held, and the run ended on purpose without a fold."""
    rec.update(status="allocated", failure_class=None, outcome="allocated", held_s=st.get("held_s"))
    if rc != 0:
        rec["exit_code_note"] = f"status allocated, but the process exited {rc}"


def all_held(records):
    """--require-allocated: whether the job ran probes and each one held its plan, status "allocated" with the plan
    in use (progress.plan_in_use of the status file, copied by progress_fields). A fit, a failure, or an "allocated"
    record without the plan in use is no proof that the watcher ended the execution."""
    return bool(records) and all(x.get("outcome") == "allocated" and x.get("plan_in_use") is True for x in records)


def held_reason(rec):
    held = rec.get("held_s")
    return (f"N={rec['N']} held: the plan was allocated and in use for "
            f"{'an unknown time' if held is None else f'{held:.0f} s'}, a memory result and not a fold")


# The host check of benchmark v2 gate part 8 (B2, added 2026-10-15). Slurm does not reserve host memory on fuse, so
# every official probe with unified memory asks official_af3_memory.py to refuse to run when the node's MemAvailable is
# below XLA's pool cap less the card plus HOST_MARGIN_GIB (stop rule 6). The probe reads the cap that XLA itself holds.
# A refusal is status refused and exit 5, which read_status records as refused: no result, and under --require-fit
# the job exits 7.

HOST_MARGIN_GIB = 128


def host_check_args(env):
    """The host-check arguments of an official probe whose environment turns on unified memory, else none."""
    return ["--host-margin-gib", str(HOST_MARGIN_GIB)] if env.get("TF_FORCE_UNIFIED_MEMORY") == "true" else []


# The 10x arm of benchmark v2 gate part 8 (B3, added 2026-10-15): E-docker with a pool cap of 10 times the card in
# place of 6. Only the memory-only run at 11392 tokens and a conditional run after an allocator failure of the climb use
# it. It sits here, at the end of the module, so the line numbers that notes cite above stay put. The functions read
# UNIFIED_ARMS when they run, so stop rule 5 covers it.
MEMORY_ENV["unified-docker-10x"] = dict(MEMORY_ENV["unified-docker"], XLA_CLIENT_MEM_FRACTION="10.0")
ARMS["E-docker-10x"] = dict(ARMS["E-docker"], memory="unified-docker-10x",
                            program="official AF3 with unified memory at 10 times the card and the Docker XLA flag",
                            predicted="two branches at 11392 (gate part 8, P3)")
TIMING["E-docker-10x"] = dict(TIMING["E-docker"])
UNIFIED_ARMS += ("E-docker-10x",)


# The arms of benchmark v2 gate part 9 (added 2026-10-15): OpenFold3's memory pull requests #318 and #321, each at its
# pinned head, and native OpenFold3 v0.5.0, the release control of #321 (owner decision 212). They sit here, at the end
# of the module, so the line numbers that notes cite above stay put. Each runs tools/openfold3_reference/pr.py in its
# own environment (benchmarks/programs/openfold3/install_pr.sh, install_release.sh), with the profile as entry_args,
# and reads the control's converted input. The PRs' prior: scaled_s=50 and overhead_s=600 give 600 + 50 x
# (8064/1024)^3, about 25,000 s, for #318's decision probe, so an 8-hour job launches it (gate part 9, Settings). The
# release control takes #321's prior: with the control's longer one (scaled_s=150), its search from 3072 tokens could
# not close a bracket near #321's central fit within one 8-hour job (benchmarks/fuse/of3pr_queues.py check --dry-run).
OPENBIND_ASSETS = "tools/openfold3_reference/assets_fuse_openfold3_openbind.json"
ARMS["OF3p2-pr318"] = dict(program="OpenFold3 PR #318 at its pinned head, in its sweetspot, with released preview2 "
                                   "weights", kind="rival", native_program="openfold3-pr318",
                           input_program="openfold3-p2", input_file="query.json", profile="tier2", recycles=3,
                           samples=5, steps=200, control_gib=None, predicted="a largest fit of 6272 to 7936",
                           python="/mnt/fuse4_data/tae/venvs/openfold3-pr318-f5e8e016/bin/python",
                           entry="tools/openfold3_reference/pr.py", entry_args=("--profile", "pr318"),
                           asset_manifest=OPENFOLD3_P2_ASSETS)
ARMS["OF3ob-pr321"] = dict(program="OpenFold3 PR #321 at its pinned head, with its low_mem preset and released "
                                   "OpenBind weights", kind="rival", native_program="openfold3-pr321",
                           input_program="openfold3-p2", input_file="query.json", profile="tier2", recycles=3,
                           samples=5, steps=200, control_gib=None, predicted="a largest fit of 3584 to 4480",
                           python="/mnt/fuse4_data/tae/venvs/openfold3-pr321-5f9f58c4/bin/python",
                           entry="tools/openfold3_reference/pr.py", entry_args=("--profile", "pr321"),
                           asset_manifest=OPENBIND_ASSETS)
ARMS["OF3ob-cueq"] = dict(program="OpenFold3 v0.5.0 with PR #321's runner settings and released OpenBind weights",
                          kind="rival", native_program="openfold3-ob-0.5.0", input_program="openfold3-p2",
                          input_file="query.json", profile="tier2", recycles=3, samples=5, steps=200,
                          control_gib=None, predicted="no prediction (gate part 9, read-back item 4)",
                          python="/mnt/fuse4_data/tae/venvs/openfold3-0.5.0/bin/python",
                          entry="tools/openfold3_reference/pr.py", entry_args=("--profile", "v050"),
                          asset_manifest=OPENBIND_ASSETS)
TIMING["OF3p2-pr318"] = dict(scaled_s=50.0, overhead_s=600.0, confirm_factor=1.0)
TIMING["OF3ob-pr321"] = dict(scaled_s=50.0, overhead_s=600.0, confirm_factor=1.0)
TIMING["OF3ob-cueq"] = dict(TIMING["OF3ob-pr321"])


# The whole-run offload of the ports (gate 11, owner decisions 419 to 422, added 2026-10-19). Each port takes AF3's two
# offload arms: its store and recompute arms with --offload-whole, which its driver reads from entry_args, so the pair
# grid stays in host memory for the whole run. Store mode with the offload after the trunk ("Ours (store + offload)",
# decision 240) is the store arm with --offload-whole-phases: diffusion,confidence, and for OpenDDE
# structural,diffusion,confidence. Its label then ended in -phases<names joined by .>. These arms are retired since
# 2026-10-30, as the offload list replaced the flags: the configurations of each port's list follow at the end of the
# module (PORT_LISTS). The driver itself runs triangle multiplication in bands of 256 rows whenever its phases
# hold the trunk, so no arm passes a band. Boltz-2 and OpenFold3 run AF3's five phases and its two rules (modes.py).
# OpenDDE adds its structural grid as the first phase, which needs the diffusion phase, and its trunk phase needs the
# structural phase too. These are copies of the OpenDDE port's OFFLOAD_WHOLE_PHASES and OFFLOAD_WHOLE_RULES
# (src/models/opendde/offload.py), which they must match. The priors are the arm of the same mode times AF3's
# ratio of the offload arm to its mode (S-offload-whole to S, S-recompute-offload-whole to S-recompute). They are a
# launch budget only, which the first finished probe replaces. The arms sit here, at the end of the module, so the
# line numbers that notes cite above stay put. The functions read them when they run.
OFFLOAD_WHOLE_RULES = (("trunk", ("confidence", "template")), ("chained", ("trunk",)))   # modes.py's two rules
OPENDDE_OFFLOAD_PHASES = ("structural", *OFFLOAD_WHOLE_PHASES)
OPENDDE_OFFLOAD_RULES = (("structural", ("diffusion",)), ("trunk", ("structural", "confidence", "template")),
                         ("chained", ("trunk",)))


def arm_phases(spec):
    """The phases of a configuration's whole-run offload, in order: its own, or AF3's OFFLOAD_WHOLE_PHASES."""
    return tuple(spec.get("offload_whole_phases", OFFLOAD_WHOLE_PHASES))


def driver_phases(spec):
    """The phases that a configuration's driver runs without --offload-whole-phases: AF3's OFFLOAD_WHOLE_PHASES for a
    StreamFold configuration (official_model.py), whose own set may be a fixed part of them, else the port's own."""
    return OFFLOAD_WHOLE_PHASES if spec.get("kind") == "streamfold" else arm_phases(spec)


def _port_offload_arms(store, recompute, **phases):
    """The two offload arms of the port whose arms without the offload are STORE and RECOMPUTE."""
    for base in (store, recompute):
        arm = f"{base}-offload-whole"
        ARMS[arm] = dict(ARMS[base], **phases, program=ARMS[base]["program"].replace(
                             " mode, ", " mode with the whole-run offload, ", 1),
                         entry_args=(*ARMS[base]["entry_args"], "--offload-whole"), offload_whole=True,   # old spelling, kept for the check across the rename
                         predicted="no prediction (gate 11)")
        like = "S-offload-whole" if base == store else "S-recompute-offload-whole"
        ratio = TIMING[like]["scaled_s"] / TIMING[like.removesuffix("-offload-whole")]["scaled_s"]
        TIMING[arm] = dict(TIMING[base], scaled_s=round(TIMING[base]["scaled_s"] * ratio, 1))


_port_offload_arms("Boltz2-S", "Boltz2-S-recompute")
_port_offload_arms("OF3p2-S", "OF3p2-S-recompute")
_port_offload_arms("OpenDDE-S", "OpenDDE-S-recompute", offload_whole_phases=OPENDDE_OFFLOAD_PHASES,
                   offload_whole_rules=OPENDDE_OFFLOAD_RULES)

# PyTorch's host allocator fails with "DefaultCPUAllocator: can't allocate memory: you tried to allocate N bytes". The
# words "tried to allocate" match TORCH_FRAMEWORK_RE, but the failure lies outside the GPU allocator: host memory ran
# out, as the whole-run offload arms can make it do. classify_line moves here, at the end of the module, so the line
# numbers that notes cite above stay put. Each caller reads the name when it runs: Runner, gate_status.py's
# rules.classify_line and kit_lines.py.
TORCH_HOST_ALLOC_RE = re.compile(r"DefaultCPUAllocator|can't allocate memory", re.I)
HOST_MEMORY_KINDS = ("pytorch", "streamfold", "rival")
_before_host_alloc_classify_line = classify_line


def host_memory_class(kind):
    """The one class of host memory running out, from a host allocator error or a kernel OOM kill (Runner.read_status).

    A PyTorch probe gets out of memory outside the allocator: the whole-run offload holds its pair grids in host
    memory, so host memory bounds the configuration. Official AF3's unified probe keeps class other, with its own stop
    reason (stop_reason): its gate counts a kernel OOM kill as no GPU ceiling and runs the line again.
    """
    return "outside_allocator" if kind in HOST_MEMORY_KINDS else "other"


def classify_line(line, kind):  # noqa: F811
    """As before, and a failure of PyTorch's host allocator takes the class of host_memory_class."""
    if line and kind in HOST_MEMORY_KINDS and TORCH_HOST_ALLOC_RE.search(line):
        return host_memory_class(kind)
    return _before_host_alloc_classify_line(line, kind)


# The ports' real inputs (gate 11, block D, owner decision 503 b, added 2026-10-20). R1 of the gate writes each port's
# batch of a real complex with the port accuracy test's hooks (tools/port_accuracy/convert.py:283-287,
# tools/port_accuracy/batch.py:121-128): one alignment for each entity, and <folder>/batch.npz. The runner contract of
# the port drivers (--input-file, --batch-root) reads one alignment and <root>/batch/bench_n<N>.npz, so it cannot read
# them. A real input runs through each port driver's smoke interface, --batch and --weights, which reads the batch as it
# is, as the port accuracy job does (benchmarks/accuracy/port_accuracy.sh:382-391). That interface writes a status of its
# own layout, and smoke_fields maps it onto the names that Runner.read_status and the collector read. The code sits
# here, at the end of the module, so the line numbers that notes cite above stay put.

SMOKE_FAMILIES = ("boltz2", "openfold3", "opendde")
# the settings that the smoke records, under the names of the runner contract
SMOKE_SETTINGS = ("mode", "precision", "kernels", "resolved_precision", "allocator", "offload", "chain",
                  "sampler_bands", "samples", "steps", "seed", "structural_tokens", "bit_identical_to_store",
                  "repeats_bit_identical", "tokens")
NONFINITE_LINE = "non-finite coordinates (stop rule 2)"   # the runner contract's line (benchmarks/run/boltz2_model.py:569-571)


def _failed_forward():
    """The row of a forward that failed: the smoke records no peak or time of it."""
    return dict(execute_s=None, allocated_peak_gib=None, reserved_peak_gib=None, coords_finite=False)


def _largest(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return max(values) if values else None


def _openfold3_smoke(st):
    """OpenFold3's smoke writes fit, nonfinite or failed, with one row for each finished forward in runs
    (benchmarks/run/openfold3_model.py:382-435). Its first forward is finite when the repeats are bit identical and the
    last one is finite. A failure keeps the forwards that finished before it."""
    settings, raw = st.get("settings") or {}, st.get("status")
    rows = [dict(execute_s=r.get("forward_s"), allocated_peak_gib=r.get("allocated_peak_gib"),
                 reserved_peak_gib=r.get("reserved_peak_gib"), coords_finite=None) for r in st.get("runs") or []]
    out = dict(failure_class=st.get("failure_class"), stage=st.get("stage"), first_error_line=st.get("first_error_line"),
               coords_finite=st.get("coords_finite"), peak_phase=None, execute_s=None, first=None)
    if raw in ("fit", "nonfinite") and rows:
        finite = st.get("coords_finite") is True
        for row in rows[:-1]:
            row["coords_finite"] = True if finite and st.get("repeats_bit_identical") is True else None
        rows[-1]["coords_finite"] = finite
        phases = (st.get("runs") or [{}])[-1].get("phases") or {}
        out.update(status="fit" if finite and raw == "fit" else "error", stage=None, execute_s=rows[-1]["execute_s"],
                   first=rows[0] if len(rows) > 1 else None, coords_finite=finite,
                   peak_phase=max(phases, key=lambda k: phases[k].get("allocated_peak_gib") or 0) if phases else None)
        if out["status"] == "error":
            out.update(failure_class="other", first_error_line=NONFINITE_LINE)
    elif raw == "failed":
        cls = st.get("failure_class")
        out.update(status="oom" if cls in MEMORY_CLASSES else "error", first=rows[0] if rows else None,
                   coords_finite=False)
        rows.append(_failed_forward())
    else:
        out["status"] = raw
    trunk = None if settings.get("recycles") is None else settings["recycles"] + 1
    return out, rows, dict(settings, trunk_passes=trunk, repeats_bit_identical=st.get("repeats_bit_identical"))


def _batch_smoke(st, family):
    """Boltz-2's and OpenDDE's smokes write fit, oom or error, with the timed forward's time and peaks, and the first
    forward's apart (benchmarks/run/boltz2_model.py:422-496, benchmarks/run/opendde_model.py:260-302). They record no
    finite check of the first forward, whose outputs they drop. A failure records neither forward."""
    status = st.get("status")
    rows = []
    if st.get("first_forward_s") is not None:
        rows.append(dict(execute_s=st["first_forward_s"], allocated_peak_gib=st.get("first_forward_allocated_gib"),
                         reserved_peak_gib=st.get("first_forward_reserved_gib"), coords_finite=None))
    if st.get("execute_s") is not None:
        rows.append(dict(execute_s=st["execute_s"], allocated_peak_gib=st.get("allocated_peak_gib"),
                         reserved_peak_gib=st.get("reserved_peak_gib"), coords_finite=st.get("coords_finite")))
    else:
        rows = [_failed_forward()]
    out = dict(status=status, failure_class=st.get("failure_class"), stage=st.get("stage"),
               first_error_line=st.get("first_error_line"), coords_finite=st.get("coords_finite"),
               peak_phase=st.get("peak_phase"), execute_s=st.get("execute_s"), first=rows[0] if len(rows) > 1 else None)
    if status == "error" and st.get("coords_finite") is False and not out["first_error_line"]:
        out["first_error_line"] = NONFINITE_LINE
    passes = st.get("passes") if family == "opendde" else None if st.get("recycles") is None else st["recycles"] + 1
    return out, rows, dict(st, trunk_passes=passes)


def smoke_fields(family, st):
    """The status of a port's smoke interface (FAMILY's driver with --batch) in the names of the runner contract, which
    Runner.read_status and the collector read, or None without a status. The driver's own file stays as written.

    forwards holds one row for each forward, the first one first, with its time, its peaks and whether its samples are
    finite (None: not recorded). The run's peak is the larger peak of its forwards, as the runner contract records it
    (benchmarks/run/boltz2_model.py:583-592). trunk_passes counts every pass, and structural_tokens is OpenDDE's M
    (benchmarks/run/opendde_model.py:194-201). smoke_status keeps the driver's own word."""
    if family not in SMOKE_FAMILIES:
        raise ValueError(f"no smoke interface of {family!r}: the ports are {', '.join(SMOKE_FAMILIES)}")
    if not st:
        return None
    out, rows, settings = _openfold3_smoke(st) if family == "openfold3" else _batch_smoke(st, family)
    first = out.pop("first") or {}
    out.update(compile_s=None, first_forward_s=first.get("execute_s"),
               first_forward_allocated_gib=first.get("allocated_peak_gib"),
               first_forward_reserved_gib=first.get("reserved_peak_gib"),
               allocated_peak_gib=_largest(rows, "allocated_peak_gib"),
               reserved_peak_gib=_largest(rows, "reserved_peak_gib"), forwards=rows,
               execute_seconds=[row["execute_s"] for row in rows], trunk_passes=settings.get("trunk_passes"),
               **{key: settings.get(key) for key in SMOKE_SETTINGS}, interface="batch", smoke_status=st.get("status"))
    return out


# --real-input ROOT --input-name NAME folds a port's real complex from R1's folder ROOT/<NAME in upper case>/<the
# port's folder>. Each form below holds, by the arm's native_program, R1's folder of the port, the converter's program
# (tools/port_accuracy/contract.py:13), the weight file in the arm's weights folder, as the port accuracy job names it
# (benchmarks/accuracy/port_accuracy.sh:382-392), and the smoke's flags of the trunk passes, the outputs and the status, and
# its other flags. OpenDDE's smoke counts every trunk pass and refuses --recycles (benchmarks/run/opendde_model.py:
# 212-217). OpenFold3's smoke runs its forwards with --repeat and leaves out its large outputs above 1024 tokens, the
# runner contract's cut (benchmarks/run/openfold3_model.py:159,446). A native program has no form, so it folds no real
# input until decision 504. A native arm would add one form, of the runner contract.
REAL_INPUT_FORMS = {
    "streamfold-boltz2": dict(family="boltz2", program="boltz2", weights="boltz2_conf.state_dict.pt",
                              passes="--recycles", outputs="--save-outputs", status="--status-json", other=()),
    "streamfold-openfold3": dict(family="openfold3", program="openfold3-p2", weights="of3-p2-155k.pt",
                                 passes="--recycles", outputs="--out", status="--status",
                                 other=("--release", "preview2")),
    "streamfold-opendde": dict(family="opendde", program="opendde", weights="checkpoint/opendde.pt",
                               passes="--passes", outputs="--save-outputs", status="--status-json", other=()),
}
# The speed gate's diagnostic arms change one precision setting of a port's store arm. They fold synthetic inputs only,
# and the time job's REAL_PORTS leaves them out.
REAL_INPUT_DIAGNOSTICS = ("OF3p2-S-bf16", "Boltz2-S-tf32")
REAL_INPUT_ARMS = tuple(arm for arm, spec in ARMS.items()
                        if spec["kind"] == "rival" and spec.get("native_program") in REAL_INPUT_FORMS
                        and arm not in REAL_INPUT_DIAGNOSTICS)
REAL_LARGE_OUTPUT_TOKENS = 1024
REAL_INPUT_WAIT = "only the ports fold a real input; the native programs wait for decision 504"
_before_real_input_parse_args = parse_args
_before_real_input_runner = Runner


def real_input_form(arm):
    """The smoke form of ARM, or None for an arm that folds no real input."""
    return REAL_INPUT_FORMS[ARMS[arm]["native_program"]] if arm in REAL_INPUT_ARMS else None


def parse_args():  # noqa: F811
    """As before, and --real-input ROOT with --input-name NAME for a port's arm. Without --real-input, every argument
    reads as before. The batch R1 wrote becomes --batch-file, so the label ends in -<NAME> and the probe hashes the
    batch (Runner.launch), as for a Tier 1 complex."""
    pre = argparse.ArgumentParser(prog="ceiling_probe.py", add_help=False)
    pre.add_argument("--real-input")
    pre.add_argument("--input-name")
    known, rest = pre.parse_known_args(sys.argv[1:])
    if known.real_input is None:
        a = _before_real_input_parse_args()
        a.real_input = a.real_form = a.real_folder = None
        return a
    argv = sys.argv
    sys.argv = [argv[0], *rest]
    try:
        a = _before_real_input_parse_args()
    finally:
        sys.argv = argv
    form = real_input_form(a.arm)
    if form is None:
        pre.error(f"--real-input: {a.arm} takes none: {REAL_INPUT_WAIT}. StreamFold and official AF3 read a complex "
                  "with --batch-file")
    if known.input_name is None:
        pre.error("--real-input needs --input-name, the complex's name such as 8aql")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", known.input_name):
        pre.error("--input-name is a short name such as 8aql")
    if not a.lengths or len({x.strip() for x in a.lengths.split(",")}) != 1:
        pre.error("--real-input runs one batch at its own token count: give exactly one --lengths N")
    folder = Path(known.real_input) / known.input_name.upper() / form["family"]
    a.real_input, a.real_form, a.real_folder = known.real_input, form, str(folder)
    a.input_name, a.batch_file = known.input_name, str(folder / "batch.npz")
    return a


def real_input_weights(a, spec, form):
    """(weight file, checkpoint facts) of a port's smoke, as its runner contract records them. The smoke's load checks
    the file's SHA-256 itself before the GPU (src/models/boltz2/weights.py:97-109,
    src/models/openfold3/weights.py:128-139, src/models/opendde/weights.py:90-99). Boltz-2's facts come from the
    state dict's sidecar (benchmarks/run/boltz2_model.py:592-596), OpenFold3's from the reference's asset manifest,
    and OpenDDE's from SHA256SUMS of its weights folder
    (benchmarks/run/opendde_model.py:364-369). Raises ValueError for a missing file or record."""
    folder = Path(a.rival_weights) / spec["weights_folder"]
    weights = folder / form["weights"]
    if not weights.is_file():
        raise ValueError(f"no weight file {weights}")
    if form["family"] == "boltz2":
        sidecar = read_json(weights.with_suffix(".json"))
        if not sidecar:
            raise ValueError(f"no sidecar {weights.with_suffix('.json')} of the state dict")
        return weights, dict(weights_sha256=sidecar.get("state_dict_sha256"),
                             checkpoint=dict(path=sidecar.get("release"), sha256=sidecar.get("release_sha256")))
    if form["family"] == "openfold3":
        want = ((read_json(Path(a.code_repo) / OPENFOLD3_P2_ASSETS) or {}).get("checkpoint") or {}).get("sha256")
        sidecar = weights.with_name(weights.name + ".sha256")
        if sidecar.is_file() and sidecar.read_text().split()[:1] != [want]:
            raise ValueError(f"{sidecar} names another checkpoint than preview2's {str(want)[:12]}")
    else:
        try:
            sums = dict(reversed(line.split(maxsplit=1)) for line in (folder / "SHA256SUMS").read_text().splitlines()
                        if line.strip())
        except (OSError, ValueError):
            sums = {}
        want = sums.get(form["weights"]) or sums.get(f"*{form['weights']}")
    if not want:
        raise ValueError(f"no recorded SHA-256 of {weights}")
    return weights, dict(weights_sha256=want, checkpoint=dict(path=str(weights), sha256=want))


def real_input_facts(a, spec, n):
    """R1's record of the real input that the probe folds at N tokens, after the CPU checks, or ValueError. The record
    names the arm's program, the complex and no template, and the input and each alignment match their SHA-256
    (tools/port_accuracy/convert.py:314-323). batch.json names the port and the complex, the batch matches its
    SHA-256, and N is the port's own count (tools/port_accuracy/batch.py:121-128). Its copy of the record, which the
    featuriser made the batch from (tools/parity/boltz2/target_batch.py:90), names the same input and alignments by
    their SHA-256, so a folder converted again after R1 stops here. af3_tokens is official AF3's count of the targets'
    table, and tokens the port's."""
    form, folder, target = a.real_form, Path(a.real_folder), a.input_name.upper()
    record = read_json(folder / "metadata.json")
    if record is None:
        raise ValueError(f"no R1 record {folder / 'metadata.json'}: run R1 for {target} first")
    if record.get("kind") != "target" or record.get("program") != form["program"] or record.get("target") != target:
        raise ValueError(f"{folder / 'metadata.json'} holds {record.get('program')}'s input of {record.get('target')}, "
                         f"not {form['program']}'s input of {target}")
    if record.get("templates", 0):
        raise ValueError(f"{folder / 'metadata.json'} names {record['templates']} templates: block D folds none")
    files = {record.get("input_file"): record.get("input_sha256"), **(record.get("msa_files") or {})}
    for path, digest in files.items():
        if not path or folder.resolve() not in Path(path).resolve().parents:
            raise ValueError(f"{path}: R1's record names a file outside {folder}")
        if file_sha256(path) != digest:
            raise ValueError(f"{path}: SHA-256 differs from R1's record")
    meta = read_json(folder / "batch.json") or {}
    if meta.get("pair") != form["family"] or meta.get("target") != target:
        raise ValueError(f"{folder / 'batch.json'} names the batch of {meta.get('pair')} for {meta.get('target')}, not "
                         f"of {form['family']} for {target}")
    made_from = meta.get("converted_input")
    if not isinstance(made_from, dict):
        raise ValueError(f"{folder / 'batch.json'} records no converted input: make R1's batch again")
    for what, old, new in (("input", [made_from.get("input_sha256")], [record.get("input_sha256")]),
                           ("alignment", sorted((made_from.get("msa_files") or {}).values()),
                            sorted((record.get("msa_files") or {}).values()))):
        if old != new:
            raise ValueError(f"batch.json's converted input differs from metadata.json: {what} SHA-256, so the "
                             f"converter wrote {folder} again after R1's batch")
    batch = Path(a.batch_file)
    digest = file_sha256(batch)
    if digest is None or digest != meta.get("npz_sha256"):
        raise ValueError(f"{batch}: SHA-256 {str(digest)[:12]} differs from batch.json's "
                         f"{str(meta.get('npz_sha256'))[:12]}")
    if meta.get("tokens") != n:
        raise ValueError(f"the batch holds {meta.get('tokens')} tokens, not the probe's {n}: run the port's own count")
    weights, checkpoint = real_input_weights(a, spec, form)
    alignments = sorted((record.get("msa_files") or {}).values())
    return dict(folder=str(folder), target=target, program=form["program"], interface="batch",
                af3_tokens=record.get("tokens"), tokens=meta["tokens"], chains=record.get("chains"),
                chain_ids=record.get("chain_ids"), alignment=record.get("alignment"),
                templates=record.get("templates", 0), input_file=record["input_file"],
                input_sha256=record["input_sha256"], alignment_files=len(alignments),
                msa_sha256=hashlib.sha256("\n".join(alignments).encode()).hexdigest(), batch=str(batch),
                batch_sha256=digest, weights=str(weights), **checkpoint)


def real_input_of(runner):
    """The real input of a runner, or None. Tests call Runner's methods on a plain namespace, which may have no
    arguments or arguments without real_input, so the methods below call the earlier class by name and never super()."""
    return getattr(getattr(runner, "a", None), "real_input", None)


class Runner(_before_real_input_runner):  # noqa: F811
    """As before, and with --real-input a port folds R1's batch through its driver's smoke interface: the CPU checks of
    real_input_facts before the GPU (in a dry run too), the smoke's command, and its status read through smoke_fields.
    Without --real-input every method runs as before."""

    def real_check(self, n, rec):
        """Record R1's facts in rec, or the failure of a missing input (Runner.prepare). False on a failure."""
        try:
            rec["real_input"] = real_input_facts(self.a, self.spec, n)
        except ValueError as exc:
            rec.update(status="error", stage="prepare", failure_class="other", outcome="stop",
                       first_error_line=str(exc))
            return False
        return True

    def prepare(self, n, cache, rec):
        if not real_input_of(self):
            return _before_real_input_runner.prepare(self, n, cache, rec)
        return self.real_check(n, rec)

    def fake(self, rec, timeout):
        if real_input_of(self) and not self.real_check(rec["N"], rec):
            return None
        return _before_real_input_runner.fake(self, rec, timeout)

    def command(self, n, steps, variant, memory, pdir, status_path, cache):
        """The smoke's command (the module's comment above), with the synthetic command's working directory and
        environment: the native allocator and the fresh caches."""
        if not real_input_of(self):
            return _before_real_input_runner.command(self, n, steps, variant, memory, pdir, status_path, cache)
        _, cwd, env = _before_real_input_runner.command(self, n, steps, variant, memory, pdir, status_path, cache)
        a, spec, form = self.a, self.spec, self.a.real_form
        args = list(spec["entry_args"])
        at = args.index("--batch-root")
        del args[at:at + 2]
        passes = self.settings["recycles"] + (1 if form["passes"] == "--passes" else 0)
        weights = Path(a.rival_weights) / spec["weights_folder"] / form["weights"]
        cmd = [rival_python(spec, a),
               str(Path(a.code_repo) / spec["entry"]), *args, "--batch", str(cache), "--weights", str(weights),
               *form["other"], "--seed", "1", "--samples", str(self.settings["samples"]), form["passes"], str(passes),
               "--steps", str(steps), form["outputs"], str(pdir / "output" / "outputs.npz")]
        if form["family"] == "openfold3" and n > REAL_LARGE_OUTPUT_TOKENS:
            cmd.append("--out-skip-large")
        cmd += [form["status"], str(status_path)]
        if form["family"] == "openfold3":
            cmd += ["--repeat", "2" if a.warmup else "1"]
        elif not a.warmup:
            cmd.append("--no-warmup")
        return cmd, cwd, env

    def read_status(self, rec, status_path, log_path, rc, timed_out, timeout):
        """The smoke's status through smoke_fields, written beside the driver's file as status_fields.json."""
        if not real_input_of(self):
            return _before_real_input_runner.read_status(self, rec, status_path, log_path, rc, timed_out, timeout)
        fields = smoke_fields(self.a.real_form["family"], read_json(status_path))
        mapped = Path(status_path).with_name("status_fields.json")
        mapped.unlink(missing_ok=True)
        if fields is not None:
            mapped.write_text(json.dumps(fields, indent=2, default=str) + "\n")
        return _before_real_input_runner.read_status(self, rec, mapped, log_path, rc, timed_out, timeout)


# The configuration of a run for gate 11's port gate (builder item 1, added 2026-10-20). TIER2_PORT_GROUP names a port's
# four modes as configurations, store mode first (benchmarks/tier2/port_ok.sh). benchmarks/tier2/ceiling.sh gates its run
# by the configuration that port_configuration gives. It sits here, at the end of the module, so the line numbers that
# notes cite above stay put.


def configuration(arm, phases=None):
    """The configuration of a run of ARM: its ID, as Runner labels its probes. Raises ValueError for phases of the
    whole-run offload's flags, which the offload list replaced, and for a retired configuration."""
    if phases is not None:
        raise ValueError(f"--offload-whole-phases is gone: the offload list's ID names the configuration, such as "   # old spelling, kept for the check across the rename
                         f"{RETIRED.get(arm, arm)}")
    if ARMS[arm].get("retired"):
        raise ValueError(f"{arm} spells the whole-run offload's flags, which the offload list replaces: run "
                         f"{ARMS[arm]['retired']}")
    return arm


def port_configuration(argv, group=None):
    """ceiling.sh with TIER2_PORT_GROUP (GROUP): print the configuration of the run ID FLAGS... (ARGV) and return 0. A run
    of the group's port, an ID that is store mode's configuration or starts with it, must be a configuration of the group:
    else return 2 after a usage line, as for phases that the driver refuses. Any other ID, such as the port's reference,
    prints itself."""
    group = (os.environ.get("TIER2_PORT_GROUP", "") if group is None else group).split("+")
    parser = argparse.ArgumentParser(prog="ceiling.sh", add_help=False, allow_abbrev=False)
    parser.add_argument("--offload-whole-phases")   # old spelling, kept for the check across the rename
    arm, (a, _) = argv[0], parser.parse_known_args(argv[1:])
    try:
        conf = configuration(arm, a.offload_whole_phases) if arm in ARMS else arm
    except ValueError as exc:
        print(f"usage: {exc}", file=sys.stderr)
        return 2
    if conf not in group and (arm == group[0] or arm.startswith(f"{group[0]}-")):
        print(f"usage: TIER2_PORT_GROUP={'+'.join(group)} names no configuration {conf}, which this run of {arm} "
              "folds", file=sys.stderr)
        return 2
    print(conf)
    return 0


def card_id():
    """nvidia-smi's --id=<bus> for the job's card, which gpu_identity names, when the card guard chose the card from the
    table of node cards: with SF_NODE and SF_CARD, it exports the card's bus, SF_CARD_BUS (benchmarks/cluster/card_guard.sh:125-130,276).
    nvidia-smi lists every GPU of the job, and a row of the table can give a job a second card, listed before its own.
    Without SF_NODE and SF_CARD none, and nvidia-smi's first GPU is the job's card: a stale SF_CARD_BUS of the submitting
    shell changes nothing (benchmarks/accuracy/accuracy_gate.sh card_lines). Added 2026-10-20 for gate 11."""
    env = os.environ
    return [f"--id={env['SF_CARD_BUS']}"] if env.get("SF_NODE") and env.get("SF_CARD") and env.get("SF_CARD_BUS") else []


# The offload list (src/runtime/offload_list.py, the offload rename, added 2026-10-30). A StreamFold configuration with a
# tensor in host memory names its sorted list in "offload" and each setting that is not the default in "chain",
# "sampler_bands", "template_output" or "prefetch", as its driver takes them (official_model.py --offload, --chain,
# --sampler-bands, --template-output and --prefetch). Its ID is the run ID of the list (offload_list.run_id). The
# configurations are every list of AF3's rules in store and recompute mode, and the settings of the rename's bit table.
# This module imports no src: the accuracy jobs import its failure rules with a native program's Python
# (benchmarks/accuracy/port_accuracy.sh, classify_seed). So the table is written out, and
# Store
# mode with the pair in host memory in the trunk runs triangle multiplication in bands of 256 rows, as official_model.py
# asks (src/models/af3/modes.py:497-500). The configurations of the whole-run offload's flags stay as retired entries
# for the readers of their records: "retired" names the new ID, and parse_args refuses to run one. It sits here, at the
# end of the module, so the line numbers that notes cite above stay put.
OFFLOAD_SETTINGS = {"chain": "--chain", "sampler_bands": "--sampler-bands", "template_output": "--template-output",
                    "prefetch": "--prefetch"}   # the keys of an entry's settings and the driver's flags
_EVERY = "pair:trunk+diffusion+confidence"
OFFLOAD_ARMS = {   # ID: (mode, list, settings, the ID whose prior time it takes)
    "S-offload-pair-diffusion": ("store", "pair:diffusion", {}, "S-offload-diffusion"),
    "S-offload-pair-diffusion-confidence": ("store", "pair:diffusion+confidence", {}, "S-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence": ("store", _EVERY, {}, "S-offload-whole"),
    "S-offload-pair-diffusion-confidence-logits-diffusion": ("store", "pair:diffusion+confidence,logits:diffusion", {},
                                                             "S-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion": ("store", f"{_EVERY},logits:diffusion", {},
                                                                   "S-offload-whole"),
    "S-recompute-offload-pair-diffusion": ("recompute", "pair:diffusion", {}, "S-recompute-offload-diffusion"),
    "S-recompute-offload-pair-diffusion-confidence": ("recompute", "pair:diffusion+confidence", {},
                                                      "S-recompute-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence": ("recompute", _EVERY, {}, "S-recompute-offload-whole"),
    "S-recompute-samplerbands": ("recompute", "none", {"sampler_bands": "on"}, "S-recompute-sampler-bands"),
    "S-offload-pair-trunk-diffusion-confidence-chainnone": ("store", _EVERY, {"chain": "none"}, "S-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence-chainnone": ("recompute", _EVERY, {"chain": "none"},
                                                                      "S-recompute-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-chainnone": (
        "store", f"{_EVERY},logits:diffusion", {"chain": "none"}, "S-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-templatewhole": ("store", _EVERY, {"template_output": "whole"},
                                                                "S-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence-prefetch0": ("recompute", _EVERY, {"prefetch": 0},
                                                                      "S-recompute-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence-prefetch2": ("recompute", _EVERY, {"prefetch": 2},
                                                                      "S-recompute-offload-whole"),
    # the MSA in host memory during its pair updates (msa:trunk), beside the pair in host memory in the trunk
    "S-offload-pair-trunk-diffusion-confidence-msa-trunk": ("store", f"{_EVERY},msa:trunk", {}, "S-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence-msa-trunk": ("recompute", f"{_EVERY},msa:trunk", {},
                                                                      "S-recompute-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk": (
        "store", f"{_EVERY},logits:diffusion,msa:trunk", {}, "S-offload-whole"),
    # the template sum in host memory (template-sum:trunk), beside the pair in host memory in the trunk
    "S-offload-pair-trunk-diffusion-confidence-template-sum-trunk": ("store", f"{_EVERY},template-sum:trunk", {},
                                                                     "S-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence-template-sum-trunk": (
        "recompute", f"{_EVERY},template-sum:trunk", {}, "S-recompute-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-template-sum-trunk": (
        "store", f"{_EVERY},logits:diffusion,template-sum:trunk", {}, "S-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-msa-trunk-template-sum-trunk": (
        "store", f"{_EVERY},msa:trunk,template-sum:trunk", {}, "S-offload-whole"),
    "S-recompute-offload-pair-trunk-diffusion-confidence-msa-trunk-template-sum-trunk": (
        "recompute", f"{_EVERY},msa:trunk,template-sum:trunk", {}, "S-recompute-offload-whole"),
    "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-template-sum-trunk": (
        "store", f"{_EVERY},logits:diffusion,msa:trunk,template-sum:trunk", {}, "S-offload-whole"),
}
# Each port's lists (src/models/<model>/offload_rules.py), in store and recompute mode. A port's configuration passes its
# list to its driver in entry_args. OpenDDE's pair:diffusion+confidence keeps its structural pair in host memory too.
# Its prior time is that of the retired configuration of its mode, or of its mode for the pair in ordinary host memory.
PORT_LISTS = {"Boltz2": ("pair:diffusion", "pair:diffusion+confidence", _EVERY),
              "OF3p2": ("pair:diffusion+confidence", _EVERY), "OpenDDE": ("pair:diffusion+confidence", _EVERY)}
# The retired configurations and their new IDs. S-offload-whole and each port's <port>-S-offload-whole ran every phase
# without --offload-whole-phases.
RETIRED = {"S-offload-diffusion": "S-offload-pair-diffusion",
           "S-recompute-offload-diffusion": "S-recompute-offload-pair-diffusion",
           "S-offload-whole": "S-offload-pair-trunk-diffusion-confidence",
           "S-recompute-offload-whole": "S-recompute-offload-pair-trunk-diffusion-confidence",
           "S-recompute-sampler-bands": "S-recompute-samplerbands",
           **{f"{port}-S{mode}-offload-whole": f"{port}-S{mode}-offload-pair-trunk-diffusion-confidence"
              for port in PORT_LISTS for mode in ("", "-recompute")}}


def offload_flags(spec):
    """The driver's flags of a configuration's list and settings, each list one word, or none without a list or a
    setting (offload_list.Offload.flags of the same list)."""
    if spec.get("offload", "none") == "none" and not any(key in spec for key in OFFLOAD_SETTINGS):
        return []
    return ["--offload", spec.get("offload", "none"),
            *(word for key, flag in OFFLOAD_SETTINGS.items() if key in spec for word in (flag, str(spec[key])))]


for _arm, (_mode, _text, _settings, _timing) in OFFLOAD_ARMS.items():
    _old = next((name for name, new in RETIRED.items() if new == _arm), None)
    ARMS[_arm] = dict(ARMS["S" if _mode == "store" else "S-recompute"], **_settings, offload=_text,
                      program=f"StreamFold {_mode} mode with the offload list {_text}"
                              + "".join(f", {key.replace('_', ' ')} {value}" for key, value in _settings.items()),
                      predicted=ARMS[_old]["predicted"] if _old else "none written")
    if _mode == "store" and "pair:trunk" in _text:
        ARMS[_arm]["trimul_band"] = 256
    TIMING[_arm] = dict(TIMING[_timing])
for _port, _lists in PORT_LISTS.items():
    for _mode in ("", "-recompute"):
        _base = f"{_port}-S{_mode}"
        for _text in _lists:
            _arm = f"{_base}-offload-" + _text.replace(":", "-").replace("+", "-")
            _old = next((name for name, new in RETIRED.items() if new == _arm), None)
            ARMS[_arm] = dict(ARMS[_base], offload=_text, entry_args=(*ARMS[_base]["entry_args"], "--offload", _text),
                              program=f"{ARMS[_base]['program']}, with the offload list {_text}",
                              predicted=ARMS[_old]["predicted"] if _old else "no prediction")
            TIMING[_arm] = dict(TIMING[f"{_base}-offload-whole" if _text != "pair:diffusion" else _base])
for _old, _new in RETIRED.items():
    ARMS[_old]["retired"] = _new
_before_offload_list_parse_args = parse_args


def parse_args():  # noqa: F811
    """As before, and a retired configuration stops with exit 2 and names its new ID."""
    a = _before_offload_list_parse_args()
    new = ARMS[a.arm].get("retired")
    if new:
        print(f"ceiling_probe.py: error: {a.arm} spells the whole-run offload's flags, which the offload list "
              f"replaces: run {new}", file=sys.stderr)
        raise SystemExit(2)
    return a


if __name__ == "__main__":
    sys.exit(main())
