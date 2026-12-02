"""Compare triangle-attention kernels alone and inside the real operation on one card.

Commands, environments, stages and records are documented in README.md.

Adapters replace only the flash step of src.ops.triangle. Operation timing includes all
adapter copies, bias staging, masks and output writes; kernel timing starts with the
adapter's layout prepared. Both orientations run on seeded BF16 grids with three padded
tokens, and the kernel checks include tail bands, an interior masked key and float32.
The float32 reference checks valid rows/queries; padded rows must remain finite.

ClaudeKit is called directly, without its fallback: SM90, BF16, head size 32 and prefix
masks only. M2 stages the scaled bias once per operation. cuEquivariance's pinned custom
operator bypasses its small-input fallback, uses its own family/layout predicate and
records adapter copies and family mismatches. k10 executes only the checked KIT_PINS
bytes, stages its bias in each band, and includes its output copy in operation time.
No unavailable or unsupported kernel is replaced with another.

Every operation call resets its working grid outside the timer. Warm-up precedes
CUDA-event timing; kernel order reverses on alternate rounds. Memory peaks reset after
emptying the cache, and the separate profiler call is never timed. Child pre-checks
isolate CUDA failures; k10 checks every planned length within one shared budget.
Started rows are flushed before the first call so crashes leave evidence.

Bit checks compare repeated calls and same-process partners. Row variants promise bits
only at lengths divisible by 16; TIMED_ONLY cannot be selected. Failed variants leave
only that card's candidate set, and a verdict fails if no choosable variant remains.
Missing planned cases fail. Outside kernels' differing bits are not variant promises.

Merge ratios pair the same job, case and environment. Round windows join card samples;
the floor is at least 2% and includes the A/A spread. Floors above 5% remain flagged.

Nsight Compute observes one warmed call in measured/attn_start, on SF_CARD_BUS.
Acceptance requires every expected launch, nonzero DRAM reads and no unsupported/error
log lines. A limited profile requires exactly its recorded main launches; k10 requires
equal bias-preparation/forward counts, and cuEquivariance requires one fprop per band
with the selected family. The record does not claim unread cuEquivariance registers.
"""

from __future__ import annotations

import math
import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

# Before torch loads, as official_model.py does: expandable segments, StreamFold's default (gate 08, Settings).
if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import ast
import collections
import contextlib
import csv
import functools
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import json
import linecache
import re
import signal
import socket
import stat
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F
from cuda_timing import median_ms

import src.ops.triangle as triangle_ops
from benchmarks.run.triattn_capture import (
    CAPTURE_LAYER,
    CAPTURE_PASS,
    CAPTURE_SCOPE,
    REAL_MEMORY_GIB,
    REAL_TARGETS,
    CaptureError,
    capture_real,
)
from src.kernels import triattn_sm90
from src.kernels.constants import (
    TRIANGLE_ATTENTION_BATCH_GROUP,
    TRIANGLE_ATTENTION_TILES,
    TRITON_DIVISIBILITY,
)
from src.kernels.flash_attention import flash_attention, reference_attention
from src.models.af3 import ParamScope, random_official_params
from src.models.af3 import fast_trunk as ft
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE
from src.models.af3.weights import OfficialParams
from src.runtime.policy import FastPolicy

# The data file's columns, in the order of the gate's Method ("Data file columns").
COLUMNS = ("step", "gpu", "compute_capability", "pci_bus", "node", "card", "job", "commit", "environment", "torch",
           "triton", "cuequivariance", "bionemo_ir", "cutlass_dsl", "level", "kernel", "kernel_family", "orientation",
           "n_tokens", "band_rows", "heads", "head_dim", "padded_tokens", "middle_masked_key", "input_dtype",
           "bias_dtype_at_kernel", "status", "reason", "rounds", "median_ms", "min_ms", "max_ms", "ratio_to_ours",
           "ratio_to_ours_same_env", "max_abs_diff_valid", "max_abs_diff_ours", "max_abs_diff_flash_ours",
           "padded_rows_finite", "same_bits_twice", "host_device_copies", "kernel_names", "allocated_peak_gib",
           "reserved_peak_gib", "started_utc", "round_ms", "round_position", "round_start_s", "round_end_s",
           "round_sm_mhz", "round_power_w", "round_throttle", "ratio_to_yardstick", "floor", "bits_partner",
           "same_bits_as_partner", "torch_cuda", "env_path", "window_start_s", "window_end_s",
           "attention_batch_group", "attention_key_mask", "adapter_copies", "adapter_copy_bytes", "selected_family",
           "family_mismatch", "kit_commit", "kit_config", "kit_kernel", "kit_launches", "round_samples", "round_sm_range",
           "input_kind", "input_target", "input_sha256", "input_seed", "capture_pass", "capture_layer", "capture_scope",
           "real_tokens", "feature_bucket", "capture_bucket", "operation_n", "capture_node", "real_size",
           "padding_reference_kernel", "padding_max_abs_diff", "padding_rms_diff", "padding_atol", "padding_status")
# The launch of triangle attention (launch_of), and an outside kernel's own record (Adapter.record): which of q, k and v
# its adapter copied for the kernel and the bytes of those copies, for one band at the kernel level and inside each
# timed call at the operation level, the family that the library's predicate selected, and whether the profiler's
# kernel_family differs from it. A file from before them has the columns before them, and reads them empty.
LAUNCH_COLUMNS = ("attention_batch_group", "attention_key_mask")
ADAPTER_COLUMNS = ("adapter_copies", "adapter_copy_bytes", "selected_family", "family_mismatch")
# k10's own record (KitAdapter, gate 39's B8): the kit's commit, the configuration, the registers, spills and shared
# memory of its main launch (the kit's KERNEL_INFO), and name:count:device microseconds of each of its launches in the
# profiled call, joined by ";". Other kernels' rows and older files read them empty.
CLOCK_COLUMNS = ("round_sm_range",)
REAL_COLUMNS = ("input_kind", "input_target", "input_sha256", "input_seed", "capture_pass", "capture_layer", "capture_scope")
NATURAL_COLUMNS = ("real_tokens", "feature_bucket", "capture_bucket", "operation_n", "capture_node", "real_size")
PADDING_COLUMNS = ("padding_reference_kernel", "padding_max_abs_diff", "padding_rms_diff", "padding_atol", "padding_status")
SAMPLE_COLUMNS = ("round_samples",)
KIT_COLUMNS = ("kit_commit", "kit_config", "kit_kernel", "kit_launches")
ROW_MAJOR, BAND_COPY = "row-major", "band-copy"   # the layouts of attention_key_mask (attention_kernel.py)
# Shared-bias variants: kernel -> flash keywords. Programs serve R batch entries sharing one bias tile.
ROWS = {name: dict(tile) for name, tile in TRIANGLE_ATTENTION_TILES.items() if "rows" in tile}
# The variant with no bit claim, a timed comparison only that is never the card's tile (decision 22 a, 2026-11-09
# 15:33). The others, CHOOSABLE, can be the card's tile. A copy of TIMED_ONLY of tests/core/kernels/test_flash_rows.py
TIMED_ONLY = ("128x64s2w8",)
CHOOSABLE = tuple(name for name in ROWS if name not in TIMED_ONLY)
# sm90: M2, our Hopper kernel (gate 21); sm90-fab1-n8-pv: its kept build, for gate 21's job S1 (B8a); cueq: row 77's
# outside kernel (gate 39, B4), and k10: the kit's kernel (gate 39, B8), which run in the environment outside only
KERNELS = ("ours", "ours-copy", "2b", "2b-g4", "2b-g8", "2b-g16", "2b-g32", "ours-s3w4", "ours-s4w4", "ours-s2w8",
           "ours-s3w8", "ours-s4w8", *ROWS, "sm90", "sm90-fab1-n8-pv", "sm90-fab1-n8-pv-d35",
           "claude-kit", "claude-kit-copy", "cueq", "k10")
# Gate 16's row-major key mask: kernel -> the group size of flash_attention's batch_group, or None for today's order
GROUPS = {"2b": None, "2b-g4": 4, "2b-g8": 8, "2b-g16": 16, "2b-g32": 32}
# Gate 33's tile screen on the RTX PRO 6000: kernel -> the pipeline stages and the warps of our flash kernel, at
# today's 64 x 64 blocks (constants.py, FLASH_NUM_STAGES and FLASH_NUM_WARPS). Each takes the launch order of its call.
TILES = {"ours-s3w4": (3, 4), "ours-s4w4": (4, 4), "ours-s2w8": (2, 8), "ours-s3w8": (3, 8), "ours-s4w8": (4, 8)}
OUR_FLASH = ("ours", "ours-copy", *GROUPS, *TILES, *ROWS)   # the kernels that run our Triton flash kernel
ROWS_KERNEL = "_flash_fwd_rows"   # the main launch of a variant of ROWS (src/kernels/_flash_triton.py)
# BioIR's classes of the CuTe adapter: kernel -> (class, metadata class) in triangle_attention of the wheel
BIOIR_CLASSES = {
    "claude-kit": ("ClaudeKitTriangleAttentionSM90D32", "ClaudeKitTriangleAttentionMetadata"),
    "claude-kit-copy": ("ClaudeKitTriangleAttentionSM90D32", "ClaudeKitTriangleAttentionMetadata"),
}
CLAUDE_KIT_KERNEL = "triangle_attention_kernel"   # ClaudeKit's attention kernel (the wheel's kit/ sources)
CUEQ_MODULE = "cuequivariance_ops_torch.triangle_attention"   # the module of the operator and its predicate
# A part of the name of each forward kernel of cuEquivariance 0.12.0's library, as its symbols name them (libcue_ops.so
# of cuequivariance-ops-cu12 0.12.0): cudnn_fmha::fwd::warp_tiled::fprop (fprop_fmha_sm120.h), cudnn_sm80_fprop_sdpa,
# native_sm80_fprop_fmha and cudnn_sm100_fprop_sdpa. Its families by a further part, the first that a name holds
CUEQ_KERNEL = "fprop"
CUEQ_FAMILIES = (("sm100", "SM100F"), ("warp_tiled", "SM120F"), ("sm120", "SM120F"), ("sm80", "GENERIC"))
# k10 (gate 39, B8): the kit of decision 22, the 7 files of anthropics/uplifting-biomolecular-modeling's folder
# common/opt_core/opt_core/kernels/triattn/triattn_native/pkg/v11/ at KIT_COMMIT (Apache-2.0), in the folder of
# TRIATTN_KIT_DIR. No file of the kit enters our code or git. The SHA-256 of each file, 42,087 bytes in all, as
# downloaded on 2026-11-09. The adapter runs the 5 files of triton/triattn/ and reads triton/candidate.py as text only.
# The check also covers the kit's __init__.py.
KIT_ENV = "TRIATTN_KIT_DIR"
KIT_KERNEL = "k10"
KIT_COMMIT = "f4f62fa6592ae4938d49b1757bea0cfeff9f468e"   # in full, as benchmarks/fuse/kit_job.sh:9 names it
KIT_PINS = {
    "__init__.py": "0c7f5678d5005d0593f2f1ff162293afff01ecb1ee1cfe595b9154a0420a6892",
    "triton/candidate.py": "e7c267e726a6d0dd761d1060982752ffadb6265c7ff7a2562599ecbafa65cb74",
    "triton/triattn/__init__.py": "bd1b547c05da61fe54c9ad5b8653e758fe1b684814f0d6d66266570ac67e3ab6",
    "triton/triattn/errors.py": "dd47b89c893e1b7698d7e6dcbfa21193187944463d7eebfed466939d7d4d1e44",
    "triton/triattn/k10.py": "c0c5f1be3bef1a8f4426e4a002abb3ce29250f4f878e0954fd513387d5cfd5d4",
    "triton/triattn/launch.py": "f26efe33872ef76701ba3c4d1051f91133a8faf82f6e32033a8c5c485493a8d8",
    "triton/triattn/masking.py": "2aadcf456cba3a3edeb00fece47600545a93ad239a6e3dd024e2a23bf3a194fd",
}
KIT_PACKAGE = "triattn"
# The modules that k10 needs, in the order of their imports: each imports only those before it, PyTorch, Triton and
# the standard library (the kit's k10.py:31-32, masking.py:22)
KIT_MODULES = ((KIT_PACKAGE, "triton/triattn/__init__.py"), ("triattn.errors", "triton/triattn/errors.py"),
               ("triattn.launch", "triton/triattn/launch.py"), ("triattn.masking", "triton/triattn/masking.py"),
               ("triattn.k10", "triton/triattn/k10.py"))
KIT_CANDIDATE = "triton/candidate.py"   # K10_CONFIG, read from its syntax tree
K10_MAIN = "_fwd"   # k10's main launch, the generated attention kernel (the kit's k10.py:133)
# The bits partner of each kernel in its process: at the operation level, and at the kernel level with the copy
OPERATION_PARTNERS = {"ours-copy": "ours", **dict.fromkeys(GROUPS, "ours"), **dict.fromkeys(TILES, "ours"),
                      **dict.fromkeys(ROWS, "ours"), "claude-kit": "ours"}
KERNEL_PARTNERS = {**OPERATION_PARTNERS, "claude-kit-copy": "claude-kit"}
LEVELS = ("kernel", "operation")
ORDER_KERNELS = ("ours", "ours-copy", *GROUPS)   # gate 16's sweep: S1 and S2
STEPS = {   # the defaults of each step: gate 14's check and A1, gate 16's S1, S1b and S2, and the tile screen, at head
    # size 32
    # gate 14's decision rule 1: the kernel level at 512, 1001 and 4096 tokens, untimed. Gate 21's job C4d adds M2
    # (sm90) and 8064 tokens, where M2's band call has 63 key steps (B5b)
    "check": dict(kernels=("ours", "sm90", "claude-kit"), levels=("kernel",), shapes=(512, 1001, 4096, 8064),
                  accuracy_only=(512, 1001, 4096, 8064)),
    # A1: decision rule 1's cases, then 5 rounds at the operation level at 4096 and 8064 tokens, after one warm minute
    "smoke": dict(kernels=("ours", "claude-kit", "claude-kit-copy"), levels=LEVELS, shapes=(512, 1001, 4096),
                  accuracy_only=(512, 1001, 4096), operation_shapes=(4096, 8064), rounds=5, warmup_s=60.0),
    # gate 16's S1, S1b and S2: the operation level only, after one warm minute; an even count of rounds runs half of
    # them in each order
    "order": dict(kernels=ORDER_KERNELS, levels=("operation",), shapes=(2048, 4096, 8064), accuracy_only=(),
                  rounds=10, warmup_s=60.0),
    "order-long": dict(kernels=("ours", "ours-copy", "2b-g8", "2b-g16", "2b-g32"), levels=("operation",),
                       shapes=(11392,), accuracy_only=(), rounds=6, warmup_s=60.0),
    "order-short": dict(kernels=ORDER_KERNELS, levels=("operation",), shapes=(2048, 4096), accuracy_only=(),
                        rounds=10, warmup_s=60.0),
    # gate 33's tile screen: the measure of order-short, with each tile of TILES in place of the groups
    "tiles": dict(kernels=("ours", "ours-copy", *TILES), levels=("operation",), shapes=(2048, 4096), accuracy_only=(),
                  rounds=10, warmup_s=60.0),
    # gate 39's screen of the variants (K1): the measure of the tile screen, with each variant of ROWS
    "rows": dict(kernels=("ours", "ours-copy", *ROWS), levels=("operation",), shapes=(2048, 4096), accuracy_only=(),
                 rounds=10, warmup_s=60.0),
    # gate 39's screen beside an outside kernel (K1 and K2): ours and its copy, the yardstick, and the outside kernels of
    # the process's environment (OUTSIDE_KERNELS); --tile adds the chosen variant
    "rows-smoke": dict(kernels=("ours", "ours-copy", "claude-kit", "claude-kit-copy"), levels=("operation",),
                       shapes=(2048, 4096), accuracy_only=(), rounds=10, warmup_s=60.0),
    # Alternate sustained operation stretches with untimed tail-band accuracy.
    "steady": dict(kernels=("sm90-fab1-n8-pv", "claude-kit", "claude-kit-copy"), levels=LEVELS,
                   shapes=(1001,), accuracy_only=(1001,), operation_shapes=(4096,), rounds=4, steady_s=30.0),
    # Real capture supplies the grid, mask and layer weights for both nodes.
    "real": dict(kernels=("ours", "sm90-fab1-n8-pv", "claude-kit", "claude-kit-copy"), levels=LEVELS,
                 shapes=(), accuracy_only=(), operation_shapes=(), rounds=4, steady_s=30.0, warmup_s=60.0),
}
ORDER_STEPS = ("order", "order-long", "order-short")
# These steps run one kernel per sustained stretch.
STRETCH_STEPS = ("steady", "real")
RULE1_TOKENS = (512, 1001, 4096)   # decision rule 1's lengths: 1001 holds a tail band of 105 rows
RULE1_MORE_TOKENS = {"sm90": (8064,)}   # gate 21's job C4d: M2 at 8064 tokens too (B5b)
RULE1_DIFF = 1.25                  # a kernel's largest difference is at most 1.25 times ours on the same case
ENVIRONMENTS = ("ours", "cute020", "outside")
# cuEquivariance's operators for PyTorch: the CUDA 13 build, or the CUDA 12 build of the Boltz-2 program's environment
# (benchmarks/programs/boltz2/install.sh:14-17)
CUEQ_PACKAGES = ("cuequivariance-ops-torch-cu13", "cuequivariance-ops-torch-cu12")
# The packages and the version that an environment must hold: BioIR 0.2.0 in the CuTe environment, and cuEquivariance
# 0.12.0, the version of Boltz-2's native program, in the outside one (gate 39's answer to item 3)
ENV_PINS = {"cute020": (("bionemo-ir",), "0.2.0"), "outside": (CUEQ_PACKAGES, "0.12.0")}
# The outside environment (gate 39, row 77): the Python of TRIATTN_OUTSIDE_PY (triattn_job.sh), which runs the outside
# kernels beside ours and its copy. Its plan checks its pin too (main), so the job's plan step stops an environment
# without cuEquivariance 0.12.0 before any work.
OUTSIDE_ENV = "outside"
OUTSIDE_KERNELS = ("cueq", "k10")
BAND_ROWS = 128           # triangle attention's bands (benchmarks/run/official_model.py:377)
HEADS = 4                 # the heads of both layers
PADDED_TOKENS = 3         # masked tokens at the end of the grid
CHECK_TOKENS = 512        # the length of the middle-masked key case and the float32-input case
MIDDLE_KEY = 200
ORIENTATIONS = ("starting", "ending")     # transpose False and True
LAYERS = {32: (TRUNK_PAIRFORMER_SCOPE, 128)}   # head size: scope, channels (the trunk pairformer)
PACKAGES = dict(torch="torch", triton="triton", cuequivariance=CUEQ_PACKAGES, bionemo_ir="bionemo-ir",
                cutlass_dsl="nvidia-cutlass-dsl")
RESULT_KEY = ("job", "environment", "level", "kernel", "orientation", "n_tokens", "head_dim", "band_rows",
              "middle_masked_key", "input_dtype")
RATIO_KEY = ("job", "level", "orientation", "n_tokens", "head_dim", "band_rows", "middle_masked_key", "input_dtype")
SAME_ENV_KEY = (*RATIO_KEY, "environment")   # ratio_to_ours_same_env: ours of the row's own process
ENV_FLAG = (0.95, 1.05)   # the ours row of another environment over ours in our environment, record only
SCRIPT = Path(__file__).resolve()


@dataclass(frozen=True)
class Case:
    """One row of each kernel: a level, an orientation (with the band at the kernel level), a length and a head size."""

    level: str
    orientation: str
    n_tokens: int
    head_dim: int
    band_rows: int
    middle_masked_key: int | None = None
    input_dtype: str = "bfloat16"
    timed: bool = True

    @property
    def node(self):
        return self.orientation.split("-")[0]

    @property
    def band(self):
        return self.orientation.split("-")[1] if "-" in self.orientation else None


@dataclass
class Band:
    """The flash step's inputs of one band, in our layout: q, k, v ``[rows, H, N, D]``, the bias ``[H, N, N]`` that
    every row shares, and the key mask ``[rows, N]``, true for a key that may be attended."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    bias: torch.Tensor
    key_mask: torch.Tensor
    start: int = 0

    def to(self, dtype):
        return Band(self.q.to(dtype), self.k.to(dtype), self.v.to(dtype), self.bias.to(dtype), self.key_mask,
                    self.start)

    def masking(self, key):
        mask = self.key_mask.clone()
        mask[:, key] = False
        return Band(self.q, self.k, self.v, self.bias, mask, self.start)


def band_starts(n, valid=None):
    """The first row of the first band and of the last band that holds a valid row; one band when they are the same.
    ``valid`` is the count of the rows that hold a real token, and every row after it is padding. ``None`` keeps the
    literal last band, which the generated grid takes: its masked tail is the PADDED_TOKENS tokens at the end, and no
    shape of the plan leaves them alone in a band of their own. A real target pads to its run bucket, so a target whose
    masked tokens fill the literal last band takes the band before it instead. That band then holds the boundary
    between the real rows and the padding, which is the sharper edge case of the two."""
    end = n if valid is None else max(0, min(n, valid))
    last = (end - 1) // BAND_ROWS * BAND_ROWS
    return {"first": 0} if last <= 0 else {"first": 0, "last": last}


def masked_tail_band(n, valid):
    """The first row of the literal last band when it holds no valid row, else None. Such a band is padding only, so a
    difference over its valid rows has nothing to read. ``valid`` of None keeps the literal band, and gives None."""
    if valid is None:
        return None
    literal = band_starts(n).get("last")
    return literal if literal is not None and literal >= valid else None


def masked_tail_reason(n, tail, valid):
    """The reason of a band that holds no valid row: it is a record, and the rule compares nothing on it."""
    return (f"the band from row {tail} of {n} holds no valid row of the {valid} real tokens, "
            f"so there is nothing to difference")


def real_valid(args):
    """The count of the rows that hold a real token at the step real, and None at every other step, whose generated
    grid keeps the literal last band. :func:`plan` and :func:`run_cases` both take it, so that the cases and the bands
    they capture name the same band. A capture enforces that its batch holds this count of tokens
    (``benchmarks/run/triattn_capture.py:224``) and pads to the run bucket, so it is also the count of the captured
    grid's valid rows."""
    target = getattr(args, "real_target", None)
    return REAL_TARGETS[target].tokens if target else None


def plan(args):
    """Every case of the run, in the order it runs: for each head size and length, the kernel level, then the
    operation level."""
    cases = []
    valid = real_valid(args)   # the step real samples the last band that holds a valid row of its target
    for head_dim in args.head_dims:
        for n in dict.fromkeys((*args.shapes, *args.operation_shapes)):
            timed = n not in args.accuracy_only
            if "kernel" in args.levels and n in args.shapes:
                for node in ORIENTATIONS:
                    for band, start in band_starts(n, valid).items():
                        rows = min(BAND_ROWS, n - start)
                        cases.append(Case("kernel", f"{node}-{band}", n, head_dim, rows, timed=timed))
                        if n == CHECK_TOKENS:
                            cases.append(Case("kernel", f"{node}-{band}", n, head_dim, rows, MIDDLE_KEY, timed=False))
                            cases.append(Case("kernel", f"{node}-{band}", n, head_dim, rows, input_dtype="float32",
                                              timed=False))
            if "operation" in args.levels and n in args.operation_shapes:
                cases.extend(Case("operation", node, n, head_dim, BAND_ROWS) for node in ORIENTATIONS)
    return [case for case in cases if not getattr(args, "real_node", None) or case.node == args.real_node]


def _reason(exc):
    return re.sub(r"\s+", " ", f"{type(exc).__name__}: {exc}")[:300]


@contextlib.contextmanager
def flash_step(fn):
    """Triangle attention with ``fn`` at its flash step (``src/ops/triangle.py:186``)."""
    original = triangle_ops.flash_attention
    triangle_ops.flash_attention = fn
    try:
        yield
    finally:
        triangle_ops.flash_attention = original


@contextlib.contextmanager
def launch_switch(group):
    """Triangle attention with ``group`` at its one switch of the launch order and the key mask's layout."""
    original = triangle_ops.attention_batch_group
    triangle_ops.attention_batch_group = group
    try:
        yield
    finally:
        triangle_ops.attention_batch_group = original


def operation_call(adapter, scope, act, pair_mask, *, transpose, policy, flash=None):
    """One call of the whole triangle attention of one node, which adds into ``act`` in place, with ``adapter`` at
    the flash step, or ``flash`` when it is given."""
    adapter.begin_call()
    # the call's whole key mask: AF3's swapped mask at both nodes (src/ops/triangle.py:128-129,177-179), a view
    adapter.call_key_mask(pair_mask.transpose(0, 1))
    with adapter.operation_context(), flash_step(flash or adapter.operation_flash):
        ft._grid_self_attention(scope, act, pair_mask, transpose=transpose, policy=policy)


def checked_flash(flash, diffs):
    """``flash`` at the flash step, then our kernel on the same inputs into a scratch output. Appends to ``diffs`` the
    largest absolute difference of the ``out`` that ``flash`` wrote from ours, over the band's valid rows (a key
    that may be attended) and valid query tokens (a key of some row). Ours takes the step's backend only, never
    another keyword of the call, so no form checks itself."""
    def step(q, k, v, *, bias, key_mask, mask_mode, out, backend="triton", **kwargs):
        result = flash(q, k, v, bias=bias, key_mask=key_mask, mask_mode=mask_mode, out=out, backend=backend, **kwargs)
        mask = key_mask.bool()
        want = flash_attention(q, k, v, bias=bias, key_mask=key_mask, mask_mode=mask_mode, backend=backend,
                               out=torch.empty_like(out))
        rows, tokens = mask.any(dim=-1), mask.any(dim=0)
        if bool(rows.any()):
            diffs.append((out[rows][:, :, tokens].float() - want[rows][:, :, tokens].float()).abs().max())
        return result

    return step


# The adapters. Each takes a band in our layout, prepares its kernel's layout (``prepare``), calls the kernel
# (``call``) and gives the output in our layout (``to_ours``). ``flash`` serves the operation level: it has the flash
# step's signature, so every copy of ``prepare`` and ``write`` counts in the operation's time.
class Adapter:
    name = ""
    required_kernel = None   # a part of a kernel name that the profiled call must hold, or None
    required_whole = False   # True: the profiled call must hold required_kernel as a whole name (launch_matches)

    def __init__(self):
        self._bias = None

    def setup(self):
        """Import the kernel's package. An exception here gives not_runnable rows."""

    def operation_context(self):
        """The context of an operation call: nothing, or a change of the call site."""
        return contextlib.nullcontext()

    def supports(self, case):
        """None, or why the kernel cannot run the case."""
        return None

    def begin_call(self):
        """Forget the converted bias: the next band starts a new operation call."""
        self._bias = None

    def call_key_mask(self, key_mask):
        """The whole key mask ``[rows, keys]`` of the operation call that begins, as a view: nothing, or kept by a
        kernel that reads it once for each call (M2's change A)."""

    def shared_bias(self, convert, band):
        """The bias in the kernel's form, converted once for each operation call and never once for each band."""
        if self._bias is None:
            self._bias = convert(band)
        return self._bias

    def prepare(self, band, out=None):
        raise NotImplementedError

    def call(self, p):
        raise NotImplementedError

    def to_ours(self, raw, p):
        return raw

    def write(self, raw, p, out):
        out.copy_(self.to_ours(raw, p))

    def bias_dtype(self, p):
        return str(p.bias.dtype).removeprefix("torch.")

    def record(self, p):
        """The adapter's own fields of a row (ADAPTER_COLUMNS): none, or an outside kernel's."""
        return {}

    def launch_fields(self, launches):
        """The adapter's fields of a row from the launches of its profiled call (profile_call): none, or k10's."""
        return {}

    def flash(self, q, k, v, *, bias=None, key_mask=None, mask_mode, out=None, **_):
        if mask_mode != "where":
            raise NotImplementedError(f"{self.name}: AF3's mask only (mask_mode='where'), not {mask_mode!r}")
        if bias is None or key_mask is None or out is None:
            raise NotImplementedError(f"{self.name}: needs the pair bias, the key mask and out")
        if (bias.shape[0] > 1 and bias.stride(0) != 0) or not bias[0].is_contiguous():
            # Boltz-2's ending node reads the bias transposed (src/ops/triangle.py:184-185)
            raise NotImplementedError(f"{self.name}: one untransposed bias [H, N, N] shared by every row only")
        p = self.prepare(Band(q, k, v, bias[0], key_mask), out)
        self.write(self.call(p), p, out)
        self.last_bias_dtype, self.last_record = self.bias_dtype(p), self.record(p)
        return out

    @property
    def operation_flash(self):
        return self.flash


class OursAdapter(Adapter):
    """Our Triton kernel. The operation level runs the original flash step, the production path, so it takes the
    default of ``src.ops.triangle``. The kernel level runs today's order on its band's mask."""

    name = "ours"

    def __init__(self, backend="triton"):
        super().__init__()
        self.backend = backend

    def prepare(self, band, out=None):
        return SimpleNamespace(q=band.q, k=band.k, v=band.v, bias=band.bias[None], key_mask=band.key_mask,
                               out=torch.empty_like(band.q) if out is None else out)

    def call(self, p):
        return flash_attention(p.q, p.k, p.v, bias=p.bias, key_mask=p.key_mask, mask_mode="where",
                               backend=self.backend, out=p.out)

    @property
    def operation_flash(self):
        return flash_attention


class OursCopyAdapter(OursAdapter):
    """ours-copy: a second instance of ours, timed in the same rounds, so that ours and this copy give the A/A gap."""

    name = "ours-copy"


class RowMajorMaskAdapter(OursAdapter):
    """2b and 2b-g4 to 2b-g32 (gate 16): our kernel with a row-major uint8 key mask, and for 2b-gG the grouped launch
    order with groups of G batch entries (``flash_attention``'s ``batch_group``), today's tile. The kernel level makes
    the mask in ``prepare``, before the timer. The operation level makes it once for each call, as the switch
    ``attention_batch_group`` of ``src.ops.triangle`` holds a group. The flash step gets the kernel's own group, not the
    switch's that ``TriangleAttentionBands.update`` passes (``src/ops/triangle.py``)."""

    def __init__(self, name, backend="triton"):
        super().__init__(backend)
        self.name, self.group = name, GROUPS[name]

    def prepare(self, band, out=None):
        p = super().prepare(band, out)
        p.key_mask = band.key_mask.to(torch.bool).contiguous().view(torch.uint8)   # values 0 and 1 only
        return p

    def call(self, p):
        return flash_attention(p.q, p.k, p.v, bias=p.bias, key_mask=p.key_mask, mask_mode="where",
                               backend=self.backend, out=p.out, batch_group=self.group)

    def operation_context(self):
        return launch_switch(TRIANGLE_ATTENTION_BATCH_GROUP)

    @property
    def operation_flash(self):
        def flash(*args, batch_group=None, **kwargs):   # a partial would lose to the call's keyword
            return flash_attention(*args, **kwargs, batch_group=self.group)

        return flash


class TileAdapter(OursAdapter):
    """ours-sSwW, gate 33's tile screen (TILES): our kernel with S pipeline stages and W warps, at today's blocks. And
    gate 39's variants (ROWS), named by their tiles: the rows kernel with the tile's query block, stages, warps and rows,
    on BF16 inputs only. The operation level passes on the call's own launch order and key mask, the default of
    ``src.ops.triangle``, as ours does. The kernel level runs today's order on its band's mask, as ours does."""

    def __init__(self, name, backend="triton"):
        super().__init__(backend)
        self.name = name
        self.keywords = dict(ROWS[name]) if name in ROWS else dict(zip(("num_stages", "num_warps"), TILES[name]))

    def supports(self, case):
        if self.name in ROWS and case.input_dtype != "bfloat16":
            return "BF16 inputs only: the rows kernel refuses float32"
        return None

    def call(self, p):
        return flash_attention(p.q, p.k, p.v, bias=p.bias, key_mask=p.key_mask, mask_mode="where",
                               backend=self.backend, out=p.out, **self.keywords)

    @property
    def operation_flash(self):
        def flash(*args, **kwargs):   # the call's batch_group passes through
            return flash_attention(*args, **kwargs, **self.keywords)

        return flash


class CuteAdapter(Adapter):
    """A class of BioIR's ``triangle_attention`` with its CuTe contract, for prefix key masks: 0.2.0's ClaudeKit
    (``claude_kit.py:101-213`` of the wheel). Each adapter keeps its own instances, so a copy never shares one with its
    original."""

    required_kernel = CLAUDE_KIT_KERNEL

    def __init__(self, name, class_name, metadata_name, *, backend_cls=None, metadata_cls=None):
        super().__init__()
        self.name, self.class_name, self.metadata_name = name, class_name, metadata_name
        self.backend_cls, self.metadata_cls, self.instances = backend_cls, metadata_cls, {}

    def setup(self):
        if self.backend_cls is None:
            module = importlib.import_module("bionemo_ir._torch.attention_backend.triangle_attention")
            self.backend_cls = getattr(module, self.class_name)
            self.metadata_cls = getattr(module, self.metadata_name)
        if not self.backend_cls.native_available():
            raise RuntimeError("no ClaudeKit kernel: BioIR's kernel library holds no ClaudeKit launcher "
                               "(native_available() is False)")

    def supports(self, case):
        if case.middle_masked_key is not None:
            return "prefix key masks only: one count of valid keys for each row"
        if case.input_dtype != "bfloat16":
            return "BF16 inputs only"
        if case.head_dim != 32:
            return "head size 32 only (ClaudeKit's SM90 kernel)"
        return None

    def instance(self, heads, head_dim):
        key = (heads, head_dim)
        if key not in self.instances:
            self.instances[key] = self.backend_cls(layer_idx=0, num_heads=heads, head_dim=head_dim)
        return self.instances[key]

    @staticmethod
    def packed(t):
        """True when the view ``[..., H, D]`` holds H and D packed. BioIR's CUBIN launcher passes the shape and the
        strides of the first two dimensions of ``[rows, N, H, D]`` only (``tensor_s3_d2``, ``_cubin.py:87,92``), so
        the kernel reads H and D as packed."""
        return t.stride(-1) == 1 and t.stride(-2) == t.shape[-1]

    def prepare(self, band, out=None):
        rows, heads, n, dim = band.q.shape

        def kernel_view(t):   # [rows, H, N, D] to [1, rows, N, H, D], copied only when H and D are not packed
            t = t.permute(0, 2, 1, 3)
            return (t if self.packed(t) else t.contiguous()).unsqueeze(0)

        bias = self.shared_bias(lambda b: F.pad(b.bias, (0, -n % 8)).unsqueeze(0).contiguous(), band)
        # The operation's out is packed in the kernel's layout, so the kernel writes it in place. Else BioIR
        # allocates its output, and write() copies it into out.
        output = None if out is None else out.permute(0, 2, 1, 3)
        return SimpleNamespace(q=kernel_view(band.q), k=kernel_view(band.k), v=kernel_view(band.v), bias=bias,
                               lengths=band.key_mask.sum(dim=-1, dtype=torch.int32).unsqueeze(0),
                               output=output if output is not None and dim % 32 == 0 and self.packed(output) else None,
                               instance=self.instance(heads, dim), metadata=self.metadata_cls())

    def call(self, p):
        return p.instance.forward(p.q, p.k, p.v, biases=[p.lengths, p.bias], metadata=p.metadata, output=p.output)

    def to_ours(self, raw, p):
        return raw[0].permute(0, 2, 1, 3)

    def write(self, raw, p, out):
        if p.output is None or raw.data_ptr() != p.output.data_ptr():
            out.copy_(self.to_ours(raw, p))


class CueqAdapter(Adapter):
    """cueq, row 77 (gate 39, B4): cuEquivariance 0.12.0's custom operator
    ``torch.ops.cuequivariance.triangle_attention``, never its Python wrapper, which falls back to PyTorch. ``op`` and
    ``module`` stand in for the operator and its module in the CPU tests: ``module._select_forward_backend(q, k, mask,
    lengths)`` gives the family that the operator selects (the 0.12.0 wheel's ``triangle_attention.py:390-398``), and
    ``module._layout_ok(t, False)`` whether SM120F and SM100F can read a view (``:108-151``). The adapter changes no
    state of the library."""

    required_kernel = CUEQ_KERNEL

    def __init__(self, name="cueq", *, op=None, module=None):
        super().__init__()
        self.name, self.op, self.module = name, op, module
        self.copied, self.copied_bytes = (), 0

    def begin_call(self):
        super().begin_call()
        self.copied, self.copied_bytes = (), 0   # the copies of the operation call that begins

    def setup(self):
        if self.op is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError(f"{self.name}: cuEquivariance's operator runs on CUDA only, and this process sees no "
                               "CUDA device")
        try:
            self.module = importlib.import_module(CUEQ_MODULE)   # registers torch.ops.cuequivariance
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"{self.name}: no cuEquivariance in {sys.prefix}: {_reason(exc)}") from exc
        try:
            self.op = torch.ops.cuequivariance.triangle_attention
        except (AttributeError, RuntimeError) as exc:
            raise RuntimeError(f"{self.name}: cuEquivariance registers no operator triangle_attention: "
                               f"{_reason(exc)}") from exc

    def converted_bias(self, bias, q, k, mask):
        """The bias ``[1, 1, H, N, N]`` in the dtype that the selected family reads: q's for SM100F and SM120F, float32
        for the generic kernel (the wheel's ``triangle_attention.py:609-629``), and the family's name."""
        backend, _ = self.module._select_forward_backend(q, k, mask, None)
        family = getattr(backend, "name", str(backend))
        dtype = q.dtype if family in ("SM100F", "SM120F") else torch.float32
        return SimpleNamespace(family=family, bias=bias[None, None].to(dtype).contiguous())

    def prepare(self, band, out=None):
        views = dict(q=band.q.unsqueeze(0), k=band.k.unsqueeze(0), v=band.v.unsqueeze(0))   # [1, rows, H, N, D]
        mask = band.key_mask[None, :, None, None, :].to(torch.bool).contiguous()   # [1, rows, 1, 1, N]
        shared = self.shared_bias(lambda b: self.converted_bias(b.bias, views["q"], views["k"], mask), band)
        # As the library's wrapper does for inference (the wheel's triangle_attention.py:1574-1590,1624): SM120F and
        # SM100F read a view that passes the layout test of their vector loads, the generic kernel contiguous tensors
        direct = shared.family in ("SM100F", "SM120F")
        kept = {name: t if direct and self.module._layout_ok(t, False) else t.contiguous() for name, t in views.items()}
        copied = tuple(name for name, t in views.items() if kept[name] is not t)
        self.copied = tuple(dict.fromkeys((*self.copied, *copied)))
        self.copied_bytes += sum(kept[name].numel() * kept[name].element_size() for name in copied)
        return SimpleNamespace(**kept, mask=mask, bias=shared.bias, family=shared.family, copied=copied,
                               scale=band.q.shape[-1] ** -0.5)

    def record(self, p):
        """The copies since the call began, with their bytes, and the selected family."""
        return dict(adapter_copies=",".join(self.copied) or "none", adapter_copy_bytes=self.copied_bytes,
                    selected_family=p.family)

    def call(self, p):
        out, _lse, _max = self.op(p.q, p.k, p.v, p.bias, p.mask, None, scale=p.scale)
        return out

    def to_ours(self, raw, p):
        return raw[0]


def kit_check(root):
    """The check of the kit's files in ``root`` against KIT_PINS (gate 39, B8): the verdict of each file,
    (file, passed, text), and the bytes of each file that passed. A file passes when no link sits on its path inside
    ``root``, it is a regular file, and the SHA-256 of its bytes equals its pin. Each file is read once, so the loader
    runs the bytes that the check read. Nothing of the kit runs here."""
    root, verdicts, data = Path(root), [], {}
    for rel, pin in KIT_PINS.items():
        parts = Path(rel).parts
        link = next((Path(*parts[:i]) for i in range(1, len(parts) + 1) if root.joinpath(*parts[:i]).is_symlink()),
                    None)
        raw = None
        try:
            if link is not None:
                why = f"a link at {link.as_posix()}"
            elif not stat.S_ISREG(os.lstat(root / rel).st_mode):
                why = "not a regular file"
            else:   # O_NOFOLLOW: a link put there since the lstat fails to open
                with os.fdopen(os.open(root / rel, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as f:
                    raw = f.read() if stat.S_ISREG(os.fstat(f.fileno()).st_mode) else None
                digest = None if raw is None else hashlib.sha256(raw).hexdigest()
                why = ("not a regular file" if raw is None else None if digest == pin else
                       f"SHA-256 {digest} is not its pin {pin}")
        except FileNotFoundError:
            why = "missing"
        except OSError as exc:
            why = f"unreadable: {_reason(exc)}"
        if why is None:
            data[rel] = raw
        verdicts.append((rel, why is None, why or "ok"))
    return verdicts, data


def k10_config(text, head_dim=32):
    """``K10_CONFIG[head_dim]`` of the kit's ``triton/candidate.py``, from its syntax tree: the literal keywords of the
    ``dict(...)`` call at that key (the kit's ``candidate.py:30-33``). An import of the file fails on the kernels k11
    and k12, which the 7 files lack (``candidate.py:25-27``), and ``ast.literal_eval`` cannot read a call."""
    for node in ast.parse(text).body:
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(isinstance(target, ast.Name) and target.id == "K10_CONFIG" for target in node.targets)):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if not (isinstance(key, ast.Constant) and key.value == head_dim):
                continue
            if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict"
                    and not value.args and all(keyword.arg for keyword in value.keywords)):
                raise ValueError(f"K10_CONFIG[{head_dim}] of {KIT_CANDIDATE} is no dict(...) of keywords")
            return {keyword.arg: ast.literal_eval(keyword.value) for keyword in value.keywords}
    raise ValueError(f"{KIT_CANDIDATE} holds no K10_CONFIG[{head_dim}]")


def load_kit(root, data):
    """The package ``triattn`` of the kit from the checked bytes ``data`` (:func:`kit_check`), with no change to
    ``sys.path``. Each module of KIT_MODULES, in the order of its imports, is compiled from its checked text with its
    own path as its file name, so k10 finds its ``_gen/`` beside it (the kit's ``k10.py:35``). The line cache holds
    that text first, so Triton's JIT reads each kernel's source from it (``inspect.getsource``), never from the disk.
    The package's empty ``__path__`` lets no other file of the folder load. Returns the modules by name."""
    stale = [name for name in sys.modules if name == KIT_PACKAGE or name.startswith(KIT_PACKAGE + ".")]
    for name in stale:
        del sys.modules[name]
    modules = {}
    try:
        for name, rel in KIT_MODULES:
            path, text = os.path.abspath(os.path.join(root, rel)), data[rel].decode("utf-8")
            module = ModuleType(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, None, origin=path, is_package=name == KIT_PACKAGE)
            module.__file__, module.__package__ = path, KIT_PACKAGE
            if name == KIT_PACKAGE:
                module.__path__ = []
            else:
                setattr(modules[KIT_PACKAGE], name.rpartition(".")[2], module)
            linecache.cache[path] = (len(text), None, text.splitlines(True), path)
            sys.modules[name] = modules[name] = module
            exec(compile(text, path, "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        for name in modules:
            sys.modules.pop(name, None)
        raise
    return modules


class KitAdapter(Adapter):
    """k10 (gate 39, B8): ``triattn_k10`` of Anthropic's kit, a yardstick only. Its setup refuses a process without
    CUDA, an unset TRIATTN_KIT_DIR and a failed check, then reads the configuration and loads the checked bytes. The
    call is the kit's route for head size 32 on compute capability 12.0 (the kit's ``__init__.py:25``,
    ``candidate.py:52-54,62-68``): views, the scale and the configuration, and no other keyword, so k10's defaults stage
    the bias and fold the key mask in every band call (``k10.py:316-324,362-402``). ``k10``, ``config`` and
    ``kernel_info`` stand in for ``triattn_k10``, ``K10_CONFIG[32]`` and the kit's ``KERNEL_INFO`` in the CPU tests."""

    required_kernel = K10_MAIN
    required_whole = True   # "_fwd" is a part of the names of our _flash_fwd and _flash_fwd_rows

    def __init__(self, name="k10", *, k10=None, config=None, kernel_info=None):
        super().__init__()
        self.name, self.k10, self.config = name, k10, config
        self.kernel_info = {} if kernel_info is None else kernel_info

    def setup(self):
        if self.k10 is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError(f"{self.name}: the kit's Triton kernel runs on CUDA only, and this process sees no CUDA "
                               "device")
        root = os.environ.get(KIT_ENV)
        if not root:
            raise RuntimeError(f"{self.name}: {KIT_ENV} is unset, so no kit's folder names the files to check")
        verdicts, data = kit_check(root)
        refused = [(rel, text) for rel, ok, text in verdicts if not ok]
        if refused:
            raise RuntimeError(f"{self.name}: the check refused " + "; ".join(
                f"{rel} ({'another SHA-256' if text.startswith('SHA-256') else text})" for rel, text in refused)
                + f", in {root}, so nothing of the kit ran")
        self.config = k10_config(data[KIT_CANDIDATE].decode("utf-8"))
        k10 = load_kit(root, data)["triattn.k10"]
        self.k10, self.kernel_info = k10.triattn_k10, k10.KERNEL_INFO

    def supports(self, case):
        if case.input_dtype not in ("bfloat16", "float16"):
            return "BF16 or FP16 inputs only: k10 refuses float32 (the kit's k10.py:338-339)"
        return None

    def prepare(self, band, out=None):
        mask = band.key_mask
        if mask.dtype == torch.uint8:   # the row-major mask of src.ops.triangle, values 0 and 1 only: a bool view
            mask = mask.view(torch.bool)
        elif mask.dtype != torch.bool:
            raise NotImplementedError(f"{self.name}: a bool or uint8 key mask only, not {mask.dtype}")
        # [1, rows, H, N, D] views of q, k and v, the shared [1, 1, H, N, N] bias and a bool [1, rows, 1, 1, N] key
        # mask. k10 reads strided views with a unit last stride, and it copies a mask with another (k10.py:349-370)
        return SimpleNamespace(q=band.q.unsqueeze(0), k=band.k.unsqueeze(0), v=band.v.unsqueeze(0),
                               bias=band.bias[None, None], mask=mask[None, :, None, None, :],
                               scale=band.q.shape[-1] ** -0.5)

    def call(self, p):
        return self.k10(p.q, p.k, p.v, p.bias, p.mask, p.scale, config=self.config)

    def to_ours(self, raw, p):
        return raw[0]   # k10's own output [1, rows, H, N, D]: write() copies it into out

    def record(self, p):
        """The kit's commit, the configuration, and the registers, spills and shared memory of each compiled main
        launch, which k10 reads with getattr, so a count may read None (k10.py:427-430)."""
        return dict(kit_commit=KIT_COMMIT, kit_config=";".join(f"{k}={v}" for k, v in (self.config or {}).items()),
                    kit_kernel=" | ".join(";".join(f"{k}={v}" for k, v in info.items())
                                          for info in self.kernel_info.values()))

    def launch_fields(self, launches):
        """name:count:device microseconds of each launch of k10 (NCU_KERNELS) in the profiled call."""
        parts = []
        for name in NCU_KERNELS[KIT_KERNEL]:
            mine = [value for launch, value in launches.items() if launch_matches(name, launch)]
            parts.append(f"{name}:{sum(count for count, _ in mine)}:{sum(us for _, us in mine):.1f}")
        return dict(kit_launches=";".join(parts))


class ReplicaAdapter(Adapter):
    """M1, the traffic replica of our Hopper kernel (gate 21, ``src/kernels/_triattn_sm90_cute.py``): a call moves the
    bytes of the real kernel and computes nothing, so its output is no attention. Only the stage ncu runs it. It stages
    the bias once for each operation call, keeps each band's result (``triattn_sm90.traffic_replica``) in ``calls``,
    one list for each operation call, and records the start of each tile in the first ``record_calls`` calls."""

    def __init__(self, name, order, fence, step_cycles=4483, record_calls=1):
        super().__init__()
        self.name, self.order, self.fence, self.step_cycles = name, order, fence, step_cycles
        self.fence_sem = "acq_rel"    # the fence's loads and adds (traffic_replica)
        self.record_calls, self.calls = record_calls, []

    def setup(self):
        importlib.import_module("src.kernels._triattn_sm90_cute")    # imports CuTe DSL: fails clearly without it

    def begin_call(self):
        super().begin_call()
        self.calls.append([])

    def flash(self, q, k, v, *, bias=None, key_mask=None, mask_mode, out=None, **_):
        if mask_mode != "where" or bias is None or key_mask is None or out is None:
            raise NotImplementedError(f"{self.name}: AF3's mask, the pair bias, the key mask and out")
        if (bias.shape[0] > 1 and bias.stride(0) != 0) or not bias[0].is_contiguous():
            raise NotImplementedError(f"{self.name}: one untransposed bias [H, N, N] shared by every row only")
        scale = q.shape[-1] ** -0.5
        staged = self.shared_bias(lambda b: triattn_sm90.stage_bias(b, scale), bias[0])
        order = self.order or (1, -(-q.shape[2] // triattn_sm90.SM90_QUERY_TILE))
        result = triattn_sm90.traffic_replica(q, k, v, staged, out, order=order, fence=self.fence,
                                              fence_sem=self.fence_sem,
                                              step_cycles=self.step_cycles, record=len(self.calls) <= self.record_calls)
        self.calls[-1].append(result)
        return out


class Sm90Adapter(ReplicaAdapter):
    """M2, the full kernel of our Hopper triangle attention (gate 21, ``triattn_sm90.band_attention``), in one of its
    builds: the design, or a row of the producer-speed check, whose output is no attention, with the changes of
    phase 1 of its math (``triattn_sm90.M2_CHANGES``). The stage ncu runs each row at the flash step: the adapter
    stages each operation call once (``triattn_sm90.stage_call``), with change A from the call's whole key mask
    (``call_key_mask``), gives each band its own mask (``triattn_sm90.band_mask``), and keeps each band's result in
    ``calls``, as the replica's adapter does, so its record has the replica's fields. The stage check runs the row
    ``sm90`` at the kernel level (``prepare``, ``call``), gate 21's job C4d, where each band is a call of its own."""

    required_kernel = "Attention_object_at"    # ATTENTION_KERNEL

    def __init__(self, name, order, fence, mode, changes=(), record_calls=1):
        super().__init__(name, order, fence, step_cycles=None, record_calls=record_calls)
        self.mode, self.changes, self.key_mask = mode, triattn_sm90.m2_changes(changes), None

    def call_key_mask(self, key_mask):
        self.key_mask = key_mask

    def stage(self, bias, key_mask, scale):
        """The staging of one operation call (``triattn_sm90.stage_call``) from its whole key mask."""
        if "a" in self.changes and key_mask is None:
            raise NotImplementedError(f"{self.name}: change A reads the whole key mask of each operation call")
        return triattn_sm90.stage_call(bias, scale, None if key_mask is None else key_mask.to(torch.bool),
                                       self.changes)

    def supports(self, case):
        if case.input_dtype != "bfloat16":
            return "BF16 inputs only"
        if case.head_dim != 32:
            return "head size 32 only (step 1 of gate 21)"
        return None

    def prepare(self, band, out=None):
        scale = band.q.shape[-1] ** -0.5
        call = self.shared_bias(lambda b: self.stage(b.bias, b.key_mask, scale), band)
        return SimpleNamespace(q=band.q, k=band.k, v=band.v, bias=call["staged"], scale=scale,
                               bits=triattn_sm90.band_mask(band.key_mask.bool(), call["changes"]),
                               changes=call["changes"], out=torch.empty_like(band.q) if out is None else out)

    def call(self, p):
        order = self.order or (1, -(-p.q.shape[2] // triattn_sm90.SM90_QUERY_TILE))
        triattn_sm90.band_attention(p.q, p.k, p.v, p.bias, p.bits, p.out, scale=p.scale, mask_mode="where",
                                    order=order, fence=self.fence, mode=self.mode, changes=p.changes)
        return p.out

    def flash(self, q, k, v, *, bias=None, key_mask=None, mask_mode, out=None, **_):
        if mask_mode != "where" or bias is None or key_mask is None or out is None:
            raise NotImplementedError(f"{self.name}: AF3's mask, the pair bias, the key mask and out")
        if (bias.shape[0] > 1 and bias.stride(0) != 0) or not bias[0].is_contiguous():
            raise NotImplementedError(f"{self.name}: one untransposed bias [H, N, N] shared by every row only")
        scale = q.shape[-1] ** -0.5
        call = self.shared_bias(lambda b: self.stage(b, self.key_mask, scale), bias[0])
        order = self.order or (1, -(-q.shape[2] // triattn_sm90.SM90_QUERY_TILE))
        result = triattn_sm90.band_attention(q, k, v, call["staged"],
                                             triattn_sm90.band_mask(key_mask.bool(), call["changes"]), out,
                                             scale=scale, mask_mode=mask_mode, order=order, fence=self.fence,
                                             record=len(self.calls) <= self.record_calls, mode=self.mode,
                                             changes=call["changes"])
        self.calls[-1].append(result)
        return out


def wave_skew(starts):
    """The skew of each wave in tiles: the spread of its blocks' start times over the median time of one tile.
    ``starts`` is ``[waves, blocks]`` nanoseconds, -1 where a block has no tile. A tile's time is the median gap
    between two tiles of one block. A wave with fewer than two blocks has no skew."""
    rows = [[int(x) for x in wave if int(x) >= 0] for wave in starts]
    blocks = max((len(row) for row in rows), default=0)
    gaps = [later[b] - earlier[b] for earlier, later in zip(rows, rows[1:]) for b in range(min(len(earlier),
                                                                                              len(later)))]
    tile = statistics.median(gaps) if gaps else 0
    if tile <= 0 or blocks < 2:
        return []
    return [(max(row) - min(row)) / tile for row in rows if len(row) >= 2]


def nearest_rank(values, share):
    """The nearest-rank percentile ``share`` (0 to 1) of ``values``: the smallest value with at least that share of
    the values at or below it. None without values."""
    values = sorted(values)
    if not values:
        return None
    return values[max(1, int(-(-share * len(values) // 1))) - 1]


def replica_record(adapter):
    """The record fields of a replica row: its settings, the waits that passed their budget, the fence's timeouts of
    the warm call and the measured call, and the skew of each wave of the warm call (gate 21, decision rule 3). The
    first band call with a failed wait gives its earliest failure (``triattn_sm90.replica_failures``): the wait that
    failed first, as the failures after it may follow from it."""
    warm, measured = adapter.calls[0], adapter.calls[-1]
    skews = [s for result in warm if result["starts"] is not None for s in wave_skew(result["starts"].cpu())]
    failed = [triattn_sm90.replica_failures(r["fails"], r.get("bias_slots", triattn_sm90.BIAS_SLOTS))
              for call in adapter.calls for r in call if int(r["status"].item()) and r.get("fails") is not None]
    return {"order": list(adapter.order) if adapter.order else "query tile fastest", "fence": adapter.fence,
            "fence_sem": adapter.fence_sem if adapter.fence else None,
            "step_cycles": adapter.step_cycles, "mode": getattr(adapter, "mode", None),
            # M2's switches of phase 1, and the mask path of each band call of the measured call (stop rule 14)
            "changes": list(getattr(adapter, "changes", ())),
            "mask_paths": sorted({r["mask_path"] for call in adapter.calls for r in call if "mask_path" in r}),
            "mask_path_by_launch": [r["mask_path"] for r in measured if "mask_path" in r],
            "wait_failures": sum(int(r["status"].item()) for call in adapter.calls for r in call),
            "fence_timeouts_warm": sum(int(r["timeouts"].item()) for r in warm),
            "fence_timeouts_measured": sum(int(r["timeouts"].item()) for r in measured),
            # each band launch of the measured call, so a count can be placed in a launch that ncu profiled
            "fence_timeouts_by_launch": [int(r["timeouts"].item()) for r in measured],
            "skew_waves": len(skews), "skew_tiles_p50": nearest_rank(skews, 0.5),
            "skew_tiles_p90": nearest_rank(skews, 0.9), "skew_tiles_max": max(skews, default=None),
            "first_wait_failure": next((rows[0] for rows in failed if rows), None)}


def make_adapter(name, backend="triton"):
    if name == "ours":
        return OursAdapter(backend)
    if name == "ours-copy":
        return OursCopyAdapter(backend)
    if name in GROUPS:
        return RowMajorMaskAdapter(name, backend)
    if name in TILES or name in ROWS:
        return TileAdapter(name, backend)
    if name in BIOIR_CLASSES:
        return CuteAdapter(name, *BIOIR_CLASSES[name])
    if name == "cueq":
        return CueqAdapter(name)
    if name == KIT_KERNEL:
        return KitAdapter(name)
    if name in REPLICA_ROWS:
        return ReplicaAdapter(name, *REPLICA_ROWS[name])
    if name in SM90_ROWS:
        return Sm90Adapter(name, *SM90_ROWS[name])
    raise ValueError(f"no kernel {name!r}; the kernels are {', '.join(KERNELS)}")


def kernel_order(kernels):
    """The kernels in the order that they run: as KERNELS lists them, so each partner runs before its kernel and each
    copy after its original, and BioIR's classes run last."""
    return sorted(kernels, key=lambda name: KERNELS.index(name) if name in KERNELS else len(KERNELS))


# The reference and the checks
def reference(band, rows):
    """``reference_attention`` in float32 on ``band``, ``rows`` rows at a time."""
    out = torch.empty(band.q.shape, dtype=torch.float32, device=band.q.device)
    bias = band.bias.float()[None]
    for r in range(0, band.q.shape[0], rows):
        s = slice(r, r + rows)
        out[s] = reference_attention(band.q[s].float(), band.k[s].float(), band.v[s].float(), bias=bias,
                                     key_mask=band.key_mask[s], mask_mode="where")
    return out


def reference_rows(heads, n, gib):
    """Rows per reference chunk: about five float32 ``[rows, H, N, N]`` buffers within ``gib``, 1 to 16 rows."""
    return max(1, min(16, int(gib * 2**30 // (5 * heads * n * n * 4))))


def valid_diff(y, ref, start, n_valid):
    """The largest absolute difference over the valid rows and valid query tokens, or None without a valid row."""
    rows = max(0, min(y.shape[0], n_valid - start))
    if rows == 0:
        return None
    return (y[:rows, :, :n_valid].float() - ref[:rows, :, :n_valid]).abs().max().item()


def round_order(names, rounds):
    """The kernel order of each timed round: as given, then reversed in every second round."""
    return [list(names) if r % 2 == 0 else list(reversed(names)) for r in range(rounds)]


def kernel_family(kernel, names):
    """The kernel family that the profiler record names, or ``unknown`` when it names no kernel of ``kernel``."""
    if kernel in ROWS:
        return "triton_flash_rows" if ROWS_KERNEL in names else "unknown"
    if kernel in OUR_FLASH:
        return "triton_flash" if "_flash_fwd" in names else "unknown"
    if kernel.startswith("claude-kit"):
        return "claude_kit" if any(CLAUDE_KIT_KERNEL in n for n in names) else "unknown"
    if kernel in SM90_ROWS:
        return "triattn_sm90" if any(ATTENTION_KERNEL in n for n in names) else "unknown"
    if kernel == "cueq":
        text = " ".join(n for n in names if CUEQ_KERNEL in n).lower()
        return next((family for part, family in CUEQ_FAMILIES if part in text), "unknown")
    if kernel == KIT_KERNEL:
        return "kit_k10" if any(launch_matches(K10_MAIN, n) for n in names) else "unknown"
    return "unknown"


def profile_call(fn, sync):
    """The top 5 CUDA kernel names of one call of ``fn`` by device time, its copies between host and GPU, and each
    kernel name's count of launches and device time in microseconds."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        sync()
    totals, counts, copies = {}, {}, 0
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        if event.name.startswith(("Memcpy HtoD", "Memcpy DtoH")):
            copies += 1
            continue
        totals[event.name] = totals.get(event.name, 0.0) + event.time_range.elapsed_us()
        counts[event.name] = counts.get(event.name, 0) + 1
    return ([name for name, _ in sorted(totals.items(), key=lambda kv: -kv[1])[:5]], copies,
            {name: (counts[name], totals[name]) for name in totals})


# The run
def version(package):
    """The installed version of ``package``, or of the first of a tuple of names that is installed, or ""."""
    for name in (package,) if isinstance(package, str) else package:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return ""


def versions():
    return dict({column: version(package) for column, package in PACKAGES.items()}, python=sys.version.split()[0],
                allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))


def commit():
    """``git describe`` of this checkout, as ``trimul_contraction.py`` names it."""
    return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=7"], capture_output=True, text=True,
                          cwd=SCRIPT.parent).stdout.strip() or "unknown"


def cuda_pci_bus():
    """The PCI bus of CUDA's device 0, as nvidia-smi writes it."""
    props = torch.cuda.get_device_properties(0)
    parts = [getattr(props, f"pci_{name}_id", None) for name in ("domain", "bus", "device")]
    return "" if None in parts else f"{parts[0]:08X}:{parts[1]:02X}:{parts[2]:02X}.0"


def pci_bus():
    """The card's PCI bus: the card guard's SF_CARD_BUS, else CUDA's device properties."""
    if os.environ.get("SF_CARD_BUS"):
        return os.environ["SF_CARD_BUS"]
    return cuda_pci_bus()


def provenance(args):
    major, minor = torch.cuda.get_device_capability()
    return dict(step=args.step, gpu=torch.cuda.get_device_name(), compute_capability=f"{major}.{minor}",
                pci_bus=pci_bus(), node=args.node, card=args.card, job=os.environ.get("SLURM_JOB_ID", ""),
                commit=commit(), environment=args.env, torch_cuda=torch.version.cuda or "", env_path=sys.prefix,
                **{column: version(package) for column, package in PACKAGES.items()})


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Rows:
    """The data file, written one row at a time and flushed, so that a crash keeps every row before it."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.file.flush()
        self.rows = []

    def write(self, row):
        self.writer.writerow({column: row.get(column, "") for column in COLUMNS})
        self.file.flush()
        self.rows.append(row)

    def close(self):
        self.file.close()


def _f(value, spec):
    return "" if value is None else format(value, spec)


def launch_of(kernel, level):
    """The group of ``kernel`` at ``level``, None for today's order, and its key mask's layout. A 2b kernel names its own
    group and makes the row-major mask. Any other kernel takes the mask of its level: the switch of ``src.ops.triangle``
    at the operation level, and today's bands at the kernel level (:func:`capture_bands`). Only our flash kernel takes
    a group."""
    if kernel in GROUPS:
        return GROUPS[kernel], ROW_MAJOR
    switch = triangle_ops.attention_batch_group if level == "operation" else None
    return switch if kernel in OUR_FLASH else None, BAND_COPY if switch is None else ROW_MAJOR


class Bench:
    """Runs the cases of one process. ``timer``, ``sync``, ``profile`` and ``memory`` default to CUDA's; the CPU
    tests pass their own."""

    def __init__(self, args, rows, base, adapters, *, device, backend="triton", timer=None, sync=None, profile=None,
                 memory=None, clock=time.time, padded_tokens=PADDED_TOKENS):
        self.args, self.rows, self.base, self.adapters = args, rows, base, adapters
        self.clock = clock   # epoch seconds, for the start and the end of each round
        # Real padding differs from the synthetic three-token tail.
        self.padded_tokens = padded_tokens
        self.device, self.backend = device, backend
        self.timer = timer or (lambda fn: median_ms(fn, 1, warmup=0))
        self.sync = sync or torch.cuda.synchronize
        self.profile = profile or (lambda fn: profile_call(fn, self.sync))
        self.memory = memory or cuda_peaks
        self.empty_cache = torch.cuda.empty_cache if device.type == "cuda" else (lambda: None)

    def write(self, case, adapter, **fields):
        group, mask = launch_of(adapter.name, case.level)
        row = dict(self.base, level=case.level, kernel=adapter.name, orientation=case.orientation,
                   attention_batch_group=_f(group, "d"), attention_key_mask=mask,
                   n_tokens=case.n_tokens, band_rows=case.band_rows, heads=fields.pop("heads", ""),
                   head_dim=case.head_dim, padded_tokens=self.padded_tokens,
                   middle_masked_key="" if case.middle_masked_key is None else case.middle_masked_key,
                   input_dtype=case.input_dtype, **fields)
        self.rows.write(row)
        if row.get("status") != "started":
            print(" ".join(f"{k}={row.get(k, '')}" for k in ("level", "kernel", "orientation", "n_tokens", "head_dim",
                                                               "band_rows", "status", "kernel_family", "median_ms",
                                                               "max_abs_diff_valid", "reason")), flush=True)

    def forget_biases(self):
        """Clear the bias that each adapter keeps for its operation call, so that no kernel's memory block and no
        later case holds another kernel's bias. At the kernel level, the timed calls keep their prepared inputs,
        the bias included, until the case ends."""
        for adapter in self.adapters:
            adapter.begin_call()

    def not_runnable(self, case, adapter, reason, started):
        self.write(case, adapter, status="not_runnable", reason=reason, started_utc=started)

    def timed_rounds(self, calls, reset=None):
        """``--rounds`` rounds of one timed call of each kernel, or with ``--steady-s`` those of ``steady_rounds``; a
        call that raises ends that kernel's rounds.
        ``reset``, when given, runs before each timed call, outside the timer. Returns the times of each kernel,
        the errors, and each round's start and end in epoch seconds with each kernel's position in it (from 1) and
        its window: the epoch seconds after its reset is done and after its timed call. No nvidia-smi runs between
        the calls: the merge joins the windows with the job monitor's samples."""
        if getattr(self.args, "steady_s", 0):
            return self.steady_rounds(calls, reset)
        times, errors, rounds = {name: [] for name in calls}, {}, []
        for order in round_order(list(calls), self.args.rounds):
            record = dict(start=self.clock(), positions={}, windows={})
            for name in order:
                if name in errors:
                    continue
                try:
                    if reset is not None:
                        reset()
                        self.sync()   # the timer synchronizes before its start event, so the time stays the same
                    start = self.clock()
                    times[name].append(self.timer(calls[name]))
                    record["windows"][name] = (start, self.clock())
                    record["positions"][name] = order.index(name) + 1
                except Exception as exc:
                    errors[name] = _reason(exc)
            record["end"] = self.clock()
            rounds.append(record)
        return times, errors, rounds

    def steady_rounds(self, calls, reset=None):
        """``--rounds`` rounds of each kernel alone (the step steady): in each round, in ``round_order``, each kernel
        runs its timed calls back to back until ``--steady-s`` seconds have passed since its stretch began, so the
        card's clock settles under the kernel's own power. Each call is a round of its kernel alone, with its window,
        its kernel's position in the round's order, and the start and the end of its stretch. Returns what
        ``timed_rounds`` returns."""
        times, errors, rounds = {name: [] for name in calls}, {}, []
        for order in round_order(list(calls), self.args.rounds):
            for name in order:
                if name in errors:
                    continue
                stretch, start = [], self.clock()
                try:
                    while self.clock() - start < self.args.steady_s:
                        if reset is not None:
                            reset()
                            self.sync()
                        begin = self.clock()
                        times[name].append(self.timer(calls[name]))
                        stretch.append(dict(start=start, positions={name: order.index(name) + 1},
                                            windows={name: (begin, self.clock())}))
                except Exception as exc:
                    errors[name] = _reason(exc)
                end = self.clock()
                rounds += [dict(record, end=end) for record in stretch]
        return times, errors, rounds

    def finish(self, case, results, times, errors, ours_diff, rounds=()):
        for adapter, fields in results:
            if adapter.name in errors:
                self.not_runnable(case, adapter, errors[adapter.name], fields["started_utc"])
                continue
            values = times.get(adapter.name, [])
            if values:
                # Sustained rounds contain calls of only one kernel.
                mine = [r for r in rounds if adapter.name in r["windows"]]
                windows = [r["windows"][adapter.name] for r in mine]
                fields.update(rounds=len(values), median_ms=f"{statistics.median(values):.4f}",
                              min_ms=f"{min(values):.4f}", max_ms=f"{max(values):.4f}",
                              round_ms=";".join(f"{v:.4f}" for v in values),
                              round_position=";".join(str(r["positions"][adapter.name]) for r in mine),
                              round_start_s=";".join(f"{r['start']:.3f}" for r in mine),
                              round_end_s=";".join(f"{r['end']:.3f}" for r in mine),
                              window_start_s=";".join(f"{w[0]:.3f}" for w in windows),
                              window_end_s=";".join(f"{w[1]:.3f}" for w in windows))
            self.write(case, adapter, status="ok", max_abs_diff_ours=_f(ours_diff, ".3e"), **fields)

    def kernel_case(self, case, band, ref):
        """One kernel-level case on a captured band, every kernel, then the timed rounds."""
        started = utc_now()
        n_valid = case.n_tokens - self.padded_tokens
        results, calls, ours_diff = [], {}, None
        firsts, needed = {}, {KERNEL_PARTNERS.get(a.name) for a in self.adapters}   # first outputs of partners
        for adapter in self.adapters:
            why = adapter.supports(case)
            if why:
                self.write(case, adapter, status="not_supported", reason=why, started_utc=started)
                continue
            self.write(case, adapter, status="started", started_utc=started)
            try:
                adapter.begin_call()
                p = adapter.prepare(band)
                first = adapter.to_ours(adapter.call(p), p).clone()
                self.sync()
                again = adapter.to_ours(adapter.call(p), p)
                self.sync()
                same = torch.equal(first, again)
                diff = valid_diff(first, ref, band.start, n_valid)
                finite = bool(torch.isfinite(first).all())
                allocated, reserved = self.memory(lambda a=adapter, p=p: a.call(p), self.sync)
                names, copies, launches = self.profile(lambda a=adapter, p=p: a.call(p))
                require_kernel(adapter, names)
                partner = KERNEL_PARTNERS.get(adapter.name) if KERNEL_PARTNERS.get(adapter.name) in firsts else ""
                same_partner = torch.equal(first, firsts[partner]) if partner else ""
                if adapter.name in needed:
                    firsts[adapter.name] = first
                del first, again
            except Exception as exc:
                self.not_runnable(case, adapter, _reason(exc), started)
                continue
            if adapter.name == "ours":
                ours_diff = diff
            family = kernel_family(adapter.name, names)
            results.append((adapter, dict(
                adapter_fields(adapter.record(p), family), **adapter.launch_fields(launches), kernel_family=family,
                bias_dtype_at_kernel=adapter.bias_dtype(p),
                heads=band.q.shape[1], max_abs_diff_valid=_f(diff, ".3e"), padded_rows_finite=finite,
                same_bits_twice=same, host_device_copies=copies, kernel_names="; ".join(n[:160] for n in names),
                allocated_peak_gib=_f(allocated, ".3f"), reserved_peak_gib=_f(reserved, ".3f"),
                started_utc=started, bits_partner=partner, same_bits_as_partner=same_partner)))
            calls[adapter.name] = lambda a=adapter, p=p: a.call(p)
        del firsts
        times, errors, rounds = self.timed_rounds(calls) if case.timed else ({}, {}, [])
        self.finish(case, results, times, errors, ours_diff, rounds)
        self.forget_biases()

    def operation_case(self, case, scope, act, pair_mask):
        """One operation-level case: the whole triangle attention of one node with each kernel at the flash step.
        The operation adds into the grid in place, so every call runs on ``work``, which ``reset`` sets back to
        ``act`` before the call and outside the timed, measured and profiled calls. ``act`` stays as it was. The
        bit check keeps the first call's output on the host and reads the grid in row chunks, so the case holds
        two grids on the device at most: at 8064 tokens and head size 32, a third grid does not fit beside them.
        The host copy of a bits partner stays until the case ends, so the case holds two host grids at most."""
        started = utc_now()
        policy = FastPolicy(backend=self.backend, dtype=act.dtype, band_rows=case.band_rows)
        transpose = case.node == "ending"
        work = act.clone()

        def reset():
            work.copy_(act)

        def run(adapter, x, flash=None):
            operation_call(adapter, scope, x, pair_mask, transpose=transpose, policy=policy, flash=flash)

        results, calls = [], {}
        kept, needed = {}, {OPERATION_PARTNERS.get(a.name) for a in self.adapters}   # host grids of partners
        for adapter in self.adapters:
            self.write(case, adapter, status="started", started_utc=started)
            first = None
            try:
                reset()
                run(adapter, work)
                self.sync()
                reset()
                self.forget_biases()
                allocated, reserved = self.memory(lambda a=adapter: run(a, work), self.sync)
                reset()
                names, copies, launches = self.profile(lambda a=adapter: run(a, work))
                require_kernel(adapter, names)
                reset()
                run(adapter, work)
                self.sync()
                finite = all_finite(work, case.band_rows)
                first = host_copy(work)   # after the profiled call, so the record counts none of its copies
                reset()
                run(adapter, work)
                self.sync()
                same = equal_to_host(work, first, case.band_rows)
                partner = OPERATION_PARTNERS.get(adapter.name) if OPERATION_PARTNERS.get(adapter.name) in kept else ""
                same_partner = torch.equal(first, kept[partner]) if partner else ""
                if adapter.name in needed:
                    kept[adapter.name] = first
            except Exception as exc:
                self.not_runnable(case, adapter, _reason(exc), started)
                continue
            finally:
                first = None   # 15.5 GiB of host memory at 8064 tokens and head size 32
            flash_diff, diffs = None, []
            if adapter.name != "ours":
                try:   # a failure of the check leaves the kernel's row as it is
                    reset()
                    run(adapter, work, checked_flash(adapter.operation_flash, diffs))
                    self.sync()
                    flash_diff = torch.stack(diffs).max().item() if diffs else None   # NaN stays NaN
                except Exception as exc:
                    print(f"WARN: the flash check of {adapter.name} at {case.orientation} N={case.n_tokens} head "
                          f"{case.head_dim} failed: {_reason(exc)}", flush=True)
                del diffs
            # the original flash step reads the bias in the grid's dtype (src/ops/triangle.py:145,186)
            bias_dtype = getattr(adapter, "last_bias_dtype", str(act.dtype).removeprefix("torch."))
            family = kernel_family(adapter.name, names)
            results.append((adapter, dict(
                adapter_fields(getattr(adapter, "last_record", {}), family), **adapter.launch_fields(launches),
                kernel_family=family,
                bias_dtype_at_kernel=bias_dtype,
                heads=scope.get("q_projection", "weights").shape[0], padded_rows_finite=finite, same_bits_twice=same,
                max_abs_diff_flash_ours=_f(flash_diff, ".3e"), host_device_copies=copies, kernel_names="; ".join(n[:160] for n in names),
                allocated_peak_gib=_f(allocated, ".3f"), reserved_peak_gib=_f(reserved, ".3f"),
                started_utc=started, bits_partner=partner, same_bits_as_partner=same_partner)))
            calls[adapter.name] = lambda a=adapter: run(a, work)
        kept.clear()
        times, errors, rounds = self.timed_rounds(calls, reset) if case.timed else ({}, {}, [])
        self.finish(case, results, times, errors, None, rounds)
        self.forget_biases()



def adapter_fields(record, family):
    """An adapter's own fields of a row (Adapter.record). A record that names the family that the library selected
    gets family_mismatch: True when the profiler's kernel_family (CUEQ_FAMILIES) differs, so the row keeps both."""
    if "selected_family" not in record:
        return dict(record)
    return dict(record, family_mismatch=record["selected_family"] != family)


def require_kernel(adapter, names):
    """Raise when the profiled call of ``adapter`` ran none of the kernels that it must run: a ClaudeKit row whose
    kernels hold no ``triangle_attention_kernel`` ran some other kernel. A k10 row needs a launch named ``_fwd`` as a
    whole name (``required_whole``)."""
    holds = launch_matches if adapter.required_whole else (lambda part, name: part in name)
    if adapter.required_kernel and not any(holds(adapter.required_kernel, name) for name in names):
        which = "ClaudeKit" if adapter.name.startswith("claude-kit") else adapter.name
        raise RuntimeError(f"no {which} kernel ran: the profiled kernels hold no {adapter.required_kernel}: "
                           + "; ".join(n[:80] for n in names))


def cuda_peaks(fn, sync):
    """The allocated and reserved peaks of one call of ``fn``, in GiB, after the cache of the kernel before it is
    emptied, so that its reserved peak does not carry over."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    sync()
    return torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30


def host_copy(x):
    """A copy of ``x`` in host memory. On a CPU device ``.cpu()`` would return ``x`` itself."""
    return x.to("cpu", copy=True)


def all_finite(x, rows):
    """Whether every value of ``x`` is finite, ``rows`` rows at a time. ``torch.isfinite`` of a whole grid makes a
    full-size ``abs`` and three full-size bools."""
    return all(bool(torch.isfinite(x[r0:r0 + rows]).all()) for r0 in range(0, x.shape[0], rows))


def equal_to_host(x, host, rows):
    """``torch.equal(x, host)`` on the device of ``x``, ``rows`` rows of ``host`` at a time, so that no third grid
    and no full-size bool is made there."""
    return x.shape == host.shape and all(torch.equal(x[r0:r0 + rows], host[r0:r0 + rows].to(x.device))
                                         for r0 in range(0, x.shape[0], rows))


def layer_scope(params, head_dim, device):
    """The ``pair_attention1`` weights of layer 0 for ``head_dim``, on ``device``, and the pair channels."""
    scope, channels = LAYERS[head_dim]
    sub = f"{scope}/pair_attention1/"
    tree = {name: {leaf: t.to(device) for leaf, t in leaves.items()}
            for name, leaves in params.tree.items() if name.startswith(sub)}
    return ParamScope(OfficialParams(tree, params.identifier), scope, layer=0).child("pair_attention1"), channels


def pair_grid(n, channels, device, dtype=torch.bfloat16, seed=0):
    """A seeded random pair grid ``[N, N, C]`` and its pair mask, which masks the last PADDED_TOKENS tokens."""
    generator = torch.Generator(device=device).manual_seed(seed)
    act = torch.randn(n, n, channels, generator=generator, device=device, dtype=dtype)
    tokens = (torch.arange(n, device=device) < n - PADDED_TOKENS).float()
    return act, tokens[:, None] * tokens[None, :]


def capture_bands(scope, act, pair_mask, *, transpose, backend, valid=None):
    """The flash step's inputs of the first and the last band of one operation call, as copies in our layout. ``valid``
    is the count of the rows that hold a real token, and the last band taken is then the last one that holds a valid
    row (:func:`band_starts`). It must be the count that :func:`plan` took, or a case names no captured band."""
    n = act.shape[0]
    wanted = {start: name for name, start in band_starts(n, valid).items()}
    bands, starts = {}, iter(range(0, n, BAND_ROWS))

    def record(q, k, v, *, bias, key_mask, out, **_):
        start = next(starts)
        if start in wanted:
            copy = [t.clone(memory_format=torch.contiguous_format) for t in (q, k, v)]
            bands[wanted[start]] = Band(*copy, bias[0], key_mask.clone(), start)
        return out.zero_()

    # today's mask, so that the kernel level keeps its bands whatever the default of the operation level
    with launch_switch(None), flash_step(record):
        ft._grid_self_attention(scope, act.clone(), pair_mask, transpose=transpose,
                                policy=FastPolicy(backend=backend, dtype=act.dtype, band_rows=BAND_ROWS))
    return bands


def synthetic_band(n, head_dim, device, rows=BAND_ROWS, heads=HEADS, seed=0):
    """A random BF16 band with the key mask of the run's valid rows, for the pre-check and the CUDA tests."""
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = min(rows, n)

    def r(*shape):
        return torch.randn(*shape, generator=generator, device=device, dtype=torch.bfloat16)

    key_mask = (torch.arange(n, device=device) < n - PADDED_TOKENS).expand(rows, n).clone()
    return Band(r(rows, heads, n, head_dim), r(rows, heads, n, head_dim), r(rows, heads, n, head_dim),
                r(heads, n, n), key_mask, 0)


def warm_up(adapters, seconds, device, *, sync, clock=time.monotonic, band=None):
    """Kernel-level calls of claude-kit, else of ours, for ``seconds`` before the first timed
    case, so that the card is warm (gate 14's Harness: one minute of 0.2.0's kernel). A kernel whose call raises
    gives its place to the next one with a WARN line, and its cases record the error as not_runnable. Returns the
    kernel's name and the count of calls, or ``(None, 0)`` when no kernel warmed the card."""
    by_name = {adapter.name: adapter for adapter in adapters}
    if seconds <= 0:
        return None, 0
    for adapter in filter(None, (by_name.get(name) for name in ("claude-kit", "ours"))):
        band = band if band is not None else synthetic_band(4096, 32, device)
        calls = 0
        try:
            adapter.begin_call()
            p, start = adapter.prepare(band), clock()
            while clock() - start < seconds:
                adapter.call(p)
                sync()
                calls += 1
        except Exception as exc:
            print(f"WARN: the warm-up call of {adapter.name} failed after {calls} calls: {_reason(exc)}", flush=True)
            continue
        finally:
            p = None
            adapter.begin_call()
        return adapter.name, calls
    return None, 0


def setup_adapters(kernels, crashed, make=make_adapter):
    """The adapters of the kernels that passed the pre-check and imported, and the reason of each other kernel."""
    adapters, failed = [], dict(crashed)
    for name in kernels:
        if name in crashed:
            continue
        adapter = make(name)
        try:
            adapter.setup()
        except Exception as exc:
            failed[name] = _reason(exc)
            continue
        adapters.append(adapter)
    return adapters, failed


def natural_padding_metrics(capture, adapter, *, policy, sync):
    """Compare valid outputs in bands without asserting shape-dependent bit identity."""
    if not capture.natural:
        raise CaptureError("padding comparison requires a natural capture")
    scope, natural, mask = capture.operation_inputs()
    if natural.data_ptr() == capture.act.data_ptr():
        natural = natural.clone()
    padded = capture.act.clone()
    operation_call(adapter, scope, padded, capture.pair_mask,
                   transpose=capture.node == "ending", policy=policy)
    operation_call(adapter, scope, natural, mask, transpose=capture.node == "ending", policy=policy)
    sync()
    n = capture.tokens
    maximum, sum_squares, valid_scalars = 0.0, 0.0, 0
    for start in range(0, n, BAND_ROWS):
        stop = min(start + BAND_ROWS, n)
        difference = natural[start:stop].float() - padded[start:stop, :n].float()
        difference = difference[mask[start:stop].to(torch.bool)]
        if not difference.numel():
            continue
        if not bool(torch.isfinite(difference).all()):
            raise CaptureError("natural versus padded comparison contains nonfinite valid outputs")
        maximum = max(maximum, float(difference.abs().max()))
        sum_squares += float(difference.double().square().sum())
        valid_scalars += difference.numel()
    if not valid_scalars:
        raise CaptureError("natural padding comparison has no valid pair-mask outputs")
    return dict(padding_max_abs_diff=maximum, padding_rms_diff=math.sqrt(sum_squares / valid_scalars))


def natural_padding_difference(capture, adapter, *, policy, sync):
    """Maximum valid output difference, retained for existing Python callers."""
    return natural_padding_metrics(capture, adapter, policy=policy, sync=sync)["padding_max_abs_diff"]


def padding_record(capture, adapter, *, policy, sync, atol=None):
    metrics = natural_padding_metrics(capture, adapter, policy=policy, sync=sync)
    # An arbitrary absolute tolerance is diagnostic, not a calibrated transform floor.
    status = "unassessed" if atol is None else "diagnostic"
    return dict(metrics, padding_reference_kernel=adapter.name, padding_atol="" if atol is None else atol,
                padding_status=status)


def memory_stop(bench, capture, limit=REAL_MEMORY_GIB):
    """Leave room for the accuracy reference before constructing another node's work grid."""
    if capture is None or bench.device.type != "cuda":
        return
    allocated = torch.cuda.max_memory_allocated(bench.device) / 2**30
    if allocated > limit:
        raise CaptureError(f"the timing phase of {capture.target} holds {allocated:.1f} GiB, above {limit:g} GiB")


def run_cases(args, bench, failed, params, crashed_at=None, capture=None):
    """Every case of the plan, a head size and a length at a time: the kernel level on the bands of each node, then
    the operation level. A kernel of ``failed`` gets a not_runnable row for each case. A kernel of ``crashed_at``,
    (kernel, length) -> reason (precheck_lengths), gets one for each case at that length, which runs without it.
    ``capture``, a RealCapture of the step real, gives the scope and the pair grid in place of layer_scope and
    pair_grid, so the two values that a real example changes are the layer scope and the grid, and every call below
    them is the bench as it stands."""
    cases = plan(args)
    valid = real_valid(args)   # the count that plan took, so that the captured bands are the cases' own bands
    crashed_at = {key: why for key, why in (crashed_at or {}).items() if key[0] not in failed}
    for case in cases:
        for name, reason in [*failed.items(), *((name, why) for (name, n), why in crashed_at.items()
                                                 if n == case.n_tokens)]:
            bench.write(case, SimpleNamespace(name=name), status="not_runnable", reason=reason, started_utc=utc_now())
    groups = {}
    for case in cases:
        groups.setdefault((case.head_dim, case.n_tokens), []).append(case)
    everyone = bench.adapters
    for (head_dim, n), group in groups.items():
        bench.adapters = [adapter for adapter in everyone if (adapter.name, n) not in crashed_at]
        if capture is None:
            scope, channels = layer_scope(params, head_dim, bench.device)
            act, pair_mask = pair_grid(n, channels, bench.device)
        else:
            if n != capture.operation_n:
                raise CaptureError(f"the plan of the step real holds {n} tokens, not the capture's "
                                   f"{capture.run_bucket}")
            scope, act, pair_mask = capture.operation_inputs()
        for node in ORIENTATIONS:
            mine = [case for case in group if case.level == "kernel" and case.node == node]
            if not mine:
                continue
            bands = capture_bands(scope, act, pair_mask, transpose=node == "ending", backend=bench.backend,
                                  valid=valid)
            refs = {}
            for case in mine:
                band = bands[case.band]
                if case.middle_masked_key is not None:
                    band = band.masking(case.middle_masked_key)
                key = (case.band, case.middle_masked_key)
                if key not in refs:   # float32 inputs hold the same values, so they share the BF16 case's reference
                    refs[key] = reference(band, reference_rows(band.q.shape[1], n, args.reference_gib))
                if case.input_dtype == "float32":
                    band = band.to(torch.float32)
                bench.kernel_case(case, band, refs[key])
            del bands, refs
            bench.empty_cache()
        for case in group:
            if case.level == "operation":
                memory_stop(bench, capture)   # Check before allocating the node's working copy.
                bench.operation_case(case, scope, act, pair_mask)
        del act, pair_mask
        bench.empty_cache()
    bench.adapters = everyone


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False   # the reference multiplies in full float32
    device = torch.device("cuda", torch.cuda.current_device())
    base = provenance(args)
    print("== provenance " + json.dumps(dict(base, host=socket.gethostname(),
                                             allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))), flush=True)
    kernels = kernel_order(args.kernels)   # partners first, BioIR's classes last
    each = [name for name in kernels if name in PRECHECK_EACH_LENGTH] if args.precheck else []
    crashed = precheck_kernels(args, [name for name in kernels if name not in each]) if args.precheck else {}
    crashed_at = {(name, n): why for name in each for n, why in precheck_lengths(args, name).items()}
    adapters, failed = setup_adapters(kernels, crashed)
    if args.warmup_s > 0:
        start = time.monotonic()
        name, calls = warm_up(adapters, args.warmup_s, device, sync=torch.cuda.synchronize)
        print(f"== warm-up: {calls} kernel-level calls of {name} at 4096 tokens, head 32, in "
              f"{time.monotonic() - start:.1f} s", flush=True)
    capture = None
    if args.step == "real":   # the real pair activation, after the warm-up and before any timed case
        try:
            capture = capture_real(args.real_target, device, natural=args.real_size == "natural",
                                   node=args.real_node or "starting", passes=args.capture_pass,
                                   layer=args.capture_layer)
        except CaptureError as error:
            print(f"FAIL: {error}", flush=True)
            return 1
        base.update(capture_provenance(capture))
    if capture and capture.natural:
        reference_adapter = next((adapter for adapter in adapters if adapter.name == "ours"), None)
        if reference_adapter is None:
            print("FAIL: natural padding comparison requires the runnable ours reference", flush=True)
            return 1
        try:
            base.update(padding_record(capture, reference_adapter,
                                      policy=FastPolicy(backend="triton", dtype=capture.act.dtype, band_rows=BAND_ROWS),
                                      sync=torch.cuda.synchronize, atol=args.natural_padding_atol))
        except CaptureError as error:
            print(f"FAIL: {error}", flush=True)
            return 1
    rows = Rows(args.out)
    bench = Bench(args, rows, base, adapters, device=device,
                  padded_tokens=capture.operation_n - capture.tokens if capture else PADDED_TOKENS)
    try:
        # Real captures already own their layer weights.
        run_cases(args, bench, failed, None if capture else random_official_params(seed=0), crashed_at, capture)
    except CaptureError as error:   # Preserve already written records on capture failure.
        rows.close()
        print(f"FAIL: {error}", flush=True)
        return 1
    rows.close()
    print(f"wrote {len(rows.rows)} rows to {args.out}")
    return 0


# The pre-check: each kernel's first call in a child process, so that a native crash leaves the timed process alive.
# k10's runs at every length of the plan, each length in a child of its own (gate 39, B8): a sticky CUDA error at one
# length then costs k10's rows at that length only.
PRECHECK_EACH_LENGTH = (KIT_KERNEL,)
STICKY_EXIT = 3   # precheck_main's exit after a sticky CUDA error
# Shared child-process budget, distinct from a memory ceiling.
PRECHECK_BUDGET_S = 300


def precheck_command(args, kernel, n=None, levels=()):
    """The child's command: the first calls of ``kernel`` at ``n`` tokens, by default the run's smallest length, at
    ``levels``, by default both."""
    return [sys.executable, str(SCRIPT), "precheck", "--kernel", kernel, "--n", str(min(args.shapes) if n is None else n),
            "--head-dims", ",".join(map(str, args.head_dims)), *(["--levels", ",".join(levels)] if levels else []),
            *(["--real-target", args.real_target] if getattr(args, "real_target", None) else [])]


def signal_name(number):
    try:
        return signal.Signals(number).name
    except ValueError:
        return str(number)


def precheck_child(cmd, label, timeout):
    """None, or why the child process of ``cmd`` crashed: no exit within ``timeout`` s, a signal, a sticky CUDA error
    (STICKY_EXIT, a class of its own), or another exit above 0."""
    print(f"== pre-check of {label}: {' '.join(cmd)}", flush=True)
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"   {label}: crashed: no exit within {timeout} s", flush=True)
        return f"crashed: no exit within {timeout} s"
    for line in (done.stdout + done.stderr).splitlines()[-20:]:
        print(f"   {label}: {line}", flush=True)
    if done.returncode < 0:
        return f"crashed: signal {signal_name(-done.returncode)}"
    if done.returncode == STICKY_EXIT:
        return f"crashed: a sticky CUDA error (exit {STICKY_EXIT})"
    return f"crashed: exit {done.returncode}" if done.returncode > 0 else None


def precheck_kernels(args, kernels, command=precheck_command):
    """The kernels whose first call crashed its child process, with the reason. A Python exception in the child is
    no crash: the child prints it and exits 0, and the timed process records it in its own rows."""
    crashed = {}
    for name in kernels:
        why = precheck_child(command(args, name), name, args.precheck_timeout)
        if why:
            crashed[name] = why
    return crashed


def planned_lengths(args):
    """Each length of the plan, in the order that it runs, with the levels that the plan runs there."""
    found = {}
    for case in plan(args):
        found.setdefault(case.n_tokens, set()).add(case.level)
    return {n: tuple(level for level in LEVELS if level in levels) for n, levels in found.items()}


def precheck_lengths(args, kernel, command=precheck_command, clock=time.monotonic):
    """The lengths at which the first calls of ``kernel`` crashed their child, with the reason: one child for each
    length of the plan, at the levels that the plan runs there. All the children share ``--precheck-budget`` seconds,
    so a slow child cannot pass the job's time limit: once it is spent, or once a child reaches its time limit, each
    later length is not pre-checked, and the kernel's rows there are not_runnable."""
    crashed, start, stop = {}, clock(), None
    for n, levels in planned_lengths(args).items():
        left = int(args.precheck_budget - (clock() - start))
        if stop is None and left < 1:
            stop = f"the pre-check's budget of {args.precheck_budget} s ran out"
        if stop is not None:
            crashed[n] = f"not pre-checked: {stop} before {n} tokens"
            continue
        why = precheck_child(command(args, kernel, n, levels), f"{kernel} at {n} tokens",
                             min(args.precheck_timeout, left))
        if why:
            crashed[n] = f"{why} in the pre-check at {n} tokens"
            if why.startswith("crashed: no exit within"):   # a time limit, never an out-of-memory error
                stop = f"the pre-check at {n} tokens reached its time limit"
    return crashed


def precheck_main(argv, *, make=make_adapter, device=None, backend="triton", sync=None, params=None):
    """Precheck each supported case twice on the same prepared inputs, including masked tail rows.

    Operation inputs reset before both calls. Injectable execution hooks allow CPU regression tests.
    """
    ap = argparse.ArgumentParser(prog="triattn_bench.py precheck", allow_abbrev=False,
                                 description="two same-input calls of a kernel")
    ap.add_argument("--kernel", required=True, choices=KERNELS)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--head-dims", default="32")
    ap.add_argument("--levels", default=",".join(LEVELS), help="kernel, operation or both, separated by commas")
    ap.add_argument("--real-target", choices=tuple(REAL_TARGETS))
    args = ap.parse_args(argv)
    levels = args.levels.split(",")
    if not levels or set(levels) - set(LEVELS):
        ap.error(f"--levels is kernel, operation or both, not {args.levels}")
    adapter = make(args.kernel)
    try:
        adapter.setup()
    except Exception as exc:
        print(json.dumps(dict(kernel=args.kernel, status="not_runnable", reason=_reason(exc))), flush=True)
        return 0
    device = device or torch.device("cuda", torch.cuda.current_device())
    sync = sync or torch.cuda.synchronize
    capture = capture_real(args.real_target, device) if args.real_target else None
    if capture and (args.n != capture.run_bucket or args.head_dims != "32"):
        ap.error("real precheck requires its pinned bucket and head size 32")
    params = random_official_params(seed=0) if params is None and capture is None else params

    def inputs(head_dim):
        if capture:
            return capture.scope, capture.act, capture.pair_mask
        scope, channels = layer_scope(params, head_dim, device)
        act, pair_mask = pair_grid(args.n, channels, device)
        return scope, act, pair_mask

    def report(fn, **where):
        try:
            fn()
            sync()
            result = dict(status="ok")
        except Exception as exc:
            result = dict(status="not_runnable", reason=_reason(exc))
            try:
                sync()
            except Exception as again:
                # A sticky CUDA error, such as an illegal address, breaks the context. The exit marks a crash.
                print(json.dumps(dict(kernel=args.kernel, n_tokens=args.n, **where, status="crashed",
                                      reason=result["reason"], sync=_reason(again))), flush=True)
                os._exit(3)
        print(json.dumps(dict(kernel=args.kernel, n_tokens=args.n, **where, **result)), flush=True)

    def kernel_level(case, band):
        if case.middle_masked_key is not None:
            band = band.masking(case.middle_masked_key)
        if case.input_dtype == "float32":
            band = band.to(torch.float32)
        adapter.begin_call()
        p = adapter.prepare(band)
        adapter.call(p)
        sync()
        adapter.call(p)

    def operation_level(head_dim, node):
        scope, act, pair_mask = inputs(head_dim)
        policy = FastPolicy(backend=backend, dtype=act.dtype, band_rows=BAND_ROWS)
        work = act.clone()
        for _ in range(2):
            work.copy_(act)
            operation_call(adapter, scope, work, pair_mask, transpose=node == "ending", policy=policy)
            sync()

    for head_dim in (int(d) for d in args.head_dims.split(",")):
        if "kernel" in levels:   # the first band and the last, a tail band such as 105 rows at 1001, of each node
            scope, act, pair_mask = inputs(head_dim)
            cases = plan(SimpleNamespace(head_dims=(head_dim,), shapes=(args.n,), operation_shapes=(),
                                         accuracy_only=(args.n,), levels=("kernel",), real_target=args.real_target))
            for node in ORIENTATIONS:
                bands = capture_bands(scope, act, pair_mask, transpose=node == "ending", backend=backend,
                                      valid=capture.tokens if capture else None)
                for case in (case for case in cases if case.node == node and adapter.supports(case) is None):
                    report(lambda: kernel_level(case, bands[case.band]), level="kernel", orientation=case.orientation,
                           head_dim=head_dim, band_rows=case.band_rows, middle_masked_key=case.middle_masked_key,
                           input_dtype=case.input_dtype)
                del bands
            del act, pair_mask
        if "operation" in levels:
            for node in ORIENTATIONS:
                report(lambda: operation_level(head_dim, node), level="operation", orientation=node,
                       head_dim=head_dim)
    return 0


# ncu: one operation call of our kernel inside an NVTX range, for Nsight Compute (triattn_job.sh, stage ncu).
# NVTX names nested push-pop ranges with a slash.
NCU_RANGES = ("measured", "attn_start")
NCU_FILTER = "/".join(NCU_RANGES) + "/"
# The launches of one operation call of the starting node, by kernel: launch name -> (least, most) launches for each
# band. A name matches a launch whose name holds it as a whole identifier, so a C++ template name such as
# ``void ns::triangle_attention_kernel<Traits<0>>(Params)`` matches ``triangle_attention_kernel``. The bias projection
# adds one launch of _ln_linear_kernel, and every kernel shares the projection and the gated projection of each band
# (``src/ops/triangle.py:89-93,151,173,186,189``).
NCU_COMMON = {"_ln_linear_kernel": (1, 1), "_gated_projection_kernel": (1, 1)}
# M1, the traffic replica of our Hopper kernel (gate 21, "Harness"): each row's order (sr, sq), None for query tile
# fastest, and whether the wave fence runs. CuTe DSL names a kernel by its module, class and arguments, so a launch of
# the replica is found by a part of its name (NCU_NAME_PARTS). The rehearsal checks the part on a real page. Its
# consumers spin ClaudeKit's measured key step, in SM cycles (gate 21, "Settings").
REPLICA_ROWS = {"sm90-wait": ((19, 6), True), "sm90-wait-qtfast": (None, False),
                "sm90-wait-nofence": ((19, 6), False), "sm90-wait-14x8": ((14, 8), True)}
REPLICA_KERNEL = "Replica_object_at"
# M2, the full kernel (gate 21, B5b and B5c): each row's order, whether the wave fence runs, its build
# (triattn_sm90.M2_MODES) and its changes of phase 1 of M2's math (triattn_sm90.M2_CHANGES). "sm90" is M2 as designed.
# "sm90-feed" and "sm90-math" are the rows of the producer-speed check (decision rule 8): every copy without the math,
# and the math without the copies after the first tile, with the fence off. The rows of phase 1 (decision rule 10)
# run each change alone, F, A and B1 together, those with the tile of 8 ones, and the feed build with change F's
# loaders. The rows of phase 2 (decision rule 11) run phase 1's decision row with W, PV and H, alone and together,
# and the speed check's rows of the last: its math build, and the feed build with change F's loaders and change H's
# ring. Phase 3 (decision rule 12) adds the math build of sm90-fab1-n8-pv, the kept build, for rule 8, and change PF on
# the kept build with its math build. CuTe DSL names M2's kernel after its class, as it names the replica's
_FAB1_N8 = ("f", "a", "b1", "n8")
SM90_ROWS = {"sm90": ((14, 8), True, "design", ()), "sm90-feed": ((14, 8), True, "feed", ()),
             "sm90-math": ((14, 8), False, "math", ()),
             "sm90-f": ((14, 8), True, "design", ("f",)), "sm90-a": ((14, 8), True, "design", ("a",)),
             "sm90-b1": ((14, 8), True, "design", ("b1",)), "sm90-fab1": ((14, 8), True, "design", ("f", "a", "b1")),
             "sm90-fab1-n8": ((14, 8), True, "design", _FAB1_N8),
             "sm90-feed-f": ((14, 8), True, "feed", ("f",)),
             "sm90-fab1-n8-w": ((14, 8), True, "design", (*_FAB1_N8, "w")),
             "sm90-fab1-n8-pv": ((14, 8), True, "design", (*_FAB1_N8, "pv")),
             "sm90-fab1-n8-pv-o11x10": ((11, 10), True, "design", (*_FAB1_N8, "pv")),
             "sm90-fab1-n8-pv-d35": ((14, 8), True, "design", (*_FAB1_N8, "pv", "d35")),
             "sm90-fab1-n8-pv-d35-fd": ((14, 8), True, "design", (*_FAB1_N8, "pv", "d35", "fd")),
             "sm90-fab1-n8-pv-rm": ((14, 8), True, "design", (*_FAB1_N8, "pv", "rm")),
             "sm90-fab1-n8-pv-fd": ((14, 8), True, "design", (*_FAB1_N8, "pv", "fd")),
             "sm90-fab1-n8-pv-tl": ((14, 8), True, "design", (*_FAB1_N8, "pv", "tl")),
             "sm90-fab1-n8-h": ((14, 8), True, "design", (*_FAB1_N8, "h")),
             "sm90-fab1-n8-wpvh": ((14, 8), True, "design", (*_FAB1_N8, "w", "pv", "h")),
             "sm90-math-fab1-n8-wpvh": ((14, 8), False, "math", (*_FAB1_N8, "w", "pv", "h")),
             "sm90-feed-fh": ((14, 8), True, "feed", ("f", "h")),
             "sm90-math-fab1-n8-pv": ((14, 8), False, "math", (*_FAB1_N8, "pv")),
             "sm90-fab1-n8-pv-pf": ((14, 8), True, "design", (*_FAB1_N8, "pv", "pf")),
             "sm90-math-fab1-n8-pv-pf": ((14, 8), False, "math", (*_FAB1_N8, "pv", "pf"))}
ATTENTION_KERNEL = "Attention_object_at"
# cueq's forward kernels hold CUEQ_KERNEL inside a longer name in three of its four families (CUEQ_FAMILIES), such as
# native_sm80_fprop_fmha_fp32_ffma_64x32x32, so the check finds them by a part of the name too
NCU_NAME_PARTS = {REPLICA_KERNEL, ATTENTION_KERNEL, CUEQ_KERNEL}
REPLICA_STEP_CYCLES = {4096: 4483, 8064: 4458}
NCU_KERNELS = {
    "ours": {"_flash_fwd": (1, 1)},
    **{row: {ROWS_KERNEL: (1, 1)} for row in ROWS},   # gate 39's variants, each in our environment
    **{row: {REPLICA_KERNEL: (1, 1)} for row in REPLICA_ROWS},
    **{row: {ATTENTION_KERNEL: (1, 1)} for row in SM90_ROWS},
    # ClaudeKit stages the key lengths and the bias, then runs its kernel, on every call (the wheel's
    # kit/stage_bias.cu and kernel.cu)
    "claude-kit": {"stage_length_kernel": (1, 1), "stage_bias_kernel": (1, 1), CLAUDE_KIT_KERNEL: (1, 1)},
    # k10 (gate 39, B8) builds its mask tables, stages the bias and runs its kernel in every band call (the kit's
    # masking.py:83-89, k10.py:398,413), in our environment
    KIT_KERNEL: {"_orpat_kernel": (1, 1), "_rowinfo_kernel": (1, 1), "_bias_prep": (1, 1), K10_MAIN: (1, 1)},
    # cueq (gate 39, decision 46 a): one forward kernel of cuEquivariance's operator in every band call, in the outside
    # environment. The adapter's copies of the key mask and the output add PyTorch's launches, which the check allows
    "cueq": {CUEQ_KERNEL: (1, 1)},
}
# The main launch of each kernel: the launch that ncu's kernel filter keeps when the stage ncu profiles a few launches
# only (triattn_job.sh, TRIATTN_NCU_LAUNCHES, gate 17's route b). k10 has two, its bias staging and its kernel, and
# the filter keeps the first half of the count of each
NCU_MAIN = {"ours": "_flash_fwd", "claude-kit": CLAUDE_KIT_KERNEL, **dict.fromkeys(REPLICA_ROWS, REPLICA_KERNEL),
            **dict.fromkeys(SM90_ROWS, ATTENTION_KERNEL), **dict.fromkeys(ROWS, ROWS_KERNEL),
            KIT_KERNEL: ("_bias_prep", K10_MAIN), "cueq": CUEQ_KERNEL}
# The kernels whose registers the profiled process cannot read, and why. The page's launch__registers_per_thread and
# sm__warps_active.avg.per_cycle_active still give them for each launch (triattn_floors.py flash)
NCU_REGISTERS_NOT_READ = {"cueq": "not read: cuEquivariance launches a compiled kernel of its library, and Python "
                                  "holds no handle to that kernel"}
NCU_DRAM_READS = ("dram__bytes_read.sum", "dram__bytes_op_read.sum")   # gh100's name and gb202's (triattn_job.sh)
NCU_LOG_FAILURES = ("not supported", "no kernels were profiled")   # parts of a failed log line, in any case


def ncu_mains(kernel):
    """The main launches of ``kernel`` (NCU_MAIN), as a tuple."""
    main = NCU_MAIN[kernel]
    return main if isinstance(main, tuple) else (main,)


def ncu_filter(kernel):
    """The regex of ncu's --kernel-name for the main launches of ``kernel``: the name, or ^(a|b)$ for two."""
    mains = ncu_mains(kernel)
    return mains[0] if len(mains) == 1 else "^(" + "|".join(mains) + ")$"


def ncu_launches(n, kernel="ours", band_rows=None, count=None):
    """The launches in one call of the starting node with ``kernel`` at the flash step, name -> [least, most]: the
    bias projection, then the projection, the kernel's launches and the gated projection of each band. With
    ``count``, ncu's kernel filter keeps the first ``count`` launches of the main launches (NCU_MAIN) only, an equal
    share of each."""
    if count is not None:
        mains = ncu_mains(kernel)
        return {name: [count // len(mains)] * 2 for name in mains}
    bands = -(-n // (band_rows or BAND_ROWS))
    common = {name: [lo * bands, hi * bands] for name, (lo, hi) in NCU_COMMON.items()}
    common["_ln_linear_kernel"] = [c + 1 for c in common["_ln_linear_kernel"]]
    launches = {name: [lo * bands, hi * bands] for name, (lo, hi) in NCU_KERNELS[kernel].items()}
    first, rest = list(common.items())[:1], list(common.items())[1:]
    return dict(first + list(launches.items()) + rest)


def launch_matches(name, launch):
    """Whether a launch's name holds ``name`` as a whole identifier, or anywhere for a part of a CuTe DSL kernel's
    name (NCU_NAME_PARTS)."""
    if name in NCU_NAME_PARTS:
        return name in launch
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", launch) is not None


def _count_text(count):
    lo, hi = count if isinstance(count, (list, tuple)) else (count, count)
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def ncu_call(adapter, scope, act, pair_mask, *, policy, sync, nvtx, transpose=False):
    """One untimed warm call of the requested node, then one call inside the nested NVTX ranges ``NCU_RANGES``. Each
    call runs on ``work``, which is set back to ``act`` before it and outside the ranges. ``nvtx`` is (push, pop)."""
    push, pop = nvtx
    work = act.clone()
    operation_call(adapter, scope, work, pair_mask, transpose=transpose, policy=policy)
    sync()
    work.copy_(act)
    sync()
    for name in NCU_RANGES:
        push(name)
    operation_call(adapter, scope, work, pair_mask, transpose=transpose, policy=policy)
    sync()
    for _ in NCU_RANGES:
        pop()
    return work


def parse_ncu_args(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py ncu",
                                 description="one operation call of our kernel inside an NVTX range, for ncu")
    ap.add_argument("--n", type=int, default=4096, help="tokens (default 4096)")
    ap.add_argument("--head-dim", type=int, default=32, choices=tuple(LAYERS), help="32, the trunk pairformer")
    ap.add_argument("--kernel", default="ours", choices=tuple(NCU_KERNELS),
                    help="the kernel at the flash step (default ours, the production path)")
    ap.add_argument("--real-target", choices=tuple(REAL_TARGETS))
    ap.add_argument("--real-size", choices=("legacy", "natural"), default="legacy")
    ap.add_argument("--capture-pass", type=int, default=CAPTURE_PASS, help="one-based trunk pass to capture")
    ap.add_argument("--capture-layer", type=int, default=CAPTURE_LAYER, help="zero-based pairformer layer")
    ap.add_argument("--real-node", choices=ORIENTATIONS, default="starting")
    ap.add_argument("--out", type=Path, help="the JSON record of the profiled process")
    ap.add_argument("--launches", type=int,
                    help="ncu profiles only the first N launches of the kernel's main launch (NCU_MAIN), with its "
                         "--kernel-name and --launch-count; default every launch of the call")
    ap.add_argument("--order", help="a replica row's order SRxSQ in place of its own (gate 21, sweeps)")
    ap.add_argument("--step-cycles", type=int,
                    help="SM cycles that a replica's consumers spin for each key step; default ClaudeKit's measured "
                         "step at 4096 and 8064 tokens (REPLICA_STEP_CYCLES), else 4483")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop; needs no CUDA")
    args = ap.parse_args(argv)
    if args.capture_pass < 1 or not 0 <= args.capture_layer < 48:
        ap.error("capture requires a positive pass and layer in [0, 48)")
    if not args.real_target and args.real_size != "legacy":
        ap.error("natural sizing requires --real-target, never generated input")
    if not args.real_target and (args.capture_pass, args.capture_layer) != (CAPTURE_PASS, CAPTURE_LAYER):
        ap.error("capture scope controls require --real-target")
    if args.real_target:
        wanted = REAL_TARGETS[args.real_target]
        expected = wanted.tokens if args.real_size == "natural" else wanted.bucket
        if any(value == "--n" or value.startswith("--n=") for value in argv) and args.n != expected:
            ap.error("real NCU requires the selected target's operation length")
        args.n = expected
        if args.head_dim != 32:
            ap.error("real NCU requires head size 32")
    if args.order and args.kernel not in (*REPLICA_ROWS, *SM90_ROWS):
        ap.error("--order serves a replica row or a row of M2 only")
    if args.step_cycles and args.kernel not in REPLICA_ROWS:
        ap.error("--step-cycles serves a replica row only")
    if args.order:
        try:
            args.order = tuple(int(x) for x in args.order.lower().split("x"))
            triattn_sm90.check_order(*args.order)
        except ValueError:
            ap.error(f"--order is SRxSQ with two positive integers, not {args.order!r}")
    if args.n <= PADDED_TOKENS:
        ap.error(f"--n is a token count above {PADDED_TOKENS}, not {args.n}")
    if args.out is None and not args.dry_run:
        ap.error("--out names the record")
    if args.launches is not None:
        mains = ncu_mains(args.kernel)
        least = min(ncu_launches(args.n, args.kernel)[main][0] for main in mains)
        if len(mains) > 1:   # k10: an equal share of each of its main launches
            if args.launches % len(mains) or not len(mains) <= args.launches <= least * len(mains):
                ap.error(f"--launches is a multiple of {len(mains)} from {len(mains)} to {least * len(mains)}, the "
                         f"launches of {' and '.join(mains)} in the call, not {args.launches}")
        elif not 1 <= args.launches <= least:
            ap.error(f"--launches is a count from 1 to the {least} launches of {mains[0]} in the call, "
                     f"not {args.launches}")
    return args


def ncu_plan(args):
    launches = ncu_launches(args.n, args.kernel, count=args.launches)
    what = ("triton, the production flash step" if args.kernel == "ours" else
            f"triton, the flash step with the tile {args.kernel}" if args.kernel in ROWS else "its adapter at the flash step")
    least, most = (sum(count[i] for count in launches.values()) for i in (0, 1))
    lines = [f"ncu plan: one untimed warm call, then one operation call of the {args.real_node} node inside the NVTX range "
             f"{'/'.join(NCU_RANGES)} (ncu --nvtx-include \"{NCU_FILTER}\")",
             f"kernel {args.kernel} ({what}), n={args.n}, head={args.head_dim}, rows={BAND_ROWS}, bfloat16, "
             f"out {args.out}"]
    if args.real_target:
        lines.append(f"real target={args.real_target}, size={args.real_size}, capture pass={args.capture_pass}, "
                     f"layer={args.capture_layer}, independently captured node={args.real_node}")
    if args.launches is not None:
        mains = " and ".join(ncu_mains(args.kernel))
        lines.append(f"ncu's kernel filter: the first {args.launches} launches of {mains} only "
                     f"(--kernel-name regex:{ncu_filter(args.kernel)} --launch-count {args.launches})")
    return lines + ["launches in the range: " + ", ".join(f"{name} {_count_text(count)}"
                                                          for name, count in launches.items())
                    + f", {_count_text((least, most))} in all"]


def ncu_main(argv, *, device=None, backend="triton", sync=None, nvtx=None, params=None, make=make_adapter):
    """The profiled process of the stage ncu. It writes its record to ``--out`` after the call. ``device``,
    ``backend``, ``sync``, ``nvtx``, ``params`` and ``make`` default to CUDA's and make_adapter; the CPU tests pass
    their own."""
    args = parse_ncu_args(argv)
    if args.kernel == "cueq":   # the outside environment's pin, cuEquivariance 0.12.0, else exit 2, the plan's too
        check_environment(OUTSIDE_ENV)
    if args.dry_run:
        print("\n".join(ncu_plan(args)))
        return 0
    if device is None:
        if not torch.cuda.is_available():
            raise SystemExit("needs a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device())
    cuda = device.type == "cuda"
    record = dict(job=os.environ.get("SLURM_JOB_ID", ""), commit=commit(), torch=torch.__version__,
                  torch_cuda=torch.version.cuda or "", triton=version("triton"), gpu="", cuda_pci_bus="",
                  sf_card_bus=os.environ.get("SF_CARD_BUS", ""), n_tokens=args.n, head_dim=args.head_dim,
                  orientation=args.real_node, band_rows=BAND_ROWS, nvtx_range="/".join(NCU_RANGES),
                  kernel=args.kernel, launches=ncu_launches(args.n, args.kernel, count=args.launches),
                  **dict(zip(LAUNCH_COLUMNS, launch_of(args.kernel, "operation"))),
                  launch_count=args.launches, bionemo_ir=version("bionemo-ir"),
                  cutlass_dsl=version("nvidia-cutlass-dsl"), cuequivariance=version(CUEQ_PACKAGES),
                  env_path=sys.prefix, allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
    if args.kernel in NCU_REGISTERS_NOT_READ:
        record["kernel_registers"] = NCU_REGISTERS_NOT_READ[args.kernel]
    if cuda:
        record.update(gpu=torch.cuda.get_device_name(device), cuda_pci_bus=cuda_pci_bus())
        # An srun step sets its own CUDA_VISIBLE_DEVICES, so the job script passes the card guard's on. Check it.
        if record["sf_card_bus"] and record["cuda_pci_bus"].upper() != record["sf_card_bus"].upper():
            raise SystemExit(f"FAIL: CUDA's device is on bus {record['cuda_pci_bus']}, not on the card guard's "
                             f"{record['sf_card_bus']}")
    print("\n".join(ncu_plan(args)), flush=True)
    sync = sync or torch.cuda.synchronize
    nvtx = nvtx or (torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop)
    params = (random_official_params(seed=0) if params is None and not args.real_target else params)
    adapter = make(args.kernel, backend)
    if args.kernel in REPLICA_ROWS or args.kernel in SM90_ROWS:
        adapter.order = args.order or adapter.order
    if args.kernel in REPLICA_ROWS:
        adapter.step_cycles = args.step_cycles or REPLICA_STEP_CYCLES.get(args.n, REPLICA_STEP_CYCLES[4096])
    try:
        adapter.setup()   # before any call, so that an import error stops the process before ncu profiles
    except Exception as exc:
        raise SystemExit(f"FAIL: the setup of {args.kernel} failed: {_reason(exc)}") from exc
    capture = (capture_real(args.real_target, device, node=args.real_node,
                            natural=args.real_size == "natural", passes=args.capture_pass,
                            layer=args.capture_layer) if args.real_target else None)
    if capture:
        if (capture.operation_n != args.n or capture.node != args.real_node
                or capture.pass_index != args.capture_pass or capture.layer != args.capture_layer):
            raise CaptureError("real NCU capture differs from requested length, node, pass or layer")
        scope, act, pair_mask = capture.operation_inputs()
        record.update(capture_provenance(capture))
    else:
        scope, channels = layer_scope(params, args.head_dim, device)
        act, pair_mask = pair_grid(args.n, channels, device)
        record["input_kind"] = "generated"
    policy = FastPolicy(backend=backend, dtype=act.dtype, band_rows=BAND_ROWS)
    ncu_call(adapter, scope, act, pair_mask, policy=policy, sync=sync, nvtx=nvtx,
             transpose=args.real_node == "ending")
    if args.kernel in REPLICA_ROWS or args.kernel in SM90_ROWS:
        record.update(replica_record(adapter))
    record.update(getattr(adapter, "last_record", None) or {})   # k10's: the kit's commit, its configuration, registers
    record["status"] = "ok"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print("== ncu record " + json.dumps(record), flush=True)
    return 0


def _number(text):
    """A float from a cell of ncu's raw page, or None. Thousands separators and blanks give way."""
    text = str(text or "").split(" (")[0].strip().replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def ncu_launch_rows(path):
    """The launches of ncu's raw CSV page (``ncu --import REPORT --page raw --csv``): one dict per launch. The page
    starts at its header line, whose first cell is "ID". The units line has no ID, so it gives no launch."""
    lines = Path(path).read_text().splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if first is None:
        raise ValueError(f"{path} holds no raw CSV page (no header line that starts with \"ID\")")
    reader = csv.reader(lines[first:])
    header = next(reader)
    return header, [dict(zip(header, cells)) for cells in reader
                    if len(cells) == len(header) and cells[0].strip().isdigit()]


def ncu_check(record_path, raw_path, log_path, bus=None):
    """The leg's pass check: the profiled process wrote its record (on the card guard's bus, when ``bus`` is given),
    the report holds each launch of ``ncu_launches`` (other kernels may join them, except behind ncu's kernel filter,
    when the record has a ``launch_count``), every one of those launches has a nonzero DRAM read (NCU_DRAM_READS), and no
    log line holds "not supported", "ERR_" or "No kernels were profiled". A row of M2 with change A must run the fold
    in every band call (gate 21, stop rule 14). Each kernel of a row of cueq whose name places a family must be of
    the family that the library selected (CUEQ_FAMILIES, the record's ``selected_family``). A name that places none, as
    ncu shortens namespaces, reads unknown and fails nothing. Returns whether it passes and the lines of its record."""
    lines, failures = [], []
    record_path, raw_path, log_path = Path(record_path), Path(raw_path), Path(log_path)
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    if record.get("status") != "ok":
        failures.append(f"no record of a finished call at {record_path}")
    else:
        lines.append(f"record: torch {record['torch']} (CUDA {record['torch_cuda']}), triton {record['triton']}, "
                     f"{record['gpu']} at bus {record['cuda_pci_bus']}, n={record['n_tokens']} "
                     f"head={record['head_dim']}, kernel {record.get('kernel', 'ours')}")
        if bus and record["cuda_pci_bus"].upper() != bus.upper():
            failures.append(f"the call ran on bus {record['cuda_pci_bus']}, not on the card guard's {bus}")
        if record.get("wait_failures"):
            failures.append(f"{record['wait_failures']} band calls of the replica had a wait pass its budget")
        if record.get("changes"):
            lines.append(f"changes {'+'.join(record['changes'])}, mask paths {record.get('mask_paths')}")
        if "a" in (record.get("changes") or []) and record.get("mask_paths") != ["fold"]:
            failures.append(f"change A ran the mask paths {record.get('mask_paths')}, not the fold alone")
        if record.get("first_wait_failure"):
            lines.append("first failed wait: " + json.dumps(record["first_wait_failure"], sort_keys=True))
    want = {name: count if isinstance(count, list) else [count, count]
            for name, count in (record.get("launches") or {}).items()}
    launches = []
    if not raw_path.is_file() or raw_path.stat().st_size == 0:
        failures.append(f"no raw page of the report at {raw_path}")
    else:
        try:
            header, launches = ncu_launch_rows(raw_path)
        except ValueError as exc:
            failures.append(str(exc))
            header = []
        found, others, ours = dict.fromkeys(want, 0), {}, []
        for launch in launches:
            launch_name = launch.get("Kernel Name", "?")
            names = [name for name in want if launch_matches(name, launch_name)]
            for name in names:
                found[name] += 1
            if names:
                ours.append(launch)
            else:
                others[launch_name] = others.get(launch_name, 0) + 1
        lines.append("launches: " + ", ".join(f"{name} {found[name]} of {_count_text(count)}"
                                              for name, count in want.items()))
        lines.append("other launches: " + (", ".join(f"{name[:80]} x{count}" for name, count in others.items())
                                           or "none"))
        if not want or any(not count[0] <= found[name] <= count[1] for name, count in want.items()):
            failures.append("the report does not hold each launch of the call once")
        if record.get("launch_count") and others:
            failures.append("ncu's kernel filter let other launches into the report")
        if record.get("kernel") == "cueq":   # each profiled kernel is of the family that the library selected
            selected = record.get("selected_family", "none")
            families = collections.Counter(kernel_family("cueq", [launch.get("Kernel Name", "")]) for launch in ours
                                           if launch_matches(CUEQ_KERNEL, launch.get("Kernel Name", "")))
            lines.append("cueq's families on the page: " + (", ".join(f"{family} x{count}" for family, count in
                                                                       sorted(families.items())) or "none")
                         + f"; {selected} selected")
            if families["unknown"]:   # ncu shortens namespaces, so a name may hold no part of CUEQ_FAMILIES
                lines.append(f"cueq's family: {families['unknown']} launches hold no part that names a family, so they "
                             "read unknown and fail nothing")
            others = sum(count for family, count in families.items() if family not in ("unknown", selected))
            if others:
                failures.append(f"{others} of the page's cueq kernels are of another family than the library's "
                                f"selected {selected}")
        if header and not (dram := next((name for name in NCU_DRAM_READS if name in header), None)):
            failures.append(f"the report has no {' or '.join(NCU_DRAM_READS)}")
        elif ours:
            values = [_number(launch.get(dram)) for launch in ours]
            nonzero = sum(1 for v in values if v is not None and v > 0)
            lines.append(f"{dram}: {nonzero} of {len(values)} launches nonzero, "
                         f"{sum(v for v in values if v is not None) / 1e9:.3f} GB in all")
            if nonzero != len(values):
                failures.append(f"{len(values) - nonzero} launches have no nonzero {dram}")
    bad = []
    if log_path.is_file():
        bad = [line for line in log_path.read_text(errors="replace").splitlines()
               if "ERR_" in line or any(part in line.lower() for part in NCU_LOG_FAILURES)]
    else:
        failures.append(f"no log at {log_path}")
    lines.extend(f"log: {line[:200]}" for line in bad[:10])
    if bad:
        failures.append(f"{len(bad)} log lines hold \"not supported\", \"ERR_\" or \"No kernels were profiled\"")
    lines.extend(f"fail: {failure}" for failure in failures)
    lines.append("verdict: " + ("fail" if failures else "pass"))
    return not failures, lines


def ncu_check_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py ncu-check", description="the ncu leg's pass check")
    ap.add_argument("record", type=Path, help="the profiled process's record, ncu --out")
    ap.add_argument("raw_csv", type=Path, help="ncu --import REPORT --page raw --csv --print-units base")
    ap.add_argument("log", type=Path, help="the output of ncu and the profiled process")
    ap.add_argument("--bus", default="", help="the card guard's SF_CARD_BUS")
    args = ap.parse_args(argv)
    ok, lines = ncu_check(args.record, args.raw_csv, args.log, bus=args.bus)
    print("\n".join(lines), flush=True)
    return 0 if ok else 1


# sass-ops: the SASS opcodes of each profiled kernel (CPU). ncu --import REPORT --page source --print-source sass --csv
# prints, for each profiled launch, a block: a line that names its kernel, then a header and one row per instruction.
# So a kernel of 4 profiled launches has 4 blocks. The parser reads the header loosely: a column named "Source" holds
# the instruction, and a column of executed instructions, when the page has one, gives each its weight.
SASS_COLUMNS = ("kernel", "opcode", "static", "executed")
_PREDICATE = re.compile(r"^@!?U?P[T0-9]+$")


def sass_ops(path, kernels=""):
    """Each kernel's opcodes on a SASS page: (kernel, opcode) -> [static count, executed count for each launch].
    ``static`` counts the first block of each kernel name, as each block lists the same code. ``executed`` is the sum
    over the kernel's blocks over their count. Only the kernels whose names match the regex ``kernels`` count. The
    opcode drops its predicate and its modifiers after a dot."""
    counts, kernel, header, blocks = {}, "", None, collections.Counter()
    with open(path, newline="", errors="replace") as f:
        for cells in csv.reader(f):
            cells = [cell.strip() for cell in cells]
            if not cells or not any(cells):
                continue
            if len(cells) >= 2 and cells[0].lower() in ("kernel name", "kernel", "function name"):
                kernel, header = cells[1], None
                blocks[kernel] += 1
                continue
            if "Source" in cells:   # a header: an instruction is never the bare word Source
                header = cells
                continue
            if header is None or len(cells) != len(header) or (kernels and not re.search(kernels, kernel)):
                continue
            row = dict(zip(header, cells))
            words = [w for w in row["Source"].replace(",", " ").split() if not _PREDICATE.match(w)]
            if not words:
                continue
            opcode = words[0].split(".")[0]
            executed = next((_number(value) for name, value in row.items() if "executed" in name.lower()), None)
            entry = counts.setdefault((kernel, opcode), [0, 0])
            if blocks[kernel] <= 1:    # the first block of its kernel, or a page without a kernel's line
                entry[0] += 1
            entry[1] += int(executed or 0)
    return {key: [static, executed / max(blocks[key[0]], 1)] for key, (static, executed) in counts.items()}


def sass_ops_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py sass-ops", description="count the SASS opcodes (CPU)")
    ap.add_argument("page", type=Path, help="ncu --import REPORT --page source --print-source sass --csv")
    ap.add_argument("--kernels", default="", help="a regex of the kernel names that count (default: every kernel)")
    ap.add_argument("--out", type=Path, required=True, help="sass_ops.csv")
    args = ap.parse_args(argv)
    try:
        counts = sass_ops(args.page, args.kernels)
    except OSError as error:
        ap.error(str(error))
    rows = [dict(kernel=kernel, opcode=opcode, static=static, executed=executed)
            for (kernel, opcode), (static, executed) in sorted(counts.items())]
    write_csv(args.out, SASS_COLUMNS, rows)
    for kernel in dict.fromkeys(row["kernel"] for row in rows):
        mine = sorted((row for row in rows if row["kernel"] == kernel), key=lambda row: -row["static"])
        print(f"{kernel[:100]}: {sum(row['static'] for row in mine)} instructions, top "
              + ", ".join(f"{row['opcode']} {row['static']}" for row in mine[:8]))
    if not rows:
        print(f"FAIL: no instruction row of {args.kernels or 'any kernel'} in {args.page}")
        return 1
    return 0


# merge: the rows of both processes of a job in one file, with ratio_to_ours and ratio_to_ours_same_env
# Accept each historical header, filling newer columns with empty cells.
NEW_COLUMN_GROUPS = (PADDING_COLUMNS, NATURAL_COLUMNS, REAL_COLUMNS, CLOCK_COLUMNS, SAMPLE_COLUMNS, KIT_COLUMNS,
                     ADAPTER_COLUMNS, LAUNCH_COLUMNS)
HEADERS = tuple(COLUMNS[:len(COLUMNS) - cut] for cut in
                (0, *(sum(map(len, NEW_COLUMN_GROUPS[:i]))
                      for i in range(1, len(NEW_COLUMN_GROUPS) + 1))))


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) not in HEADERS:
            raise ValueError(f"{path} does not have the columns of triattn_bench.py")
        return [{**dict.fromkeys(COLUMNS, ""), **row} for row in reader]


def _key(row, names):
    return tuple(row[name] for name in names)


def capture_provenance(capture):
    wanted = REAL_TARGETS[capture.target]
    return dict(input_kind="real", input_target=capture.target, input_sha256=capture.batch_sha256,
                input_seed=str(capture.seed), capture_pass=str(capture.pass_index),
                capture_layer=str(capture.layer), capture_scope=getattr(capture, "capture_scope", CAPTURE_SCOPE),
                real_tokens=str(getattr(capture, "tokens", wanted.tokens)),
                feature_bucket=str(getattr(capture, "bucket", wanted.bucket)),
                capture_bucket=str(getattr(capture, "run_bucket", wanted.bucket)),
                operation_n=str(getattr(capture, "operation_n", wanted.bucket)),
                capture_node=getattr(capture, "node", "starting"),
                real_size="natural" if getattr(capture, "natural", False) else "legacy")


def validate_real_provenance(rows, target=""):
    """One job compares one verified capture on one build, card and environment."""
    jobs = {}
    columns = (*REAL_COLUMNS, "commit", "gpu", "pci_bus", "node", "card", "environment", "torch", "triton",
               "bionemo_ir", "cutlass_dsl", "torch_cuda", "env_path")
    for row in rows:
        if row.get("step") == "real":
            jobs.setdefault(row.get("job", ""), []).append(row)
    for job, mine in jobs.items():
        modes = {row.get("real_size") or "legacy" for row in mine}
        if len(modes) != 1 or not modes <= {"legacy", "natural"}:
            raise ValueError("real rows mix legacy and natural size contracts")
        natural = modes == {"natural"}
        identity = tuple(column for column in columns if not natural or column != "capture_scope")
        if natural:
            identity += ("real_tokens", "feature_bucket", "capture_bucket", "operation_n", "real_size")
        if not job or any(not row.get(column) for row in mine for column in identity):
            raise ValueError("real rows lack input or execution provenance")
        if len({tuple(row[column] for column in identity) for row in mine}) != 1:
            raise ValueError("real rows mix input, build, card or environment provenance")
        row = mine[0]
        name = row["input_target"]
        if natural:
            valid_scope = (_number(row["capture_pass"]) is not None and float(row["capture_pass"]).is_integer()
                           and int(float(row["capture_pass"])) >= 1 and _number(row["capture_layer"]) is not None
                           and float(row["capture_layer"]).is_integer() and 0 <= int(float(row["capture_layer"])) < 48)
        else:
            valid_scope = (row["capture_pass"] == str(CAPTURE_PASS)
                           and row["capture_layer"] == str(CAPTURE_LAYER) and row["capture_scope"] == CAPTURE_SCOPE)
        if (row["input_kind"] != "real" or name not in REAL_TARGETS or (target and name != target)
                or row["input_seed"] != "1" or not valid_scope
                or not re.fullmatch(r"[0-9a-f]{64}", row["input_sha256"]) or "dirty" in row["commit"]):
            raise ValueError("real rows name an unsupported capture or unverified input")
        pin = REAL_TARGETS[name].sha256
        if pin and row["input_sha256"] != pin:
            raise ValueError("real rows differ from the pinned input digest")
        if natural:
            wanted = REAL_TARGETS[name]
            if (row["real_tokens"] != str(wanted.tokens) or row["operation_n"] != str(wanted.tokens)
                    or row["capture_bucket"] != str(wanted.bucket)
                    or _number(row["feature_bucket"]) is None
                    or not float(row["feature_bucket"]).is_integer()
                    or not wanted.tokens <= float(row["feature_bucket"]) <= wanted.bucket):
                raise ValueError("natural rows differ from pinned target dimensions")
            for item in mine:
                node = item.get("capture_node")
                scope = "pair_attention1" if node == "starting" else "pair_attention2"
                if (node not in ORIENTATIONS or item["capture_scope"] != scope
                        or item.get("orientation", "").split("-")[0] != node):
                    raise ValueError("natural rows require independently captured matching node scopes")


def requested_real_nodes(rows, real_node=""):
    """A selected scope never silently drops foreign captures."""
    if not real_node:
        return ORIENTATIONS
    if real_node not in ORIENTATIONS:
        raise ValueError("unknown real node selector")
    if not rows or any(row.get("real_size") != "natural" for row in rows):
        raise ValueError("--real-node aggregation requires explicit natural records")
    if {row.get("capture_node") for row in rows} != {real_node}:
        raise ValueError("real node selector differs from captured scope or includes foreign nodes")
    return (real_node,)


def natural_padding_errors(rows):
    """Validate diagnostic integrity, without certifying transform scientific acceptance."""
    if not rows or rows[0].get("real_size") != "natural":
        return []
    errors = []
    for node in {item.get("capture_node") for item in rows}:
        records = {tuple(str(item.get(field, "")) for field in PADDING_COLUMNS)
                   for item in rows if item.get("capture_node") == node}
        if len(records) != 1:
            errors.append("natural rows mix padding transform evidence")
            continue
        reference, maximum, rms, atol, status = records.pop()
        numbers = [_number(value) for value in (maximum, rms)]
        tolerance = _number(atol)
        if (reference != "ours" or status not in ("unassessed", "diagnostic")
                or any(value is None or not math.isfinite(value) or value < 0 for value in numbers)
                or numbers[1] > numbers[0]
                or (status == "diagnostic" and (tolerance is None or not math.isfinite(tolerance) or tolerance < 0))
                or (status == "unassessed" and atol != "")):
            errors.append("natural padding diagnostic is missing, inconsistent or claims uncalibrated acceptance")
    return errors


ORDER_YARDSTICK = ("ours", "ours-copy")   # gate 16's A/A pair
# Same-process A/A pairs establish the timing floor.
YARDSTICKS = {("smoke", 32): ("claude-kit", "claude-kit-copy"),
              **{(step, 32): ("claude-kit", "claude-kit-copy") for step in STRETCH_STEPS},
              **{(step, 32): ORDER_YARDSTICK for step in (*ORDER_STEPS, "tiles", "rows", "rows-smoke")}}
FLOOR_MIN = 0.02     # decision rule 3: the floor is 2% at least
WIDE_FLOOR = 0.05    # the wide-floor stop rule (gate 14's 8, gate 16's 5): a point whose floor exceeds 5% is unresolved
CASE_KEY = ("job", "environment", "level", "orientation", "n_tokens", "head_dim", "band_rows", "middle_masked_key",
            "input_dtype")
POINT_KEY = ("job", "step", "environment", "level", "n_tokens", "head_dim", "band_rows", "input_dtype")
POINT_COLUMNS = ("job", "step", "environment", "kernel", "level", "n_tokens", "head_dim", "band_rows", "input_dtype",
                 "yardstick", "rounds", "ratio_to_yardstick", "floor", "via", "wide_floor", *LAUNCH_COLUMNS)


def round_times(row):
    """The time of each round of a row, in the rounds' order, or [] for a row with no rounds."""
    return [float(v) for v in row["round_ms"].split(";")] if row.get("round_ms") else []


def round_values(row):
    """The row's value of each round for the ratio: the round's own time for a row of one call a round, or, for a row
    of a stretch step (STRETCH_STEPS), the mean time of the calls of each stretch, as its rounds hold one kernel alone
    and stretches of one length hold different call counts. [] when the cells of a stretch row do not pair."""
    if row.get("step") not in STRETCH_STEPS:
        return round_times(row)
    times = round_times(row)
    starts = row["round_start_s"].split(";") if row.get("round_start_s") else []
    if not times or len(starts) != len(times) or not all(starts):
        return []
    sums, counts, order = {}, {}, []
    for ms, start in zip(times, starts):
        if start not in sums:
            order.append(start)
            sums[start] = counts[start] = 0.0
        sums[start] += ms
        counts[start] += 1
    return [sums[start] / counts[start] for start in order]


def ratio_and_floor(x, y, y_copy):
    """m(X), the median over rounds of x_r / y_r, and the floor F, the larger of 2% and the largest |y_r / y'_r - 1|.
    None for either when the rounds do not pair."""
    m = statistics.median(a / b for a, b in zip(x, y)) if x and len(x) == len(y) else None
    floor = (max(FLOOR_MIN, *(abs(a / b - 1) for a, b in zip(y, y_copy)))
             if y and len(y) == len(y_copy) else None)
    return m, floor


def yardstick_rows(rows):
    """Fill ratio_to_yardstick and floor of each ok row whose case holds the yardstick and its copy in the row's own
    process. Other rows keep them blank."""
    validate_real_provenance(rows)
    cases = {}
    for row in rows:
        row["ratio_to_yardstick"] = row["floor"] = ""
        if row["status"] == "ok":
            cases.setdefault(_key(row, CASE_KEY), {})[row["kernel"]] = row
    for kernels in cases.values():
        any_row = next(iter(kernels.values()))
        pair = YARDSTICKS.get((any_row["step"], int(any_row["head_dim"])))
        if not pair or not all(name in kernels for name in pair):
            continue
        y, y_copy = (round_values(kernels[name]) for name in pair)
        for row in kernels.values():
            m, floor = ratio_and_floor(round_values(row), y, y_copy)
            row["ratio_to_yardstick"], row["floor"] = _f(m, ".4f"), _f(floor, ".4f")


def points(rows):
    """Gate 14's points: each step, head size and length at the operation level, both nodes summed in each round,
    in a process that holds the yardstick. A round's value is round_values, so a steady stretch counts as one round
    at its calls' mean time. Returns the point rows and the FLAG lines of wide floors."""
    validate_real_provenance(rows)
    groups = {}
    for row in rows:
        if row["level"] == "operation" and row["status"] == "ok" and row.get("round_ms"):
            groups.setdefault(_key(row, POINT_KEY), {}).setdefault(row["kernel"], {})[row["orientation"]] = row

    def summed(nodes):
        times = [round_values(nodes[node]) for node in ORIENTATIONS if node in nodes]
        if len(times) != len(ORIENTATIONS) or len({len(t) for t in times}) != 1:
            return []
        return [sum(values) for values in zip(*times)]

    found, out, flags = {}, [], []
    for key, kernels in groups.items():
        point = dict(zip(POINT_KEY, key))
        pair = YARDSTICKS.get((point["step"], int(point["head_dim"])))
        if not pair or not all(name in kernels for name in pair):
            continue
        y, y_copy = (summed(kernels[name]) for name in pair)
        for kernel, nodes in kernels.items():
            m, floor = ratio_and_floor(summed(nodes), y, y_copy)
            found[key, kernel] = (m, floor, pair[0])
            row = next(iter(nodes.values()))   # one process: both nodes of a kernel run one launch
            out.append(dict(point, kernel=kernel, yardstick=pair[0], rounds=len(y), ratio_to_yardstick=_f(m, ".4f"),
                            floor=_f(floor, ".4f"), via="", wide_floor=floor is not None and floor > WIDE_FLOOR,
                            **{column: row.get(column, "") for column in LAUNCH_COLUMNS}))
        if y and len(y) == len(y_copy) and found[key, pair[0]][1] > WIDE_FLOOR:
            flags.append(f"FLAG: the floor of {point['step']} N={point['n_tokens']} head {point['head_dim']} in "
                         f"{point['environment']} is {found[key, pair[0]][1]:.4f}, above {WIDE_FLOOR}: unresolved "
                         f"(the wide-floor stop rule)")
    return out, flags


def bus_key(bus):
    """A PCI bus without its domain, such as D8:00.0, for nvidia-smi's 00000000:D8:00.0 and the card guard's."""
    return bus.strip().upper()[-7:]


def read_monitor(path):
    """The samples of job_monitor.sh's gpu_<job>.csv (nvidia-smi's csv,noheader,nounits under a header of the field
    names): the time in epoch seconds, read from nvidia-smi's node-local timestamp, the bus, the SM clock, the power
    and the throttle reasons. The merge runs on the job's node, so its local time is the node's."""
    samples = []
    with open(path, newline="") as f:
        reader = csv.reader(f, skipinitialspace=True)
        header = [name.strip() for name in next(reader, [])]
        for cells in reader:
            if len(cells) != len(header):
                continue
            sample = dict(zip(header, (cell.strip() for cell in cells)))
            try:
                epoch = datetime.strptime(sample.get("timestamp", ""), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            reason = sample.get("clocks_event_reasons.active") or sample.get("clocks_throttle_reasons.active") or ""
            samples.append(dict(t=epoch, bus=bus_key(sample.get("pci.bus_id", "")), sm=_number(sample.get("clocks.sm")),
                                power=_number(sample.get("power.draw")), throttle=reason))
    return samples


def _union(reasons):
    """The union of throttle reasons: the OR of nvidia-smi's bit masks, or the distinct texts joined by |."""
    try:
        return hex(functools.reduce(lambda a, b: a | b, (int(r, 16) for r in reasons), 0))
    except ValueError:
        return "|".join(sorted(set(reasons)))


def join_monitor(rows, samples, bus=""):
    """Fill round_sm_mhz, round_power_w and round_throttle of each row with rounds: for each round, the median SM
    clock, the median power and the union of the throttle reasons of the card's samples inside the row's own window
    of that round, or inside the round for a row without windows, or of the sample nearest the middle when none falls
    inside. A call of a stretch step (STRETCH_STEPS) takes no sample of another kernel: with none inside its own
    window, it takes the samples of the stretch that holds it, because that stretch runs its kernel alone and a call
    can be far shorter than the monitor's second. With no sample inside that stretch either, its three fields stay
    blank, so a stopped monitor still reads unresolved. Only a stretch step's row holds round_samples: for each round,
    the count of the card's samples inside the round itself, which for a stretch step is its stretch, so a reader can
    tell a sample-poor stretch from a slow one. A row of another step leaves it empty, as an older file reads it."""
    mine = [s for s in samples if not bus or s["bus"] == bus_key(bus)]
    for row in rows:
        own = bool(row.get("window_start_s"))
        starts, ends = (row.get("window_start_s"), row.get("window_end_s")) if own else (row.get("round_start_s"),
                                                                                        row.get("round_end_s"))
        if not starts or not mine:
            continue
        bounds = list(zip(map(float, starts.split(";")), map(float, ends.split(";"))))
        stretch = row.get("step") in STRETCH_STEPS
        rounds = (list(zip(map(float, row["round_start_s"].split(";")), map(float, row["round_end_s"].split(";"))))
                  if stretch and row.get("round_start_s") and row.get("round_end_s") else [])
        sm, power, throttle, count, ranges = [], [], [], [], []
        for i, (start, end) in enumerate(bounds):
            # Never borrow monitor evidence from another kernel's stretch.
            wide = rounds[i] if (stretch and i < len(rounds)) else (start, end)
            inside = [s for s in mine if start <= s["t"] <= end]
            if not inside:   # a call can be far shorter than the monitor's second, so take the stretch's samples
                inside = ([s for s in mine if wide[0] <= s["t"] <= wide[1]] if stretch
                          else [min(mine, key=lambda s: abs(s["t"] - (start + end) / 2))])
            clocks = [s["sm"] for s in inside if s["sm"] is not None]
            watts = [s["power"] for s in inside if s["power"] is not None]
            sm.append(_f(statistics.median(clocks) if clocks else None, ".0f"))
            power.append(_f(statistics.median(watts) if watts else None, ".1f"))
            throttle.append(_union([s["throttle"] for s in inside if s["throttle"]]) if inside else "")
            if stretch:
                stretch_clocks = [s["sm"] for s in mine if wide[0] <= s["t"] <= wide[1] and s["sm"] is not None]
                ranges.append(f"{min(stretch_clocks):g}:{max(stretch_clocks):g}" if stretch_clocks else "")
            if stretch:   # the count serves the stretch steps' readers alone, so another step leaves the column empty
                count.append(str(len([s for s in mine if wide[0] <= s["t"] <= wide[1]])))
        row["round_sm_mhz"], row["round_power_w"], row["round_throttle"] = map(";".join, (sm, power, throttle))
        row["round_samples"] = ";".join(count)
        row["round_sm_range"] = ";".join(ranges)


def write_csv(path, columns, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def merge(out, inputs, *, monitor=None, bus="", points_out=None):
    """Write the rows of ``inputs`` and the rows of other jobs in ``out`` to ``out``. ``monitor``, the job monitor's
    samples of this job, fills the clock and the power of each round of the new rows. Every row then gets its ratio to
    the yardstick and its floor, and ``points_out`` gets gate 14's points of the jobs of ``inputs`` only. Returns the
    rows and the flags: the ``ours`` rows of another environment, and each of those points whose floor is wide."""
    new = [row for path in inputs for row in read_rows(path)]
    validate_real_provenance(new)
    if monitor is not None:
        join_monitor(new, read_monitor(monitor), bus)
    jobs = {row["job"] for row in new}
    rows = [row for row in read_rows(out) if row["job"] not in jobs] if Path(out).exists() else []
    rows += new
    done = {_key(row, RESULT_KEY) for row in rows if row["status"] != "started"}
    rows = [row for row in rows if row["status"] != "started" or _key(row, RESULT_KEY) not in done]
    seen = set()
    for row in rows:
        key = _key(row, RESULT_KEY)
        if row["status"] != "started" and key in seen:
            raise ValueError(f"two rows for {dict(zip(RESULT_KEY, key))}")
        seen.add(key)
    ours = {_key(row, SAME_ENV_KEY): float(row["median_ms"]) for row in rows
            if row["kernel"] == "ours" and row["status"] == "ok" and row["median_ms"]}
    flags = []
    for row in rows:
        for column, env in (("ratio_to_ours", "ours"), ("ratio_to_ours_same_env", row["environment"])):
            baseline = ours.get((*_key(row, RATIO_KEY), env))
            row[column] = f"{baseline / float(row['median_ms']):.4f}" if baseline and row["median_ms"] else ""
        if row["kernel"] == "ours" and row["environment"] != "ours" and row["ratio_to_ours"]:
            if not ENV_FLAG[0] <= float(row["ratio_to_ours"]) <= ENV_FLAG[1]:
                flags.append(f"FLAG: ours in {row['environment']} at {row['level']} {row['orientation']} "
                             f"N={row['n_tokens']} head {row['head_dim']}: ratio_to_ours {row['ratio_to_ours']}, "
                             f"outside {ENV_FLAG[0]} to {ENV_FLAG[1]} (record only)")
    yardstick_rows(rows)
    write_csv(out, COLUMNS, rows)
    if points_out is not None:
        found, wide = points([row for row in rows if row["job"] in jobs])   # a rerun's file: its own job only
        write_csv(points_out, POINT_COLUMNS, found)
        flags += wide
    return rows, flags


def merge_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py merge", description="join the files of one job (CPU)")
    ap.add_argument("out", type=Path)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--monitor", type=Path, help="job_monitor.sh's gpu_<job>.csv of this job")
    ap.add_argument("--bus", default="", help="the card's PCI bus, the card guard's SF_CARD_BUS")
    ap.add_argument("--points", type=Path, help="gate 14's points (default: OUT's folder, points.csv)")
    args = ap.parse_args(argv)
    points_out = args.points or args.out.with_name("points.csv")
    try:
        rows, flags = merge(args.out, args.inputs, monitor=args.monitor, bus=args.bus, points_out=points_out)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    for flag in flags:
        print(flag)
    print(f"wrote {len(rows)} rows to {args.out} and the points to {points_out}")
    return 0


# rule1: gate 14's decision rule 1 on the kernel-level rows of a check or a smoke (CPU)
RULE1_COLUMNS = ("job", "environment", "kernel", "head_dim", "n_tokens", "orientation", "band_rows", "status",
                 "max_abs_diff_valid", "max_abs_diff_ours", "same_bits_twice", "padded_rows_finite", "verdict",
                 "reason")


def rule1(rows):
    """Decision rule 1 for each process and kernel: every kernel-level BF16 case with a prefix key mask at 512, 1001
    and 4096 tokens, and at 8064 for M2 (RULE1_MORE_TOKENS, gate 21's job C4d), has a largest difference of at most
    1.25 times ours on the same case, two calls with the same
    bits, and finite padded rows. Each head that the kernel supports needs both nodes at each length and the tail
    band of 105 rows at 1001 tokens. A not_runnable row at such a case fails. A not_supported row is listed, as the
    kernel refuses that case by design. Returns the rows of rule1.csv and whether every kernel passes."""
    cases = [row for row in rows if row["level"] == "kernel" and row["input_dtype"] == "bfloat16"
             and row["middle_masked_key"] == "" and row["n_tokens"]
             and int(row["n_tokens"]) in RULE1_TOKENS + RULE1_MORE_TOKENS.get(row["kernel"], ())
             and row["status"] != "started"]
    out, groups = [], {}
    for row in cases:
        groups.setdefault((row["job"], row["environment"], row["kernel"]), []).append(row)
    for (job, env, kernel), mine in sorted(groups.items()):
        for row in mine:
            reasons = []
            if row["status"] == "not_runnable":
                reasons.append(f"not runnable: {row['reason']}")
            elif row["status"] == "ok":
                diff, ours = _number(row["max_abs_diff_valid"]), _number(row["max_abs_diff_ours"])
                if diff is None or ours is None:
                    reasons.append("no difference of the kernel or of ours on the case")
                elif not diff <= RULE1_DIFF * ours:
                    reasons.append(f"difference {diff:.3e} above {RULE1_DIFF} x ours {ours:.3e}")
                if row["same_bits_twice"] != "True":
                    reasons.append("two calls differ")
                if row["padded_rows_finite"] != "True":
                    reasons.append("a padded row is not finite")
            verdict = "listed" if row["status"] == "not_supported" else "fail" if reasons else "pass"
            out.append(dict({c: row.get(c, "") for c in RULE1_COLUMNS}, verdict=verdict,
                            reason="; ".join(reasons) or (row["reason"] if verdict == "listed" else "")))
        supported = {row["head_dim"] for row in mine if row["status"] != "not_supported"}
        for head in sorted(supported):
            ok = {(row["orientation"], int(row["n_tokens"]), row["band_rows"]) for row in mine
                  if row["head_dim"] == head and row["status"] == "ok"}
            missing = [f"{node} at {n}" for n in RULE1_TOKENS + RULE1_MORE_TOKENS.get(kernel, ())
                       for node in ORIENTATIONS if not any(o.startswith(node) and m == n for o, m, _ in ok)]
            missing += [f"the tail band of {node} at 1001" for node in ORIENTATIONS
                        if (f"{node}-last", 1001, str(1001 - band_starts(1001)["last"])) not in ok]
            if missing:
                out.append(dict(job=job, environment=env, kernel=kernel, head_dim=head, orientation="coverage",
                                verdict="fail", reason="no ok row: " + "; ".join(missing)))
    return out, not any(row["verdict"] == "fail" for row in out)


def rule1_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py rule1", description="gate 14's decision rule 1 (CPU)")
    ap.add_argument("rows", type=Path, nargs="+", help="the data files of the check or the smoke")
    ap.add_argument("--out", type=Path, required=True, help="rule1.csv")
    args = ap.parse_args(argv)
    try:
        rows = [row for path in args.rows for row in read_rows(path)]
    except (OSError, ValueError) as error:
        ap.error(str(error))
    out, passed = rule1(rows)
    write_csv(args.out, RULE1_COLUMNS, out)
    summary = {}
    for row in out:
        summary.setdefault((row["environment"], row["kernel"]), []).append(row["verdict"])
    for (env, kernel), verdicts in sorted(summary.items()):
        word = "fail" if "fail" in verdicts else "pass"
        print(f"rule 1 {env} {kernel}: {word} ({verdicts.count('pass')} cases pass, {verdicts.count('fail')} fail, "
              f"{verdicts.count('listed')} not supported)")
    print(f"rule 1: {'pass' if passed else 'fail'}; rows in {args.out}")
    return 0 if passed else 1


# bits: gate 16's verdict that each kernel gives its partner's bits at every case of its step (CPU)
BITS_CASE = ("level", "orientation", "n_tokens", "head_dim", "middle_masked_key", "input_dtype")
PARTNERS = {"kernel": KERNEL_PARTNERS, "operation": OPERATION_PARTNERS}


def planned_cases(step, shapes=()):
    """The cases of ``step``'s own plan, or of its plan at ``shapes``, as its rows write them (BITS_CASE), in order."""
    args = parse_args(["--step", step, "--env", ENVIRONMENTS[0], "--dry-run", *_shapes_option(shapes)])
    return [(case.level, case.orientation, str(case.n_tokens), str(case.head_dim),
             "" if case.middle_masked_key is None else str(case.middle_masked_key), case.input_dtype)
            for case in plan(args)]


def bits_verdict(rows, kernel, cases):
    """Whether ``kernel`` gives its partner's bits. Each case of ``cases`` (BITS_CASE), and each other case of the
    kernel's rows at those levels, needs one ok row of ``kernel`` with the same bits twice and its partner's bits. A
    case with no row, or with a started row only, fails. Returns the lines of the verdict and whether it passes."""
    levels = {case[0] for case in cases}
    mine = {}
    for row in rows:
        if row["kernel"] == kernel and row["level"] in levels:
            key = _key(row, BITS_CASE)
            if row["status"] != "started" or key not in mine:   # a result replaces its started row
                mine[key] = row
    lines, failures = [], []
    for key in dict.fromkeys([*cases, *mine]):
        level, orientation, n, head, masked, dtype = key
        where = (f"{level} {orientation} N={n} head {head}" + (f" masked key {masked}" if masked else "")
                 + ("" if dtype == "bfloat16" else f" {dtype}"))
        row = mine.get(key)
        if kernel in ROWS and int(n) % TRITON_DIVISIBILITY:   # gate 39's bit promise covers AF3's lengths (21 a)
            lines.append(f"{where}: no bit claim, as {n} is not a multiple of {TRITON_DIVISIBILITY}")
        elif row is None or row["status"] == "started":
            failures.append(f"{where}: {'no row' if row is None else 'started, with no result'}")
        elif row["status"] != "ok":
            failures.append(f"{where}: {row['status']} {row['reason']}")
        elif row["same_bits_twice"] != "True" or row["same_bits_as_partner"] != "True":
            failures.append(f"{where}: same bits twice {row['same_bits_twice']}, as "
                            f"{row['bits_partner'] or 'no partner'} {row['same_bits_as_partner'] or 'unknown'}")
        else:
            lines.append(f"{where}: the bits of {row['bits_partner']}")
    lines += [f"fail: {failure}" for failure in failures]
    lines.append(f"bits of {kernel}: " + ("fail" if failures else "pass"))
    return lines, not failures


def bits_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py bits", description="each kernel gives its partner's bits (CPU)")
    ap.add_argument("rows", type=Path, nargs="+", help="the data files of one process")
    ap.add_argument("--dir", type=Path, required=True, help="the folder of bits_<kernel>.txt")
    ap.add_argument("--kernels", help="the kernels whose verdicts count, separated by commas or by + (default: each "
                                      "kernel of the step and the rows with a partner)")
    ap.add_argument("--run-shapes", action="store_true", help="plan the cases at the lengths of ours's ok rows")
    args = ap.parse_args(argv)
    chosen = set(args.kernels.replace("+", ",").split(",")) if args.kernels else None
    if chosen and chosen - set(KERNELS):
        ap.error(f"--kernels names kernels of {', '.join(KERNELS)}, not {', '.join(sorted(chosen - set(KERNELS)))}")
    try:
        rows = [row for path in args.rows for row in read_rows(path)]
    except (OSError, ValueError) as error:
        ap.error(str(error))
    steps = {row["step"] for row in rows}
    if len(steps) != 1 or not steps <= set(STEPS):
        ap.error(f"the rows hold one step of {', '.join(STEPS)}, not {', '.join(sorted(steps)) or 'none'}")
    step = steps.pop()
    planned = planned_cases(step, run_shapes(rows, ap) if args.run_shapes else ())
    args.dir.mkdir(parents=True, exist_ok=True)
    passed, kept, left = True, [], []
    kernels = {*STEPS[step]["kernels"], *(row["kernel"] for row in rows)} if chosen is None else chosen
    for kernel in kernel_order(kernels):
        cases = [case for case in planned if kernel in PARTNERS[case[0]]]
        if not cases:   # ours, and claude-kit-copy at the operation level, have no partner
            continue
        lines, ok = bits_verdict(rows, kernel, cases)
        if kernel in TIMED_ONLY:   # a timed comparison has no bit claim, so its verdict is a record (decision 22 a)
            lines[-1] = (f"bits of {kernel}: a record, as a timed comparison has no bit claim "
                         f"({'the bits of ours' if ok else 'other bits'})")
        elif kernel in CHOOSABLE:   # a choosable variant with other bits leaves the gate on this card (decision 21 a)
            (kept if ok else left).append(kernel)
            lines[-1] += "" if ok else "; it leaves the gate on this card"
        else:
            passed = passed and ok
        (args.dir / f"bits_{kernel}.txt").write_text("\n".join(lines) + "\n")
        print(f"{lines[-1]}; lines in {args.dir / f'bits_{kernel}.txt'}")
    if left:   # the verdict fails only when no choosable variant keeps its bits (stop rule 2 and rule 4)
        print(f"bits: {', '.join(left)} leave the gate on this card; choosable variants that stay: "
              f"{', '.join(kept) or 'none'}")
    return 0 if passed and (kept or not left) else 1


# Per-stretch clock and timing records.
SETTLED_MIN_CALLS = 5   # a stretch of fewer calls holds too few windows of the monitor's samples
SETTLED_COLUMNS = ("job", "orientation", "n_tokens", "kernel", "round", "calls", "samples", "median_ms", "sm_mhz",
                   "power_w", "throttle", "reading", "reason")


def _cells(row, column, count):
    """The ``count`` values of a column with one value for each call, "" for each when the column holds no such list."""
    values = row[column].split(";") if row.get(column) else []
    return values if len(values) == count else [""] * count


def settled_rounds(row):
    """The lines of one timed row of a stretch step: one for each stretch of the row, in time order, as a kernel runs
    one stretch in each round. A line holds the stretch's call count, its fewest samples of the card, its median time,
    median SM clock, median power and throttle union, or reads unresolved, with its reason and no number, when the
    stretch holds fewer than SETTLED_MIN_CALLS calls or a call of it has no clock."""
    times = round_times(row)
    starts = _cells(row, "round_start_s", len(times))
    sm, power, throttle, samples = (_cells(row, column, len(times)) for column in
                                    ("round_sm_mhz", "round_power_w", "round_throttle", "round_samples"))
    stretches = list(dict.fromkeys(start for start in starts if start))
    if not stretches:
        return [dict(round="", calls=str(len(times)), samples="0", reading="unresolved",
                     reason="the row holds no stretch")]
    lines = []
    for number, stretch in enumerate(stretches, 1):
        calls = [i for i, start in enumerate(starts) if start == stretch]
        # Each call carries its stretch's sample count.
        where = dict(round=str(number), calls=str(len(calls)),
                     samples=str(min((int(samples[i]) for i in calls if samples[i]), default=0)))
        if len(calls) < SETTLED_MIN_CALLS:
            lines.append(dict(where, reading="unresolved",
                              reason=f"the stretch holds {len(calls)} calls, fewer than {SETTLED_MIN_CALLS}"))
        elif not all(sm[i] for i in calls):
            lines.append(dict(where, reading="unresolved", reason="a call of the stretch has no SM clock"))
        else:
            watts = [float(power[i]) for i in calls if power[i]]
            lines.append(dict(where, median_ms=f"{statistics.median(times[i] for i in calls):.4f}",
                              sm_mhz=f"{statistics.median(float(sm[i]) for i in calls):.0f}",
                              power_w=_f(statistics.median(watts) if watts else None, ".1f"),
                              throttle=_union([throttle[i] for i in calls if throttle[i]]), reading="resolved"))
    return lines


def settled(rows, job):
    """The record of the step steady in ``job``: a line for each node, kernel and round of its timed rows. Returns
    the lines and the timed rows that hold no clock at all."""
    mine = [row for row in rows if row["step"] == "steady" and row["job"] == job and row["level"] == "operation"
            and row["status"] == "ok" and row.get("round_ms")]
    blank = [row for row in mine if not any(_cells(row, "round_sm_mhz", len(round_times(row))))]
    order = {name: i for i, name in enumerate(kernel_order({row["kernel"] for row in mine}))}
    lines = []
    for row in sorted(mine, key=lambda row: (row["orientation"], int(row["n_tokens"]), order[row["kernel"]])):
        where = dict(job=job, orientation=row["orientation"], n_tokens=row["n_tokens"], kernel=row["kernel"])
        records = settled_rounds(row)
        _, reasons = settled_calls(row)
        drift = settled_drift(row)
        if reasons or drift:
            present = {record.get("round") for record in records}
            records.extend(dict(round=str(n), reading="unresolved", reason="missing steady stretch")
                           for n in SETTLED_ROUNDS if str(n) not in present)
            for record in records:
                if record.get("round") in {str(n) for n in SETTLED_ROUNDS}:
                    record.update(reading="unresolved", reason="; ".join([*reasons, drift]))
        lines += [dict(where, **line) for line in records]
    return lines, blank


def settled_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py settled",
                                 description="the clock and time record of the step steady (CPU)")
    ap.add_argument("merged", type=Path, help="the merged rows, after merge --monitor")
    ap.add_argument("--job", required=True, help="the job whose rows it reads")
    ap.add_argument("--out", type=Path, required=True, help="the record: one line for each node, kernel and round")
    args = ap.parse_args(argv)
    try:
        rows = read_rows(args.merged)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    lines, blank = settled(rows, args.job)
    write_csv(args.out, SETTLED_COLUMNS, lines)
    for line in lines:
        print("settled " + " ".join(f"{c}={line[c]}" for c in SETTLED_COLUMNS[1:] if line.get(c)), flush=True)
    if not lines:
        print(f"settled: no timed row of the step steady in job {args.job}")
    for row in blank:   # the clock is the measure (no monitor file, or no sample of the card)
        print(f"FAIL: {row['kernel']} at {row['orientation']} N={row['n_tokens']} holds no SM clock")
    return 3 if blank or not lines or any(line["reading"] != "resolved"
                                         and line.get("round") in {str(n) for n in SETTLED_ROUNDS}
                                         for line in lines) else 0


# Settled real-input comparison with accuracy and clock gates.
SETTLED_ROUNDS = (3, 4)      # the rounds that a verdict reads: the first two let the card's clock settle
SETTLED_MIN_SAMPLES = 20     # a 1 s monitor over a 30 s stretch gives about 30 samples of the card
SETTLED_CLOCK_DRIFT = 0.02   # the settling check: the median SM clock of round 3 against that of round 4
REAL_SETTLED_COLUMNS = ("job", "target", "orientation", "n_tokens", "kind", "kernel", "rounds", "calls", "samples",
                        "median_ms", "sm_mhz", "power_w", "throttle", "time_ratio", "clock_ratio", "cycles_ratio",
                        "floor", "verdict", "reason", *REAL_COLUMNS, *NATURAL_COLUMNS, *PADDING_COLUMNS)


def clock_range_steady(text):
    try:
        low, high = map(float, text.split(":"))
        return math.isfinite(low) and math.isfinite(high) and 0 < low <= high <= low * (1 + SETTLED_CLOCK_DRIFT)
    except (ValueError, TypeError):
        return False


def settled_calls(row, rounds=SETTLED_ROUNDS):
    """The calls of ``row``'s settled rounds, and the reasons why a settled round gives no call: a stretch of fewer
    than SETTLED_MIN_CALLS calls, one of fewer than SETTLED_MIN_SAMPLES samples of the card, one call with no SM clock
    of its own, or a round that the row does not hold."""
    times = round_times(row)
    starts = _cells(row, "round_start_s", len(times))
    sm, power, throttle, samples = (_cells(row, column, len(times)) for column in
                                    ("round_sm_mhz", "round_power_w", "round_throttle", "round_samples"))
    ranges = _cells(row, "round_sm_range", len(times))
    stretches = list(dict.fromkeys(start for start in starts if start))
    reasons = [f"the row holds no round {number}" for number in rounds if number > len(stretches)]
    calls = []
    for number, stretch in enumerate(stretches, 1):
        if number not in rounds:
            continue
        mine = [i for i, start in enumerate(starts) if start == stretch]
        fewest = min((int(samples[i]) for i in mine if samples[i]), default=0)
        if len(mine) < SETTLED_MIN_CALLS:
            reasons.append(f"round {number} holds {len(mine)} calls, fewer than {SETTLED_MIN_CALLS}")
        elif not all(sm[i] and math.isfinite(float(sm[i])) and float(sm[i]) > 0
                     and math.isfinite(times[i]) and times[i] > 0 for i in mine):
            reasons.append(f"round {number} holds a call whose stretch has no SM clock sample")
        elif not all(clock_range_steady(ranges[i]) for i in mine):
            reasons.append(f"round {number} has missing or unsteady within-stretch SM clocks")
        elif fewest < SETTLED_MIN_SAMPLES:
            reasons.append(f"round {number} holds {fewest} samples of the card, fewer than {SETTLED_MIN_SAMPLES}")
        else:
            calls += [dict(ms=times[i], sm=float(sm[i]), power=_number(power[i]), throttle=throttle[i],
                           samples=fewest) for i in mine]
    return calls, reasons


def settled_drift(row, rounds=SETTLED_ROUNDS):
    """Why a kernel has not settled in a cell: its median SM clock of the settled rounds differs by more than
    SETTLED_CLOCK_DRIFT, against the earlier round's clock. "" when it settled or when a round gives no clock, which
    :func:`settled_calls` already reports."""
    clocks = {line["round"]: line.get("sm_mhz") for line in settled_rounds(row) if line["reading"] == "resolved"}
    mine = [float(clocks[str(number)]) for number in rounds if clocks.get(str(number))]
    if len(mine) != len(rounds) or not mine[0]:
        return ""
    drift = abs(mine[1] - mine[0]) / mine[0]
    return ("" if drift <= SETTLED_CLOCK_DRIFT else
            f"the median SM clock moves by {drift:.1%} between the settled rounds, from {mine[0]:.0f} MHz to "
            f"{mine[1]:.0f} MHz, more than {SETTLED_CLOCK_DRIFT:.0%}")


def settled_medians(calls):
    """The medians of one kernel's settled calls in one cell: its time, its SM clock, its power and its throttle
    reasons. {} with no settled call."""
    if not calls:
        return {}
    watts = [call["power"] for call in calls if call["power"] is not None]
    return dict(ms=statistics.median(call["ms"] for call in calls),
                sm=statistics.median(call["sm"] for call in calls),
                power=statistics.median(watts) if watts else None,
                throttle=_union([call["throttle"] for call in calls if call["throttle"]]),
                calls=len(calls), samples=min(call["samples"] for call in calls))


def real_build(kernels, yardstick, yardstick_copy):
    """The row of our kernel that a cell times: the one kernel of the process that is neither ``ours``, the accuracy
    rule's denominator, nor the A/A pair that gives the floor. None when the process holds no single such row."""
    builds = [name for name in kernels if name not in ("ours", yardstick, yardstick_copy)]
    return builds[0] if len(builds) == 1 else None


def real_cell(where, stats, reasons, build, yardstick, yardstick_copy, failed=()):
    """One cell's line: R, F, the clock ratio, the cycles ratio and the verdict. The cycles ratio is the time ratio
    times the clock ratio, so a reader can tell a real gain from a clock band."""
    where = dict(where, kind="cell", kernel=build, rounds=",".join(map(str, SETTLED_ROUNDS)))
    missing = [name for name in (build, yardstick, yardstick_copy) if not name or name not in stats]
    if missing:
        reasons = [*reasons, f"the cell holds no settled call of {', '.join(name or 'our row' for name in missing)}"]
    if reasons:
        return dict(where, verdict="unresolved", reason="; ".join(reasons))
    m, floor = ratio_and_floor([stats[build]["ms"]], [stats[yardstick]["ms"]], [stats[yardstick_copy]["ms"]])
    clock = stats[build]["sm"] / stats[yardstick]["sm"]
    numbers = dict(time_ratio=_f(m, ".4f"), clock_ratio=_f(clock, ".4f"), cycles_ratio=_f(m * clock, ".4f"),
                   floor=_f(floor, ".4f"))
    if floor > WIDE_FLOOR:
        return dict(where, **numbers, verdict="unresolved",
                    reason=f"the floor {floor:.4f} exceeds {WIDE_FLOOR}, the wide-floor stop rule")
    if build in failed or yardstick in failed:
        who = ", ".join(name for name in (build, yardstick) if name in failed)
        return dict(where, **numbers, verdict="record",
                    reason=f"the accuracy rule failed {who}, so the time rows are records only")
    verdict = "win" if m < 1 - floor else "loss" if m > 1 + floor else "tie"
    return dict(where, **numbers, verdict=verdict,
                reason="a tie keeps the comparator and supports no claim" if verdict == "tie" else "")


def real_settled(rows, job, target="", failed=(), *, real_node=""):
    """Operation timing records, with scientific natural-transform acceptance kept separate."""
    scoped = [row for row in rows if row.get("step") == "real" and row.get("job") == job]
    try:
        requested_real_nodes(scoped, real_node)
    except ValueError as error:
        return [dict(job=job, target=target, orientation=real_node or "coverage", n_tokens="", kind="cell",
                     kernel="coverage", verdict="unresolved", reason=str(error))], []
    checked, passed = accuracy(rows, job, target, real_node=real_node)
    failed = set(failed) | {row["kernel"] for row in checked if row["verdict"] == "fail"}
    if not passed:
        failed.update(row["kernel"] for row in rows if row.get("step") == "real" and row.get("job") == job)
    mine = [row for row in rows if row["step"] == "real" and row["job"] == job and row["level"] == "operation"
            and row["status"] == "ok" and row.get("round_ms")]
    blank = [row for row in mine if not any(_cells(row, "round_sm_mhz", len(round_times(row))))]
    yardstick, yardstick_copy = YARDSTICKS[("real", 32)]
    build = real_build({row["kernel"] for row in mine}, yardstick, yardstick_copy)
    order = {name: i for i, name in enumerate(kernel_order({row["kernel"] for row in mine}))}
    lines, cells = [], {}
    for row in sorted(mine, key=lambda row: (row["orientation"], int(row["n_tokens"]), order[row["kernel"]])):
        calls, reasons = settled_calls(row)
        drift = settled_drift(row)
        stats = settled_medians(calls)
        where = dict(job=job, target=target, orientation=row["orientation"], n_tokens=row["n_tokens"],
                     **{column: row.get(column, "") for column in (*REAL_COLUMNS, *NATURAL_COLUMNS, *PADDING_COLUMNS)})
        lines.append(dict(where, kind="kernel", kernel=row["kernel"], rounds=",".join(map(str, SETTLED_ROUNDS)),
                          calls=str(stats.get("calls", 0)), samples=str(stats.get("samples", 0)),
                          median_ms=_f(stats.get("ms"), ".4f"), sm_mhz=_f(stats.get("sm"), ".0f"),
                          power_w=_f(stats.get("power"), ".1f"), throttle=stats.get("throttle", ""),
                          verdict="resolved" if stats else "unresolved", reason="; ".join([*reasons, drift])))
        cell = cells.setdefault(row["orientation"], dict(where=where, stats={}, reasons=[]))
        if stats:
            cell["stats"][row["kernel"]] = stats
        cell["reasons"] += [f"{row['kernel']}: {reason}" for reason in [*reasons, drift] if reason]
    for node, cell in cells.items():
        result = real_cell(cell["where"], cell["stats"], cell["reasons"], build, yardstick, yardstick_copy, failed)
        if result.get("real_size") == "natural" and result["verdict"] in ("win", "tie", "loss"):
            result.update(verdict="record", reason="natural transform scientific acceptance is unassessed: "
                          "no independently calibrated floor evidence")
        lines.append(result)
    return lines, blank


def real_settled_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py real-settled",
                                 description="the settled record and the verdicts of the step real (CPU)")
    ap.add_argument("merged", type=Path, help="the merged rows, after merge --monitor")
    ap.add_argument("--job", required=True, help="the job whose rows it reads")
    ap.add_argument("--target", default="", help="the real target of the job, for the record")
    ap.add_argument("--real-node", choices=ORIENTATIONS, default="",
                    help="natural records only: assess this captured node, otherwise require both")
    ap.add_argument("--accuracy", type=Path,
                    help="the accuracy rule's rows: a cell of a kernel that it failed reads record only")
    ap.add_argument("--out", type=Path, required=True, help="the record: a line for each kernel and each cell")
    args = ap.parse_args(argv)
    try:
        rows = read_rows(args.merged)
        failed = ()
        if args.accuracy:
            kernels = {row["kernel"] for row in rows if row.get("step") == "real" and row.get("job") == args.job}
            failed = accuracy_failures(args.accuracy, job=args.job, target=args.target, kernels=kernels,
                                       real_node=args.real_node)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    lines, blank = real_settled(rows, args.job, args.target, failed, real_node=args.real_node)
    write_csv(args.out, REAL_SETTLED_COLUMNS, lines)
    for line in lines:
        print("real-settled " + " ".join(f"{c}={line[c]}" for c in REAL_SETTLED_COLUMNS[1:] if line.get(c)),
              flush=True)
    if not lines:
        print(f"real-settled: no timed row of the step real in job {args.job}")
    for line in lines:
        if line["kind"] == "cell" and line["verdict"] != "win":
            print(f"NO WIN: the cell {line['orientation']} N={line['n_tokens']} reads {line['verdict']}"
                  f"{': ' + line['reason'] if line['reason'] else ''}")
    for row in blank:   # the clock is the measure (no monitor file, or no sample of the card)
        print(f"FAIL: {row['kernel']} at {row['orientation']} N={row['n_tokens']} holds no SM clock")
    return 3 if blank or not lines or any(line["kind"] == "cell" and line["verdict"] in ("unresolved", "record")
                                         for line in lines) else 0


# Real-band accuracy plus whole-grid finiteness coverage.
ACCURACY_COLUMNS = ("job", "target", "kernel", "orientation", "n_tokens", "band_start", "band_rows", "status",
                    "max_abs_diff_valid", "max_abs_diff_ours", "ratio_to_ours", "verdict", "reason",
                    *REAL_COLUMNS, *NATURAL_COLUMNS, *PADDING_COLUMNS)
ALL_MASKED = "all_masked"   # the status of a band that holds no valid row, so the rule compares nothing on it
WHOLE_GRID = "whole_grid"   # the status of a line that reads the operation level's record of the whole grid


def accuracy_grids(rows, job):
    """The operation level's rows of the step real in ``job``, by kernel. Each one carries ``padded_rows_finite`` over
    every row of the whole grid (:func:`all_finite`), so they guard the padding rows that the rule's sampled bands
    leave out, the band of padding only among them. A kernel that never ran the operation level has no row here."""
    grids = {}
    for row in rows:
        if row["step"] == "real" and row["job"] == job and row["level"] == "operation" and row["status"] == "ok":
            grids.setdefault(row["kernel"], []).append(row)
    return grids


def real_execution_errors(row):
    errors = []
    if row.get("same_bits_twice") != "True":
        errors.append("same-input repeatability is missing or failed")
    expected = ("claude_kit" if row["kernel"].startswith("claude-kit") else
                "triattn_sm90" if row["kernel"] in SM90_ROWS else
                "triton_flash" if row["kernel"] == "ours" else None)
    if row.get("family_mismatch") == "True" or (expected and row.get("kernel_family") != expected):
        errors.append("expected kernel family is missing or mismatched")
    if row["level"] == "operation" and row["kernel"] != "ours":
        difference = _number(row.get("max_abs_diff_flash_ours"))
        if difference is None or not math.isfinite(difference) or difference < 0:
            errors.append("whole-operation bandwise comparison is missing or nonfinite")
    return errors


def accuracy(rows, job, target="", *, real_node=""):
    """Operation accuracy over requested real nodes, never scientific transform acceptance.

    A not_supported row is listed, as the kernel refuses that case by design, and a not_runnable row fails.
    A wholly masked literal band
    joins the record as a listed line of its own with the status ALL_MASKED, beside the four compared cases. An
    operation row whose grid holds a value that is not finite fails with a line of the status WHOLE_GRID, so the
    padding rows that no compared case samples keep their guard."""
    real_rows = [row for row in rows if row.get("step") == "real" and row.get("job") == job]
    try:
        validate_real_provenance(real_rows, target)
        nodes = requested_real_nodes(real_rows, real_node)
        transform_errors = natural_padding_errors(real_rows)
        if transform_errors:
            raise ValueError("; ".join(transform_errors))
    except ValueError as error:
        return [dict(job=job, target=target, kernel="coverage", orientation="coverage", verdict="fail",
                     reason=str(error))], False
    kernels = {row["kernel"] for row in real_rows}
    required = {"ours", *YARDSTICKS[("real", 32)]}
    build = real_build(kernels, *YARDSTICKS[("real", 32)])
    if not real_rows or not required <= kernels or build is None:
        return [dict(job=job, target=target, kernel=build or "coverage", orientation="coverage", verdict="fail",
                     reason="missing real accuracy kernels or unique build")], False
    cases = [row for row in real_rows if row["level"] == "kernel"
             and row["input_dtype"] == "bfloat16" and row["middle_masked_key"] == ""
             and row["status"] != "started"]
    lengths = {int(row["n_tokens"]) for row in real_rows}
    recorded = real_rows[0]["input_target"]
    wanted_target = REAL_TARGETS[recorded]
    natural = real_rows[0].get("real_size") == "natural"
    operation_n = wanted_target.tokens if natural else wanted_target.bucket
    if lengths != {operation_n}:
        return [dict(job=job, target=target, kernel="coverage", orientation="coverage", verdict="fail",
                     reason="missing or inconsistent pinned target dimensions")], False
    if any(_number(row.get("padded_tokens")) != operation_n - wanted_target.tokens
           or row.get("head_dim") != "32" for row in real_rows):
        return [dict(job=job, target=target, kernel="coverage", orientation="coverage", verdict="fail",
                     reason="inconsistent real padding or head dimensions")], False
    order = {name: i for i, name in enumerate(kernel_order(kernels))}
    valid = {operation_n: wanted_target.tokens}
    grids = accuracy_grids(rows, job)
    out = []
    for row in sorted(cases, key=lambda row: (row["orientation"], int(row["n_tokens"]), order[row["kernel"]])):
        diff, ours = _number(row["max_abs_diff_valid"]), _number(row["max_abs_diff_ours"])
        n = int(row["n_tokens"])
        start = band_starts(n, valid[n]).get(row["orientation"].rpartition("-")[2])   # the band this row sampled
        reasons, bad = [], False
        if row["status"] == "not_runnable":
            reasons.append(f"not runnable: {row['reason']}")
            bad = True
        elif row["status"] == "ok":
            reasons.extend(real_execution_errors(row))
            bad = bool(reasons)
            if diff is None or ours is None or not all(math.isfinite(v) and v >= 0 for v in (diff, ours)):
                reasons.append("no difference of the kernel or of ours on the case")
                bad = True
            elif not diff <= RULE1_DIFF * ours:
                reasons.append(f"difference {diff:.3e} above {RULE1_DIFF} x ours {ours:.3e}")
                bad = True
            if row["padded_rows_finite"] != "True":
                reasons.append("a padded row is not finite")
                bad = True
        verdict = "fail" if bad else "listed" if row["status"] == "not_supported" else "pass"
        out.append(dict({column: row.get(column, "") for column in ACCURACY_COLUMNS
                         if column not in ("target", "band_start", "ratio_to_ours", "verdict", "reason")},
                        target=target, band_start="" if start is None else str(start),
                        ratio_to_ours=_f(diff / ours, ".4f") if diff is not None and ours else "",
                        verdict=verdict, reason="; ".join(reasons) or (row["reason"] if verdict == "listed" else
                            "operation accuracy only; transform scientific acceptance is unassessed" if natural else "")))
    for kernel in sorted(kernels, key=lambda name: order.get(name, len(order))):
        mine = [row for row in cases if row["kernel"] == kernel]
        lengths = [operation_n]
        grid_nodes = {row["orientation"] for row in grids.get(kernel, ())}
        if grid_nodes != set(nodes) or len(grids.get(kernel, ())) != len(nodes):
            out.append(dict(job=job, target=target, kernel=kernel, orientation="coverage", verdict="fail",
                            reason="missing whole-grid finiteness check at required nodes"))
        for n in lengths:   # the literal last band of a target whose masked tokens fill it: a record, not a case
            tail = masked_tail_band(n, valid[n])
            if tail is None:
                continue
            for node in nodes:
                out.append(dict(job=job, target=target, kernel=kernel, orientation=f"{node}-last", n_tokens=str(n),
                                band_start=str(tail), band_rows=str(min(BAND_ROWS, n - tail)), status=ALL_MASKED,
                                verdict="listed", reason=masked_tail_reason(n, tail, valid[n])))
        # The whole operation guards padding outside the sampled bands.
        for row in grids.get(kernel, ()):
            reasons = real_execution_errors(row)
            if row.get("padded_rows_finite") != "True":
                reasons.append("a row of the whole grid is not finite")
            if reasons:
                out.append(dict(job=job, target=target, kernel=kernel, orientation=f"{row['orientation']}-grid",
                                n_tokens=row["n_tokens"], status=WHOLE_GRID, verdict="fail",
                                reason="; ".join(reasons)))
        # Both nodes remain required unless a natural scope was explicitly selected.
        ok = {(row["orientation"], row["n_tokens"]) for row in mine if row["status"] == "ok"}
        wanted = {(f"{node}-{band}", str(n)) for node in nodes for n in lengths
                  for band in band_starts(n, valid[n])}
        missing = sorted(f"{orientation} at {n}" for orientation, n in wanted - ok)
        if missing:
            out.append(dict(job=job, target=target, kernel=kernel, orientation="coverage", verdict="fail",
                            reason="no ok row: " + "; ".join(missing)))
        if len(mine) != len(wanted) or len(ok) != len(mine):
            out.append(dict(job=job, target=target, kernel=kernel, orientation="coverage", verdict="fail",
                            reason="duplicate, unsupported or unexpected real band cases"))
    return out, not any(row["verdict"] == "fail" for row in out)


def accuracy_failures(path, *, job="", target="", kernels=(), real_node=""):
    """Reject missing, foreign and incomplete external accuracy evidence."""
    if not Path(path).is_file():
        raise ValueError(f"no accuracy rule file {path}")
    with open(path, newline="") as f:
        records = list(csv.DictReader(f))
    if not records or any(row.get("verdict") not in ("pass", "fail", "listed")
                          or (job and row.get("job") != job) or (target and row.get("target") != target)
                          for row in records):
        raise ValueError("missing or foreign accuracy rule evidence")
    nodes = requested_real_nodes(records, real_node)
    failed = {row["kernel"] for row in records if row["verdict"] == "fail"}
    for kernel in kernels:
        compared = {row.get("orientation") for row in records
                    if row.get("kernel") == kernel and row.get("verdict") == "pass"}
        if kernel not in failed and compared != {f"{node}-{band}" for node in nodes for band in ("first", "last")}:
            raise ValueError(f"incomplete accuracy evidence for {kernel}")
    return failed


def accuracy_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py accuracy",
                                 description="the accuracy rule on the real bands of the step real (CPU)")
    ap.add_argument("rows", type=Path, nargs="+", help="the data files of the step real")
    ap.add_argument("--job", required=True, help="the job whose rows it reads")
    ap.add_argument("--target", default="", help="the real target of the job, for the record")
    ap.add_argument("--real-node", choices=ORIENTATIONS, default="",
                    help="natural records only: assess this captured node, otherwise require both")
    ap.add_argument("--out", type=Path, required=True,
                    help="the record: one line for each real case and kernel, one for each band of padding only, and "
                         "one for each whole grid that holds a row which is not finite")
    args = ap.parse_args(argv)
    try:
        rows = [row for path in args.rows for row in read_rows(path)]
    except (OSError, ValueError) as error:
        ap.error(str(error))
    out, passed = accuracy(rows, args.job, args.target, real_node=args.real_node)
    write_csv(args.out, ACCURACY_COLUMNS, out)
    for kernel in sorted({row["kernel"] for row in out}):
        mine = [row for row in out if row["kernel"] == kernel]
        verdicts = [row["verdict"] for row in mine]
        masked = sum(row.get("status") == ALL_MASKED for row in mine)   # listed, and compared on nothing
        grid = sum(row.get("status") == WHOLE_GRID for row in mine)   # a whole grid's row that is not finite
        print(f"accuracy {kernel}: {'fail' if 'fail' in verdicts else 'pass'} ({verdicts.count('pass')} real cases "
              f"pass, {verdicts.count('fail') - grid} fail, {verdicts.count('listed') - masked} not supported, "
              f"{masked} of padding only" + (f", {grid} of the whole grid)" if grid else ")"))
    if any(row.get("real_size") == "natural" for row in out):
        print("natural transform: diagnostic only; scientific acceptance requires an independently calibrated floor")
    print(f"accuracy: {'pass' if passed else 'fail'}; rows in {args.out}")
    return 0 if passed else 1


# left (CPU): gate 39's variants that leave the gate on this card at the CUDA tests (rule 2, decision 21 a of
# 2026-11-09 15:33). A failed test whose id names one variant takes that variant out, and the job goes on with the
# rest. So do a spill at a multiple of 16 and a launch that the card refuses, by the register records of
# tests/core/kernels/test_flash_rows.py. A failed test that names no variant, a CUDA error in the log, or no choosable
# variant left fails (stop rule 2).
LEFT_FAILURES = ("FAILED ", "ERROR ")   # the lines of the short summary of pytest -rfE
# A CUDA error can end every later CUDA call of the process, so the tests after it fail for another variant's crash. The
# summary line drops its reason when the test's id fills the width, so left reads the whole log for these words.
LEFT_STICKY = ("CUDA error", "illegal memory access")


def failed_variant(node):
    """The one variant of ROWS that the parameters of a failed test's id name as a whole word, else None. No name of
    a variant holds a "-", so 128x64s2w8 never matches 128x64s2w8r2."""
    if not node.endswith("]") or "[" not in node:
        return None
    named = set(node[node.index("[") + 1:-1].split("-")) & set(ROWS)
    return named.pop() if len(named) == 1 else None


def spill_left(records):
    """Each variant that the register records take out of the gate, with its reasons: a spill at a length that is a
    multiple of TRITON_DIVISIBILITY, or a launch that the card refuses. A copy of out_of_gate of
    tests/core/kernels/test_flash_rows.py. A record without its length raises ValueError."""
    left = collections.defaultdict(list)
    for record in records:
        if "n_tokens" not in record:
            raise ValueError(f"a register record without its length n_tokens: {record}")
        where = f"{record.get('case')} at {record['n_tokens']} tokens, group {record.get('group')}"
        if "error" in record:
            left[record["variant"]].append(f"the card cannot launch it in {where}: {record['error']}")
        elif record["n_spills"] and record["n_tokens"] % TRITON_DIVISIBILITY == 0:
            left[record["variant"]].append(f"{record['n_spills']} spills in {where}")
    return left


def left_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py left", description="gate 39's variants that leave the gate "
                                                                           "on this card at the CUDA tests (CPU)")
    ap.add_argument("log", type=Path, help="the pytest log of the stage cudatests, with the short summary of -rfE")
    ap.add_argument("--registers", type=Path, help="the register records of the tests, read when the file exists")
    ap.add_argument("--out", type=Path, required=True,
                    help="left.txt: each variant that leaves and why, then the verdict")
    args = ap.parse_args(argv)
    try:
        log = args.log.read_text().splitlines()
        failed = [line.split(" ", 1)[1].split(" - ", 1)[0] for line in log if line.startswith(LEFT_FAILURES)]
        records = ([json.loads(line) for line in args.registers.read_text().splitlines() if line.strip()]
                   if args.registers and args.registers.exists() else [])
        reasons = spill_left(records)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    loose = []   # failed tests that name no variant, and a CUDA error, which names none either
    sticky = next((line.strip() for line in log if any(word in line for word in LEFT_STICKY)), None)
    if sticky:
        loose.append(f"a CUDA error in the log, which can fail every later test: {sticky[:200]}")
    for node in dict.fromkeys(failed):
        variant = failed_variant(node)
        if variant is None:
            loose.append(node)
        else:
            reasons[variant].append(f"failed {node}")
    ran = bool(records or reasons)   # the tests of the rows kernel ran
    stays = [name for name in CHOOSABLE if name not in reasons]
    lines = [f"{name}: leaves the gate on this card: {'; '.join(reasons[name])}" for name in ROWS if name in reasons]
    lines += [f"choosable variants that stay: {', '.join(stays) or 'none'}"] if ran else []
    lines += [f"a failed test that names no variant: {node}" for node in loose]
    ok = not loose and bool(stays or not ran)
    lines.append("left: " + ("pass" if ok else "fail, as a failed test names no variant" if loose else
                             "fail, as no choosable variant stays (stop rule 2)"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0 if ok else 1


# group-size: gate 16's decision rules 3 and 4 on the points of S1, S1b and S2 (CPU)
GROUP_DEFAULT = "2b-g8"                          # rule 3: G = 8 stays unless a challenger passes
GROUP_CHALLENGERS = ("2b-g4", "2b-g16", "2b-g32")
GROUP_POINT = ("order", 8064)                    # rule 3's bar and its tie
GROUP_NEAR = (("order", 2048), ("order", 4096))  # rule 3's second condition, with order-long's 11392 when given
KEEP_BELOW = (("order", 4096), ("order", 8064))  # rule 4: m below 1 - F here, at most 1 + F at each other point


def _where(key):
    return f"{key[0]} N={key[1]}"


def read_points(paths):
    """The points of gate 16's steps in ``paths``: (step, n_tokens) -> kernel -> (m, F, wide floor). The step names
    the card, as points.csv has no card column: order and order-long run on the H100, order-short on the RTX 4090.
    A second point of one step, length and kernel, such as a rerun's, raises ValueError. So does a yardstick that holds
    a group: the rules read m against today's order, and against the default m(2b-g8) lies near 1 and rule 4 fails."""
    found = {}
    for path in paths:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) not in (POINT_COLUMNS, POINT_COLUMNS[:-len(LAUNCH_COLUMNS)]):
                raise ValueError(f"{path} does not have the columns of a points file")
            for row in reader:
                if row["step"] not in ORDER_STEPS:
                    continue
                if row["kernel"] in ORDER_YARDSTICK and row.get(LAUNCH_COLUMNS[0]):
                    raise ValueError(f"{row['kernel']} at {row['step']} N={row['n_tokens']} in {path} runs group "
                                     f"{row[LAUNCH_COLUMNS[0]]}, not today's order, so its points give no m")
                if not row["ratio_to_yardstick"] or not row["floor"]:
                    continue
                kernels = found.setdefault((row["step"], int(row["n_tokens"])), {})
                if row["kernel"] in kernels:
                    raise ValueError(f"two points of {row['kernel']} at {row['step']} N={row['n_tokens']}: give "
                                     f"the points of one job of each step")
                kernels[row["kernel"]] = (float(row["ratio_to_yardstick"]), float(row["floor"]),
                                          row["wide_floor"] == "True")
    return found


def group_size(found):
    """Decision rule 3. A challenger replaces G = 8 when its m at 8064 tokens lies below m(2b-g8) x (1 - F), and its
    m at 2048, 4096 and order-long's 11392 is at most m(2b-g8) x (1 + F), each with its point's own F. A challenger
    with no point at such a length fails there. Of the challengers that pass, the lower m at 8064 wins, and the
    smaller G wins within F of it. Returns the winner, the bar at 8064, each challenger's m at 8064 and the reasons
    it fails, and the points of a wide floor that the outcome reads."""
    near = [*GROUP_NEAR, *sorted(key for key in found if key[0] == "order-long")]
    for key in (GROUP_POINT, *near):
        if GROUP_DEFAULT not in found.get(key, {}):
            raise ValueError(f"no point of {GROUP_DEFAULT} at {_where(key)}")
    m8, floor, _ = found[GROUP_POINT][GROUP_DEFAULT]
    bar = m8 * (1 - floor)
    challengers = {}
    for kernel in GROUP_CHALLENGERS:
        m, reasons = found[GROUP_POINT].get(kernel, (None,))[0], []
        if m is None:
            reasons.append(f"no point at {_where(GROUP_POINT)}")
        elif not m < bar:
            reasons.append("not below the bar")
        for key in near:
            g8, f, _ = found[key][GROUP_DEFAULT]
            if kernel not in found[key]:
                reasons.append(f"no point at {_where(key)}")
            elif not found[key][kernel][0] <= g8 * (1 + f):
                reasons.append(f"{found[key][kernel][0]:.4f} above {g8 * (1 + f):.4f} at {_where(key)}")
        challengers[kernel] = (m, reasons)
    passed = sorted((m, kernel) for kernel, (m, reasons) in challengers.items() if not reasons)
    winner = GROUP_DEFAULT
    if passed:
        winner = min((kernel for m, kernel in passed if m <= passed[0][0] * (1 + floor)), key=GROUPS.get)
    read = [GROUP_POINT, *(near if any(m is not None and m < bar for m, _ in challengers.values()) else ())]
    wide = [(key, found[key][GROUP_DEFAULT][1]) for key in read if found[key][GROUP_DEFAULT][2]]
    return dict(winner=winner, m=m8, floor=floor, bar=bar, challengers=challengers, wide=wide)


def keep_rule(found, kernel):
    """Decision rule 4 for ``kernel``, rule 3's winner: m below 1 - F at order's 4096 and 8064 tokens, and at most
    1 + F at each other point (order's 2048, order-long's 11392, order-short's 2048 and 4096), each with its point's
    own F. A point of the files without ``kernel`` fails. Returns whether the rule holds, each point's (key, m, limit,
    below, ok) and the points of a wide floor."""
    checks, wide = [], []
    for key in sorted(found, key=lambda key: (ORDER_STEPS.index(key[0]), key[1])):
        below = key in KEEP_BELOW
        if kernel not in found[key]:
            checks.append((key, None, None, below, False))
            continue
        m, floor, is_wide = found[key][kernel]
        limit = 1 - floor if below else 1 + floor
        checks.append((key, m, limit, below, m < limit if below else m <= limit))
        if is_wide:
            wide.append((key, floor))
    return all(check[-1] for check in checks), checks, wide


def _unresolved(wide):
    return ("; unresolved: " + ", ".join(f"{_where(key)}'s floor {floor:.4f} passes {WIDE_FLOOR}"
                                         for key, floor in wide) + " (the wide-floor stop rule)") if wide else ""


def group_size_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py group-size",
                                 description="gate 16's decision rules 3 and 4 on the points of its sweep (CPU)")
    ap.add_argument("points", type=Path, nargs="+", help="points.csv of S1, and of S1b and S2 when they ran")
    args = ap.parse_args(argv)
    try:
        found = read_points(args.points)
        rule3 = group_size(found)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    winner, default = GROUPS[rule3["winner"]], GROUPS[GROUP_DEFAULT]
    head = f"G = {default} stays" if winner == default else f"G = {winner} replaces G = {default}"
    parts = [f"{kernel} {'none' if m is None else f'{m:.4f}'}: {', '.join(reasons) or 'passes'}"
             for kernel, (m, reasons) in rule3["challengers"].items()]
    print(f"rule 3: {head}. At {_where(GROUP_POINT)} the bar is m({GROUP_DEFAULT}) {rule3['m']:.4f} x "
          f"(1 - {rule3['floor']:.4f}) = {rule3['bar']:.4f}; " + "; ".join(parts) + _unresolved(rule3["wide"]))
    holds, checks, wide = keep_rule(found, rule3["winner"])
    parts = [f"{_where(key)} no point" if m is None else
             f"{_where(key)} {m:.4f} {('<' if below else '<=') if ok else ('not below' if below else 'above')} "
             f"{limit:.4f}" for key, m, limit, below, ok in checks]
    print(f"rule 4: {rule3['winner']} {'holds at every point' if holds else 'fails'}: " + ", ".join(parts)
          + _unresolved(wide))
    return 0 if holds else 1


def _ints(text, what, ap):
    try:
        values = tuple(int(v) for v in text.split(",") if v.strip())
    except ValueError:
        ap.error(f"{what} is whole numbers separated by commas, not {text!r}")
    return values


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=tuple(STEPS),
                    help="check (decision rule 1) or smoke (A1) of gate 14, order (S1), order-long (S1b) or "
                         "order-short (S2) of gate 16, tiles, gate 33's tile screen, rows and rows-smoke, gate "
                         "39's screens, steady, the steady pair at 4,096 tokens, or real, the same steady pattern on "
                         "a real pair activation at --real-target's run bucket")
    ap.add_argument("--env", required=True, choices=ENVIRONMENTS,
                    help=f"the environment that runs this process; {OUTSIDE_ENV} runs ours and its copy beside the "
                         f"outside kernels ({', '.join(OUTSIDE_KERNELS)})")
    ap.add_argument("--level", help="kernel, operation or both, separated by commas (default: the step's)")
    ap.add_argument("--kernels", help=f"of {', '.join(KERNELS)}, separated by commas or by +, as sbatch splits "
                                      "--export at each comma (default: the step's)")
    ap.add_argument("--tile", choices=CHOOSABLE, help="a variant of gate 39 that joins the kernels (the chosen variant "
                                                       f"of rows-smoke), never {', '.join(TIMED_ONLY)}, a timed "
                                                       "comparison only")
    ap.add_argument("--shapes", help="token counts, separated by commas (default: the step's)")
    ap.add_argument("--accuracy-only", help="shapes of --shapes that run the kernel level untimed and no operation "
                                            "level (default: the step's)")
    ap.add_argument("--head-dims", help="head sizes: 32, the trunk pairformer (default: 32)")
    ap.add_argument("--operation-shapes", help="token counts of the operation level (default: the step's, else the "
                                               "shapes of --shapes that --accuracy-only leaves out)")
    ap.add_argument("--rounds", type=int, default=None, help="timed rounds after one untimed call (default: the "
                                                             "step's, else 7)")
    ap.add_argument("--warmup-s", type=float, default=None,
                    help="seconds of kernel-level calls of claude-kit, else ours, before the first case "
                         "(default: the step's)")
    ap.add_argument("--steady-s", type=float, default=None,
                    help="the steps steady and real only: seconds of each kernel's timed calls alone and back to back "
                         "in each round (default: the step's)")
    ap.add_argument("--real-target", choices=tuple(REAL_TARGETS),
                    help="the step real only: the target whose real pair activation the step times, so that the "
                         "target's run bucket is the step's one length")
    ap.add_argument("--real-size", choices=("legacy", "natural"), default="legacy")
    ap.add_argument("--capture-pass", type=int, default=CAPTURE_PASS, help="one-based trunk pass to capture")
    ap.add_argument("--capture-layer", type=int, default=CAPTURE_LAYER, help="zero-based pairformer layer")
    ap.add_argument("--real-node", choices=ORIENTATIONS,
                    help="independently capture this node only, required for natural sizing")
    ap.add_argument("--natural-padding-atol", type=float,
                    help="diagnostic absolute tolerance only, never calibrated scientific transform acceptance")
    ap.add_argument("--node", default="", help="the node, for the record")
    ap.add_argument("--card", default="", help="the card of node_cards.tsv, for the record")
    ap.add_argument("--out", type=Path, help="the data file")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop; needs no CUDA")
    ap.add_argument("--reference-gib", type=float, default=12.0, help="GPU memory for one chunk of the reference")
    ap.add_argument("--precheck-timeout", type=int, default=900, help="seconds for each kernel's pre-check")
    ap.add_argument("--precheck-budget", type=int, default=PRECHECK_BUDGET_S,
                    help=f"seconds for all the children of {KIT_KERNEL}'s pre-check at every length (default "
                         f"{PRECHECK_BUDGET_S})")
    ap.add_argument("--no-precheck", dest="precheck", action="store_false", help="no child process before the run")
    args = ap.parse_args(argv)
    step = STEPS[args.step]
    if args.kernels:
        args.kernels = tuple(args.kernels.replace("+", ",").split(","))
    elif args.env == OUTSIDE_ENV:   # ours and its copy, the yardstick, beside the outside kernels
        kit = bool(os.environ.get(KIT_ENV))
        args.kernels = ("ours", "ours-copy", *(name for name in OUTSIDE_KERNELS if name != KIT_KERNEL or kit))
        if KIT_KERNEL not in args.kernels:   # no kernel takes k10's place
            print(f"== {KIT_KERNEL} left out of the outside kernels: {KIT_ENV} is unset", flush=True)
    else:
        args.kernels = step["kernels"]
    if args.env == OUTSIDE_ENV and not set(args.kernels) & set(OUTSIDE_KERNELS):
        ap.error(f"--env {OUTSIDE_ENV} runs an outside kernel of {', '.join(OUTSIDE_KERNELS)}, and --kernels names "
                 "none. Nothing ran")
    if args.env != OUTSIDE_ENV and set(args.kernels) & set(OUTSIDE_KERNELS):
        ap.error(f"{', '.join(sorted(set(args.kernels) & set(OUTSIDE_KERNELS)))} runs in --env {OUTSIDE_ENV} only, "
                 "whose pin names its library")
    if args.tile and args.tile not in args.kernels:
        args.kernels = (*args.kernels, args.tile)
    args.levels = tuple(args.level.split(",")) if args.level else step["levels"]
    args.warmup_s = step.get("warmup_s", 0.0) if args.warmup_s is None else args.warmup_s
    args.rounds = step.get("rounds", 7) if args.rounds is None else args.rounds
    if args.steady_s is not None and "steady_s" not in step:   # the other steps time one call of each kernel a round
        ap.error(f"--steady-s serves the steps {' and '.join(STRETCH_STEPS)} only, not {args.step}")
    args.steady_s = step.get("steady_s", 0.0) if args.steady_s is None else args.steady_s
    if args.capture_pass < 1 or not 0 <= args.capture_layer < 48:
        ap.error("capture requires a positive pass and layer in [0, 48)")
    changed_scope = (args.capture_pass, args.capture_layer) != (CAPTURE_PASS, CAPTURE_LAYER)
    if args.natural_padding_atol is not None and (not math.isfinite(args.natural_padding_atol)
                                                or args.natural_padding_atol < 0):
        ap.error("--natural-padding-atol requires a finite nonnegative value")
    if args.natural_padding_atol is not None and args.real_size != "natural":
        ap.error("--natural-padding-atol serves natural real sizing only")
    if args.step != "real" and (changed_scope or args.natural_padding_atol is not None):
        ap.error("capture scope and padding tolerance serve step real only")
    if changed_scope and (args.real_size != "natural" or args.precheck):
        ap.error("alternate capture scope requires natural sizing and --no-precheck")
    if args.step != "real" and (args.real_size != "legacy" or args.real_node):
        ap.error("--real-size and --real-node serve step real only")
    if args.real_node and args.real_size == "legacy" and args.precheck:
        ap.error("independent real node capture requires --no-precheck")
    if args.real_target is not None and args.step != "real":
        ap.error(f"--real-target serves the step real only, not {args.step}")
    if args.step == "real":
        if args.real_target is None:
            ap.error(f"the step real takes --real-target, one of {', '.join(REAL_TARGETS)}")
        # The real target fixes the one measured bucket.
        wanted = REAL_TARGETS[args.real_target]
        bucket = (wanted.tokens if args.real_size == "natural" else wanted.bucket,)
        step = dict(step, shapes=bucket, accuracy_only=bucket, operation_shapes=bucket)
    args.shapes_given = bool(args.shapes)
    args.shapes = _ints(args.shapes, "--shapes", ap) if args.shapes else step["shapes"]
    args.accuracy_only = (_ints(args.accuracy_only, "--accuracy-only", ap) if args.accuracy_only is not None
                          else tuple(n for n in step["accuracy_only"] if n in args.shapes))
    args.head_dims = _ints(args.head_dims, "--head-dims", ap) if args.head_dims else step.get("head_dims", tuple(LAYERS))
    if args.operation_shapes is not None:
        args.operation_shapes = _ints(args.operation_shapes, "--operation-shapes", ap)
    elif "operation_shapes" in step and not args.shapes_given:
        args.operation_shapes = step["operation_shapes"]
    else:
        args.operation_shapes = tuple(n for n in args.shapes if n not in args.accuracy_only)
    if not args.kernels or set(args.kernels) - set(KERNELS) or len(set(args.kernels)) != len(args.kernels):
        ap.error(f"--kernels names each of {', '.join(KERNELS)} at most once, not {','.join(args.kernels)}")
    if not args.levels or set(args.levels) - set(LEVELS):
        ap.error(f"--level is kernel, operation or both, not {','.join(args.levels)}")
    if not args.shapes or min(args.shapes) <= MIDDLE_KEY + PADDED_TOKENS:
        ap.error(f"--shapes holds token counts above {MIDDLE_KEY + PADDED_TOKENS}")
    if set(args.accuracy_only) - set(args.shapes):
        ap.error("--accuracy-only names shapes of --shapes only")
    if args.operation_shapes and min(args.operation_shapes) <= MIDDLE_KEY + PADDED_TOKENS:
        ap.error(f"--operation-shapes holds token counts above {MIDDLE_KEY + PADDED_TOKENS}")
    if not args.head_dims or set(args.head_dims) - set(LAYERS):
        ap.error(f"--head-dims is {', '.join(map(str, LAYERS))}, not {args.head_dims}")
    if args.rounds < 1:
        ap.error("--rounds is 1 or more")
    if args.warmup_s < 0:
        ap.error("--warmup-s is 0 or more")
    if "steady_s" in step and args.steady_s <= 0:
        ap.error(f"the step {args.step} takes --steady-s above 0, the seconds of each kernel's stretch")
    if "steady_s" in step and args.rounds % 2:
        ap.error(f"the step {args.step} takes an even --rounds, as every second round reverses the order, not "
                 f"{args.rounds}")
    if args.step == "real":
        wanted = REAL_TARGETS[args.real_target]
        expected = (wanted.tokens if args.real_size == "natural" else wanted.bucket,)
        if args.real_size == "natural" and (not args.real_node or args.precheck):
            ap.error("natural real requires --real-node and --no-precheck until child routing supports it")
        if (args.shapes != expected or args.operation_shapes != expected or args.accuracy_only != expected
                or args.head_dims != (32,) or set(args.levels) != set(LEVELS)):
            ap.error("real requires its pinned bucket, head size 32, both levels and untimed kernel accuracy")
        if "ours" not in args.kernels:
            ap.error("real requires ours as the same-input accuracy reference")
    if args.out is None and not args.dry_run:
        ap.error("--out names the data file")
    return args


def print_plan(args):
    cases = plan(args)
    kernels = kernel_order(args.kernels)
    print(f"plan: step {args.step}{f' of the real target {args.real_target}' if args.real_target else ''}, "
          f"environment {args.env}, kernels {','.join(kernels)}, levels "
          f"{','.join(args.levels)}, shapes {','.join(map(str, args.shapes))}, accuracy only "
          f"{','.join(map(str, args.accuracy_only)) or 'none'}, head sizes {','.join(map(str, args.head_dims))}, "
          f"{args.rounds} rounds{f' of {args.steady_s:g} s of each kernel alone' if args.steady_s else ''}, "
          f"operation shapes {','.join(map(str, args.operation_shapes)) or 'none'}, warm-up "
          f"{args.warmup_s:g} s, out {args.out}")
    if args.real_target:
        print(f"capture: size={args.real_size}, node={args.real_node or 'legacy-reused-starting'}, "
              f"pass={args.capture_pass}, layer={args.capture_layer}, padding_atol={args.natural_padding_atol}")
    for case in cases:
        extra = "" if case.middle_masked_key is None else f" masked_key={case.middle_masked_key}"
        print(f"case {case.level} {case.orientation} n={case.n_tokens} head={case.head_dim} rows={case.band_rows} "
              f"{case.input_dtype}{extra} {'timed' if case.timed else 'untimed'}")
    print(f"{len(cases)} cases, {len(cases) * len(kernels)} rows; columns {','.join(COLUMNS)}")
    if KIT_KERNEL in kernels:   # the check of each file of the kit; a failed check makes not_runnable rows, not a stop
        root = os.environ.get(KIT_ENV)
        verdicts = kit_check(root)[0] if root else [("the kit's folder", False, f"unknown: {KIT_ENV} is unset")]
        for rel, _, text in verdicts:
            print(f"kit check: {rel} {text}")


def check_environment(env):
    """Exit 2 when an environment does not hold the package and the version of its pin (ENV_PINS): BioIR 0.2.0 in the
    CuTe environment, cuEquivariance 0.12.0 in the outside one. It reads the package metadata and imports nothing."""
    if env not in ENV_PINS:
        return
    packages, want = ENV_PINS[env]
    found = version(packages)
    if found != want:
        print(f"FAIL: --env {env} needs {' or '.join(packages)} {want}, and {sys.prefix} holds {found or 'none'}",
              file=sys.stderr)
        raise SystemExit(2)


# clocks (CPU): the SM, L2 and DRAM clocks of each profiled launch on ncu's raw page (triattn_job.sh,
# TRIATTN_NCU_CLOCK), so the rows of two jobs show whether they ran at one clock. A page without a clock's column reads
# n/a for that clock.
NCU_CLOCKS = {"sm": "sm__cycles_elapsed.avg.per_second", "l2": "lts__cycles_elapsed.avg.per_second",
              "dram": "dram__cycles_elapsed.avg.per_second"}


def ncu_clocks(path):
    """Each launch of a raw page (``--print-units base``, so in Hz): its ID, its kernel, and its SM, L2 and DRAM clocks
    in GHz, None where the page has no such value."""
    _, rows = ncu_launch_rows(path)
    launches = []
    for row in rows:
        hz = {name: _number(row.get(metric)) for name, metric in NCU_CLOCKS.items()}
        launches.append({"launch": row["ID"], "kernel": row.get("Kernel Name", ""),
                         **{f"{name}_ghz": None if v is None else v / 1e9 for name, v in hz.items()}})
    return launches


def clocks_main(argv):
    ap = argparse.ArgumentParser(prog="triattn_bench.py clocks", description="the clocks of each profiled launch (CPU)")
    ap.add_argument("raw_csv", type=Path, help="ncu --import REPORT --page raw --csv --print-units base")
    ap.add_argument("--out", type=Path, required=True, help="clocks.tsv: one line for each launch")
    ap.add_argument("--label", default="", help="the row and the clock mode, which the summary line names")
    args = ap.parse_args(argv)
    launches = ncu_clocks(args.raw_csv)
    columns = ["launch", "kernel", *(f"{name}_ghz" for name in NCU_CLOCKS)]
    with open(args.out, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows({k: f"{v:.4f}" if isinstance(v, float) else ("n/a" if v is None else v) for k, v in row.items()}
                      for row in launches)
    ranges = []
    for name, label in zip(NCU_CLOCKS, ("SM", "L2", "DRAM")):
        values = [row[f"{name}_ghz"] for row in launches if row[f"{name}_ghz"] is not None]
        ranges.append(f"{label} {min(values):.4f} to {max(values):.4f} GHz" if values else f"{label} n/a")
    print(f"clocks {args.label}: {len(launches)} launches, {', '.join(ranges)}", flush=True)
    return 0


def run_shapes(rows, ap):
    """The token counts of the ok rows of ours, the run's own lengths, for ``bits --run-shapes``: rows-smoke runs
    2,048 and 4,096 tokens in K1 and 4,096 and 8,064 in K2 (gate 39). Stops ``ap`` when the rows hold none."""
    shapes = sorted({int(row["n_tokens"]) for row in rows if row["kernel"] == "ours" and row["status"] == "ok"})
    if not shapes:
        ap.error("--run-shapes reads the run's lengths from the ok rows of ours, and the rows hold none")
    return shapes


def _shapes_option(shapes):
    """The option --shapes of parse_args for the token counts ``shapes``, or none."""
    return ["--shapes", ",".join(map(str, shapes))] if shapes else []


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["clocks"]:
        return clocks_main(argv[1:])
    if argv[:1] == ["merge"]:
        return merge_main(argv[1:])
    if argv[:1] == ["precheck"]:
        return precheck_main(argv[1:])
    if argv[:1] == ["ncu"]:
        return ncu_main(argv[1:])
    if argv[:1] == ["ncu-check"]:
        return ncu_check_main(argv[1:])
    if argv[:1] == ["rule1"]:
        return rule1_main(argv[1:])
    if argv[:1] == ["bits"]:
        return bits_main(argv[1:])
    if argv[:1] == ["settled"]:
        return settled_main(argv[1:])
    if argv[:1] == ["real-settled"]:
        return real_settled_main(argv[1:])
    if argv[:1] == ["accuracy"]:
        return accuracy_main(argv[1:])
    if argv[:1] == ["left"]:
        return left_main(argv[1:])
    if argv[:1] == ["group-size"]:
        return group_size_main(argv[1:])
    if argv[:1] == ["sass-ops"]:
        return sass_ops_main(argv[1:])
    if argv[:1] == ["versions"]:
        print(json.dumps(versions(), sort_keys=True))
        return 0
    args = parse_args(argv)
    if args.env == OUTSIDE_ENV:   # the job's plan step: an environment without the outside kernel stops it (exit 2)
        check_environment(args.env)
    if args.dry_run:
        print_plan(args)
        return 0
    check_environment(args.env)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
