"""Probe the pinned CuTe DSL toolchain and sm_90a attention features.

Setup and commands: README.md. FEATURES maps each probe to its API and PTX evidence.
Compiles and GPU cases use isolated processes so an abort or hung kernel cannot hide
other results. Keep the process timeouts, wait budgets and status flags intact.

Compile, run and cache checks verify every CUTLASS DSL wheel file against its RECORD
hash, with libs-cu13 authoritative for paths also written by libs-base. Mixed builds fail
before compilation. SASS checks retain register/spill checks, instruction comparisons,
storage mirrors and ptxas's serialized-wgmma evidence for each build.

Exact integer wgmma inputs must match PyTorch bit for bit; random RS and SS results must
also match. TMA validates its view, box and transaction count before launching; copies
must preserve bits with clear wait-status flags, and the fence must observe every CTA.
Attention cases retain the float32 reference, production-kernel and build-bit checks.
Two fresh cache processes share only the file cache; KEEP disables that cache.
"""

from __future__ import annotations

import argparse
import base64
import collections
import csv
import faulthandler
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "cute_sm90_kernels.py"

# Phase 1 of M2's math (gate 21): the changes of each row's build (triattn_sm90.M2_CHANGES), by the row's name after
# "sm90-", with "_" for "-". The feed row "sm90-feed-f" runs the feed build with change F's loaders
M2_PHASE1_ROWS = {"f": ("f",), "a": ("a",), "b1": ("b1",), "fab1": ("f", "a", "b1"), "fab1_n8": ("f", "a", "b1", "n8")}
M2_LENGTH_SUFFIXES = ("", "_4096", "_8064")    # the compile shape, then both lengths of jobs E1 and E2
# Phase 2 (gate 21, "Phase 2 of M2's math"): phase 1's decision row with each change of phase 2 and with all three.
# The speed check's rows of the decision row (decision rule 11): its math build, and the feed build "sm90-feed-fh"
# with change F's loaders and change H's ring
M2_PHASE2_ROWS = {f"fab1_n8_{name}": ("f", "a", "b1", "n8", *changes)
                  for name, changes in (("w", ("w",)), ("pv", ("pv",)), ("h", ("h",)), ("wpvh", ("w", "pv", "h")))}
# Phase 3 (gate 21, "The changes of phase 3"): the kept build, phase 1's decision row with PV, and change PF on it
M2_KEPT = M2_PHASE2_ROWS["fab1_n8_pv"]
M2_PHASE3_ROWS = {"fab1_n8_pv_pf": (*M2_KEPT, "pf")}

# The kernels, by probe: the class of cute_sm90_kernels.py and its constructor's arguments. Trivial is the control: a
# kernel with no feature of step 1, so its failure blames the toolchain and not the features.
PROBES = {
    "trivial": ("Trivial", ()),
    "wgmma_ss": ("WgmmaTile", (False,)),
    "wgmma_rs": ("WgmmaTile", (True,)),
    "tma_4d": ("TmaTile", ()),
    "bulk": ("BulkSlot", ()),
    "fence": ("WaveFence", ()),
    "regsplit": ("RegisterSplit", ()),
    # step 1's kernels (src/kernels/_triattn_sm90_cute.py): the decode of its schedule, the accumulator's fragment
    # that the staged bias must follow, and M1, the traffic replica, in its two builds: the design's producer, and
    # M1's producer of one warp, the CUDA test's control (compile only, as the replica stages run it). The layouts are
    # static, so each shape is a build of its own: replica_4096 is the design's build at the speed check's 4,096 tokens
    "decode": ("DecodeProbe", ()),
    "fragment": ("FragmentProbe", ()),
    "replica": ("Replica", (True,)),
    "replica_m1": ("Replica", (False,)),
    "replica_4096": ("Replica", (True,)),
    # M2, the full kernel (compile only): at the compile shape and at the two lengths of the speed check, job D1,
    # with the feed and math builds of D1's rows at those lengths
    "attention": ("Attention", ()),
    "attention_4096": ("Attention", ()),
    "attention_8064": ("Attention", ()),
    "attention_feed_4096": ("Attention", ("feed",)),
    "attention_feed_8064": ("Attention", ("feed",)),
    "attention_math_4096": ("Attention", ("math",)),
    "attention_math_8064": ("Attention", ("math",)),
    # B4c's SS switch: at the compile shape and at job P1's 4,096 tokens, the length of the row sm90-ss
    "attention_ss": ("Attention", ("design", False)),
    "attention_ss_4096": ("Attention", ("design", False)),
    # phase 1 of M2's math: each row's build at the compile shape and at both lengths, and the feed row at both lengths
    **{f"attention_{row}{suffix}": ("Attention", ("design", True, changes))
       for row, changes in M2_PHASE1_ROWS.items() for suffix in M2_LENGTH_SUFFIXES},
    **{f"attention_feed_f{suffix}": ("Attention", ("feed", True, ("f",))) for suffix in M2_LENGTH_SUFFIXES[1:]},
    # phase 2: each row's build at the compile shape and at both lengths of jobs E3 and E4, and the speed check's math
    # and feed builds of the decision row at both lengths
    **{f"attention_{row}{suffix}": ("Attention", ("design", True, changes))
       for row, changes in M2_PHASE2_ROWS.items() for suffix in M2_LENGTH_SUFFIXES},
    **{f"attention_math_fab1_n8_wpvh{suffix}": ("Attention", ("math", True, M2_PHASE2_ROWS["fab1_n8_wpvh"]))
       for suffix in M2_LENGTH_SUFFIXES[1:]},
    **{f"attention_feed_fh{suffix}": ("Attention", ("feed", True, ("f", "h"))) for suffix in M2_LENGTH_SUFFIXES[1:]},
    # phase 3: the math build of the kept build, sm90-fab1-n8-pv, at both lengths of job E5, for rule 8. Each row's
    # build at the compile shape and at both lengths of job E6, and the math build of each at both lengths
    **{f"attention_math_fab1_n8_pv{suffix}": ("Attention", ("math", True, M2_KEPT))
       for suffix in M2_LENGTH_SUFFIXES[1:]},
    **{f"attention_{row}{suffix}": ("Attention", ("design", True, changes))
       for row, changes in M2_PHASE3_ROWS.items() for suffix in M2_LENGTH_SUFFIXES},
    **{f"attention_math_{row}{suffix}": ("Attention", ("math", True, changes))
       for row, changes in M2_PHASE3_ROWS.items() for suffix in M2_LENGTH_SUFFIXES[1:]},
}
REPLICA_BUILDS = ("replica", "replica_m1", "replica_4096")    # each must set the registers and spill nothing
ATTENTION_BUILDS = tuple(p for p in PROBES if p.startswith("attention"))    # the same for each build of M2
SS_BUILDS = tuple(p for p in ATTENTION_BUILDS if "_ss" in p)    # Q K^T in the SS form, P V in the RS form
RS_BUILDS = tuple(p for p in ATTENTION_BUILDS if "_feed_" not in p and p not in SS_BUILDS)    # the RS form only
# The order of the GPU run: the wgmma pair first, as it answers (c), then the fence, whose spins end at SPIN_LIMIT.
# Three probes can hang until the process's timeout, so they come last: setmaxnreg.inc waits for registers that a
# wrong entry count never frees, and a wrong byte count leaves an mbarrier wait open.
RUN_ORDER = ("trivial", "wgmma", "fence", "decode", "fragment", "regsplit", "bulk", "tma_4d", "replica")
COMPILE_TIMEOUT_S = 300    # the limit of one kernel's compile process
RUN_ONE_TIMEOUT_S = 25     # the limit of one probe's GPU process: about 8 s of imports and under 1 s of work

_WGMMA = r"wgmma\.mma_async\.sync\.aligned\.m64n32k16\.f32\.bf16\.bf16\s*\{[^}]*\}\s*,\s*"
# Each feature of step 1: (feature, probe, API names that the kernel source holds, PTX patterns that must all match
# the probe's PTX). The PTX syntax follows the PTX ISA. The first dump of job C replaces any pattern it refutes.
FEATURES = (
    ("a plain kernel compiles without a GPU (the control)", "trivial", ("class Trivial",),
     (r"\.entry\s", r"\bst\.global")),
    ("wgmma m64n32k16, A from shared memory (SS)", "wgmma_ss", ("OperandSource.SMEM", "make_trivial_tiled_mma"),
     (_WGMMA + "%",)),
    ("wgmma m64n32k16, A from registers (RS)", "wgmma_rs", ("OperandSource.RMEM", "make_fragment_A"),
     (_WGMMA + r"\{",)),
    ("TMA tensor map of a strided 4-D view", "tma_4d", ("make_tiled_tma_atom", "CopyBulkTensorTileG2SOp",
                                                        "tma_partition"),
     # the destination may be shared::cta (CUTLASS DSL 4.5.2 writes it) or shared::cluster
     (r"cp\.async\.bulk\.tensor\.4d\.shared::(cta|cluster)\.global\.[\w.:]*mbarrier::complete_tx::bytes",)),
    ("TMA L2 cache hint (evict-last policy)", "tma_4d", ("cache_policy=", "createpolicy"),
     (r"createpolicy\.fractional\.L2::evict_last", r"cp\.async\.bulk\.tensor\.4d[^;]*L2::cache_hint")),
    ("mbarriers with a transaction count", "tma_4d", ("mbarrier_init", "mbarrier_arrive_and_expect_tx",
                                                     "mbarrier_try_wait", "WAIT_BUDGET_NS"),
     (r"mbarrier\.init", r"mbarrier\.arrive\.expect_tx", r"mbarrier\.try_wait")),
    ("bulk copy of a 16 KiB slot (cp.async.bulk)", "bulk", ("CopyBulkG2SOp", "group_bulk_copy_modes"),
     (r"cp\.async\.bulk\.shared::\w+\.global",)),
    ("register reallocation per warpgroup (24 / 160)", "regsplit", ("setmaxregister_decrease",
                                                                    "setmaxregister_increase"),
     (r"setmaxnreg\.dec\.sync\.aligned\.u32\s+24\b", r"setmaxnreg\.inc\.sync\.aligned\.u32\s+160\b",
      r"\.reqntid\s+512\b", r"\.minnctapersm\s+1\b")),
    ("acquire load, gpu scope", "fence", ('sem="acquire"',), (r"\bld\.[\w.:]*acquire\.gpu",)),
    # PTX ISA 9.4, sections 9.7.15.5 (atom) and 9.7.15.6 (red): "If the .scope qualifier is absent, .gpu scope is
    # assumed by default." So release with .gpu or with no scope passes, in any order; .cta, .cluster or .sys fails.
    ("release atomic add, gpu scope", "fence", ('sem="release"', "atomic_add"),
     (r"\b(?:atom|red)(?=(?:\.[\w:]+)*\.release\b)(?=(?:\.[\w:]+)*\.add\b)"
      r"(?!(?:\.[\w:]+)*\.(?:cta|cluster|sys)\b)(?:\.[\w:]+)+",)),
    ("nanosleep by inline PTX", "fence", ("nanosleep.u32", "llvm.inline_asm"), (r"nanosleep\.u32",)),
    ("%globaltimer", "fence", ("read_ptx_sreg_globaltimer",), (r"%globaltimer",)),
    ("step 1: the kernel's decode of the schedule", "decode", ("def decode(",), (r"\.entry\s",)),
    ("step 1: the accumulator fragment of m64n32k16", "fragment", ("partition_C(identity)",), (r"\.entry\s",)),
    ("step 1: M1, the traffic replica", "replica", ("class Replica", "bounded_wait("),
     (r"cp\.async\.bulk\.tensor\.4d\.shared::(cta|cluster)\.global\.[\w.:]*mbarrier::complete_tx::bytes",
      r"cp\.async\.bulk\.shared::\w+\.global", r"setmaxnreg\.dec\.sync\.aligned\.u32\s+32\b",
      r"setmaxnreg\.inc\.sync\.aligned\.u32\s+160\b", r"\.minnctapersm\s+1\b", r"\bld\.[\w.:]*acquire\.gpu",
      r"nanosleep\.u32", r"%globaltimer", r"%clock64")),
    # M2: Q K^T and P V in the RS form (A in registers), the row sums against a tile of ones by m64n16k16, and the
    # exponents on MUFU
    ("step 1: M2, the full kernel", "attention", ("class Attention", "softmax_chunk(", "make_fragment_A"),
     (_WGMMA + r"\{", r"wgmma\.mma_async\.sync\.aligned\.m64n16k16\.f32\.bf16\.bf16\s*\{[^}]*\}\s*,\s*\{",
      r"\bex2\.approx", r"cp\.async\.bulk\.tensor\.4d\.shared::(cta|cluster)\.global",
      r"cp\.async\.bulk\.shared::\w+\.global", r"setmaxnreg\.dec\.sync\.aligned\.u32\s+32\b",
      r"setmaxnreg\.inc\.sync\.aligned\.u32\s+160\b", r"\.minnctapersm\s+1\b")),
)

# The SASS of the cubins: HGMMA's second operand is a register in the RS form and a descriptor in the SS form.
SASS_HGMMA = re.compile(r"HGMMA\.64x32x16\.F32\.BF16\S*\s+R\d+\s*,\s*(R\d+|gdesc)")
SASS_SPILL = re.compile(r"\b(LDL|STL)(\.\S+)?\s")
SASS_RECORDED = {   # recorded, not required: the names of these SASS instructions are not checked yet
    "USETMAXREG": r"\bUSETMAXREG\b", "NANOSLEEP": r"\bNANOSLEEP\b", "GLOBALTIMER": r"GLOBALTIMER",
    "UTMALDG": r"\bUTMALDG\b", "UBLKCP": r"\bUBLKCP\b", "LDG strong gpu": r"\bLDG\.E[\w.]*STRONG\.GPU",
    "SYNCS": r"\bSYNCS\.", "ATOM or RED": r"\b(ATOMG|REDG|RED)\b",
}

# wgmma's integer inputs lie in [-INT_RANGE, INT_RANGE]. BF16 holds each one exactly, and each float32 partial sum of
# K products is an integer of magnitude at most K * INT_RANGE^2, exact in any order of summation.
INT_RANGE = 4
# The TMA probe's view: K of a projection buffer [rows, tokens, PROJ], as src/ops/triangle.py:168-175 splits it
# (q, k, v and the gate, each of HEADS x 32 dims), seen as [tokens, dims, rows, heads]: token stride PROJ elements.
TMA_ROWS, TMA_TOKENS, HEADS = 3, 256, 4
PROJ = 4 * HEADS * 32
TMA_AT = (1, 2, 3)    # the tile, row and head that the probe loads


# The wheels of the CUTLASS DSL, by dist-info name. libs-cu13 comes first: its RECORD rules every path it lists.
CUTE_DISTS = ("nvidia_cutlass_dsl_libs_cu13", "nvidia_cutlass_dsl_libs_base", "nvidia_cutlass_dsl")


def _record_hashes(dist_info: Path) -> dict:
    """A RECORD's hashed rows: path, relative to site-packages, to its sha256 in RECORD's form."""
    rows = csv.reader((dist_info / "RECORD").read_text().splitlines())
    return {row[0]: row[1][len("sha256="):] for row in rows if len(row) >= 2 and row[1].startswith("sha256=")}


def _file_hash(path: Path) -> str:
    """The sha256 of a file in RECORD's form: URL-safe base64 without padding."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode()


def cute_env_check(site: Path) -> dict:
    """Every file of the CUTLASS DSL wheels in site-packages against its RECORD hash. libs-base writes 180 paths that
    libs-cu13 also writes, 99 of them with other bytes, and a parallel install keeps whichever copy came last. So
    libs-cu13's hash rules each path that it lists, and every other path takes the hash of the wheel that lists it."""
    infos = {name: sorted(site.glob(f"{name}-*.dist-info")) for name in CUTE_DISTS}
    problems = [f"{name}: {len(found)} dist-info folders, not 1" for name, found in infos.items() if len(found) != 1]
    if problems:
        return {"ok": False, "site": str(site), "checked": 0, "problems": problems}
    expected = {}
    for name in reversed(CUTE_DISTS):    # libs-cu13 last, so its hash wins on a shared path
        try:
            rows = _record_hashes(infos[name][0])
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            problems.append(f"{name}: unreadable RECORD ({type(exc).__name__}: {exc})")
            continue
        if not rows:    # a RECORD without one hashed row would check nothing of its wheel
            problems.append(f"{name}: RECORD holds no sha256 row")
        expected.update(rows)
    for rel, digest in sorted(expected.items()):
        path = site / rel
        try:
            if not path.is_file():
                problems.append(f"missing {rel}")
            elif _file_hash(path) != digest:
                problems.append(f"differs from its RECORD {rel}")
        except OSError as exc:
            problems.append(f"unreadable {rel} ({type(exc).__name__}: {exc})")
    if not expected:
        problems.append("no file of the CUTLASS DSL wheels was checked")
    return {"ok": not problems, "site": str(site), "checked": len(expected), "problems": problems,
            "wheels": [info[0].name for info in infos.values()]}


def require_clean_cute_env(out: Path) -> bool:
    """Print the environment, check its CUTLASS DSL files and write env_check.json; False on any problem."""
    out.mkdir(parents=True, exist_ok=True)
    check = cute_env_check(Path(sysconfig.get_paths()["purelib"]))
    check.update(prefix=sys.prefix, python=sys.executable)
    _write(out / "env_check.json", check)
    print(f"env {sys.prefix} (python {sys.executable}): {check['checked']} files of the CUTLASS DSL wheels, "
          f"{len(check['problems'])} problems", flush=True)
    for problem in check["problems"][:40]:
        print(f"  FAIL {problem}", flush=True)
    return check["ok"]


def tma_box_problems(shape, strides, elem_bytes: int, box, tx_bytes: int, smem_align: int,
                     base_addr: int | None = None) -> list:
    """The rules of a TMA tile load that a bad view breaks, checked on the host before a launch. shape, strides (in
    elements) and box follow the global view's modes. The tensor map needs a 16-byte aligned base, one unit-stride
    mode, every other stride a multiple of 16 bytes below 2^40, a box of 1 to 256 elements in each mode and no larger
    than the mode, and an inner box row of a multiple of 16 bytes. The box lands at a 128-byte aligned shared address,
    and the mbarrier's transaction count must equal the box's bytes, or the wait never ends."""
    problems = []
    if base_addr is not None and base_addr % 16:
        problems.append(f"the global address {base_addr:#x} is not 16-byte aligned")
    unit = [mode for mode, stride in enumerate(strides) if stride == 1]
    if len(unit) != 1:
        problems.append(f"{len(unit)} unit-stride modes, not 1")
    for mode, (size, stride, edge) in enumerate(zip(shape, strides, box)):
        if stride != 1 and ((stride * elem_bytes) % 16 or stride * elem_bytes >= 2 ** 40):
            problems.append(f"mode {mode}: a stride of {stride * elem_bytes} bytes is no multiple of 16 below 2^40")
        if not 1 <= edge <= min(256, size):
            problems.append(f"mode {mode}: a box of {edge} is outside 1 to min(256, {size})")
    if len(unit) == 1 and (box[unit[0]] * elem_bytes) % 16:
        problems.append(f"the inner box row of {box[unit[0]] * elem_bytes} bytes is no multiple of 16")
    if smem_align % 128:
        problems.append(f"the shared-memory alignment {smem_align} is no multiple of 128")
    box_bytes = elem_bytes
    for edge in box:
        box_bytes *= edge
    if tx_bytes != box_bytes:
        problems.append(f"the transaction count {tx_bytes} differs from the box's {box_bytes} bytes")
    return problems


def judge_copy(status: int, equal: bool) -> dict:
    """A copy probe's verdict: the kernel's status flag is 1 when an mbarrier wait passed its budget."""
    return {"timed_out": status != 0, "equal": equal, "passed": status == 0 and equal}


def exact_integer_bound(k: int, value_range: int) -> bool:
    """True when BF16 holds every integer of [-value_range, value_range] and float32 holds every partial sum of k
    products of them: so a dot product of such inputs is exact in any order of summation."""
    return value_range <= 256 and k * value_range * value_range < 2 ** 24


def ptx_evidence(ptx: str, patterns) -> tuple[list[str], list[str]]:
    """The patterns that the PTX holds and those it lacks."""
    found = [p for p in patterns if re.search(p, ptx, re.S)]
    return found, [p for p in patterns if p not in found]


def sass_summary(sass: str) -> dict:
    """HGMMA 64x32x16 forms, spill instructions and the counts of SASS_RECORDED in one SASS listing."""
    return {"hgmma": sorted({"rs" if m.group(1).startswith("R") else "ss" for m in SASS_HGMMA.finditer(sass)}),
            "spills": len(SASS_SPILL.findall(sass)),
            "counts": {name: len(re.findall(p, sass)) for name, p in SASS_RECORDED.items()}}


def sass_checks(summaries: dict) -> dict:
    """The required SASS facts: RS in wgmma_rs, SS alone in wgmma_ss, USETMAXREG in regsplit and in each build of the
    replica, no spill anywhere, each build of the replica among the listings. ptxas can drop a setmaxnreg without a
    spill, so each build's split needs its own check."""
    def get(probe):
        return summaries.get(probe, {"hgmma": [], "spills": 0, "counts": {}})
    builds = REPLICA_BUILDS + ATTENTION_BUILDS
    return {"wgmma_rs has the RS form": "rs" in get("wgmma_rs")["hgmma"],
            "wgmma_ss has the SS form only": get("wgmma_ss")["hgmma"] == ["ss"],
            "regsplit sets the registers": get("regsplit")["counts"].get("USETMAXREG", 0) >= 2,
            **{f"{p} sets the registers": get(p)["counts"].get("USETMAXREG", 0) >= 2 for p in builds},
            **{f"{p} has the RS form only": get(p)["hgmma"] == ["rs"] for p in RS_BUILDS},
            **{f"{p} has the SS form": "ss" in get(p)["hgmma"] for p in SS_BUILDS},
            "no LDL or STL": (all(s["spills"] == 0 for s in summaries.values()) and set(builds) <= summaries.keys())}


# Phase 1 of M2's math (gate 21, B6f, prediction P31, stop rule 13): the SASS of each build without its addresses,
# encodings and kernel names, the counts of these opcodes and of each HGMMA shape, and the marks of each change
SASS_COUNTED = ("FMNMX", "FSEL", "LOP3", "LDG", "ATOMS", "SHFL", "VOTE")
SASS_LINE = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s+([@A-Z][^;]*?)\s*;")
SASS_KERNEL = re.compile(r"^\s*\.global\s+(\S+)", re.M)
SASS_RELEASE = re.compile(r"^(MEMBAR\.ALL\.CTA|FENCE\.VIEW\.ASYNC\.S|SYNCS\.ARRIVE\S*)")
# The split probe's word: field 4 of the producer's row of the failure record, after the 16 mbarriers of 8 bytes
# (_triattn_sm90_cute.py, Storage), the compare-and-swap that change F removes
SPLIT_WORD = re.compile(r"\bATOMS\.CAS\S*\s+[^,]+,\s*\[[^\]]*\+0xa0\]")
SASS_TEST_VOTE = re.compile(r"^VOTEU?\.ANY\s+U?P\d+,\s*!?U?P\d+$")    # a vote of a predicate into a predicate
A_FSEL_CUT = 128    # change A: the mask's select of each of a thread's 32 scores in each of 4 chunks (P31)
B1_VOTES = 16       # change B1: one vote more for each of 4 row slots in each of 4 chunks


def sass_instructions(sass: str) -> list:
    """The instructions of a listing in order, with their predicates and operands, without addresses, encodings,
    directives and labels. Each kernel's name becomes ``<kernel>``."""
    names = sorted(set(SASS_KERNEL.findall(sass)), key=len, reverse=True)
    name = re.compile("|".join(rf"(?<![\w$.]){re.escape(n)}(?![\w$])" for n in names)) if names else None
    out = []
    for line in sass.splitlines():
        m = SASS_LINE.match(line)
        if m:
            text = name.sub("<kernel>", m.group(1)) if name else m.group(1)
            out.append(" ".join(text.split()))
    return out


def sass_compare(new: str, ref: str) -> dict:
    """Two listings, instruction for instruction (``sass_instructions``): equal, the counts, and the first place where
    they differ, with both instructions there."""
    a, b = sass_instructions(new), sass_instructions(ref)
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
    return {"equal": a == b and bool(a), "instructions": len(a), "ref_instructions": len(b), "first_difference": first,
            "new": a[first] if first is not None and first < len(a) else None,
            "ref": b[first] if first is not None and first < len(b) else None}


def sass_counts(sass: str) -> dict:
    """The counts of SASS_COUNTED by opcode, of each HGMMA shape, of FENCE.VIEW.ASYNC.S, of the split probe's
    compare-and-swap, of the votes of a test (``VOTE.ANY`` or ``VOTEU.ANY`` of a predicate, as of a row's growth, not
    an active mask's), and the order of the releases: each MEMBAR.ALL.CTA, FENCE.VIEW.ASYNC.S and arrival, in order."""
    instructions = [i.split(None, 1)[1] if i.startswith("@") else i for i in sass_instructions(sass)]
    ops = [i.split()[0] for i in instructions]
    counts = {name: sum(1 for op in ops if op.split(".")[0] == name) for name in SASS_COUNTED}
    counts["votes of a test"] = sum(1 for i in instructions if SASS_TEST_VOTE.match(i))
    for op in ops:
        if op.startswith("HGMMA."):
            shape = op.split(".")[1]
            counts[f"HGMMA.{shape}"] = counts.get(f"HGMMA.{shape}", 0) + 1
    counts["FENCE.VIEW.ASYNC.S"] = sum(1 for op in ops if op == "FENCE.VIEW.ASYNC.S")
    counts["split probe CAS"] = sum(1 for i in instructions if SPLIT_WORD.search(i))
    counts["releases"] = [op for op in ops if SASS_RELEASE.match(op)]
    return counts


def phase1_sass_checks(listings: dict) -> dict:
    """Stop rule 13 and prediction P31 on the SASS of one compile, ``listings``: build -> listing. Each build of phase 1
    against M2's build of its length (the feed build for sm90-feed-f): its SASS differs, it keeps the count of
    FENCE.VIEW.ASYNC.S and the order of each release, and it shows the mark of each of its changes. F: no
    compare-and-swap of the split probe. A: at least A_FSEL_CUT fewer FSEL and fewer LDG, as the key bits go. The
    padded rows' branch keeps the static count of FMNMX, so only the executed count falls. B1: B1_VOTES more votes of
    a test. n8: HGMMA 64x8x16 and no 64x16x16 for the row sums. A build with several changes reads the marks of A and
    B1 against M2's counts plus the change in each count that each of its other changes gives alone at that length
    (``sm90-f``, ``sm90-a`` and ``sm90-b1``). n8 adds 0, as job C5a's first run showed that it moves none of them."""
    counts = {build: sass_counts(text) for build, text in listings.items()}
    checks = {}
    for suffix in M2_LENGTH_SUFFIXES:
        base = f"attention{suffix}"
        alone = {"f": f"attention_f{suffix}", "a": f"attention_a{suffix}", "b1": f"attention_b1{suffix}"}
        deltas = {c: _count_delta(counts, build, base) for c, build in alone.items()}
        deltas["n8"] = dict.fromkeys(MARKED_COUNTS, 0)    # fab1_n8 against fab1 would read A and B1 as fab1's
        for row, changes in M2_PHASE1_ROWS.items():
            checks.update(_phase1_build_checks(f"attention_{row}{suffix}", base, changes, listings, counts, deltas))
    for suffix in M2_LENGTH_SUFFIXES[1:]:
        checks.update(_phase1_build_checks(f"attention_feed_f{suffix}", f"attention_feed{suffix}", ("f",), listings,
                                           counts, {}))
    return checks


MARKED_COUNTS = ("FSEL", "LDG", "votes of a test")


def _count_delta(counts, build, base) -> dict:
    """The change in each count of MARKED_COUNTS from ``base`` to ``build``, 0 without both listings."""
    if build not in counts or base not in counts:
        return dict.fromkeys(MARKED_COUNTS, 0)
    return {k: counts[build][k] - counts[base][k] for k in MARKED_COUNTS}


def _phase1_build_checks(build, base, changes, listings, counts, deltas) -> dict:
    if build not in listings or base not in listings:
        return {f"{build} and {base} have listings": False}
    c, b = counts[build], counts[base]

    def without(change):    # M2's counts plus what each other change of the build gives alone
        return {k: b[k] + sum(deltas.get(o, {}).get(k, 0) for o in changes if o != change) for k in MARKED_COUNTS}

    checks = {f"{build} differs from {base}": sass_instructions(listings[build]) != sass_instructions(listings[base]),
              f"{build} keeps {base}'s FENCE.VIEW.ASYNC.S": c["FENCE.VIEW.ASYNC.S"] == b["FENCE.VIEW.ASYNC.S"],
              f"{build} keeps {base}'s order of each release": c["releases"] == b["releases"]}
    if "f" in changes:
        checks[f"{build} has no split probe (F)"] = c["split probe CAS"] == 0 < b["split probe CAS"]
    if "a" in changes:
        ref = without("a")
        checks[f"{build} drops the mask (A)"] = c["FSEL"] <= ref["FSEL"] - A_FSEL_CUT and c["LDG"] < ref["LDG"]
    if "b1" in changes:
        checks[f"{build} votes before the shuffles (B1)"] = (c["votes of a test"]
                                                             >= without("b1")["votes of a test"] + B1_VOTES)
    if "n8" in changes:
        checks[f"{build} sums the rows on n8 (n8)"] = c.get("HGMMA.64x8x16", 0) > 0 == c.get("HGMMA.64x16x16", 0)
    return checks


# Phase 2 of M2's math (gate 21, B7e, prediction P42, stop rule 17): the marks of changes W, PV and H in the SASS of
# each build of phase 2, each against phase 1's decision row of its length (or the feed or math build of phase 1). A
# consumer's arrival has no transaction count; its mbarrier comes from the constant offset of its address, by the
# build's array of mbarriers (triattn_sm90.barrier_names), or from the wait on the same base register
# (arrival_barrier). ptxas's log of each build with PV must report no serialized wgmma (PTXAS_SERIAL). Each line of
# the log starts "ptxas info", or "ptxas-blackwell info" from the ptxas of CUDA 13.3 (job C6a)
SASS_ARRIVE = "SYNCS.ARRIVE.TRANS64.A1T0"
SASS_TRYWAIT = "SYNCS.PHASECHK.TRANS64.TRYWAIT"
SASS_OFFSET = re.compile(r"\[[^\]]*?(?:\+(0x[0-9a-f]+))?\]")
SASS_ADDRESS = re.compile(r"\[([^\]]*?)(?:\+(0x[0-9a-f]+))?\]")    # the base registers and the constant offset
PTXAS_SERIAL = re.compile(r"wgmma[^\n]*serializ|serializ[^\n]*wgmma", re.I)
PTXAS_INFO = re.compile(r"ptxas(?:-\w+)? info\s*:\s*(Used \d+ registers|Compiling entry function)")
PHASE2_BASE = "attention_fab1_n8"
KEY_STEP_CHUNKS = 4    # the chunks of 32 keys of one key step, each with its Q K^T, bias slot and P V


def _ops(instructions) -> list:
    """Each instruction without its predicate."""
    return [i.split(None, 1)[1] if i.startswith("@") else i for i in instructions]


def barrier_of(instruction: str, slots: int) -> str | None:
    """The ring of the mbarrier that an instruction addresses, such as B_EMPTY, by its address's constant offset in
    the build's array of mbarriers, or None for an offset past the array."""
    from src.kernels import triattn_sm90
    m = SASS_OFFSET.search(instruction)
    offset = int(m.group(1), 16) if m and m.group(1) else 0
    names = triattn_sm90.barrier_names(slots)
    return names[offset // 8].split("[")[0] if offset % 8 == 0 and offset // 8 < len(names) else None


def arrival_barrier(ops, k, slots: int) -> str | None:
    """The ring of arrival ``ops[k]``. A slot that the code picks at run time may keep the ring's offset in the
    address, or, as change H's slots do, put the slot's B_FULL into the base register of its wait and its release, as
    ``[UR27]`` and ``[UR27+0x28]``. So an arrival ``slots`` mbarriers past the last wait before it on the same base
    registers is that slot's B_EMPTY. Any other arrival takes ``barrier_of``."""
    m = SASS_ADDRESS.search(ops[k])
    for op in reversed(ops[:k] if m else []):
        w = SASS_ADDRESS.search(op) if op.startswith(SASS_TRYWAIT) else None
        if w and w.group(1) == m.group(1):
            if int(m.group(2) or "0", 16) - int(w.group(2) or "0", 16) == 8 * slots:
                return "B_EMPTY"
            break
    return barrier_of(ops[k], slots)


def _qk_groups(ops) -> list:
    """The places of each chunk's Q K^T in the listing: runs of HGMMA 64x32x16 without the transposed B of P V, as
    (first, last). Another HGMMA, a fence or an arrival ends a run, as each chunk frees its bias slot between its
    Q K^T and the next chunk's. A WARPGROUP instruction does not, as ptxas's serialization waits after each HGMMA."""
    groups, first, last = [], None, None
    for k, op in enumerate(ops):
        if op.startswith("HGMMA.64x32x16") and "tnspB" not in op:
            first = k if first is None else first
            last = k
        elif first is not None and (op.startswith(("HGMMA.", SASS_ARRIVE))
                                    or op in ("MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S")):
            groups.append((first, last))
            first = None
    if first is not None:
        groups.append((first, last))
    return groups


def phase2_build_checks(build, base, changes, listings, slots, storage=None, ptxas=None) -> dict:
    """P42 for one build of phase 2 against ``base``. Every build differs from its base, and in each build with the
    math every arrival on a B_EMPTY barrier follows MEMBAR.ALL.CTA and FENCE.VIEW.ASYNC.S. W: no MEMBAR.ALL.CTA lies
    between a chunk's last bias LDS.128 and its Q K^T, and the release, MEMBAR.ALL.CTA, FENCE.VIEW.ASYNC.S and an
    arrival on B_EMPTY, follows the WARPGROUP.DEPBAR that ends that Q K^T. PV: the loop holds DEPBAR.LE gsb0, 0x1, each
    one after a P V and before an exponent, a DEPBAR.LE gsb0, 0x0 lies between each arrival on KV_EMPTY and the last
    HGMMA before it, after the softmax there for one arrival at least, and ptxas reports no serialized wgmma. A build without PV holds no DEPBAR.LE gsb0, 0x1. H: two more mbarriers at the block's setup
    (SYNCS.EXCH.64), 16 KiB more of shared memory than its base, and a block within the H100's. ``storage``: build ->
    the Storage bytes of its compile record. ``ptxas``: build -> ptxas's log of its PTX."""
    from src.kernels import triattn_sm90
    if build not in listings or base not in listings:
        return {f"{build} and {base} have listings": False}
    new, ref = sass_instructions(listings[build]), sass_instructions(listings[base])
    ops, base_ops = _ops(new), _ops(ref)
    feed = "_feed_" in build
    checks = {f"{build} differs from {base}": new != ref}
    arrivals = [(k, arrival_barrier(ops, k, slots)) for k, op in enumerate(ops) if op.startswith(SASS_ARRIVE)]
    fences = [k for k, op in enumerate(ops)
              if op in ("MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S") or op.startswith(SASS_ARRIVE)]
    if not feed:
        b_empty = [k for k, ring in arrivals if ring == "B_EMPTY"]
        fenced = all(fences.index(k) >= 2 and [ops[j].split()[0] for j in fences[fences.index(k) - 2:fences.index(k)]]
                     == ["MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S"] for k in b_empty)
        checks[f"{build} frees each bias slot after MEMBAR.ALL.CTA and FENCE.VIEW.ASYNC.S"] = (
            fenced and len(b_empty) >= triattn_sm90.BIAS_SLOTS)
    else:
        checks[f"{build} keeps {base}'s order of each release"] = (
            [op.split()[0] for op in ops if SASS_RELEASE.match(op)]
            == [op.split()[0] for op in base_ops if SASS_RELEASE.match(op)])
    if "w" in changes:
        groups, ok = _qk_groups(ops), True
        for g, (first, last) in enumerate(groups):
            loads = [k for k in range(first) if ops[k].startswith("LDS.128")]
            ok &= bool(loads) and "MEMBAR.ALL.CTA" not in ops[loads[-1]:first]
            end = groups[g + 1][0] if g + 1 < len(groups) else len(ops)
            wait = next((k for k in range(last, end) if ops[k].startswith("WARPGROUP.DEPBAR")), None)
            after = [] if wait is None else [k for k in fences if wait < k < end]
            order = [("MEMBAR.ALL.CTA" if ops[k] == "MEMBAR.ALL.CTA" else "FENCE.VIEW.ASYNC.S"
                      if ops[k] == "FENCE.VIEW.ASYNC.S" else arrival_barrier(ops, k, slots)) for k in after]
            ok &= order[:3] == ["MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "B_EMPTY"]
        checks[f"{build} frees each bias slot after the wait of its Q K^T (W)"] = ok and len(groups) >= KEY_STEP_CHUNKS
    waits = [k for k, op in enumerate(ops) if op.startswith("WARPGROUP.DEPBAR")]
    in_flight = [k for k in waits if ops[k] == "WARPGROUP.DEPBAR.LE gsb0, 0x1"]
    if "pv" in changes:
        def pv_before(k):
            last = next((ops[j] for j in range(k - 1, -1, -1) if ops[j].startswith("HGMMA.")), "")
            return "tnspB" in last or last.startswith(("HGMMA.64x8x16", "HGMMA.64x16x16"))

        def exponent_after(k):
            end = next((j for j in waits if j > k), len(ops))
            return any(op.startswith("MUFU.EX2") for op in ops[k:end]) and end < len(ops) and \
                ops[end] == "WARPGROUP.DEPBAR.LE gsb0, 0x0"
        def waited(k):
            """A DEPBAR.LE gsb0, 0x0 lies between arrival k and the last HGMMA before it; and whether an exponent comes
            before the last such wait, as P V of a key step's last chunk runs through the next chunk's softmax."""
            mma = max((j for j in range(k) if ops[j].startswith("HGMMA.")), default=-1)
            full = [j for j in range(mma + 1, k) if ops[j] == "WARPGROUP.DEPBAR.LE gsb0, 0x0"]
            exps = [j for j in range(mma + 1, k) if ops[j].startswith("MUFU.EX2")]
            return bool(full), bool(full) and any(e < full[-1] for e in exps)
        # A listing that waits after each HGMMA frees K and V after a wait anyway, so a release must also wait for a
        # P V that ran through a softmax (job C6a)
        kv = [waited(k) for k, ring in arrivals if ring == "KV_EMPTY"]
        kv_ok = bool(kv) and all(ok for ok, _ in kv) and any(soft for _, soft in kv)
        checks[f"{build} keeps P V in flight through the next softmax (PV)"] = (
            len(in_flight) >= KEY_STEP_CHUNKS - 1 and all(pv_before(k) and exponent_after(k) for k in in_flight))
        checks[f"{build} frees K and V after a wait for every wgmma (PV)"] = kv_ok
        log = (ptxas or {}).get(build)
        checks[f"{build}: ptxas reports no serialized wgmma (PV)"] = (
            log is not None and bool(PTXAS_INFO.search(log)) and not PTXAS_SERIAL.search(log))
    else:
        checks[f"{build} keeps no P V in flight"] = not in_flight
    exch = sum(1 for op in ops if op.startswith("SYNCS.EXCH.64"))
    base_exch = sum(1 for op in base_ops if op.startswith("SYNCS.EXCH.64"))
    if "h" in changes:
        checks[f"{build} sets up two more mbarriers (H)"] = exch == base_exch + 2
        if storage is not None:
            size, base_size = storage.get(build), storage.get(base)
            checks[f"{build} takes 16 KiB more shared memory and fits a block (H)"] = (
                size is not None and base_size is not None and size == base_size + 4 * triattn_sm90.SLOT_FLOATS
                and size <= triattn_sm90.SM90_BLOCK_SMEM)
    else:
        checks[f"{build} keeps {base}'s mbarriers"] = exch == base_exch
    return checks


def phase2_sass_checks(listings: dict, storage: dict | None = None, ptxas: dict | None = None) -> dict:
    """Stop rule 17 and P42 on the SASS of one compile: each build of phase 2 at each length against phase 1's
    decision row of its length, the math build of the decision row against M2's math build and the feed build with F
    and H against the feed build with F (``phase2_build_checks``). With ``storage``, the compile's Storage bytes,
    every build of M2 also matches the host's mirror (``triattn_sm90.attention_smem_bytes``)."""
    from src.kernels import triattn_sm90
    checks = {}
    for suffix in M2_LENGTH_SUFFIXES:
        for row, changes in M2_PHASE2_ROWS.items():
            checks.update(phase2_build_checks(f"attention_{row}{suffix}", f"{PHASE2_BASE}{suffix}", changes, listings,
                                              triattn_sm90.bias_slots(changes), storage, ptxas))
    wpvh = M2_PHASE2_ROWS["fab1_n8_wpvh"]
    for suffix in M2_LENGTH_SUFFIXES[1:]:
        checks.update(phase2_build_checks(f"attention_math_fab1_n8_wpvh{suffix}", f"attention_math{suffix}", wpvh,
                                          listings, triattn_sm90.bias_slots(wpvh), storage, ptxas))
        checks.update(phase2_build_checks(f"attention_feed_fh{suffix}", f"attention_feed_f{suffix}", ("f", "h"),
                                          listings, triattn_sm90.BIAS_SLOTS_H, storage, ptxas))
        checks.update(phase2_build_checks(f"attention_math_fab1_n8_pv{suffix}", f"attention_math{suffix}", M2_KEPT,
                                          listings, triattn_sm90.BIAS_SLOTS, storage, ptxas))
    # Phase 3 (stop rule 21): change PF moves no release and no wait of PV, so each of its builds keeps P42's marks of
    # PV against the same base, and it differs from the kept build of its length
    for row, changes in M2_PHASE3_ROWS.items():
        for suffix in M2_LENGTH_SUFFIXES:
            checks.update(phase2_build_checks(f"attention_{row}{suffix}", f"{PHASE2_BASE}{suffix}", changes, listings,
                                              triattn_sm90.bias_slots(changes), storage, ptxas))
            kept, build = f"attention_fab1_n8_pv{suffix}", f"attention_{row}{suffix}"
            checks[f"{build} differs from {kept}"] = (
                build in listings and kept in listings
                and sass_instructions(listings[build]) != sass_instructions(listings[kept]))
        for suffix in M2_LENGTH_SUFFIXES[1:]:
            checks.update(phase2_build_checks(f"attention_math_{row}{suffix}", f"attention_math{suffix}", changes,
                                              listings, triattn_sm90.bias_slots(changes), storage, ptxas))
    if storage is not None:
        for build in ATTENTION_BUILDS:
            args = PROBES[build][1]
            changes = args[2] if len(args) > 2 else ()
            checks[f"{build}'s Storage matches the host's mirror"] = (
                storage.get(build) == triattn_sm90.attention_smem_bytes(changes))
    return checks


def ptxas_logs(out: Path, ptxas: str | None, builds) -> dict:
    """ptxas's log of each build's PTX of the compile (``out/ptx``), with ``-v`` so that it names each entry
    function: build -> stdout and stderr, kept in ``out/ptxas/<build>.log``. Without ptxas, or without a build's PTX,
    the build has no log, and its check fails."""
    logs = {}
    if not ptxas:
        return logs
    (out / "ptxas").mkdir(parents=True, exist_ok=True)
    for build in builds:
        ptx = out / "ptx" / f"{build}.ptx"
        if not ptx.is_file():
            continue
        try:
            done = subprocess.run([ptxas, "-arch=sm_90a", "-O3", "-v", "-o", os.devnull, str(ptx)], capture_output=True,
                                  text=True, timeout=COMPILE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logs[build] = f"ptxas did not run: {exc}"
            continue
        logs[build] = done.stdout + done.stderr + ("" if done.returncode == 0 else f"\nexit {done.returncode}")
        (out / "ptxas" / f"{build}.log").write_text(logs[build])
    return logs


def rescale_threshold(path: Path = HERE.parents[1] / "src" / "kernels" / "_triattn_sm90_cute.py"):
    """RESCALE_LOG2 of the kernel's source, read without an import (decision 80 a keeps it at 0)."""
    import ast
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["RESCALE_LOG2"]:
            return ast.literal_eval(node.value)
    return None


def wgmma_inputs(kind: str, m: int, n: int, k: int, seed: int = 0):
    """BF16 A [m, k] and B [n, k] on the CPU: integers of [-INT_RANGE, INT_RANGE], or seeded normal values."""
    import torch
    g = torch.Generator().manual_seed(seed)
    if kind == "integer":
        a = torch.randint(-INT_RANGE, INT_RANGE + 1, (m, k), generator=g)
        b = torch.randint(-INT_RANGE, INT_RANGE + 1, (n, k), generator=g)
    elif kind == "random":
        a, b = torch.randn((m, k), generator=g), torch.randn((n, k), generator=g)
    else:
        raise ValueError(f"kind is integer or random, not {kind!r}")
    return a.to(torch.bfloat16), b.to(torch.bfloat16)


def judge_wgmma(kind: str, a, b, c_rs, c_ss) -> dict:
    """The wgmma verdict on CPU tensors. integer: RS and SS each equal torch's float64 product, rounded to float32, bit
    for bit. random: RS equals SS bit for bit, with the largest differences from float64 and from torch's float32
    product recorded only, as a BF16 product's float32 sum may round in another order."""
    import torch
    ref64 = a.double() @ b.double().T
    rs_ss = torch.equal(c_rs, c_ss)
    out = {"kind": kind, "rs_equals_ss": rs_ss,
           "max_abs_rs_vs_float64": float((c_rs.double() - ref64).abs().max()),
           "max_abs_ss_vs_float64": float((c_ss.double() - ref64).abs().max())}
    if kind == "integer":
        ref = ref64.float()
        out.update(rs_equals_torch=torch.equal(c_rs, ref), ss_equals_torch=torch.equal(c_ss, ref))
        out["passed"] = rs_ss and out["rs_equals_torch"] and out["ss_equals_torch"]
    else:
        out["rs_equals_torch_float32"] = torch.equal(c_rs, a.float() @ b.float().T)
        out["passed"] = rs_ss
    return out


def _environment() -> dict:
    """What the process sees: versions, the arch and keep settings, the driver and the GPUs."""
    from importlib import metadata
    env = {"python": platform.python_version(), "host": platform.node(),
           **{k: os.environ.get(k) for k in ("CUTE_DSL_ARCH", "CUTE_DSL_KEEP", "CUTE_DSL_CACHE_DIR",
                                             "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID")}}
    for pkg in ("nvidia-cutlass-dsl", "torch", "cuda-python"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    try:
        from cuda.bindings import driver
        env["cuInit"] = str(driver.cuInit(0)[0])
        err, count = driver.cuDeviceGetCount()
        env["cuDeviceGetCount"] = f"{err} {count}"
    except Exception as exc:    # a host without the driver library
        env["cuInit"] = f"{type(exc).__name__}: {exc}"
    import torch
    env["torch_cuda_available"] = torch.cuda.is_available()
    if env["torch_cuda_available"]:
        env["gpu"] = torch.cuda.get_device_name(0)
        env["capability"] = list(torch.cuda.get_device_capability(0))
    return env


def _write(path: Path, record) -> None:
    path.write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n")


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:4000]


def _dsl(keep: bool, out: Path, dump: Path | None = None):
    """Import cutlass and the kernels with the arch and keep settings that this command needs."""
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    if keep:
        dump = dump or out / "dump"
        os.environ["CUTE_DSL_KEEP"] = "ptx,cubin"
        os.environ["CUTE_DSL_DUMP_DIR"] = str(dump)
        dump.mkdir(parents=True, exist_ok=True)
    else:
        os.environ.pop("CUTE_DSL_KEEP", None)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parents[1]))    # the repository root, for src.kernels
    import cute_sm90_kernels as kern
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute import runtime
    return cutlass, cute, runtime, kern


def _instance(kern, probe: str):
    name, args = PROBES[probe]
    return getattr(kern, name)(*args)


def _fake_args(probe: str, cutlass, runtime, kern):
    fake, stream = runtime.make_fake_tensor, runtime.make_fake_stream()
    bf16, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
    if probe in ("wgmma_rs", "wgmma_ss"):
        return (fake(bf16, (kern.M, kern.K), (kern.K, 1), assumed_align=16),
                fake(bf16, (kern.N, kern.K), (kern.K, 1), assumed_align=16),
                fake(f32, (kern.M, kern.N), (kern.N, 1), assumed_align=16), stream)
    if probe == "tma_4d":
        return (fake(bf16, (TMA_TOKENS, kern.DIMS, TMA_ROWS, HEADS), (PROJ, 1, TMA_TOKENS * PROJ, kern.DIMS),
                     assumed_align=16),
                fake(bf16, (kern.TILE_TOKENS, kern.DIMS), (kern.DIMS, 1), assumed_align=16),
                fake(i32, (1,), (1,), assumed_align=16), *TMA_AT, stream)
    if probe == "bulk":
        return (fake(f32, (kern.SLOT,), (1,), assumed_align=16), fake(f32, (kern.SLOT,), (1,), assumed_align=16),
                fake(i32, (1,), (1,), assumed_align=16), stream)
    if probe == "trivial":
        return (fake(i32, (kern.WG,), (1,), assumed_align=16), stream)
    if probe == "fence":
        ctas = kern.FENCE_CTAS
        return (fake(i32, (1,), (1,), assumed_align=16), fake(i32, (ctas,), (1,), assumed_align=16),
                fake(i32, (ctas,), (1,), assumed_align=16), fake(cutlass.Int64, (ctas,), (1,), assumed_align=16),
                stream)
    if probe == "decode":
        return (fake(i32, (1024, 3), (3, 1), assumed_align=16), 43, 8, 1024, 19, 6, stream)
    if probe == "fragment":
        return (fake(i32, (kern.WG, 16), (16, 1), assumed_align=16), fake(i32, (kern.WG, 16), (16, 1), assumed_align=16),
                stream)
    if probe in REPLICA_BUILDS:    # diag is a run-time value, so 0 serves each build
        return _replica_fake_args(fake, cutlass, stream, REPLICA_SPEED_N if probe == "replica_4096" else REPLICA_N)
    if probe in ATTENTION_BUILDS:
        changes = PROBES[probe][1][2] if len(PROBES[probe][1]) > 2 else ()
        return _attention_fake_args(fake, cutlass, stream, ATTENTION_N[probe], math="_math_" in probe,
                                    fold="a" in changes)
    return (fake(i32, (kern.SPLIT_WARPGROUPS * kern.WG,), (1,), assumed_align=16), stream)


# The replica's shape on the CPU compile: a band of 128 rows at 1,001 tokens, 4 heads, the starting node's views
# [tokens, dims, rows, heads] of the projection buffer (row stride N x 512, token stride 512) and of out
REPLICA_N, REPLICA_BAND = 1001, 128
REPLICA_SPEED_N = 4096    # the speed check's length (job D0b of gate 21), with the same band and views
REPLICA_FAILURES = 8    # the earliest failed waits that a launch's record keeps


def _replica_fake_args(fake, cutlass, stream, n=REPLICA_N):
    from src.kernels import triattn_sm90
    band = REPLICA_BAND
    n_rg, n_qt = triattn_sm90.tile_counts(n, band)
    tiles = HEADS * n_rg * n_qt
    waves = -(-tiles // 114)
    view = (n, 32, band, HEADS)
    proj = fake(cutlass.BFloat16, view, (PROJ, 1, n * PROJ, 32), assumed_align=16)
    out = fake(cutlass.BFloat16, view, (HEADS * 32, 1, n * HEADS * 32, 32), assumed_align=16)
    slots = HEADS * n_qt * 4 * n_qt
    i32 = cutlass.Int32
    return (proj, proj, proj, out, fake(cutlass.Float32, (slots, 4096), (4096, 1), assumed_align=16),
            fake(i32, (waves,), (1,), assumed_align=16), fake(i32, (1,), (1,), assumed_align=16),
            fake(cutlass.Int64, (waves * 114,), (1,), assumed_align=16),
            fake(cutlass.Int64, (114 * triattn_sm90.REPLICA_WARPGROUPS, triattn_sm90.FAIL_FIELDS),
                 (triattn_sm90.FAIL_FIELDS, 1), assumed_align=16),
            n, band, n_rg, n_qt, tiles, 19, 6, 1, 1120, 1, triattn_sm90.WAIT_BUDGET_NS, 0, min(114, tiles), stream)


# a build's length: the 4 digits that end its name, else the compile shape's (a name such as attention_fab1_n8 ends
# in a digit that is no length)
ATTENTION_N = {build: int(m.group(1)) if (m := re.search(r"_(\d{4})$", build)) else REPLICA_N
               for build in ATTENTION_BUILDS}


def _attention_fake_args(fake, cutlass, stream, n=REPLICA_N, math=False, fold=False):
    """M2's arguments on the CPU compile: the replica's views and slots, the key bits ``[band, 4 ceil(N / 128)]``, or
    with change A (``fold``) the row flags ``[band, 1]`` (``triattn_sm90.band_mask``), the stand-in of the scores that
    a run without the debug switch passes, a float scale and no debug tile. The fence is on, as the design runs it,
    except for the math build, which needs it off."""
    from src.kernels import triattn_sm90
    replica = _replica_fake_args(fake, cutlass, stream, n)
    n_kc = 1 if fold else 4 * -(-n // 128)
    bits = fake(cutlass.Int32, (REPLICA_BAND, n_kc), (n_kc, 1), assumed_align=16)
    scores = fake(cutlass.Float32, (1, 1, 1), (1, 1, 1), assumed_align=16)
    n_args = replica[9:16]    # n, band, n_rg, n_qt, tiles, sr and sq; then the fence
    return (*replica[:5], bits, scores, *replica[5:9], *n_args, 0 if math else 1, 32 ** -0.5 * triattn_sm90.LOG2E, -1, 1,
            triattn_sm90.WAIT_BUDGET_NS, triattn_sm90.replica_diag(), replica[-2], stream)


def _artifacts(compiled, out: Path, probe: str) -> dict:
    """Write the PTX and cubin of a compiled kernel; return their sizes and the cubin's SHA-256."""
    ptx, cubin = compiled.__ptx__, compiled.__cubin__
    rec = {"ptx_bytes": None, "cubin_bytes": None, "cubin_sha256": None}
    if ptx:
        (out / "ptx").mkdir(exist_ok=True)
        (out / "ptx" / f"{probe}.ptx").write_text(ptx)
        rec["ptx_bytes"] = len(ptx)
    if cubin:
        cubin = cubin if isinstance(cubin, bytes) else cubin.encode()
        (out / "cubin").mkdir(exist_ok=True)
        (out / "cubin" / f"{probe}.cubin").write_bytes(cubin)
        rec.update(cubin_bytes=len(cubin), cubin_sha256=hashlib.sha256(cubin).hexdigest())
    return rec


def cmd_compile_one(out: Path, probe: str) -> int:
    """One kernel's compile, in a process of its own: compile_<probe>.json. A C++ abort ends the process before the
    record, and faulthandler then prints the Python traceback into the log that cmd_compile keeps."""
    out.mkdir(parents=True, exist_ok=True)
    rec = {"probe": probe, "compiled": False, "seconds": None, "error": None, "traceback": None}
    start = time.perf_counter()
    try:
        cutlass, cute, runtime, kern = _dsl(keep=True, out=out, dump=out / "dump" / probe)
        start = time.perf_counter()
        instance = _instance(kern, probe)
        compiled = cute.compile(instance, *_fake_args(probe, cutlass, runtime, kern))
        rec.update(compiled=True, seconds=round(time.perf_counter() - start, 3))
        rec.update(_artifacts(compiled, out, probe))
        storage = getattr(instance, "storage", None)    # the shared Storage of a kernel that allocates one
        rec["storage_bytes"] = storage.size_in_bytes() if storage is not None else None
    except Exception as exc:
        rec.update(seconds=round(time.perf_counter() - start, 3), error=_error(exc),
                   traceback=traceback.format_exc()[-8000:])
    _write(out / f"compile_{probe}.json", rec)
    return 0 if rec["compiled"] else 9


def cmd_compile(out: Path) -> int:
    if not require_clean_cute_env(out):
        return 2
    out.mkdir(parents=True, exist_ok=True)
    record = {"env": _environment(), "probes": {}, "features": []}
    for probe in PROBES:
        log, rec_file = out / f"compile_{probe}.log", out / f"compile_{probe}.json"
        rec_file.unlink(missing_ok=True)
        command = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()), "compile-one", "--probe",
                   probe, "--out", str(out)]
        start = time.perf_counter()
        with open(log, "w") as fh:
            try:
                code = subprocess.run(command, stdout=fh, stderr=subprocess.STDOUT,
                                      timeout=COMPILE_TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                code = f"timeout after {COMPILE_TIMEOUT_S} s"
        rec = json.loads(rec_file.read_text()) if rec_file.exists() else {
            "probe": probe, "compiled": False, "seconds": None, "traceback": None,
            "error": f"the process ended with {code} before its record (an abort: see log_tail)"}
        rec.update(exit=code, process_seconds=round(time.perf_counter() - start, 3))
        if not rec["compiled"]:
            rec["log_tail"] = log.read_text(errors="replace")[-6000:]
        record["probes"][probe] = rec
        print(f"compile {probe}: {'ok' if rec['compiled'] else 'FAIL'} exit {code}, {rec['seconds']} s"
              f"{'' if rec['compiled'] else ': ' + rec['error'].splitlines()[0]}", flush=True)
        if not rec["compiled"]:
            print("\n".join(f"  | {line}" for line in rec["log_tail"].splitlines()[-30:]), flush=True)
    for feature, probe, _, patterns in FEATURES:
        ptx_file = out / "ptx" / f"{probe}.ptx"
        ptx = ptx_file.read_text() if ptx_file.exists() else ""
        found, missing = ptx_evidence(ptx, patterns)
        record["features"].append({"feature": feature, "probe": probe, "compiled": record["probes"][probe]["compiled"],
                                   "ptx_found": found, "ptx_missing": missing,
                                   "ok": record["probes"][probe]["compiled"] and not missing})
    record["all_ok"] = all(f["ok"] for f in record["features"])
    _write(out / "compile.json", record)
    lines = [f"{'ok' if r['compiled'] else 'FAIL'}\tkernel {p}\texit {r['exit']}\t{r['seconds']} s\t"
             f"{(r['error'] or '').splitlines()[0] if r['error'] else ''}" for p, r in record["probes"].items()]
    lines += [f"{'ok' if f['ok'] else 'FAIL'}\t{f['feature']}\t{f['probe']}\t"
              f"{'compiled' if f['compiled'] else 'no compile'}\tmissing PTX: {f['ptx_missing'] or 'none'}"
              for f in record["features"]]
    (out / "compile.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if record["all_ok"] else 9


def cmd_sass(out: Path, nvdisasm: str, ref: Path | None = None, ptxas: str | None = None) -> int:
    sys.path.insert(0, str(HERE.parents[1]))    # the repository root, for src.kernels
    summaries, errors, listings = {}, {}, {}
    (out / "sass").mkdir(parents=True, exist_ok=True)
    for cubin in sorted((out / "cubin").glob("*.cubin")):
        done = subprocess.run([nvdisasm, str(cubin)], capture_output=True, text=True)
        if done.returncode != 0:
            errors[cubin.stem] = done.stderr[-2000:]
            continue
        (out / "sass" / f"{cubin.stem}.sass").write_text(done.stdout)
        summaries[cubin.stem] = sass_summary(done.stdout)
        listings[cubin.stem] = done.stdout
    checks = sass_checks(summaries)
    checks.update(phase1_sass_checks(listings))
    storage = {}
    for build in ATTENTION_BUILDS:    # each build's Storage bytes, from its compile record
        rec_file = out / f"compile_{build}.json"
        storage[build] = json.loads(rec_file.read_text()).get("storage_bytes") if rec_file.exists() else None
    pv = [b for b in ATTENTION_BUILDS if len(PROBES[b][1]) > 2 and "pv" in PROBES[b][1][2]]
    logs = ptxas_logs(out, ptxas, pv)
    checks.update(phase2_sass_checks(listings, storage, logs))
    checks["RESCALE_LOG2 is 0"] = rescale_threshold() == 0.0
    compared = {}
    if ref is not None:
        for path in sorted(Path(ref).glob("*.sass")):    # each listing of the reference, instruction for instruction
            compared[path.stem] = (sass_compare(listings[path.stem], path.read_text()) if path.stem in listings
                                   else {"equal": False, "first_difference": "no listing in this compile"})
            checks[f"{path.stem} equals the reference"] = compared[path.stem]["equal"]
        checks["the reference holds listings"] = bool(compared)
    counts = {build: {k: v for k, v in sass_counts(text).items() if k != "releases"}
              for build, text in listings.items() if build.startswith("attention")}
    _write(out / "sass.json", {"nvdisasm": nvdisasm, "ptxas": ptxas, "summaries": summaries, "errors": errors,
                               "checks": checks, "counts": counts, "storage_bytes": storage,
                               "reference": str(ref) if ref else None, "compared": compared})
    lines = [f"{'ok' if v else 'FAIL'}\t{k}" for k, v in checks.items()]
    lines += [f"{p}\thgmma {s['hgmma']}\tspills {s['spills']}\t{s['counts']}" for p, s in summaries.items()]
    lines += [f"{p}\tcounts {c}" for p, c in counts.items()]
    lines += [f"{p}\tdiffers from the reference at {c['first_difference']}: {c.get('new')} | {c.get('ref')}"
              for p, c in compared.items() if not c["equal"]]
    if ref is None:
        lines.append("no reference: PROBE_SASS_REF is unset, so no listing is compared")
    lines += [f"FAIL\tnvdisasm {p}: {e.splitlines()[-1] if e else ''}" for p, e in errors.items()]
    (out / "sass.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if all(checks.values()) and not errors else 9


def _timed_compile(cute, instance, args) -> tuple:
    start = time.perf_counter()
    compiled = cute.compile(instance, *args)
    return compiled, round(time.perf_counter() - start, 3)


def _run_wgmma(ctx) -> dict:
    torch, cute, kern, wrap, stream, out = ctx
    rec = {"compile_seconds": {}, "cases": []}
    a_int, b_int = wgmma_inputs("integer", kern.M, kern.N, kern.K)
    compiled = {}
    for probe in ("wgmma_rs", "wgmma_ss"):
        a, b = a_int.cuda(), b_int.cuda()
        c = torch.zeros((kern.M, kern.N), device="cuda", dtype=torch.float32)
        compiled[probe], rec["compile_seconds"][probe] = _timed_compile(
            cute, _instance(kern, probe), (wrap(a), wrap(b), wrap(c), stream))
        rec[f"{probe}_artifacts"] = _artifacts(compiled[probe], out, probe)
    for kind in ("integer", "random"):
        a_cpu, b_cpu = wgmma_inputs(kind, kern.M, kern.N, kern.K)
        outs = {}
        for probe in ("wgmma_rs", "wgmma_ss"):
            a, b = a_cpu.cuda(), b_cpu.cuda()
            c = torch.zeros((kern.M, kern.N), device="cuda", dtype=torch.float32)
            compiled[probe](wrap(a), wrap(b), wrap(c), stream)
            torch.cuda.synchronize()
            outs[probe] = c.cpu()
        rec["cases"].append(judge_wgmma(kind, a_cpu, b_cpu, outs["wgmma_rs"], outs["wgmma_ss"]))
    rec["passed"] = all(case["passed"] for case in rec["cases"])
    return rec


def _run_trivial(ctx) -> dict:
    torch, cute, kern, wrap, stream, out = ctx
    got = torch.full((kern.WG,), -1, device="cuda", dtype=torch.int32)
    compiled, secs = _timed_compile(cute, _instance(kern, "trivial"), (wrap(got), stream))
    compiled(wrap(got), stream)
    torch.cuda.synchronize()
    return {"compile_seconds": secs, "artifacts": _artifacts(compiled, out, "trivial"),
            "passed": torch.equal(got.cpu(), torch.arange(kern.WG, dtype=torch.int32))}


def _run_regsplit(ctx) -> dict:
    torch, cute, kern, wrap, stream, out = ctx
    threads = kern.SPLIT_WARPGROUPS * kern.WG
    got = torch.full((threads,), -1, device="cuda", dtype=torch.int32)
    compiled, secs = _timed_compile(cute, _instance(kern, "regsplit"), (wrap(got), stream))
    compiled(wrap(got), stream)
    torch.cuda.synchronize()
    want = torch.arange(threads, dtype=torch.int32) // kern.WG
    return {"compile_seconds": secs, "artifacts": _artifacts(compiled, out, "regsplit"),
            "passed": torch.equal(got.cpu(), want)}


def _run_fence(ctx) -> dict:
    torch, cute, kern, wrap, stream, out = ctx
    ctas = kern.FENCE_CTAS
    counter = torch.zeros((1,), device="cuda", dtype=torch.int32)
    seen, spins = (torch.full((ctas,), -1, device="cuda", dtype=torch.int32) for _ in range(2))
    ticks = torch.full((ctas,), -1, device="cuda", dtype=torch.int64)
    args = (wrap(counter), wrap(seen), wrap(spins), wrap(ticks))
    compiled, secs = _timed_compile(cute, _instance(kern, "fence"), (*args, stream))
    compiled(*args, stream)
    torch.cuda.synchronize()
    seen, spins, ticks = seen.cpu(), spins.cpu(), ticks.cpu()
    return {"compile_seconds": secs, "artifacts": _artifacts(compiled, out, "fence"), "seen": seen.tolist(),
            "spins": spins.tolist(), "ticks_ns": ticks.tolist(), "counter": int(counter.item()),
            "passed": bool((seen == ctas).all() and (spins < kern.SPIN_LIMIT).all() and (ticks >= 0).all()
                           and counter.item() == ctas)}


def _run_bulk(ctx) -> dict:
    torch, cute, kern, wrap, stream, out = ctx
    src = torch.randn((kern.SLOT,), generator=torch.Generator().manual_seed(0)).cuda()
    got = torch.zeros_like(src)
    status = torch.zeros((1,), device="cuda", dtype=torch.int32)
    args = (wrap(src), wrap(got), wrap(status))
    compiled, secs = _timed_compile(cute, _instance(kern, "bulk"), (*args, stream))
    compiled(*args, stream)
    torch.cuda.synchronize()
    return {"compile_seconds": secs, "artifacts": _artifacts(compiled, out, "bulk"),
            **judge_copy(int(status.item()), torch.equal(got.cpu(), src.cpu()))}


def _run_tma(ctx) -> dict:
    torch, cute, kern, wrap, stream, out = ctx
    g = torch.Generator().manual_seed(0)
    proj = torch.randn((TMA_ROWS, TMA_TOKENS, PROJ), generator=g).to(torch.bfloat16).cuda()
    dims = kern.DIMS
    k = proj[..., HEADS * dims:2 * HEADS * dims]    # K of the projection, as src/ops/triangle.py:175 splits it
    view = k.unflatten(-1, (HEADS, dims)).permute(1, 3, 0, 2)    # [tokens, dims, rows, heads]
    tile, row, head = TMA_AT
    problems = tma_box_problems(tuple(view.shape), tuple(view.stride()), view.element_size(),
                                (kern.TILE_TOKENS, dims, 1, 1), kern.TMA_TX_BYTES, kern.TMA_SMEM_ALIGN,
                                base_addr=view.data_ptr())
    if problems:
        return {"passed": False, "refused": problems, "view_strides": list(view.stride())}
    got = torch.zeros((kern.TILE_TOKENS, dims), device="cuda", dtype=torch.bfloat16)
    status = torch.zeros((1,), device="cuda", dtype=torch.int32)
    args = (wrap(view), wrap(got), wrap(status), tile, row, head)
    compiled, secs = _timed_compile(cute, _instance(kern, "tma_4d"), (*args, stream))
    compiled(*args, stream)
    torch.cuda.synchronize()
    want = view[tile * kern.TILE_TOKENS:(tile + 1) * kern.TILE_TOKENS, :, row, head].cpu()
    return {"compile_seconds": secs, "artifacts": _artifacts(compiled, out, "tma_4d"),
            "view_strides": list(view.stride()), **judge_copy(int(status.item()), torch.equal(got.cpu(), want))}


def _run_decode(ctx) -> dict:
    """The kernel's decode against ``triattn_sm90.decode_tile`` at the corners of the schedule's tests."""
    torch, cute, kern, wrap, stream, out = ctx
    from src.kernels import triattn_sm90
    rec, compiled = {"cases": []}, None
    shapes = ((1001, 105), (1001, 37), (8064, 128))
    # one buffer of the largest case for every case: the compile fixes the tensor's shape
    rows = max(HEADS * a * b for a, b in (triattn_sm90.tile_counts(n, band) for n, band in shapes))
    got = torch.empty((rows, 3), device="cuda", dtype=torch.int32)
    for n, band in shapes:
        n_rg, n_qt = triattn_sm90.tile_counts(n, band)
        tiles = HEADS * n_rg * n_qt
        for sr, sq in ((19, 6), (14, 8), (1, n_qt)):
            got.fill_(-1)
            args = (wrap(got), n_rg, n_qt, tiles, sr, sq)
            if compiled is None:
                compiled, rec["compile_seconds"] = _timed_compile(cute, _instance(kern, "decode"), (*args, stream))
            compiled(*args, stream)
            torch.cuda.synchronize()
            want = torch.tensor([triattn_sm90.decode_tile(t, n_rg, n_qt, sr, sq) for t in range(tiles)],
                                dtype=torch.int32)
            rec["cases"].append({"n": n, "band": band, "order": [sr, sq], "equal": torch.equal(got[:tiles].cpu(), want),
                                 "untouched_after": bool((got[tiles:] == -1).all())})
    rec["passed"] = all(case["equal"] and case["untouched_after"] for case in rec["cases"])
    return rec


def slot_fragment(thread: int, value: int) -> tuple[int, int]:
    """The (row, column) of one value of the m64n32 float32 accumulator, by the staged bias's slot order
    (``triattn_sm90.SLOT_ORDER``): value ``4 j + 2 i + kk`` of thread ``32 w + 4 lr + lc`` sits at row
    ``16 w + 8 i + lr`` and column ``8 j + 2 lc + kk``."""
    j, i, kk = value // 4, value // 2 % 2, value % 2
    w, lr, lc = thread // 32, thread % 32 // 4, thread % 4
    return 16 * w + 8 * i + lr, 8 * j + 2 * lc + kk


def _run_fragment(ctx) -> dict:
    """The accumulator's (row, column) of each value of each thread, against the staged bias's slot order."""
    torch, cute, kern, wrap, stream, out = ctx
    rows = torch.full((kern.WG, 16), -1, device="cuda", dtype=torch.int32)
    cols = torch.full_like(rows, -1)
    compiled, secs = _timed_compile(cute, _instance(kern, "fragment"), (wrap(rows), wrap(cols), stream))
    compiled(wrap(rows), wrap(cols), stream)
    torch.cuda.synchronize()
    got = list(zip(rows.cpu().flatten().tolist(), cols.cpu().flatten().tolist()))
    want = [slot_fragment(t, v) for t in range(kern.WG) for v in range(16)]
    misses = [(t // 16, t % 16, g, w) for t, (g, w) in enumerate(zip(got, want)) if g != w]
    (out / "fragment.json").write_text(json.dumps({"rows": rows.cpu().tolist(), "cols": cols.cpu().tolist()}) + "\n")
    return {"compile_seconds": secs, "artifacts": _artifacts(compiled, out, "fragment"),
            "covers_the_tile": sorted(set(got)) == [(r, c) for r in range(64) for c in range(32)],
            "matches_slot_order": not misses, "first_misses": misses[:8], "passed": not misses}


def replica_case(n: int = REPLICA_N, band: int = REPLICA_BAND, *, fence: bool = True, fence_sem: str = "acq_rel",
                 step_cycles: int = 4483, budget_ns: int | None = None, calls: int = 1, producer_waits: str = "lane0",
                 fence_loop: str = "lane0", drain: bool = True) -> dict:
    """M1 on one band of HEADS heads: ``calls`` launches in this process, each on a fresh O, with the producer's mode
    ``producer_waits``, ``fence_loop`` and ``drain`` (``triattn_sm90.replica_diag``; the defaults run the design: lane-0
    waits and the drain). A launch passes when no wait passes its budget, every entry of O is written, every wave's
    counter reaches its size with the fence and stays 0 without it, and every tile records its start. A failed launch
    lists its warpgroups' first failed waits, the earliest first (``triattn_sm90.replica_failures``, at most
    REPLICA_FAILURES of them, each with its lane, active mask, progress words and its block's first split), and counts
    them by barrier and warpgroup. Every launch counts the blocks whose producer warp split
    (``triattn_sm90.replica_splits``): with lane-0 waits, the design, that is every block, and no fault. Each launch
    also prints its line, so a launch failure that ends the process leaves the launches before it in the log."""
    import torch

    from src.kernels import triattn_sm90
    budget_ns = budget_ns or triattn_sm90.WAIT_BUDGET_NS
    g = torch.Generator().manual_seed(0)
    proj = torch.randn((band, n, PROJ), generator=g).to(torch.bfloat16).cuda()
    hd = HEADS * 32

    def by_head(t):
        return t.unflatten(-1, (HEADS, 32)).permute(0, 2, 1, 3)    # [band, H, N, D], src/ops/triangle.py:168-171

    q, k, v = (by_head(proj[..., i * hd:(i + 1) * hd]) for i in range(3))
    staged = triattn_sm90.stage_bias(torch.randn((HEADS, n, n), generator=g).cuda(), 32 ** -0.5)
    n_rg, n_qt = triattn_sm90.tile_counts(n, band)
    tiles = HEADS * n_rg * n_qt
    waves = -(-tiles // 114)
    sizes = [triattn_sm90.wave_size(w, tiles) for w in range(waves)]
    rec = {"n": n, "band": band, "heads": HEADS, "fence": fence, "fence_sem": fence_sem if fence else None,
           "step_cycles": step_cycles, "budget_ns": budget_ns, "producer_waits": producer_waits,
           "fence_loop": fence_loop, "drain": drain, "tiles": tiles, "wave_sizes": sizes, "calls": []}
    for _ in range(calls):
        o = torch.full((band, n, hd), float("nan"), device="cuda", dtype=torch.bfloat16)
        start = time.perf_counter()
        res = triattn_sm90.traffic_replica(q, k, v, staged, by_head(o), fence=fence, fence_sem=fence_sem,
                                           step_cycles=step_cycles, record=True, budget_ns=budget_ns,
                                           producer_waits=producer_waits, fence_loop=fence_loop, drain=drain)
        torch.cuda.synchronize()
        starts = res["starts"].cpu()
        failures = triattn_sm90.replica_failures(res["fails"])
        call = {"seconds": round(time.perf_counter() - start, 3), "status": int(res["status"].item()),
                "failed_warpgroups": len(failures), "failed_blocks": len({row["block"] for row in failures}),
                "failures": failures[:REPLICA_FAILURES],
                "failures_by_wait": dict(sorted(collections.Counter(f"{row['barrier']} wg{row['warpgroup']}"
                                                                    for row in failures).items())),
                "split_blocks": len(triattn_sm90.replica_splits(res["fails"])),
                "timeouts": int(res["timeouts"].item()), "counters": res["counters"].cpu().tolist(),
                "o_written": bool((o == 0).all()), "tiles_recorded": int((starts >= 0).sum()),
                "wave_start_spread_ns": [int(starts[w][starts[w] >= 0].max() - starts[w][starts[w] >= 0].min())
                                         for w in range(waves)]}
        call["passed"] = (call["status"] == 0 and not failures and call["o_written"]
                          and call["counters"] == (sizes if fence else [0] * waves) and call["tiles_recorded"] == tiles)
        rec["calls"].append(call)
        print("launch", len(rec["calls"]), json.dumps(call, sort_keys=True, default=str), flush=True)
    rec["passed"] = all(call["passed"] for call in rec["calls"])
    return rec


def _run_replica(ctx) -> dict:
    """M1 on one band at 1,001 tokens: every wait ends, every row of O is written, every wave meets its fence."""
    rec = replica_case()
    rec["seconds_with_compile"] = rec["calls"][0]["seconds"]
    return rec


def cmd_replica_case(args) -> int:
    """``replica_case`` in this process: replica_<tag>.json in --out, and its record as the last line of stdout."""
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    sys.path.insert(0, str(HERE.parents[1]))    # the repository root, for src.kernels
    try:
        rec = replica_case(args.n, args.band, fence=bool(args.fence), fence_sem=args.fence_sem,
                           step_cycles=args.step_cycles, budget_ns=args.budget_ns, calls=args.calls,
                           producer_waits=args.producer_waits, fence_loop=args.fence_loop, drain=bool(args.drain))
    except Exception as exc:    # a launch failure (719) ends the case here, after the lines of its launches
        rec = {"n": args.n, "band": args.band, "fence": bool(args.fence), "producer_waits": args.producer_waits,
               "fence_loop": args.fence_loop, "drain": bool(args.drain), "passed": False, "error": _error(exc),
               "traceback": traceback.format_exc()[-8000:]}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        _write(args.out / f"replica_{args.tag}.json", rec)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)
    return 0 if rec["passed"] else 9


OUTPUT_FACTOR = 1.25    # C4b: M2's largest difference from the float32 reference, at most 1.25 times ours (gate 21)
SCORE_TOLERANCE = 1e-5    # C4b: a random score within 1e-5 of the sum of the sizes of its 32 products and its bias
PADDED_TOKENS = 3    # the pair grid's padded tokens, as in the screen's input (gate 21, Settings)


def judge_output(m2_diff: float, ours_diff: float, *, finite: bool, repeat_equal: bool, status: int) -> dict:
    """C4b's band check: M2's largest absolute difference from the float32 reference over the valid rows and queries
    at most OUTPUT_FACTOR times ours (our Triton kernel) on the same band, every value of O finite, the padded rows
    too, the calls equal bit for bit, and no wait past its budget."""
    bound = OUTPUT_FACTOR * ours_diff
    return {"m2_diff": m2_diff, "ours_diff": ours_diff, "bound": bound, "finite": finite,
            "repeat_equal": repeat_equal, "status": status,
            "passed": bool(m2_diff <= bound and finite and repeat_equal and status == 0)}


def judge_scores(got, want, size, *, integer: bool) -> dict:
    """C4b's score check of one tile, on float32 tensors of the valid queries and keys: with integer inputs every
    score equals torch's bit for bit, as every sum is exact. Else each score lies within SCORE_TOLERANCE times
    ``size``, the sum of the sizes of its 32 products and its bias: rounding moves a float32 sum of 33 terms by less
    than 32 x 2^-24 of that sum, and a misplaced value is wrong by about its own size."""
    import torch
    error = (got - want).abs()
    worst = float((error / size.clamp_min(torch.finfo(torch.float32).tiny)).max()) if error.numel() else 0.0
    passed = torch.equal(got, want) if integer else bool((error <= SCORE_TOLERANCE * size).all())
    return {"max_error": float(error.max()) if error.numel() else 0.0, "worst_over_size": worst,
            "integer": integer, "passed": bool(passed)}


def judge_bits(equal: dict, statuses: list) -> dict:
    """C4c's bits of prediction P7: each variant's O equal to the design's, bit for bit, and no failed wait in any
    call. ``equal`` maps each variant to that equality. The SS switch's equality, ``ss``, is recorded only."""
    kept = {name: same for name, same in equal.items() if name != "ss"}
    return {"equal": equal, "statuses": statuses, "passed": bool(kept and all(kept.values()) and not any(statuses))}


def band_calls(q, k, v, key_mask, buffer, by_head, statuses, *, scale, rows, size, staged_bias, changes=(), **kw):
    """M2's O of a band's first ``rows`` rows, run as whole bands of ``size`` rows, so every call has one shape, each
    with its own mask (``triattn_sm90.band_mask``) and the build's ``changes``. Appends each call's status to
    ``statuses``. Returns the O and the set of the calls' mask paths."""
    import torch

    from src.kernels import triattn_sm90
    buffer.fill_(float("nan"))
    out, paths = by_head(buffer), set()
    for r0 in range(0, rows, size):
        part = slice(r0, r0 + size)
        res = triattn_sm90.band_attention(q[part], k[part], v[part], staged_bias,
                                          triattn_sm90.band_mask(key_mask[part], changes), out[part], scale=scale,
                                          mask_mode="where", changes=changes, **kw)
        torch.cuda.synchronize()
        statuses.append(int(res["status"].item()))
        paths.add(res["mask_path"])
    return out[:rows].clone(), paths


def p7_variants(band: int, n: int, staged, restage) -> dict:
    """Prediction P7's variants of one band: name -> the keywords of ``band_calls``. ``restage`` stages the bias
    again for the variant "staged for the band"."""
    n_qt = -(-n // 128)
    return {"second call": dict(rows=band, size=band, staged_bias=staged),
            "order (1, all)": dict(rows=band, size=band, staged_bias=staged, order=(1, n_qt)),
            "order (19, 6)": dict(rows=band, size=band, staged_bias=staged, order=(19, 6)),
            "no fence": dict(rows=band, size=band, staged_bias=staged, fence=False),
            "bands of 64": dict(rows=band // 64 * 64, size=64, staged_bias=staged),
            "bands of 37": dict(rows=band // 37 * 37, size=37, staged_bias=staged),
            "staged for the band": dict(rows=band, size=band, staged_bias=restage())}


def bits_check(inputs, *, staging, key_mask, scale, n, band):
    """Prediction P7 on one band (``attention_case``): M2's O of the design, then each variant's O on the same
    inputs (``p7_variants``, and the SS switch). A variant in bands of ``size`` rows compares the band's first rows.
    Returns ``judge_bits``."""
    import torch
    if band < 64:
        raise ValueError(f"P7's bands of 64 and 37 rows need a band of 64 rows or more, got {band}")
    q, k, v, bias, buffer, by_head = inputs(0, False)
    staged = staging(bias)
    statuses = []

    def call(**kw):
        return band_calls(q, k, v, key_mask, buffer, by_head, statuses, scale=scale, **kw)[0]

    design = call(rows=band, size=band, staged_bias=staged)
    variants = {**p7_variants(band, n, staged, lambda: staging(bias)),
                "ss": dict(rows=band, size=band, staged_bias=staged, q_in_registers=False)}
    equal = {}
    for name, kw in variants.items():
        rows = kw["rows"]
        got = call(**kw)
        equal[name] = bool(torch.equal(got, design[:rows]))
        print("variant", name, json.dumps({"equal": equal[name], "rows": rows}), flush=True)
    return judge_bits(equal, statuses)


# Phase 1 of M2's math (gate 21, decision rule 10, job C5b): each row's build by its changes, the rows that must keep
# M2's bits (stop rule 12), and the two decision rows, which also run P7's variants. sm90-fab1-n8's bits are recorded
# only: it decides when they are equal (read-back 23)
PHASE1_BUILDS = {f"sm90-{row.replace('_', '-')}": changes for row, changes in M2_PHASE1_ROWS.items()}
MUST_EQUAL = ("sm90-f", "sm90-a", "sm90-b1", "sm90-fab1")
DECISION_ROWS = ("sm90-fab1-n8", "sm90-fab1")


def bf16_ulps(a, b):
    """The distance of two BF16 tensors in units in the last place, element by element: each bit pattern on one ordered
    line of integers, so +0 and -0 lie 0 apart."""
    import torch

    def line(t):
        bits = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (line(a) - line(b)).abs()


# Phase 2 (decision rule 11, job C6b, stop rule 16): each build of phase 2 must keep M2's bits by design, and the
# decision row also keeps its own bits in P7's variants. sm90-fab1-n8 does not run: job C6a compares its SASS
PHASE2_BUILDS = {f"sm90-{row.replace('_', '-')}": changes for row, changes in M2_PHASE2_ROWS.items()}
PHASE2_DECISION = "sm90-fab1-n8-wpvh"
# Phase 3 (decision rule 12, job C7c, stop rule 20): the same check for each build of phase 3
PHASE3_BUILDS = {f"sm90-{row.replace('_', '-')}": changes for row, changes in M2_PHASE3_ROWS.items()}
PHASE3_DECISION = "sm90-fab1-n8-pv-pf"


def judge_builds(rows: dict, statuses: list) -> dict:
    """Job C5b's verdict on one case: each build of MUST_EQUAL has M2's bits (``equal``), sm90-fab1 keeps its own bits
    in each variant of P7 when the case runs them, each build compiled a kernel of its own, a build with change A ran
    the fold in every call, and no call had a failed wait. ``rows`` maps each build to its record, kept in the verdict.
    The decision row is sm90-fab1-n8 when it has M2's bits and keeps its own in P7's variants, else sm90-fab1."""
    problems = [f"{name}: no record" for name in PHASE1_BUILDS if name not in rows]
    for name, rec in rows.items():
        if name in MUST_EQUAL and not rec["equal"]:
            problems.append(f"{name}: {rec['differ']} elements differ from sm90, at most {rec['max_ulps']} BF16 ulps")
        if not rec["own_compile"]:
            problems.append(f"{name}: no kernel of its own (a compile key that another build shares)")
        if "a" in PHASE1_BUILDS.get(name, ()) and rec["mask_paths"] != ["fold"]:
            problems.append(f"{name}: change A ran the mask paths {rec['mask_paths']}, not the fold alone")
        if name == "sm90-fab1" and not all(rec.get("p7", {}).values()):
            problems.append(f"{name}: a variant of P7 changed its bits: {rec['p7']}")
    if any(statuses):
        problems.append(f"{sum(1 for s in statuses if s)} calls had a failed wait")
    n8 = rows.get("sm90-fab1-n8", {})
    decides = "sm90-fab1-n8" if n8.get("equal") and all(n8.get("p7", {}).values()) else "sm90-fab1"
    return {"problems": problems, "decision_row": decides, "rows": rows, "statuses": statuses, "passed": not problems}


def judge_phase2(rows: dict, statuses: list, builds: dict = PHASE2_BUILDS, decision: str = PHASE2_DECISION) -> dict:
    """Job C6b's verdict on one case (stop rule 16): each build of PHASE2_BUILDS has M2's bits, with a kernel of its
    own and the fold in every call, the decision row keeps its own bits in each variant of P7 when the case runs them,
    and no call had a failed wait. The rule has no fallback row: a difference is a fault. ``builds`` and ``decision``
    are job C7c's for phase 3 (stop rule 20), by the same rule."""
    problems = [f"{name}: no record" for name in builds if name not in rows]
    for name, rec in rows.items():
        if not rec["equal"]:
            problems.append(f"{name}: {rec['differ']} elements differ from sm90, at most {rec['max_ulps']} BF16 ulps")
        if not rec["own_compile"]:
            problems.append(f"{name}: no kernel of its own (a compile key that another build shares)")
        if rec["mask_paths"] != ["fold"]:
            problems.append(f"{name}: change A ran the mask paths {rec['mask_paths']}, not the fold alone")
        if name == decision and not all(rec.get("p7", {}).values()):
            problems.append(f"{name}: a variant of P7 changed its bits: {rec['p7']}")
    if any(statuses):
        problems.append(f"{sum(1 for s in statuses if s)} calls had a failed wait")
    return {"problems": problems, "decision_row": decision, "rows": rows, "statuses": statuses,
            "passed": not problems}


def builds_check(inputs, *, key_mask, scale, n, band, phase=1):
    """Job C5b on one band (``attention_case``): sm90's O, then each build of PHASE1_BUILDS on the same q, k, v, bias
    and key mask in this process, each staged its own way (``triattn_sm90.stage_call``). For each build: whether its O
    equals sm90's (``torch.equal``), the count of elements that differ and the largest difference in BF16 ulps, its
    mask paths, and whether it compiled a kernel of its own. On a band of 64 rows or more, the decision rows also run
    P7's variants against their own O. Returns ``judge_builds``. ``phase`` 2 is job C6b: the builds of PHASE2_BUILDS,
    P7's variants on PHASE2_DECISION, and ``judge_phase2``. ``phase`` 3 is job C7c, the same with PHASE3_BUILDS."""
    import torch

    from src.kernels import triattn_sm90
    q, k, v, bias, buffer, by_head = inputs(0, False)
    statuses = []

    def call(**kw):
        return band_calls(q, k, v, key_mask, buffer, by_head, statuses, scale=scale, **kw)

    sm90, _ = call(rows=band, size=band, staged_bias=triattn_sm90.stage_bias(bias, scale))
    rows = {}
    builds, deciding = {1: (PHASE1_BUILDS, DECISION_ROWS), 2: (PHASE2_BUILDS, (PHASE2_DECISION,)),
                        3: (PHASE3_BUILDS, (PHASE3_DECISION,))}[phase]
    for name, changes in builds.items():
        before = set(triattn_sm90._COMPILED)
        staged = triattn_sm90.stage_call(bias, scale, key_mask, changes)
        got, paths = call(rows=band, size=band, staged_bias=staged["staged"], changes=staged["changes"])
        differ = got != sm90
        ulps = bf16_ulps(got, sm90)
        rec = {"changes": list(staged["changes"]), "mask_paths": sorted(paths),
               "own_compile": bool(set(triattn_sm90._COMPILED) - before), "equal": bool(torch.equal(got, sm90)),
               "differ": int(differ.sum()), "max_ulps": int(ulps[differ].max()) if bool(differ.any()) else 0}
        if name in deciding and band >= 64:
            restage = lambda changes=changes: triattn_sm90.stage_call(bias, scale, key_mask, changes)["staged"]  # noqa: E731
            rec["p7"] = {}
            for variant, kw in p7_variants(band, n, staged["staged"], restage).items():
                again, _ = call(changes=staged["changes"], **kw)
                rec["p7"][variant] = bool(torch.equal(again, got[:kw["rows"]]))
        rows[name] = rec
        print("build", name, json.dumps(rec), flush=True)
    if phase == 1:
        return judge_builds(rows, statuses)
    return judge_phase2(rows, statuses, builds, deciding[0])


def attention_case(n: int = REPLICA_N, band: int = REPLICA_BAND, *, start: int = 0, node: str = "start",
                   output: bool = True, scores: bool = False, mask_key: int | None = None, calls: int = 2,
                   mode: str = "design", q_in_registers: bool = True, same_bits: bool = False,
                   builds_bits: int = 0, changes: tuple = ()) -> dict:
    """M2 on rows ``start`` to ``start + band`` of a seeded pair grid of ``n`` tokens, HEADS heads, the last
    PADDED_TOKENS tokens padded, and AF3's swapped key mask (``mask_key`` also masks that key in every row). The
    starting node reads q, k and v from a projection [band, n, PROJ], the ending node from [n, band, PROJ], whose
    token stride is band x PROJ, as src/ops/triangle.py:168-171 views them. Both take the bias as it is, as AF3 does.

    * ``output``: M2's O against ``reference_attention`` in float32 and against ours on the same BF16 inputs
      (``judge_output``): ``calls`` calls, which must equal each other bit for bit. ``changes``, a build of M2's
      changes staged as ``triattn_sm90.stage_call`` stages them, as the race stage's arm of one build runs it.
    * ``scores``: the debug switch's scores of the last tile of the band's last row group, with integer inputs and a
      scale of 1, then with random inputs (``judge_scores``).
    * ``mode`` "feed" or "math", a build of the producer-speed check, in place of both: ``calls`` calls, each with no
      failed wait. Its output is no attention, so nothing compares it. The math build runs without the fence.
      ``changes`` names the build's changes (``triattn_sm90.M2_CHANGES``), staged as ``triattn_sm90.stage_call``
      stages them: phase 2's speed check runs sm90-feed-fh and sm90-math-fab1-n8-wpvh so (job C6b).
    * ``q_in_registers=False``: the output and score checks run the SS switch (B4c).
    * ``same_bits``: prediction P7's bits (``judge_bits``), in place of the other checks. The band's O of the design
      must stay the same, bit for bit, in a second call, in the orders (1, all) and (19, 6), without the fence, in
      bands of 64 and of 37 rows, and with the bias staged again for the band. The SS switch's O is recorded only.
    * ``builds_bits``: job C5b (``builds_check``), each build of phase 1 of M2's math against sm90's bits, in place of
      the other checks. ``builds_bits=2`` is job C6b, the builds of phase 2 (``judge_phase2``), and ``builds_bits=3``
      is job C7c, the builds of phase 3."""
    import torch

    from src.kernels import triattn_sm90
    from src.kernels.flash_attention import flash_attention, reference_attention
    if node not in ("start", "end"):
        raise ValueError(f"the node is start or end, got {node!r}")
    hd, scale = HEADS * 32, 32 ** -0.5
    pair_mask = torch.ones((n, n), dtype=torch.bool)
    pair_mask[n - PADDED_TOKENS:] = False
    pair_mask[:, n - PADDED_TOKENS:] = False
    key_mask = pair_mask.transpose(0, 1)[start:start + band].contiguous().cuda()    # AF3's swapped mask
    if mask_key is not None:
        key_mask[:, mask_key] = False
    bits = triattn_sm90.chunk_key_bits(key_mask)

    def inputs(seed, integer):
        g = torch.Generator().manual_seed(seed)
        shape = (band, n, PROJ) if node == "start" else (n, band, PROJ)
        draw = (lambda size: torch.randint(-3, 4, size, generator=g).float()) if integer else (
            lambda size: torch.randn(size, generator=g))
        proj = draw(shape).to(torch.bfloat16).cuda()
        bias = (torch.randint(-8, 9, (HEADS, n, n), generator=g).float() if integer
                else torch.randn((HEADS, n, n), generator=g)).to(torch.bfloat16).cuda()

        def by_head(t):    # [band, H, N, D], src/ops/triangle.py:168-171
            t = t.unflatten(-1, (HEADS, 32))
            return t.permute(0, 2, 1, 3) if node == "start" else t.permute(1, 2, 0, 3)

        q, k, v = (by_head(proj[..., i * hd:(i + 1) * hd]) for i in range(3))
        out_buffer = torch.full(shape[:2] + (hd,), float("nan"), device="cuda", dtype=torch.bfloat16)
        return q, k, v, bias, out_buffer, by_head

    rec = {"n": n, "band": band, "start": start, "node": node, "heads": HEADS, "mask_key": mask_key, "calls": calls,
           "mode": mode}
    if same_bits:
        rec["bits"] = bits_check(inputs, staging=lambda b: triattn_sm90.stage_bias(b, scale), key_mask=key_mask,
                                 scale=scale, n=n, band=band)
        rec["passed"] = rec["bits"]["passed"]
        return rec
    if builds_bits:
        rec["builds"] = builds_check(inputs, key_mask=key_mask, scale=scale, n=n, band=band, phase=builds_bits)
        rec["passed"] = rec["builds"]["passed"]
        return rec
    if mode != "design":
        q, k, v, bias, buffer, by_head = inputs(0, False)
        call = triattn_sm90.stage_call(bias, scale, key_mask, changes)    # stage_bias and the key bits without A
        rec["changes"] = list(call["changes"])
        statuses = []
        for _ in range(calls):
            mask = triattn_sm90.band_mask(key_mask, call["changes"])
            res = triattn_sm90.band_attention(q, k, v, call["staged"], mask, by_head(buffer), scale=scale,
                                              mask_mode="where", fence=mode != "math", mode=mode,
                                              changes=call["changes"])
            torch.cuda.synchronize()
            statuses.append(int(res["status"].item()))
            failures = triattn_sm90.replica_failures(res["fails"], res["bias_slots"])[:4]
            print("call", len(statuses), json.dumps({"status": statuses[-1], "timeouts": int(res["timeouts"].item()),
                                                     "failures": failures}, default=str), flush=True)
        rec["build"] = {"statuses": statuses, "passed": not any(statuses)}
        rec["passed"] = rec["build"]["passed"]
        return rec
    if output:
        q, k, v, bias, buffer, by_head = inputs(0, False)
        call = triattn_sm90.stage_call(bias, scale, key_mask, changes)    # stage_bias and the key bits without A
        staged, mask = call["staged"], triattn_sm90.band_mask(key_mask, call["changes"])
        rec["changes"] = list(call["changes"])
        outs, statuses, timeouts = [], [], []
        for _ in range(calls):
            buffer.fill_(float("nan"))
            res = triattn_sm90.band_attention(q, k, v, staged, mask, by_head(buffer), scale=scale, mask_mode="where",
                                              q_in_registers=q_in_registers, changes=call["changes"])
            torch.cuda.synchronize()
            outs.append(by_head(buffer).clone())
            statuses.append(int(res["status"].item()))
            timeouts.append(int(res["timeouts"].item()))
            failures = triattn_sm90.replica_failures(res["fails"], res["bias_slots"])[:4]
            print("call", len(outs), json.dumps({"status": statuses[-1], "timeouts": timeouts[-1],
                                                 "failures": failures}, default=str), flush=True)
        ours = flash_attention(q, k, v, bias=bias[None].expand(band, HEADS, n, n), key_mask=key_mask,
                               mask_mode="where", backend="triton")
        valid_rows = [r for r in range(band) if start + r < n - PADDED_TOKENS]
        m2_diff = ours_diff = 0.0
        for r0 in range(0, len(valid_rows), 8):    # the float32 reference, 8 rows at a time
            rows = valid_rows[r0:r0 + 8]
            ref = reference_attention(q[rows].float(), k[rows].float(), v[rows].float(), bias=bias.float()[None],
                                      key_mask=key_mask[rows], scale=scale, mask_mode="where")
            keep = slice(0, n - PADDED_TOKENS)
            m2_diff = max(m2_diff, float((outs[0][rows].float() - ref)[:, :, keep].abs().max()))
            ours_diff = max(ours_diff, float((ours[rows].float() - ref)[:, :, keep].abs().max()))
        rec["output"] = judge_output(m2_diff, ours_diff, finite=bool(torch.isfinite(outs[0]).all()),
                                     repeat_equal=all(torch.equal(outs[0], o) for o in outs[1:]),
                                     status=max(statuses))
        rec["output"]["timeouts"] = timeouts
    if scores:
        n_rg, n_qt = triattn_sm90.tile_counts(n, band)
        tile_of = list(triattn_sm90.order_tiles(n_rg, n_qt, HEADS, *triattn_sm90.SM90_ORDER))
        head, rg, qt = HEADS - 1, n_rg - 1, n_qt - 1
        tile = tile_of.index((head, rg, qt))
        rec["scores"] = {"tile": tile, "head": head, "row_group": rg, "query_tile": qt}
        for kind, integer in (("integer", True), ("random", False)):
            q, k, v, bias, buffer, by_head = inputs(1 if integer else 2, integer)
            case_scale = 1.0 if integer else scale    # with a scale of 1 the staged bias holds the integers
            staged = triattn_sm90.stage_bias(bias, case_scale)
            res = triattn_sm90.band_attention(q, k, v, staged, bits, by_head(buffer), scale=case_scale,
                                              mask_mode="where", debug_tile=tile, q_in_registers=q_in_registers)
            torch.cuda.synchronize()
            got_all, want_all, size_all = [], [], []
            q0, q1 = qt * 128, min(n, qt * 128 + 128)
            for ci in range(3):
                row = rg * 3 + ci
                if row >= band:    # the repeated last row of the band's last row group
                    continue
                qf, kf = q[row, head, q0:q1].float(), k[row, head].float()
                b = bias[head, q0:q1].float() / case_scale    # staged values, bit for bit
                got_all.append(res["scores"][ci, :q1 - q0, :n])
                want_all.append(qf @ kf.T + b)
                size_all.append(qf.abs() @ kf.abs().T + b.abs())
            verdict = judge_scores(torch.cat(got_all), torch.cat(want_all), torch.cat(size_all), integer=integer)
            verdict["status"] = int(res["status"].item())
            verdict["passed"] = verdict["passed"] and verdict["status"] == 0
            rec["scores"][kind] = verdict
    rec["passed"] = all(rec[part]["passed"] for part in ("output",) if output) and all(
        rec["scores"][kind]["passed"] for kind in ("integer", "random") if scores)
    return rec


def cmd_attention_case(args) -> int:
    """``attention_case`` in this process: attention_<tag>.json in --out, and its record as the last line of stdout."""
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    sys.path.insert(0, str(HERE.parents[1]))    # the repository root, for src.kernels
    try:
        rec = attention_case(args.n, args.band, start=args.start, node=args.node, output=bool(args.output),
                             scores=bool(args.scores), mask_key=args.mask_key, calls=args.calls, mode=args.mode,
                             q_in_registers=args.q_source == "registers", same_bits=bool(args.bits),
                             builds_bits=args.builds_bits, changes=tuple(args.changes))
    except Exception as exc:    # a launch failure ends the case here, after the lines of its calls
        rec = {"n": args.n, "band": args.band, "start": args.start, "node": args.node, "passed": False,
               "error": _error(exc), "traceback": traceback.format_exc()[-8000:]}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        _write(args.out / f"attention_{args.tag}.json", rec)
    print(json.dumps(rec, sort_keys=True, default=str), flush=True)
    return 0 if rec["passed"] else 9


# The CUDA errors of a kernel fault by the forms that the error output names them: torch's message (the runtime's
# error string, with no number), the runtime's name and the driver's name (cuda-python, CuTe DSL)
CUDA_ERRORS = {
    2: ("CUDA out of memory", "CUDA error: out of memory", "cudaErrorMemoryAllocation", "CUDA_ERROR_OUT_OF_MEMORY"),
    700: ("an illegal memory access was encountered", "cudaErrorIllegalAddress", "CUDA_ERROR_ILLEGAL_ADDRESS"),
    702: ("the launch timed out and was terminated", "cudaErrorLaunchTimeout", "CUDA_ERROR_LAUNCH_TIMEOUT"),
    710: ("device-side assert triggered", "cudaErrorAssert", "CUDA_ERROR_ASSERT"),
    715: ("an illegal instruction was encountered", "cudaErrorIllegalInstruction", "CUDA_ERROR_ILLEGAL_INSTRUCTION"),
    716: ("misaligned address", "cudaErrorMisalignedAddress", "CUDA_ERROR_MISALIGNED_ADDRESS"),
    718: ("invalid program counter", "cudaErrorInvalidPc", "CUDA_ERROR_INVALID_PC"),
    719: ("unspecified launch failure", "cudaErrorLaunchFailure", "CUDA_ERROR_LAUNCH_FAILED")}
# a number that the error output gives with a CUDA error: "CUDA error 719", "CUDA error code=719", "<unknown CUDA
# error code 999>", "CUDA_ERROR_LAUNCH_FAILED (error code: 719)", "<CUresult.CUDA_ERROR_LAUNCH_FAILED: 719>"
CUDA_NUMBER = re.compile(r"(?:CUDA error(?: code)?|CUDA_ERROR_[A-Z_]+(?: \(error code)?|cudaError[A-Za-z]+)"
                         r"\W{0,3}(\d+)\b")
# a line that names a CUDA error, with or without its number
CUDA_MARK = re.compile("|".join(["CUDA error", "CUDA_ERROR_", "cudaError[A-Za-z]"] + [
    re.escape(form) for forms in CUDA_ERRORS.values() for form in forms]))


def cuda_errors(run):
    """The CUDA errors in a process's error output, its record's error and traceback and its stderr, never its
    record's other fields, where a tile or a step can read 719: (their numbers, sorted, and the first line that names
    a CUDA error, or None)."""
    record = run["record"] or {}
    text = "\n".join(str(record.get(key) or "") for key in ("error", "traceback")) + "\n" + run["stderr"]
    numbers = {number for number, forms in CUDA_ERRORS.items() if any(form in text for form in forms)}
    numbers |= {int(number) for number in CUDA_NUMBER.findall(text)}
    line = next((line.strip() for line in text.splitlines() if CUDA_MARK.search(line)), None)
    return sorted(numbers), line and line[:300]


def control_kind(run, numbers, line):
    """The kind of a control process of this probe, by the first rule that holds (gate 21's decision 315 a counts
    error 719 alone as the control's expected failure). ``run`` holds the exit code, timed_out, the record and stderr.
    "pass", exit 0 and a record that passed (the rule of the CUDA test's replica_process); "timeout", no end within
    the process's limit; "cuda-error-<n>", the error output names one CUDA error, number n; "wrong-record",
    a record that failed and holds no error, so its launches ran and a check failed; "nonzero-exit", a nonzero exit
    with no record or with one that passed. Anything else reads "unclassified": two CUDA errors, a CUDA error whose
    number no form gives, a record whose error is not a CUDA error, exit 0 with no record."""
    record = run["record"]
    if run["exit"] == 0 and record is not None and bool(record.get("passed")):
        return "pass"
    if run["timed_out"]:
        return "timeout"
    if numbers or line is not None:
        return f"cuda-error-{numbers[0]}" if len(numbers) == 1 else "unclassified"
    if record is not None and not record.get("passed") and "error" not in record:
        return "wrong-record"
    if run["exit"] != 0 and (record is None or record.get("passed")):
        return "nonzero-exit"
    return "unclassified"


RACE_ARMS = ("A", "B")    # the race trial's arms (decision 82 a): A, the control, and B, the fix
RACE_SIGNS = ("calls-differ", "ratio-over")    # the kinds that job C4b's race gave; the others are other faults
# the line of job.txt that ends one process of the race stage (cute_sm90_probe.sh race)
RACE_EXIT = re.compile(r"^===== \S+ ([AB]) run (\d+) exit (\d+)$")


def race_kind(run, numbers, line):
    """The kind of one process of the race trial, by the first rule that holds: control_kind's kinds, with its
    "wrong-record" split by the record's output check. "failed-wait", a call with a failed wait; "calls-differ", the
    two calls' O differ bit for bit; "ratio-over", call 1's largest error above OUTPUT_FACTOR times ours;
    "not-finite", a value of O that is not finite. A failed record that none of them explains stays "wrong-record"."""
    kind = control_kind(run, numbers, line)
    if kind != "wrong-record":
        return kind
    out = run["record"].get("output") or {}
    for name, hit in (("failed-wait", out.get("status", 0) != 0), ("calls-differ", out.get("repeat_equal") is False),
                      ("ratio-over", out.get("m2_diff", 0.0) > out.get("bound", float("inf"))),
                      ("not-finite", out.get("finite") is False)):
        if hit:
            return name
    return kind


def race_summary(out: Path) -> dict:
    """The race trial in the stage's folder ``out``: one row for each process, from its exit line in job.txt, its
    record attention_<arm>_r<round>.json and its stderr stderr_<arm>_r<round>.txt, and the count of each kind for
    each arm. ``race`` counts an arm's processes of RACE_SIGNS. The control, arm A, must show the race in at least
    one process, or the fault did not show and a clean arm B proves nothing (``control_failed``). A timeout or a CUDA
    error of arm A does not count. A trial of one arm, arm A alone (gate 21's job C6c), has no control: it gives
    ``clean``, whether every process passed, and ``control_failed`` is None."""
    rows = []
    for text in (out / "job.txt").read_text().splitlines():
        hit = RACE_EXIT.match(text)
        if hit is None:
            continue
        arm, round_, code = hit.group(1), int(hit.group(2)), int(hit.group(3))
        try:
            record = json.loads((out / f"attention_{arm}_r{round_}.json").read_text())
        except (OSError, json.JSONDecodeError):
            record = None
        try:
            stderr = (out / f"stderr_{arm}_r{round_}.txt").read_text(errors="replace")
        except OSError:
            stderr = ""
        run = {"exit": code, "timed_out": code in (124, 137), "stderr": stderr,
               "record": record if isinstance(record, dict) else None}
        numbers, line = cuda_errors(run)
        output = (run["record"] or {}).get("output") or {}
        rows.append({"arm": arm, "round": round_, "exit": code, "timed_out": run["timed_out"], "cuda_errors": numbers,
                     "error": line or (run["record"] or {}).get("error"), "kind": race_kind(run, numbers, line),
                     "calls_differ": output.get("repeat_equal") is False if output else None,
                     "ratio": output["m2_diff"] / output["ours_diff"] if output.get("ours_diff") else None,
                     "status": output.get("status"), "timeouts": output.get("timeouts")})
    arms = {}
    for arm in RACE_ARMS:
        mine = [row for row in rows if row["arm"] == arm]
        arms[arm] = {"processes": len(mine), "kinds": dict(collections.Counter(row["kind"] for row in mine)),
                     "calls_differ": sum(bool(row["calls_differ"]) for row in mine),
                     "race": sum(row["kind"] in RACE_SIGNS for row in mine),
                     "ratio_max": max((row["ratio"] for row in mine if row["ratio"] is not None), default=None)}
    if rows and all(row["arm"] == "A" for row in rows):    # one arm: the trial of a build, with no control
        return {"rows": rows, "arms": arms, "control_failed": None,
                "clean": all(row["kind"] == "pass" for row in rows)}
    return {"rows": rows, "arms": arms, "control_failed": arms["A"]["race"] > 0}


def cmd_race_summary(out: Path) -> int:
    """race_summary of the stage's folder: race.jsonl with one line for each process, race.json with the arms, and one
    line for each arm on stdout. Exit 2 when job.txt names no process of the trial."""
    summary = race_summary(out)
    (out / "race.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in summary["rows"]))
    _write(out / "race.json", {key: summary[key] for key in ("arms", "control_failed", "clean") if key in summary})
    for arm in RACE_ARMS:
        print("arm", arm, json.dumps(summary["arms"][arm], sort_keys=True), flush=True)
    print("control_failed", summary["control_failed"], flush=True)
    if "clean" in summary:
        print("clean", summary["clean"], flush=True)
    return 0 if summary["rows"] else 2


RUNNERS = {"trivial": _run_trivial, "wgmma": _run_wgmma, "fence": _run_fence, "decode": _run_decode,
           "fragment": _run_fragment, "regsplit": _run_regsplit, "bulk": _run_bulk, "tma_4d": _run_tma,
           "replica": _run_replica}


def cmd_run_one(out: Path, name: str) -> int:
    """One probe of RUN_ORDER on the GPU, in a process of its own: run_<name>.json."""
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        cutlass, cute, runtime, kern = _dsl(keep=True, out=out, dump=out / "dump" / f"run_{name}")
        import cuda.bindings.driver as cuda_driver
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")

        def wrap(t):
            return runtime.from_dlpack(t, assumed_align=16)

        stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
        rec = RUNNERS[name]((torch, cute, kern, wrap, stream, out))
    except Exception as exc:
        rec = {"passed": False, "error": _error(exc), "traceback": traceback.format_exc()[-8000:]}
    rec["seconds"] = round(time.perf_counter() - start, 3)
    _write(out / f"run_{name}.json", rec)
    return 0 if rec["passed"] else 9


def cmd_run(out: Path) -> int:
    if not require_clean_cute_env(out):
        return 2
    out.mkdir(parents=True, exist_ok=True)
    record = {"env": _environment(), "probes": {}}
    for name in RUN_ORDER:
        log, rec_file = out / f"run_{name}.log", out / f"run_{name}.json"
        rec_file.unlink(missing_ok=True)
        command = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()), "run-one", "--probe", name,
                   "--out", str(out)]
        start = time.perf_counter()
        with open(log, "w") as fh:
            try:
                code = subprocess.run(command, stdout=fh, stderr=subprocess.STDOUT,
                                      timeout=RUN_ONE_TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                code = f"timeout after {RUN_ONE_TIMEOUT_S} s"
        rec = json.loads(rec_file.read_text()) if rec_file.exists() else {
            "passed": False, "error": f"the process ended with {code} before its record (a hang or an abort)"}
        rec.update(exit=code, process_seconds=round(time.perf_counter() - start, 3))
        if not rec["passed"]:
            rec["log_tail"] = log.read_text(errors="replace")[-6000:]
        record["probes"][name] = rec
        _write(rec_file, rec)
        print(f"run {name}: {'ok' if rec['passed'] else 'FAIL'} exit {code}, {rec['process_seconds']} s"
              f"{': ' + rec['error'].splitlines()[0] if rec.get('error') else ''}"
              f"{': refused ' + '; '.join(rec['refused']) if rec.get('refused') else ''}", flush=True)
    record["all_passed"] = all(r["passed"] for r in record["probes"].values())
    _write(out / "run.json", record)
    return 0 if record["all_passed"] else 9


def cmd_cache(out: Path, tag: str) -> int:
    out.mkdir(parents=True, exist_ok=True)
    if tag == "first" and not require_clean_cute_env(out):
        return 2
    cache_dir = os.environ.get("CUTE_DSL_CACHE_DIR")
    if not cache_dir:
        print("FAIL: set CUTE_DSL_CACHE_DIR, the file cache that the two processes share")
        return 2

    def files():
        return sum(1 for p in Path(cache_dir).rglob("*") if p.is_file())

    before = files()
    start = time.perf_counter()
    cutlass, cute, runtime, kern = _dsl(keep=False, out=out)
    import cuda.bindings.driver as cuda_driver
    import torch
    imported = time.perf_counter()
    a_cpu, b_cpu = wgmma_inputs("integer", kern.M, kern.N, kern.K)
    a, b = a_cpu.cuda(), b_cpu.cuda()
    c = torch.zeros((kern.M, kern.N), device="cuda", dtype=torch.float32)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    call = time.perf_counter()
    _instance(kern, "wgmma_ss")(runtime.from_dlpack(a, assumed_align=16), runtime.from_dlpack(b, assumed_align=16),
                                runtime.from_dlpack(c, assumed_align=16), stream)    # compiles, through the cache
    torch.cuda.synchronize()
    first_call = round(time.perf_counter() - call, 3)
    record = {"tag": tag, "cache_dir": cache_dir, "files_before": before, "files_after": files(),
              "import_seconds": round(imported - start, 3), "first_call_seconds": first_call,
              "correct": torch.equal(c.cpu(), (a_cpu.double() @ b_cpu.double().T).float()), "env": _environment()}
    _write(out / f"cache_{tag}.json", record)
    print(f"cache {tag}: first call {first_call} s, files {before} -> {record['files_after']}, "
          f"correct {record['correct']}")
    return 0 if record["correct"] else 9


def cache_verdict(first: dict, second: dict) -> str:
    """The file cache serves a second process when it wrote files and the second first call takes at most half the
    first one's time."""
    hit = first["files_after"] > first["files_before"] and second["first_call_seconds"] <= 0.5 * first[
        "first_call_seconds"]
    return (f"first call {first['first_call_seconds']} s (files {first['files_before']} -> {first['files_after']}), "
            f"second {second['first_call_seconds']} s: the file cache "
            f"{'serves' if hit else 'does not serve'} a second process")


def cmd_cache_verdict(out: Path) -> int:
    try:
        first, second = (json.loads((out / f"cache_{t}.json").read_text()) for t in ("first", "second"))
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 9
    line = cache_verdict(first, second)
    (out / "cache.txt").write_text(line + "\n")
    print(line)
    return 0


def main(argv=None) -> int:
    faulthandler.enable()    # a C++ abort in CuTe DSL then prints the Python traceback
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("compile-one")
    one.add_argument("--probe", choices=tuple(PROBES), required=True)
    one.add_argument("--out", type=Path, required=True)
    case = sub.add_parser("replica-case")
    case.add_argument("--n", type=int, default=REPLICA_N)
    case.add_argument("--band", type=int, default=REPLICA_BAND)
    case.add_argument("--fence", type=int, choices=(0, 1), default=1)
    case.add_argument("--fence-sem", choices=("acq_rel", "relaxed"), default="acq_rel")
    case.add_argument("--step-cycles", type=int, default=4483)
    case.add_argument("--budget-ns", type=int, default=None)
    case.add_argument("--calls", type=int, default=1)
    case.add_argument("--producer-waits", choices=("lane0", "warp"), default="lane0")
    case.add_argument("--fence-loop", choices=("lane0", "warp"), default="lane0")
    case.add_argument("--drain", type=int, choices=(0, 1), default=1)
    case.add_argument("--out", type=Path, default=None)
    case.add_argument("--tag", default="case")
    m2 = sub.add_parser("attention-case")
    m2.add_argument("--n", type=int, default=REPLICA_N)
    m2.add_argument("--band", type=int, default=REPLICA_BAND)
    m2.add_argument("--start", type=int, default=0)
    m2.add_argument("--node", choices=("start", "end"), default="start")
    m2.add_argument("--output", type=int, choices=(0, 1), default=1)
    m2.add_argument("--scores", type=int, choices=(0, 1), default=0)
    m2.add_argument("--mask-key", type=int, default=None)
    m2.add_argument("--calls", type=int, default=2)
    m2.add_argument("--mode", choices=("design", "feed", "math"), default="design")
    m2.add_argument("--q-source", choices=("registers", "shared"), default="registers")
    m2.add_argument("--bits", type=int, choices=(0, 1), default=0)
    m2.add_argument("--builds-bits", type=int, choices=(0, 1, 2, 3), default=0,
                    help="1: job C5b, the builds of phase 1 against M2's bits; 2: job C6b, the builds of phase 2; "
                         "3: job C7c, the builds of phase 3")
    m2.add_argument("--changes", type=lambda text: tuple(c for c in text.split(",") if c), default=(),
                    help="the changes of a speed check's build, names of triattn_sm90.M2_CHANGES joined by commas")
    m2.add_argument("--out", type=Path, default=None)
    m2.add_argument("--tag", default="case")
    run_one = sub.add_parser("run-one")
    run_one.add_argument("--probe", choices=RUN_ORDER, required=True)
    run_one.add_argument("--out", type=Path, required=True)
    for name in ("compile", "run", "cache-verdict", "env-check", "race-summary"):
        sub.add_parser(name).add_argument("--out", type=Path, required=True)
    sass = sub.add_parser("sass")
    sass.add_argument("--out", type=Path, required=True)
    sass.add_argument("--nvdisasm", required=True)
    sass.add_argument("--ref", type=Path, default=None, help="the sass folder of the reference compile")
    sass.add_argument("--ptxas", default=None, help="ptxas, which logs each build of PV for serialized wgmma")
    cache = sub.add_parser("cache")
    cache.add_argument("--out", type=Path, required=True)
    cache.add_argument("--tag", choices=("first", "second"), required=True)
    args = ap.parse_args(argv)
    if args.cmd == "compile":
        return cmd_compile(args.out)
    if args.cmd == "env-check":    # for other jobs that run CuTe DSL, such as triattn_job.sh's rows of gate 21
        return 0 if require_clean_cute_env(args.out) else 2
    if args.cmd == "compile-one":
        return cmd_compile_one(args.out, args.probe)
    if args.cmd == "run-one":
        return cmd_run_one(args.out, args.probe)
    if args.cmd == "replica-case":
        return cmd_replica_case(args)
    if args.cmd == "attention-case":
        return cmd_attention_case(args)
    if args.cmd == "sass":
        return cmd_sass(args.out, args.nvdisasm, args.ref, args.ptxas)
    if args.cmd == "run":
        return cmd_run(args.out)
    if args.cmd == "cache":
        return cmd_cache(args.out, args.tag)
    if args.cmd == "race-summary":
        return cmd_race_summary(args.out)
    return cmd_cache_verdict(args.out)


if __name__ == "__main__":
    sys.exit(main())
