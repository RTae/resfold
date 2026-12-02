#!/usr/bin/env python3
"""Write, check and simulate benchmark queues and collect timing/bit records.

Queues name their commit, inputs, card and fixed output folders. Each required
bit check gates later work; preparation never happens inside measurement runs.
Cold/warm runs, allocator variants and native counters remain distinct.
Dry-run checks use fake ceilings; simulation uses the local fake controller,
never real Slurm submission. Commands and options are in README.md.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FUSE_RUN = "/mnt/fuse4_data/tae/run"
JA_RUN = "/home/tae/run"
FUSE_IN = "/mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002"   # the 89 lengths and the 3 complexes
JA_IN = "/home/tae/sf_data/tier1_inputs"                           # its copy on ja, checked by SHA-256
INPUTS = {"fuse": FUSE_IN, "ja": JA_IN}
SUMS = {"fuse": "SHA256SUMS", "ja": "SHA256SUMS_20261002"}
AF3_REV12 = "c0f97eda2f1f"
H100_BUS = "27:00.0"
# The A100 timing card: a fast copier (22.8 to 23.2 GiB/s), and Slurm's GPU index 0 on octave by the job records.
# gres.conf lists File=/dev/nvidia[0-7], so the index follows the device number, not the bus: index 2 is bus 01:00.0.
# Slurm gives a job the lowest free index, so the pin takes index 0 (benchmarks/cluster/README.md).
A100_BUS = "61:00.0"
A100_PIN_INDEX = "octave:61:00.0=0"
COMPLEXES = (("7suc", 3072), ("9rvy", 4096), ("9lay", 4608))   # D1: AF3 tokens 2748, 3708, 4371, at their buckets
MANIFEST = tuple(range(1024, 12288 + 1, 128))                  # the synthetic Tier 1 inputs, 89 lengths
BITS_LENGTHS = (1024, 2048)                                    # stop rule 1
# The pairs REFERENCE:CANDIDATE that bits.sh compares (BITS_PAIRS). Every bit check compares store mode with
# recompute mode. On the H100 and the A100 it also compares each configuration of the whole-run offload with its mode
# without it (owner, 2026-10-03): the pairs of the checks of record on the RTX 4090 (04-how-to-reproduce.md, "Whole-run
# offload" and "Store mode with the whole-run offload"). The RTX 4090 keeps its check of store and recompute mode.
BITS_MODES = ("store:recompute",)
BITS_WHOLE = BITS_MODES + ("recompute:recompute-offload-whole", "store:store-offload-whole",
                           "store:store-offload-whole-after")
BITS_PAIRS = {"H100": BITS_WHOLE, "a100": BITS_WHOLE, "4090": BITS_MODES}
BITS_HOURS = {"H100": "02:00:00", "4090": "03:00:00"}   # one job folds both lengths (the gate's estimates)
# The A100's 1 h job folds one length and one half of the pairs, three configurations (the gate's estimates)
BITS_A100_JOBS = (("recompute", ("store:recompute", "recompute:recompute-offload-whole")),
                  ("store", ("store:store-offload-whole", "store:store-offload-whole-after")))
# The whole-run offload in Tier 1 (added 2026-10-03), as configurations of the offload list (2026-10-30): recompute
# mode and store mode with the pair in host memory in every phase, and store mode with it after the trunk
RECOMPUTE_EVERY = "S-recompute-offload-pair-trunk-diffusion-confidence"
STORE_EVERY = "S-offload-pair-trunk-diffusion-confidence"
STORE_AFTER = "S-offload-pair-diffusion-confidence"
# the configurations of bits.sh with the offload list, and their tags of WHOLE_RUN
BITS_WHOLE_TAG = {"recompute-offload-whole": RECOMPUTE_EVERY, "store-offload-whole": STORE_EVERY,
                  "store-offload-whole-after": STORE_AFTER}
UNIFIED_STEP = 512                                             # stop rule 5
# D5's extra run (owner, 2026-10-03): a fixed length without the whole-run offload, where official AF3 with unified
# memory finished at 1 sample (timing_of_record_h100.csv:65). Recompute mode with the diffusion offload fits it at 5
# samples with expandable segments (src/models/af3/memory_calibration_h100.csv:65).
D5_EXTRA = (7680, "S-recompute-offload-pair-diffusion")
RTX_TIMING = 4      # the RTX 4090 runs about 3.7 times slower than the H100 PCIe; the driver's prior is the H100's
SF_IDS = ("S", "S-recompute", "S-offload-pair-diffusion", "S-recompute-offload-pair-diffusion", "S-auto")
# Each configuration of the whole-run offload has a tag for job names and placeholders, its ID, and the phases that
# size its pinned host grids (host_gib; None: every phase).
AFTER_TRUNK = "diffusion,confidence"
WHOLE_RUN = (   # tag, ID, the phases of its host grids
    (RECOMPUTE_EVERY, RECOMPUTE_EVERY, None),
    (STORE_EVERY, STORE_EVERY, None),
    (STORE_AFTER, STORE_AFTER, AFTER_TRUNK),
)
WHOLE_IDS = (RECOMPUTE_EVERY, STORE_EVERY, STORE_AFTER)
# The flags that official_model.py must get for each tag (ceiling_probe.py's ARMS): the flags it holds, then the
# flags it must not hold. Store mode bands triangle multiplication only with the pair in host memory in the trunk.
WHOLE_FLAGS = {
    RECOMPUTE_EVERY: (("--mode recompute", "--trimul-band 256", "--offload pair:trunk+diffusion+confidence"),
                      ("--chain",)),
    STORE_EVERY: (("--mode store", "--trimul-band 256", "--offload pair:trunk+diffusion+confidence"), ("--chain",)),
    STORE_AFTER: (("--mode store", "--offload pair:diffusion+confidence"), ("--trimul-band",)),
}
OFFLOAD_IDS = ("S-offload-pair-diffusion", "S-recompute-offload-pair-diffusion", "S-auto") + WHOLE_IDS   # host copies
PAIR_BYTES = 256    # one BF16 pair grid, N * N * 128 channels * 2 bytes per token pair (modes.py docstring)
EVERY_PHASE = ("diffusion", "confidence", "template", "trunk", "chained")   # ceiling_probe.OFFLOAD_WHOLE_PHASES
UNIFIED_IDS = ("E", "E-docker", "T1-E-docker", "E-docker-10x")
T_IDS = ("T1-docker", "T2-docker", "T3-docker")
LIMIT_H = {"Star": 8, "a100": 1}
SCRIPTS = ("benchmarks/fuse/ceiling_gate_fuse.sh", "benchmarks/fuse/ceiling_gate_ja.sh",
           "benchmarks/fuse/tier1_timing.sh", "benchmarks/accuracy/bits.sh")

THROTTLES = {   # throttle: (cluster, parts in order, GPU gate, THROTTLE_PIN_INDEX or None for the default)
    "fuse H100": ("fuse", ["h100_1.txt", "h100_1_peak.txt", "h100_whole_1.txt", "h100_2.txt", "h100_3.txt",
                           "h100_whole_2.txt"], True, None),
    "fuse 4090": ("fuse", ["rtx4090_1.txt", "rtx4090_1_peak.txt", "rtx4090_whole_1.txt", "rtx4090_2.txt",
                           "rtx4090_whole_2.txt"], True, None),
    "fuse timing": ("fuse", ["fuse_timing.txt"], True, None),
    "fuse unified": ("fuse", ["fuse_unified.txt"], True, None),
    "ja A100": ("ja", ["a100_1.txt", "a100_1_peak.txt", "a100_whole_1.txt", "a100_1b_T.txt", "a100_2.txt",
                       "a100_whole_2.txt"], False, None),
    "ja timing": ("ja", ["a100_3_timing.txt"], True, A100_PIN_INDEX),
}

# Placeholders and their choices. A numeric one gets values on the Tier 1 grid.
CHOICES = [
    (r"__T__", T_IDS),
    (r"__OFF_G_[A-Za-z0-9]+__", T_IDS + ("T1-E-docker",)),
    (r"__OFF_A_[A-Za-z0-9]+__", ("T1-docker", "T1-E-docker", "T2-docker", "T3-docker")),
    (r"__SF_FIT5_MAX_H__", ("10112", "8448", "9472")),
    (r"__SF_FIT5_ID_H__", (RECOMPUTE_EVERY,) + SF_IDS),
    (r"__SF_[A-Za-z0-9]+_[GA]__|__SF_LSTAR(_[GA])?__|__SF_4096_G__", SF_IDS),
    # the whole-run offload's fits, near the gate's predictions, before the general patterns of each kind
    (rf"__FIT5_{RECOMPUTE_EVERY}__", ("10112", "10240")),
    (r"__FIT5_S-offload-pair(-trunk)?-diffusion-confidence__", ("6528", "6400")),
    (rf"__FIT5G_{RECOMPUTE_EVERY}__", ("4736", "4864")),
    (r"__FIT5G_S-offload-pair(-trunk)?-diffusion-confidence__", ("3200", "3072")),
    (rf"__FIT5A_{RECOMPUTE_EVERY}__", ("6656", "6400")),
    (r"__FIT5A_S-offload-pair(-trunk)?-diffusion-confidence__", ("4352", "4480")),
    (rf"__FIT1A_{RECOMPUTE_EVERY}__", ("7552", "7680")),
    (rf"__FIT1_{RECOMPUTE_EVERY}__", ("11392", "11264")),
    (r"__FIT1A_S-offload-pair(-trunk)?-diffusion-confidence__", ("4480", "4352")),
    (r"__CD_FIT__|__T_FIT__", ("5376",)),
    (r"__CD_FAIL__|__T_FAIL__", ("5504",)),
    (r"__FIT5_[A-Za-z0-9-]+__", ("5120", "7424", "8448")),
    (r"__FIT5G_[A-Za-z0-9-]+__", ("2560", "3968")),
    (r"__FIT5W_H__", ("6528", "6400")),
    (r"__FIT5W_G__", ("3200", "3072")),
    (r"__FIT5A_[A-Za-z0-9-]+__", ("3712", "5376")),
    (r"__FIT1A_[A-Za-z0-9-]+__", ("3840", "5760")),
    (r"__LSTAR__", ("5376", "4608")),
    (r"__LSTAR_G__", ("2688", "2816")),
    (r"__LSTAR_A__", ("3584", "3328")),
]
PLACEHOLDER = re.compile(r"__(?:[A-Za-z0-9-]|_(?!_))+__")


def hours(text):
    h, m, s = (int(x) for x in text.split(":"))
    return h + m / 60 + s / 3600


def grid(lo, hi):
    return list(range(lo, hi + 1, 128))


def job_name(line):
    return re.search(r" -J (\S+)", line).group(1)


def run_token(tag, inp=None):
    """The tier1_timing.sh run of a whole-run tag, ID[@INPUT]."""
    _, arm, _ = next(w for w in WHOLE_RUN if w[0] == tag)
    return arm + (f"@{inp}" if inp else "")


def host_gib(n, phases):
    """GiB of pinned host memory that a run with the whole-run offload holds at n tokens. Two BF16 pair grids when its
    phases hold the trunk: the trunk's grid beside the confidence phase's or the template module's (01-design,
    sections 2.1 and 2.3). One after the trunk. host_grid.py page-locks each grid at its exact size."""
    grids = 2 if phases is None or "trunk" in phases.split(",") else 1
    return grids * n * n * PAIR_BYTES / 2**30


def host_need(n, phases):
    """GiB that such a job asks of Slurm at up to n tokens: the pinned grids and 25% for the output grids and the
    copy buffers, and 16 GiB for the process, its batch and the driver. Store mode with every phase held 23.2 GiB
    at 6528 tokens, 2.9 GiB above its two grids (figures/ceiling_probes_store_offload_whole.csv, host peak RSS)."""
    return 1.25 * host_gib(n, phases) + 16


def host_mem(n, phases):
    """--mem for host_need, in steps of 32 GiB and at least 96G, the smallest --mem of a Tier 1 line."""
    return f"{max(96, 32 * math.ceil(host_need(n, phases) / 32))}G"


def whole_tag(arm):
    """The tag of WHOLE_RUN that ID arm runs, or None when Tier 1 runs no such configuration."""
    return next((tag for tag, id_, _ in WHOLE_RUN if arm == id_), None)


def flag_errors(tag, cmd):
    """What a command of the whole-run offload's tag lacks or holds against WHOLE_FLAGS: "without F" or "with F"."""
    cmd = " " + " ".join(cmd) + " "
    has, has_not = WHOLE_FLAGS[tag]
    return [f"without {f}" for f in has if f" {f} " not in cmd] + \
           [f"with {f}" for f in has_not if f" {f} " in cmd or f" {f.split()[0]} " in cmd]


def top_length(gargs):
    """The longest input that a gate line may run: its largest --lengths, else its --known-fail, else the largest
    Tier 1 input, where a search from --start-len may climb."""
    if "--lengths" in gargs:
        return max(int(x) for x in gargs[gargs.index("--lengths") + 1].split(","))
    if "--known-fail" in gargs:
        return int(gargs[gargs.index("--known-fail") + 1])
    return MANIFEST[-1]


def mem_gib(text):
    m = re.fullmatch(r"(\d+)([GMT]?)", str(text))
    return None if not m else int(m.group(1)) * {"": 1 / 1024, "M": 1 / 1024, "G": 1, "T": 1024}[m.group(2)]


class Writer:
    """The lines of every part, for one commit and two worktrees."""

    def __init__(self, commit, clone_fuse, clone_ja, pin_h100="all", pin_a100=A100_BUS):
        self.commit, self.sha8 = commit, commit[:8]
        self.clone_fuse, self.clone_ja = clone_fuse, clone_ja
        self.pin_h100, self.pin_a100 = pin_h100, pin_a100
        self.fuse_root = f"{FUSE_RUN}/bv2t1_{self.sha8}"
        self.ja_root = f"{JA_RUN}/bv2t1_{self.sha8}"

    def pinned(self, why):
        """whether an H100 line of this kind runs on the card of record"""
        return self.pin_h100 == "all" or why in ("bits", "timing", "unified", "offload")

    @staticmethod
    def export(env):
        return "--export=ALL," + ",".join(f"{k}={v}" for k, v in env.items())

    def fuse(self, gpu, part, name, hours_, gate_args, mem="96G", why="search"):
        """One ceiling_gate_fuse.sh job on fuse1."""
        root = f"{self.fuse_root}/{part}"
        env = {"BOLTZ_CP_REPO": self.clone_fuse, "CEILING_COMMIT": self.commit, "CEILING_RUN_ROOT": root,
               "SF_MONITOR_DIR": f"{root}/monitor"}
        if gpu == "4090":
            env["CEILING_GPU"] = "4090"
            if "--timing-factor" not in gate_args:
                gate_args += f" --timing-factor {RTX_TIMING}"
        if gpu == "H100" and self.pinned(why):
            env["SF_REQUIRE_PCI_BUS"] = H100_BUS
        return (f"sbatch -p Star --nodelist=fuse1 --gres=gpu:{gpu}:1 --cpus-per-task=8 --mem={mem} "
                f"--time={hours_} --open-mode=append -J {name} -o {root}/slurm-%j.out {self.export(env)} "
                f"{self.clone_fuse}/benchmarks/fuse/ceiling_gate_fuse.sh {gate_args} --feature-profile official "
                f"--inputs-dir {FUSE_IN} --no-prepare")

    def a100(self, part, name, gate_args, mem="96G"):
        """One ceiling_gate_ja.sh job of 1 h on octave."""
        root = f"{self.ja_root}/{part}"
        env = {"BOLTZ_CP_REPO": self.clone_ja, "CEILING_COMMIT": self.commit, "CEILING_RUN_ROOT": root,
               "SF_MONITOR_DIR": f"{root}/monitor"}
        return (f"sbatch -p a100 -A a100 --nodelist=octave --gres=gpu:a100:1 --cpus-per-task=8 --mem={mem} "
                f"--time=01:00:00 --open-mode=append -J {name} -o {root}/slurm-%j.out {self.export(env)} "
                f"{self.clone_ja}/benchmarks/fuse/ceiling_gate_ja.sh {gate_args} --feature-profile official "
                f"--inputs-dir {JA_IN} --no-prepare")

    def timing(self, gpu, part, name, n, repeats, ids, hours_, first=1, runs="both", env_extra=None, mem=None,
               why="timing"):
        """One tier1_timing.sh job: the runs of one length on one card, in one job."""
        ja = gpu == "a100"
        root = f"{self.ja_root if ja else self.fuse_root}/{part}"
        sub = f"{root}/{name}"
        env = {"BOLTZ_CP_REPO": self.clone_ja if ja else self.clone_fuse, "CEILING_COMMIT": self.commit,
               "TIMING_ROOT": sub, "TIMING_INPUTS": JA_IN if ja else FUSE_IN, "SF_MONITOR_DIR": f"{sub}/monitor",
               "TIMING_RUNS": runs}
        if first != 1:
            env["TIMING_FIRST_REPEAT"] = first
        if gpu == "4090":
            env["CEILING_GPU"] = "4090"
        if gpu == "H100" and self.pinned(why):
            env["SF_REQUIRE_PCI_BUS"] = H100_BUS
        if ja and self.pin_a100 and why == "timing":
            env["SF_REQUIRE_PCI_BUS"] = self.pin_a100
        env.update(env_extra or {})
        if ja:
            # official AF3 with unified memory keeps a pool of 3.2 times the card, mostly in host memory
            mem = mem or ("128G" if any("__OFF_A" in x or "E-docker" in x for x in ids) else "96G")
            head = (f"sbatch -p a100 -A a100 --nodelist=octave --gres=gpu:a100:1 --cpus-per-task=8 --mem={mem} "
                    f"--time=01:00:00 --open-mode=append -J {name} -o {root}/slurm-%j.out {self.export(env)}")
            script = f"{self.clone_ja}/benchmarks/fuse/tier1_timing.sh"
        else:
            head = (f"sbatch -p Star --nodelist=fuse1 --gres=gpu:{gpu}:1 --cpus-per-task=8 --mem={mem or '192G'} "
                    f"--time={hours_} --open-mode=append -J {name} -o {root}/slurm-%j.out {self.export(env)}")
            script = f"{self.clone_fuse}/benchmarks/fuse/tier1_timing.sh"
        return f"{head} {script} {n} {repeats} {' '.join(ids)}"

    def peak(self, gpu, part, name, n, ids, hours_, mem=None, why="peak"):
        """D1's peak check: a complex and the synthetic chain at one bucket, at the bisection's settings with 5
        samples, one run each. It times nothing, so it may share the node and keeps going on a slow link. A check
        that copies between host and GPU passes why="offload", so the H100 runs it on the card of record."""
        extra = {"TIMING_RECYCLES": 2, "TIMING_STEPS": 20, "TIMING_ALLOW_SHARED": 1, "TIMING_LINK_STOP": 0}
        return self.timing(gpu, part, name, n, 1, ids, hours_, runs="cold", env_extra=extra,
                           mem=mem or ("128G" if gpu != "a100" else None), why=why)

    def unified(self, gpu, part, name, n, sf, off, samples, mem, require_fit):
        """A unified-memory length as a time result: StreamFold's runs (sf, one run or a list), then official AF3
        with unified memory, on one card in one job of 8 h, alone on the node (tier1_timing.sh exit 3) and with the
        link check (exit 6). Each runs once, cold, at the fit probe's settings: 3 passes and 20 steps. With
        require_fit the job ends with exit 7 unless the official run fit, so a chain (@await) stops at that length."""
        extra = {"TIMING_SAMPLES": samples, "TIMING_RECYCLES": 2, "TIMING_STEPS": 20, "TIMING_ALTERNATE": 0}
        if require_fit:
            extra["TIMING_REQUIRE_FIT"] = off
        runs = (list(sf) if isinstance(sf, (list, tuple)) else [sf]) + [off]
        return self.timing(gpu, part, name, n, 1, runs, "08:00:00", runs="cold", env_extra=extra, mem=mem,
                           why="unified")

    def bits(self, gpu, part, name, lengths, hours_, pairs=None):
        """Stop rule 1 on one card of this GPU type: each pair of configurations (BITS_PAIRS, default the GPU's own),
        every output bit."""
        ja = gpu == "a100"
        root = f"{self.ja_root if ja else self.fuse_root}/{part}"
        sub = f"{root}/{name}"
        env = {"BOLTZ_CP_REPO": self.clone_ja if ja else self.clone_fuse, "CEILING_COMMIT": self.commit,
               "BITS_ROOT": sub, "BITS_INPUTS": JA_IN if ja else FUSE_IN,
               "BITS_PAIRS": "+".join(pairs or BITS_PAIRS[gpu]), "SF_MONITOR_DIR": f"{sub}/monitor"}
        if gpu == "4090":
            env["CEILING_GPU"] = "4090"
        if gpu == "H100" and self.pinned("bits"):
            env["SF_REQUIRE_PCI_BUS"] = H100_BUS
        if ja:
            head = (f"sbatch -p a100 -A a100 --nodelist=octave --gres=gpu:a100:1 --cpus-per-task=8 --mem=96G "
                    f"--time=01:00:00 --open-mode=append -J {name} -o {root}/slurm-%j.out {self.export(env)}")
            script = f"{self.clone_ja}/benchmarks/accuracy/bits.sh"
        else:
            head = (f"sbatch -p Star --nodelist=fuse1 --gres=gpu:{gpu}:1 --cpus-per-task=8 --mem=96G "
                    f"--time={hours_} --open-mode=append -J {name} -o {root}/slurm-%j.out {self.export(env)}")
            script = f"{self.clone_fuse}/benchmarks/accuracy/bits.sh"
        return f"{head} {script} {' '.join(str(n) for n in lengths)}"

    def bits_checks(self, gpu, tag=None):
        """Stop rule 1 for one GPU type: its bit checks, each followed by @require. The H100 and the RTX 4090 fold
        both lengths in one job. On the A100 each 1 h job folds one length and one half of the pairs (BITS_A100_JOBS),
        so every pair still runs both of its sides on one card in one job."""
        pre = f"bv2bits-{tag}-" if tag else "bv2bits-"
        out = []
        if gpu == "a100":
            for n in BITS_LENGTHS:
                for half, pairs in BITS_A100_JOBS:
                    name = f"{pre}a100-{n}-{half}"
                    out += [self.bits("a100", "bits", name, (n,), "01:00:00", pairs), f"@require {name}"]
        else:
            name = f"{pre}{gpu.lower()}"
            out += [self.bits(gpu, "bits", name, BITS_LENGTHS, BITS_HOURS[gpu]), f"@require {name}"]
        return out

    def bits_head(self, tag, gpus):
        """Stop rule 1 at the head of a queue that starts after other queues: the bit checks of each GPU type that
        it runs, each followed by @require. Its @drain passes when another queue stopped at its own @require."""
        out = ["# Stop rule 1 for this queue: @drain also passes when another queue stopped at its own bit check, so",
               "# this queue checks each GPU type it runs, and @require stops it unless the check completes."]
        for gpu in gpus:
            out += self.bits_checks(gpu, tag)
        return out

    @staticmethod
    def chain(lines_of):
        """Lines one length at a time: each next line waits for the one before to complete (@await)."""
        out, prev = [], None
        for name, line in lines_of:
            if prev:
                out.append(f"@await {prev}")
            out.append(line)
            prev = name
        return out

    @staticmethod
    def one_at_a_time(lines_of):
        """Lines that run one at a time, whatever the end of each (@after)."""
        out, prev = [], None
        for name, line in lines_of:
            if prev:
                out.append(f"@after {prev}")
            out.append(line)
            prev = name
        return out

    def parts(self):
        q = {}
        # ---------------- H100 (fuse1) ----------------
        lines = ["# h100_1: the H100 queue (THROTTLE_GATE_GPU=1). Stop rule 1 first: store mode against recompute",
                 "# mode, and each configuration of the whole-run offload against its mode without it, every bit at",
                 "# 1024 and 2048 tokens. @require stops the queue unless that job completes."]
        lines += self.bits_checks("H100")
        lines += ["# Part (a), the tuned-configuration sweep; then part (b) at 1 sample, and official AF3's searches",
                  "# that need no choice of T."]
        sweep = "5376,5504,5632,5888,6144,6400,6656"
        for arm, t, extra in (("C-docker", "02:00:00", ""), ("T1-docker", "02:00:00", ""),
                              ("T2-docker", "04:00:00", ""), ("T3-docker", "06:00:00", " --timing-factor 3")):
            lines.append(self.fuse("H100", "h100", f"bv2a-{arm}", t, f"{arm} --lengths {sweep} --no-confirm{extra}"))
        for arm, start, t, mem in (("S", 5120, "03:00:00", "96G"), ("S-offload-pair-diffusion", 5120, "03:00:00", "192G"),
                                   ("S-recompute", 7168, "05:00:00", "96G"),
                                   ("S-recompute-offload-pair-diffusion", 8192, "06:00:00", "192G"),
                                   ("S-auto", 8192, "06:00:00", "192G")):
            lines.append(self.fuse("H100", "h100", f"bv2b-{arm}-s1", t, f"{arm} --start-len {start} --allocator "
                                   "expandable", mem=mem, why="offload" if arm in OFFLOAD_IDS else "search"))
        lines.append("# PyTorch's default allocator, a separate row (D2): store and recompute mode at 1 sample only")
        for arm, start, t in (("S", 4608, "03:00:00"), ("S-recompute", 6656, "05:00:00")):
            lines.append(self.fuse("H100", "h100", f"bv2b-{arm}-s1-def", t, f"{arm} --start-len {start}"))
        lines.append(self.fuse("H100", "h100", "bv2b-C-docker-s5", "03:00:00", "C-docker --start-len 4608 --samples 5"))
        lines.append(self.fuse("H100", "h100", "bv2b-D", "08:00:00", "D --start-len 4608", mem="128G"))
        q["h100_1.txt"] = lines

        lines = ["# h100_1_peak: D1's peak check on the H100. Each job runs one real complex and the synthetic chain",
                 "# at the complex's bucket, 5 samples, 3 passes, 20 steps, one run each, for both programs."]
        for (c, n), t in zip(COMPLEXES, ("02:00:00", "02:00:00", "03:00:00")):
            lines.append(self.peak("H100", "peak_h100", f"bv2p-h100-{c}", n, [f"S@{c}", "S", f"C-docker@{c}",
                                                                              "C-docker"], t))
        q["h100_1_peak.txt"] = lines

        lines = ["# h100_2: append after the sweep is read. Fill __T__, __CD_FIT__, __CD_FAIL__, __T_FIT__, __T_FAIL__.",
                 "# C-docker and T from the sweep's brackets, then T and StreamFold at 5 samples."]
        lines.append(self.fuse("H100", "h100", "bv2b-C-docker-s1", "03:00:00",
                               "C-docker --known-fit __CD_FIT__ --known-fail __CD_FAIL__"))
        lines.append(self.fuse("H100", "h100", "bv2b-T-s1", "04:00:00", "__T__ --known-fit __T_FIT__ --known-fail __T_FAIL__"))
        lines.append(self.fuse("H100", "h100", "bv2b-T-s5", "04:00:00", "__T__ --start-len 4608 --samples 5"))
        for arm, start, t, mem in (("S", 4608, "03:00:00", "96G"), ("S-offload-pair-diffusion", 4608, "03:00:00", "192G"),
                                   ("S-recompute", 6656, "05:00:00", "96G"),
                                   ("S-recompute-offload-pair-diffusion", 7680, "06:00:00", "192G"),
                                   ("S-auto", 7680, "06:00:00", "192G")):
            lines.append(self.fuse("H100", "h100", f"bv2b-{arm}-s5", t, f"{arm} --start-len {start} --samples 5 "
                                   "--allocator expandable", mem=mem, why="offload" if arm in OFFLOAD_IDS else "search"))
        q["h100_2.txt"] = lines

        lines = ["# h100_3: append after part (b). Fill __FIT5_<ID>__ and __FIT5_T__. Part (d): each largest 5-sample",
                 "# fit once at DeepMind's settings (5 samples, 11 passes, 200 steps). D5 runs in fuse_unified."]
        for arm, t, mem in (("S", "02:00:00", "128G"), ("S-offload-pair-diffusion", "02:00:00", "192G"),
                            ("S-recompute", "04:00:00", "128G"), ("S-recompute-offload-pair-diffusion", "05:00:00", "192G"),
                            ("S-auto", "05:00:00", "192G")):
            lines.append(self.fuse("H100", "h100", f"bv2d-{arm}", t, f"{arm} --lengths __FIT5_{arm}__ --no-confirm "
                                   "--samples 5 --recycles 10 --steps 200 --allocator expandable", mem=mem,
                                   why="offload" if arm in OFFLOAD_IDS else "search"))
        lines.append(self.fuse("H100", "h100", "bv2d-T", "03:00:00", "__T__ --lengths __FIT5_T__ --no-confirm "
                               "--samples 5 --recycles 10 --steps 200", mem="128G"))
        q["h100_3.txt"] = lines
        q.update(self.whole_h100())

        # ---------------- RTX 4090 (fuse1), the gate's 24 to 32 GB card ----------------
        lines = ["# rtx4090_1: the 4090 queue (THROTTLE_GATE_GPU=1), after the sweep is read. Fill __T__. Stop rule 1",
                 "# first, then part (b) on the RTX 4090: every StreamFold mode and T at 1 and 5 samples, and the",
                 "# default allocator rows (D2). The RTX 4090's bit check compares store and recompute mode only."]
        lines += self.bits_checks("4090")
        rtx = {"S": (2048, "02:00:00", "96G"), "S-offload-pair-diffusion": (2048, "02:00:00", "128G"),
               "S-recompute": (3072, "04:00:00", "96G"), "S-recompute-offload-pair-diffusion": (4096, "06:00:00", "128G"),
               "S-auto": (4096, "06:00:00", "128G")}
        for s in (1, 5):
            for arm, (start, t, mem) in rtx.items():
                if s == 5:
                    t = {"02:00:00": "03:00:00", "04:00:00": "05:00:00", "06:00:00": "07:00:00"}[t]
                lines.append(self.fuse("4090", "4090", f"bv2b-{arm}-s{s}-4090", t, f"{arm} --start-len {start} "
                                       "--allocator expandable" + (f" --samples {s}" if s != 1 else ""), mem=mem))
        for arm, start, t in (("S", 2048, "02:00:00"), ("S-recompute", 3072, "04:00:00")):
            lines.append(self.fuse("4090", "4090", f"bv2b-{arm}-s1-def-4090", t, f"{arm} --start-len {start}"))
        lines.append(self.fuse("4090", "4090", "bv2b-T-s1-4090", "03:00:00", "__T__ --start-len 2048"))
        lines.append(self.fuse("4090", "4090", "bv2b-T-s5-4090", "04:00:00", "__T__ --start-len 2048 --samples 5"))
        q["rtx4090_1.txt"] = lines

        lines = ["# rtx4090_1_peak: D1's peak check on the RTX 4090. Official AF3 does not fit on the 24 GB card at the",
                 "# buckets 3072 to 4608, so it runs DeepMind's unified-memory setup (T1-E-docker), in its own job."]
        for c, n in COMPLEXES:
            lines.append(self.peak("4090", "peak_4090", f"bv2p-4090-{c}-sf", n, [f"S-recompute@{c}", "S-recompute"],
                                   "03:00:00"))
            lines.append(self.peak("4090", "peak_4090", f"bv2p-4090-{c}-off", n, [f"T1-E-docker@{c}", "T1-E-docker"],
                                   "08:00:00"))
        q["rtx4090_1_peak.txt"] = lines

        lines = ["# rtx4090_2: append after rtx4090_1. Fill __FIT5G_<ID>__ and __FIT5G_T__. Part (d) on the 4090."]
        for arm, t in (("S", "02:00:00"), ("S-offload-pair-diffusion", "02:00:00"), ("S-recompute", "03:00:00"),
                       ("S-recompute-offload-pair-diffusion", "04:00:00"), ("S-auto", "04:00:00")):
            lines.append(self.fuse("4090", "4090", f"bv2d-{arm}-4090", t, f"{arm} --lengths __FIT5G_{arm}__ --no-confirm "
                                   "--samples 5 --recycles 10 --steps 200 --allocator expandable", mem="128G"))
        lines.append(self.fuse("4090", "4090", "bv2d-T-4090", "03:00:00", "__T__ --lengths __FIT5G_T__ --no-confirm "
                               "--samples 5 --recycles 10 --steps 200", mem="128G"))
        q["rtx4090_2.txt"] = lines
        q.update(self.whole_4090())

        # ---------------- fuse timing ----------------
        lines = ["# fuse_timing: part (c) on fuse1, its own throttle (THROTTLE_GATE_GPU=1), after the H100 and 4090",
                 "# queues are done. @drain waits until tae has no job left; @after runs one job at a time, and",
                 "# tier1_timing.sh refuses a node with another tae job. DeepMind's settings. Each program runs once per",
                 "# repeat as one process with empty compile caches: a cold run, then a warm one (D3). The repeats",
                 "# alternate the programs. A run of official AF3 with unified memory on the 4090 runs once, cold: two",
                 "# runs at 3072 tokens or more would not fit in the 8 h job. A time limit there is stop rule 5's result.",
                 "# Fill __LSTAR__, __SF_LSTAR__, __LSTAR_G__, __SF_LSTAR_G__, __OFF_G_*__, __SF_4096_G__ and",
                 "# __SF_<complex>_G__ from parts (b) and (d). The whole-run offload (added 2026-10-03) times its three",
                 "# configurations at each GPU's largest common length, beside official AF3, one repeat per job.",
                 "@drain"]
        lines += self.bits_head("timing", ("H100", "4090"))
        jobs = []
        for n, t in ((1024, "01:00:00"), (2048, "02:00:00"), (4096, "05:00:00")):
            jobs.append(self.timing("H100", "timing_h100", f"bv2t-h100-{n}", n, 3, ["S", "D"], t))
        for r in (1, 2, 3):   # one repeat per job at the largest common length
            jobs.append(self.timing("H100", "timing_h100", f"bv2t-h100-lstar-r{r}", "__LSTAR__", 1,
                                    ["__SF_LSTAR__", "D"], "05:00:00", first=r))
        whole = [run_token(tag) for tag, _, _ in WHOLE_RUN]
        for r in (1, 2, 3):   # the whole-run offload at the largest common length, about 5 h per repeat
            jobs.append(self.timing("H100", "timing_h100", f"bv2t-h100-lstar-whole-r{r}", "__LSTAR__", 1,
                                    whole + ["D"], "08:00:00", first=r))
        for (c, n), t in zip(COMPLEXES, ("02:00:00", "03:00:00", "04:00:00")):   # D1: one repeat per complex
            jobs.append(self.timing("H100", "timing_h100", f"bv2t-h100-{c}", n, 1, [f"S@{c}", f"D@{c}"], t))
        for n, t in ((1024, "02:00:00"), (2048, "05:00:00")):
            jobs.append(self.timing("4090", "timing_4090", f"bv2t-4090-{n}", n, 3, ["S", f"__OFF_G_{n}__"], t))
        for r in (1, 2, 3):
            jobs.append(self.timing("4090", "timing_4090", f"bv2t-4090-lstar-r{r}", "__LSTAR_G__", 1,
                                    ["__SF_LSTAR_G__", "__OFF_G_LSTAR__"], "06:00:00", first=r))
        for r in (1, 2, 3):   # the whole-run offload at the 4090's largest common length, about 3 h per repeat
            jobs.append(self.timing("4090", "timing_4090", f"bv2t-4090-lstar-whole-r{r}", "__LSTAR_G__", 1,
                                    whole + ["__OFF_G_LSTAR__"], "07:00:00", first=r))
        for r in (1, 2, 3):   # item (4): official AF3 at 4096 on the RTX 4090, with unified memory, one cold run
            jobs.append(self.timing("4090", "timing_4090", f"bv2t-4090-4096-r{r}", 4096, 1,
                                    ["__SF_4096_G__", "T1-E-docker"], "08:00:00", first=r, runs="cold"))
        for c, n in COMPLEXES:
            jobs.append(self.timing("4090", "timing_4090", f"bv2t-4090-{c}", n, 1,
                                    [f"__SF_{c.upper()}_G__@{c}", f"__OFF_G_{n}__@{c}"], "08:00:00", runs="cold"))
        lines += self.one_at_a_time((job_name(x), x) for x in jobs)
        q["fuse_timing.txt"] = lines

        # ---------------- fuse unified memory: D5, then D6 on the H100, then on the RTX 4090 ----------------
        lines = ["# fuse_unified: official AF3 with unified memory, its own throttle (THROTTLE_GATE_GPU=1), after the",
                 "# timing queue. @drain waits until tae has no job left. Each job is a time result (decision rule 4,",
                 "# stop rule 5): a StreamFold run, then the unified run, on one card, once each, cold, alone on the",
                 "# node (tier1_timing.sh exit 3) and stopped by a slow link (exit 6). Its 8 h hold both runs, so the",
                 "# unified run gets the 8 h less StreamFold's minutes. The two chains run one after the other, so",
                 "# they never share fuse1's host memory.",
                 "@drain"]
        lines += self.bits_head("unified", ("H100", "4090"))
        lines += ["# D5: one run at StreamFold's largest 5-sample fit, beside that configuration, 5 samples, 3 passes,",
                  "# 20 steps (DeepMind's settings would exceed 8 h). Fill __SF_FIT5_MAX_H__ and __SF_FIT5_ID_H__: the gate",
                  "# predicts recompute mode with the whole-run offload at about 10112 tokens.",
                  self.unified("H100", "unified_h100", "bv2d5-E-docker-s5", "__SF_FIT5_MAX_H__", "__SF_FIT5_ID_H__",
                               "E-docker", 5, "480G", False),
                  "@after bv2d5-E-docker-s5",
                  f"# D5's extra run (owner, 2026-10-03): {D5_EXTRA[0]} tokens without the whole-run offload, at D5's",
                  f"# settings, {D5_EXTRA[1]} beside E-docker, for a time at equal length. At 1 sample",
                  "# E-docker finished there in 4653 s. 480G holds its whole pool of 6 times the card, 475 GiB.",
                  self.unified("H100", "unified_h100", f"bv2d5-E-docker-s5-{D5_EXTRA[0]}", D5_EXTRA[0], D5_EXTRA[1],
                               "E-docker", 5, "480G", False),
                  f"@after bv2d5-E-docker-s5-{D5_EXTRA[0]}",
                  "# The whole-run offload beyond the card (added 2026-10-03): store mode with it, in every phase and",
                  "# after the trunk, at the smaller of their largest 5-sample fits, beside E-docker, at D5's",
                  "# settings. Fill __FIT5W_H__.",
                  self.unified("H100", "unified_h100", "bv2d5-E-docker-store", "__FIT5W_H__",
                               [run_token(STORE_EVERY), run_token(STORE_AFTER)], "E-docker", 5,
                               "320G", False),
                  "@after bv2d5-E-docker-store",
                  "# D6 on the H100: E-docker, a pool of 6 times the card, from 7680 in steps of 512, beside StreamFold's",
                  "# auto mode at 1 sample. Each length runs only after the one before completed: exit 7 unless the",
                  "# official run fit. 12288 is the largest Tier 1 input, the end of the list though D6 sets no cap."]
        h100 = [(f"bv2u-E-docker-{n}", self.unified("H100", "unified_h100", f"bv2u-E-docker-{n}", n, "S-auto",
                                                    "E-docker", 1, "320G" if n <= 8704 else "480G", True))
                for n in range(7680, 12288 + 1, UNIFIED_STEP)]
        lines += self.chain(h100)
        lines += [f"@after {h100[-1][0]}",
                  "# The whole-run offload beyond the RTX 4090's card: recompute mode with it at its largest 5-sample",
                  "# fit, then store mode with it in both forms at theirs, each beside DeepMind's 40 GB setup",
                  f"# (T1-E-docker), at D5's settings. Fill __FIT5G_{RECOMPUTE_EVERY}__ and __FIT5W_G__.",
                  self.unified("4090", "unified_4090", "bv2d5-T1E-4090-recompute", f"__FIT5G_{RECOMPUTE_EVERY}__",
                               run_token(RECOMPUTE_EVERY), "T1-E-docker", 5, "128G", False),
                  "@after bv2d5-T1E-4090-recompute",
                  self.unified("4090", "unified_4090", "bv2d5-T1E-4090-store", "__FIT5W_G__",
                               [run_token(STORE_EVERY), run_token(STORE_AFTER)], "T1-E-docker", 5,
                               "128G", False),
                  "@after bv2d5-T1E-4090-store",
                  "# D6 on the RTX 4090: DeepMind's 40 GB setup (T1-E-docker, a pool of 3.2 times the card) from 3584, above",
                  "# the card's own ceiling, in steps of 512. The gate's 7680 suits the 80 GB card. With 3.2 times 24 GB",
                  "# the pool may end the climb before time does (an open decision of the read-back)."]
        lines += self.chain((f"bv2u-T1E-4090-{n}", self.unified("4090", "unified_4090", f"bv2u-T1E-4090-{n}", n,
                                                                "S-auto", "T1-E-docker", 1, "128G", True))
                            for n in range(3584, 12288 + 1, UNIFIED_STEP))
        q["fuse_unified.txt"] = lines

        # ---------------- A100 (octave), 1 h per job ----------------
        lines = ["# a100_1: the A100 queue, after the sweep is read. Stop rule 1 first, one length and one half of the",
                 "# pairs per 1 h job: store against recompute mode and recompute mode with the whole-run offload, then",
                 "# store mode against its two forms with the whole-run offload. Then part (b) on the A100 40GB as",
                 "# grids of 128 tokens, one probe per 1 h job. D6: no unified-memory search on the A100."]
        lines += self.bits_checks("a100")
        sf_grids = {
            (1, "S"): (3584, 4096), (5, "S"): (3584, 4096),
            (1, "S-offload-pair-diffusion"): (3584, 4096), (5, "S-offload-pair-diffusion"): (3584, 4096),
            (1, "S-recompute"): (5504, 6016), (5, "S-recompute"): (5248, 5760),
            (1, "S-recompute-offload-pair-diffusion"): (6272, 6784), (5, "S-recompute-offload-pair-diffusion"): (6016, 6528),
            (1, "S-auto"): (6272, 6784), (5, "S-auto"): (6016, 6528),
        }
        for (s, arm), (lo, hi) in sf_grids.items():
            for n in grid(lo, hi):
                lines.append(self.a100("a100", f"bv2b-{arm}-s{s}-{n}", f"{arm} --lengths {n} --no-confirm "
                                       "--allocator expandable" + (f" --samples {s}" if s != 1 else "")))
        lines.append("# PyTorch's default allocator (D2): store and recompute mode at 1 sample")
        for arm, (lo, hi) in (("S", (3328, 4096)), ("S-recompute", (5248, 6016))):
            for n in grid(lo, hi):
                lines.append(self.a100("a100", f"bv2b-{arm}-s1-def-{n}", f"{arm} --lengths {n} --no-confirm"))
        lines.append("# official AF3 on the card with DeepMind's 40 GB shards (T1-docker), 1 and 5 samples")
        for s in (1, 5):
            for n in grid(3072, 3968):
                lines.append(self.a100("a100", f"bv2b-T1-s{s}-{n}", f"T1-docker --lengths {n} --no-confirm"
                                       + (f" --samples {s}" if s != 1 else "")))
        q["a100_1.txt"] = lines

        lines = ["# a100_1_peak: D1's peak check on the A100, one program per 1 h job. Official AF3 fits on the card at",
                 "# 3072 (T1-docker). At 4096 and 4608 it runs DeepMind's unified-memory setup (T1-E-docker), one input",
                 "# per job, as two unified runs may not fit in 1 h. A time limit there gives no peak (stop rule 2)."]
        for c, n in COMPLEXES:
            lines.append(self.peak("a100", "peak_a100", f"bv2p-a100-{c}-sf", n, [f"S-recompute@{c}", "S-recompute"],
                                   "01:00:00"))
            if n <= 3072:
                lines.append(self.peak("a100", "peak_a100", f"bv2p-a100-{c}-off", n, [f"T1-docker@{c}", "T1-docker"],
                                       "01:00:00"))
                continue
            for run, tag in ((f"T1-E-docker@{c}", c), ("T1-E-docker", "synthetic")):
                lines.append(self.peak("a100", "peak_a100", f"bv2p-a100-{c}-off-{tag}", n, [run], "01:00:00"))
        q["a100_1_peak.txt"] = lines

        lines = ["# a100_1b: only if part (a) chooses a T other than T1-docker. Fill __T__."]
        for s in (1, 5):
            for n in grid(3584, 4480):
                lines.append(self.a100("a100", f"bv2b-T-s{s}-{n}", f"__T__ --lengths {n} --no-confirm"
                                       + (f" --samples {s}" if s != 1 else "")))
        q["a100_1b_T.txt"] = lines

        lines = ["# a100_2: append after a100_1. Fill __FIT5A_<ID>__ and __FIT1A_<ID>__. The 200-step confirmations",
                 "# that fit in 1 h (stop rule 3): first each 5-sample fit at DeepMind's settings, S-recompute at 3",
                 "# passes (the same peak), then each 1-sample fit of a grid at 200 steps."]
        for arm, rec in (("S", 10), ("S-offload-pair-diffusion", 10), ("S-recompute", 2)):
            lines.append(self.a100("a100", f"bv2d-{arm}", f"{arm} --lengths __FIT5A_{arm}__ --no-confirm --samples 5 "
                                   f"--recycles {rec} --steps 200 --allocator expandable"))
        lines.append(self.a100("a100", "bv2d-T1", "T1-docker --lengths __FIT5A_T1__ --no-confirm --samples 5 "
                               "--recycles 10 --steps 200 --no-xla-dump"))
        for arm in SF_IDS:
            lines.append(self.a100("a100", f"bv2d1-{arm}", f"{arm} --lengths __FIT1A_{arm}__ --no-confirm --steps 200 "
                                   "--allocator expandable"))
        for arm in ("S", "S-recompute"):
            lines.append(self.a100("a100", f"bv2d1-{arm}-def", f"{arm} --lengths __FIT1A_{arm}-def__ --no-confirm "
                                   "--steps 200"))
        lines.append(self.a100("a100", "bv2d1-T1", "T1-docker --lengths __FIT1A_T1__ --no-confirm --steps 200 "
                               "--no-xla-dump"))
        q["a100_2.txt"] = lines
        q.update(self.whole_a100())

        pin = f"the card at bus {self.pin_a100}" if self.pin_a100 else "any card (no pin: --pin-a100 none)"
        lines = ["# a100_3_timing: part (c) on the A100, its own throttle (THROTTLE_GATE_GPU=1 and the pin index of",
                 f"# octave), after the A100 queue. @drain, then one job at a time (@after), every job on {pin},",
                 "# so the pairs that cross jobs stay on one card. One repeat per job (the 1 h limit), alternating by",
                 "# the repeat's number. D4: __OFF_A_<N>__ is T1-docker where the card fits it, else T1-E-docker. A run",
                 "# that the job cannot hold twice runs once (TIMING_RUNS=cold), and each program gets its own job there.",
                 "# 9RVY and 9LAY get the peak check only: at DeepMind's settings they cannot finish in 1 h. The whole-run",
                 "# offload (added 2026-10-03) runs cold at 4096 beside S-auto and official AF3 with unified memory.",
                 "@drain"]
        lines += self.bits_head("timing", ("a100",))
        jobs = []
        for n in (1024, 2048):
            for r in (1, 2, 3):
                jobs.append(self.timing("a100", "timing_a100", f"bv2t-a100-{n}-r{r}", n, 1, ["S", f"__OFF_A_{n}__"],
                                        "01:00:00", first=r))
        for n, sf in ((4096, "S-auto"), ("__LSTAR_A__", "__SF_LSTAR_A__")):
            tag = "lstar" if n == "__LSTAR_A__" else n
            for r in (1, 2, 3):
                pair = [self.timing("a100", "timing_a100", f"bv2t-a100-{tag}-sf-r{r}", n, 1, [sf], "01:00:00",
                                    first=r, runs="cold"),
                        self.timing("a100", "timing_a100", f"bv2t-a100-{tag}-off-r{r}", n, 1,
                                    [f"__OFF_A_{'LSTAR' if tag == 'lstar' else n}__"], "01:00:00", first=r,
                                    runs="cold")]
                jobs += pair if r % 2 else pair[::-1]
                if n == 4096:   # the whole-run offload beside them, one cold run per 1 h job (30 to 40 minutes)
                    whole = [self.timing("a100", "timing_a100", f"bv2t-a100-4096-{w}-r{r}", n, 1, [run_token(w)],
                                         "01:00:00", first=r, runs="cold") for w, _, _ in WHOLE_RUN]
                    jobs += whole if r % 2 else whole[::-1]
        jobs.append(self.timing("a100", "timing_a100", "bv2t-a100-7suc-sf", 3072, 1, ["__SF_7SUC_A__@7suc"],
                                "01:00:00", runs="cold"))
        jobs.append(self.timing("a100", "timing_a100", "bv2t-a100-7suc-off", 3072, 1, ["__OFF_A_3072__@7suc"],
                                "01:00:00", runs="cold"))
        lines += self.one_at_a_time((job_name(x), x) for x in jobs)
        q["a100_3_timing.txt"] = lines
        return q

    # ---------------- the whole-run offload (added 2026-10-03) ----------------

    def whole_searches(self, gpu, part, plan):
        """Part (b) of the whole-run offload on fuse1: plan maps (tag, samples) to the search's arguments and its
        --time. A search with --lengths probes only those lengths, and one with --start-len may climb to the
        largest Tier 1 input, so --mem holds the host grids at that length."""
        lines = []
        for tag, arm, phases in WHOLE_RUN:
            for s in (1, 5):
                how, hours_ = plan[tag, s]
                top = max(int(x) for x in how.split()[1].split(",")) if how.startswith("--lengths") else MANIFEST[-1]
                lines.append(self.fuse(gpu, part, f"bv2b-{tag}-s{s}" + ("" if gpu == "H100" else "-4090"), hours_,
                                       f"{arm} {how} --allocator expandable"
                                       + (f" --samples {s}" if s != 1 else ""),
                                       mem=host_mem(top, phases), why="offload"))
        return lines

    def whole_peaks(self, gpu, part, hours_):
        """Part (e): D1's peak check of recompute mode with the whole-run offload at each complex's bucket. It copies
        between host and GPU, so on the H100 it runs on the card of record under either --pin-h100."""
        tag = RECOMPUTE_EVERY
        return [self.peak(gpu, part, f"bv2p-{gpu.lower()}-{c}-whole", n,
                          [run_token(tag, c), run_token(tag)], hours_, mem=host_mem(n, None), why="offload")
                for c, n in COMPLEXES]

    def whole_h100(self):
        q = {}
        lines = ["# h100_whole_1: the whole-run offload on the H100 (added 2026-10-03), no placeholder. Append it to",
                 "# the H100 queue after h100_1_peak. Part (b) at 1 and 5 samples with expandable segments: recompute",
                 "# mode with the whole-run offload probes a short list near its predicted bracket, as one probe near",
                 "# 11392 tokens takes about 1.3 h. At 1 sample the search runs --no-confirm in 6 h, and its 200-step",
                 "# check runs in h100_whole_2. In one 8 h job the driver would expect the check to take about 3.4 h,",
                 "# with about 3.5 h left: a margin too small to plan on. A first length that fails ends the job",
                 "# without a fit (README.txt gives the next job). Store mode with the whole-run offload, in every",
                 "# phase and after the trunk, searches from 6144. Then part (e): D1's peak check of recompute mode",
                 "# with the whole-run offload at each complex's bucket, on the card of record."]
        plan = {(RECOMPUTE_EVERY, 1): ("--lengths 11264,11392,11520 --no-confirm", "06:00:00"),
                (RECOMPUTE_EVERY, 5): ("--lengths 9984,10112,10240,10368", "08:00:00")}
        for tag in (STORE_EVERY, STORE_AFTER):
            plan[tag, 1] = plan[tag, 5] = ("--start-len 6144", "03:00:00")
        lines += self.whole_searches("H100", "h100", plan)
        lines += self.whole_peaks("H100", "peak_h100", "02:00:00")
        q["h100_whole_1.txt"] = lines

        lines = ["# h100_whole_2: append after h100_whole_1's part (b) is read. Fill __FIT5_<tag>__ for each tag. Part",
                 "# (d): each largest 5-sample fit of the whole-run offload once at DeepMind's settings (5 samples, 11",
                 "# passes, 200 steps). Recompute mode's run takes about 3.6 h at 10112 tokens."]
        for tag, arm, phases in WHOLE_RUN:
            lines.append(self.fuse("H100", "h100", f"bv2d-{tag}", "08:00:00" if "recompute" in tag else "03:00:00",
                                   f"{arm} --lengths __FIT5_{tag}__ --no-confirm --samples 5 --recycles 10 --steps 200 "
                                   "--allocator expandable",
                                   mem=host_mem(MANIFEST[-1], phases), why="offload"))
        lines += ["# Stop rule 3 for recompute mode's 1-sample search, which ran --no-confirm: its largest fit at 200 steps.",
                  f"# Fill __FIT1_{RECOMPUTE_EVERY}__."]
        lines.append(self.fuse("H100", "h100", f"bv2d1-{RECOMPUTE_EVERY}", "03:00:00",
                               f"{RECOMPUTE_EVERY} --lengths __FIT1_{RECOMPUTE_EVERY}__ --no-confirm "
                               "--steps 200 --allocator expandable", mem=host_mem(11520, None), why="offload"))
        q["h100_whole_2.txt"] = lines
        return q

    def whole_4090(self):
        q = {}
        lines = ["# rtx4090_whole_1: the whole-run offload on the RTX 4090 (added 2026-10-03), no placeholder. Append",
                 "# it to the 4090 queue after rtx4090_1_peak. Part (b) at 1 and 5 samples with expandable segments,",
                 "# then part (e), D1's peak check of recompute mode with the whole-run offload at each complex's",
                 "# bucket. Recompute mode's 5-sample bracket is predicted near 4608, so 9LAY at 4608 may fail for",
                 "# both inputs: that is a peak check too."]
        plan = {(RECOMPUTE_EVERY, 1): ("--start-len 4608", "06:00:00"),
                (RECOMPUTE_EVERY, 5): ("--start-len 4096", "06:00:00")}
        for tag in (STORE_EVERY, STORE_AFTER):
            plan[tag, 1] = plan[tag, 5] = ("--start-len 2560", "03:00:00")
        lines += self.whole_searches("4090", "4090", plan)
        lines += self.whole_peaks("4090", "peak_4090", "03:00:00")
        q["rtx4090_whole_1.txt"] = lines

        lines = ["# rtx4090_whole_2: append after rtx4090_whole_1's part (b) is read. Fill __FIT5G_<tag>__ for each",
                 "# tag. Part (d) on the 4090: each largest 5-sample fit once at DeepMind's settings."]
        for tag, arm, phases in WHOLE_RUN:
            lines.append(self.fuse("4090", "4090", f"bv2d-{tag}-4090", "04:00:00" if "recompute" in tag else "02:00:00",
                                   f"{arm} --lengths __FIT5G_{tag}__ --no-confirm --samples 5 --recycles 10 --steps 200 "
                                   "--allocator expandable", mem=host_mem(MANIFEST[-1], phases)))
        q["rtx4090_whole_2.txt"] = lines
        return q

    def whole_a100(self):
        q = {}
        lines = ["# a100_whole_1: the whole-run offload on the A100 (added 2026-10-03), no placeholder. Append it to",
                 "# the A100 queue after a100_1_peak. Part (b) as grids of 128 tokens at 3 passes, one probe per 1 h",
                 "# job. One cold probe of recompute mode with the whole-run offload at 7680 takes about 47 minutes. A",
                 "# point that the hour stops is a time limit, never a memory result (stop rule 2), and it runs again",
                 "# at 1 trunk pass, the A100 protocol of gate 09. Then part (e), D1's peak check of recompute mode",
                 "# with the whole-run offload."]
        grids = {(RECOMPUTE_EVERY, 1): (7296, 7680), (RECOMPUTE_EVERY, 5): (6272, 6784)}
        for tag in (STORE_EVERY, STORE_AFTER):
            grids[tag, 1] = grids[tag, 5] = (4224, 4736)
        for tag, arm, phases in WHOLE_RUN:
            for s in (1, 5):
                for n in grid(*grids[tag, s]):
                    lines.append(self.a100("a100", f"bv2b-{tag}-s{s}-{n}", f"{arm} --lengths {n} --no-confirm "
                                           "--allocator expandable"
                                           + (f" --samples {s}" if s != 1 else ""), mem=host_mem(n, phases)))
        lines += self.whole_peaks("a100", "peak_a100", "01:00:00")
        q["a100_whole_1.txt"] = lines

        lines = ["# a100_whole_2: append after a100_whole_1. Fill __FIT5A_<tag>__ and __FIT1A_<tag>__ for each tag.",
                 "# The 200-step confirmations within 1 h: store mode's two forms at DeepMind's settings (about 40",
                 "# minutes) and each 1-sample fit at 3 passes. Recompute mode with the whole-run offload runs 1 trunk",
                 "# pass, the A100 protocol of gate 09: at 5 samples and 11 passes it needs about 2 h, and at 3 passes",
                 "# 50 to 54 minutes. Trunk passes do not move the peak, which lies in the diffusion phase (gate 09,",
                 "# decision rule 2)."]
        for tag, arm, phases in WHOLE_RUN:
            rec = 0 if "recompute" in tag else 10
            lines.append(self.a100("a100", f"bv2d-{tag}", f"{arm} --lengths __FIT5A_{tag}__ --no-confirm --samples 5 "
                                   f"--recycles {rec} --steps 200 --allocator expandable",
                                   mem=host_mem(grids[tag, 5][1], phases)))
        for tag, arm, phases in WHOLE_RUN:
            lines.append(self.a100("a100", f"bv2d1-{tag}", f"{arm} --lengths __FIT1A_{tag}__ --no-confirm --steps 200 "
                                   "--allocator expandable" + (" --recycles 0" if "recompute" in tag else ""),
                                   mem=host_mem(grids[tag, 1][1], phases)))
        q["a100_whole_2.txt"] = lines
        return q

    def readme(self):
        f, j = self.clone_fuse, self.clone_ja
        return f"""Benchmark v2 Tier 1 queues for commit {self.commit}, written by benchmarks/fuse/tier1_queues.py.
Nothing here is submitted. Commands and rules are in benchmarks/fuse/README.md.

Worktrees of /home/tae/boltz-cp (each at the commit, detached; their environments stay in /home/tae/boltz-cp):
  fuse  {f}
  ja    {j}
Make each one on its cluster, after the commit is pushed, with the agent forwarded (ssh -A):
  git -C /home/tae/boltz-cp fetch origin && git -C /home/tae/boltz-cp worktree add --detach {f} {self.commit}
  git -C /home/tae/boltz-cp fetch origin && git -C /home/tae/boltz-cp worktree add --detach {j} {self.commit}
Run roots: {self.fuse_root} and {self.ja_root}. H100 pin: {self.pin_h100}. A100 timing pin: {self.pin_a100 or 'none'}.
Inputs (no job builds one):
  fuse  {FUSE_IN}, made by the inputs job (benchmarks/fuse/prep_tier1_inputs_20261002.sh)
  ja    {JA_IN}, its copy (below)
Slurm writes each log into an existing folder only, so make them first:
  fuse  mkdir -p {self.fuse_root}/{{bits,h100,peak_h100,4090,peak_4090,timing_h100,timing_4090,unified_h100,unified_4090}}
  ja    mkdir -p {self.ja_root}/{{bits,a100,peak_a100,timing_a100}}

Before any GPU job, after the inputs job (inside an approved CPU Slurm job, from the worktree):
  BOLTZ_CP_REPO={f} {f}/benchmarks/fuse/tier1_readback.sh
Before any ja throttle, make ja's copy once, from the local machine, after the inputs job ended with exit 0:
  ssh fuse 'cd {FUSE_IN} && tar cf - query_only_official_n*_{AF3_REV12}.pkl.zst complexes' \\
    | ssh yes 'cd {JA_IN} && tar xf -'
  ssh fuse 'cat {FUSE_IN}/SHA256SUMS' | ssh yes 'cat > {JA_IN}/SHA256SUMS_20261002'
  ssh fuse 'sha256sum {FUSE_IN}/SHA256SUMS'; ssh yes 'sha256sum {JA_IN}/SHA256SUMS_20261002'   (one hash)
It copies all {len(MANIFEST)} lengths and the complexes, and fuse's SHA256SUMS as SHA256SUMS_20261002. Never compute
SHA256SUMS_20261002 on ja: "inputs --cluster ja" would then compare the copy with itself. ja's folder already holds
an older SHA256SUMS, of the 16 lengths of the earlier inputs. No check reads it, so leave it as it is.
Before each throttle starts, on its cluster, check the inputs of its filled queue file:
  python3 {f}/benchmarks/fuse/tier1_queues.py inputs --cluster fuse Q/h100.txt     (and every other fuse queue)
  python3 {j}/benchmarks/fuse/tier1_queues.py inputs --cluster ja Q/a100.txt       (and Q/a100_timing.txt)

Throttles, one per queue file, from the worktree (fill each part's placeholders before you append it):
  fuse H100      cp h100_1.txt Q/h100.txt; cat h100_1_peak.txt >> Q/h100.txt
                 THROTTLE_FOLLOW=1 THROTTLE_GATE_GPU=1 nohup {f}/benchmarks/cluster/throttle_submit.sh Q/h100.txt 10 >> Q/h100.log 2>&1 &
                 after the sweep: cat h100_2.txt >> Q/h100.txt; after part (b): cat h100_3.txt >> Q/h100.txt
                 the whole-run offload: cat h100_whole_1.txt >> Q/h100.txt at any time (no placeholder);
                 after its part (b): cat h100_whole_2.txt >> Q/h100.txt
  fuse 4090      after the sweep: cp rtx4090_1.txt Q/rtx4090.txt; cat rtx4090_1_peak.txt >> Q/rtx4090.txt
                 THROTTLE_FOLLOW=1 THROTTLE_GATE_GPU=1 nohup .../throttle_submit.sh Q/rtx4090.txt 10 >> Q/rtx4090.log 2>&1 &
                 after part (b): cat rtx4090_2.txt >> Q/rtx4090.txt
                 the whole-run offload: cat rtx4090_whole_1.txt >> Q/rtx4090.txt, later rtx4090_whole_2.txt
  fuse timing    after both are done: THROTTLE_GATE_GPU=1 nohup .../throttle_submit.sh Q/fuse_timing.txt 10 ...
  fuse unified   after the timing queue: THROTTLE_GATE_GPU=1 nohup .../throttle_submit.sh Q/fuse_unified.txt 10 ...
                 One throttle runs D5, D5's extra run at {D5_EXTRA[0]} tokens, the whole-run offload beyond the card, the
                 H100 chain, the whole-run offload beyond the RTX 4090's card, then the RTX 4090 chain: never two
                 unified runs at once.
  ja A100        after the sweep: cp a100_1.txt Q/a100.txt; cat a100_1_peak.txt >> Q/a100.txt [; cat a100_1b_T.txt >> Q/a100.txt]
                 THROTTLE_FOLLOW=1 nohup {j}/benchmarks/cluster/throttle_submit.sh Q/a100.txt 10 >> Q/a100.log 2>&1 &
                 after part (b): cat a100_2.txt >> Q/a100.txt
                 the whole-run offload: cat a100_whole_1.txt >> Q/a100.txt, later a100_whole_2.txt
  ja timing      after the A100 queue: THROTTLE_GATE_GPU=1 THROTTLE_PIN_INDEX={A100_PIN_INDEX} \\
                   nohup .../throttle_submit.sh Q/a100_timing.txt 10 ...
All throttles of one cluster share the cap of 10 jobs, running plus pending.
A whole file appended to a queue that started at an earlier commit runs this commit's worktree. The bit checks at the
head of that queue cover it only when the model code and the bit check did not change between the two commits:
  git diff --stat <earlier> {self.commit} -- src benchmarks/run/official_model.py benchmarks/run/fold_target.py \\
    benchmarks/accuracy/bits.sh
must print nothing. Else the whole file needs this commit's bit checks of that GPU first: its whole block, each
bits.sh line under a new -J name and followed by its own @require line. That is the one bits.sh line of
h100_1.txt or rtx4090_1.txt, or all four bits.sh lines of a100_1.txt. A queue whose head ran without the
whole-run pairs (no BITS_PAIRS, or store:recompute only, on the H100 or the A100) needs that full block before any
whole-run file.
A bit check of each GPU type heads every queue, after the @drain of the timing and unified queues. "@require" stops
that queue unless the check completed (stop rule 1). @drain passes when another queue stopped at its own check, so
the timing and unified queues check again. BITS_PAIRS names the pairs that a check compares. On the H100 and the
A100 they are store against recompute mode, and each configuration of the whole-run offload against its mode
without it. The H100 folds both lengths in one job:
  {'+'.join(BITS_WHOLE)}
Each A100 job of 1 h folds one length and one half of these pairs:
  {'+'.join(BITS_A100_JOBS[0][1])}
  {'+'.join(BITS_A100_JOBS[1][1])}
The RTX 4090 compares {'+'.join(BITS_MODES)} only. Read the job's bits_<job>.tsv, one row per length and pair. Only
once the cause is known, restart with THROTTLE_REQUIRE=<the check's -J NAME>, which passes that @require line only.
A unified chain (@await) ends at the first length whose job did not complete. A time limit (TIMEOUT) or exit 7 (the
official run did not fit) is the result of stop rule 5. The chain also ends when a job exits 3 (another of tae's jobs
on the node), 4 (squeue failed) or 6 (two busy samples in a row below the card's link). Such a stop is not a result of stop rule
5. Read the exit in the job's log. Then resume: append "@after <the last -J of Q/fuse_unified.txt>", the stopped line
and the rest of its chain with its @await lines to Q/fuse_unified.txt. Start the throttle again if it has ended. A
timing job that exits 3, 4 or 6 has no record either: append its line again in the same way.

Manual steps when a search ends without its answer:
  - An A100 grid point that ends at its time limit. Each A100 search line probes one length in a 1 h job. Its log
    then prints the stop reason "time limit at N=..." or "time budget: N=... not run", or Slurm's line "DUE TO TIME
    LIMIT". That is a time limit, never a memory result (stop rule 2). Run the point again at 1 trunk pass, the
    A100 protocol of gate 09: append its line to Q/a100.txt with --recycles 0 under a new -J name, for example
      sed -n 's/ -J \\(bv2b-S-recompute-offload-pair-trunk-diffusion-confidence-s1-7680\\) / -J \\1-1pass /p' a100_whole_1.txt \\
        | sed 's/ --no-confirm / --no-confirm --recycles 0 /' >> Q/a100.txt
  - An H100 search of recompute mode with the whole-run offload whose first length fails. The jobs
    bv2b-S-recompute-offload-pair-trunk-diffusion-confidence-s1 and -s5 probe a short list (--lengths). So a memory failure at the first
    length ends the job without a fit, and its log prints the bracket "[None, N)". Append a new job to Q/h100.txt:
    the same line under a new -J name, with --known-fail N and either a lower list or --start-len, from which the
    driver climbs its ladder of 512 tokens. For example, at 1 sample:
      sed -n 's/ -J \\(bv2b-S-recompute-offload-pair-trunk-diffusion-confidence-s1\\) / -J \\1-low /p' h100_whole_1.txt \\
        | sed 's/ --lengths 11264,11392,11520 / --lengths 10880,11008,11136 --known-fail 11264 /' >> Q/h100.txt
    The driver bisects between the largest fit of the new list and N to a bracket of 128 tokens. At 5 samples,
    use a list below 9984, such as --lengths 9600,9728,9856 --known-fail 9984. A first length that ends at the time
    limit is no memory failure: append the same list again under a new -J name.

Placeholders:
  - __T__ and the sweep's brackets: __CD_FIT__, __CD_FAIL__, __T_FIT__ and __T_FAIL__.
  - The largest 5-sample fits __FIT5_<ID>__ (H100), __FIT5G_<ID>__ (RTX 4090) and __FIT5A_<ID>__ (A100), and the
    1-sample A100 fits __FIT1A_<ID>__. For the whole-run offload, the ID of one of its three configurations:
    S-recompute-offload-pair-trunk-diffusion-confidence, S-offload-pair-trunk-diffusion-confidence or
    S-offload-pair-diffusion-confidence (store mode with the pair in host memory after the trunk).
  - __FIT1_S-recompute-offload-pair-trunk-diffusion-confidence__: the largest 1-sample fit of recompute mode with the whole-run offload on the
    H100, for its 200-step check.
  - __FIT5W_H__ and __FIT5W_G__: the smaller of the largest 5-sample fits of S-offload-pair-trunk-diffusion-confidence
    and S-offload-pair-diffusion-confidence, on the H100 and on the RTX 4090.
  - __SF_FIT5_MAX_H__: StreamFold's largest 5-sample fit on the H100, and __SF_FIT5_ID_H__ its configuration (D5).
  - The largest common lengths __LSTAR__, __LSTAR_G__ and __LSTAR_A__, and their StreamFold IDs __SF_LSTAR__,
    __SF_LSTAR_G__ and __SF_LSTAR_A__.
  - The StreamFold ID of each RTX 4090 or A100 timing run, __SF_<x>_G__ or __SF_<x>_A__.
  - The official configuration __OFF_G_<N>__ or __OFF_A_<N>__: the on-card T (T1-docker on the A100) where the
    card fits it, else T1-E-docker (D4).
Check before any part goes to a cluster: python3 benchmarks/fuse/tier1_queues.py check DIR --dry-run
Collect the timing rows: python3 benchmarks/fuse/tier1_queues.py collect {self.fuse_root} --out timing.csv
"""


def write(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sha8 = args.commit[:8]
    pin_a100 = None if args.pin_a100 == "none" else args.pin_a100
    w = Writer(args.commit, args.clone_fuse or f"/mnt/fuse4_data/tae/checkouts/bv2t1_{sha8}",
               args.clone_ja or f"/home/tae/checkouts/bv2t1_{sha8}", args.pin_h100, pin_a100)
    parts = w.parts()
    for old in out.glob("*.txt"):
        if old.name not in parts and old.name != "README.txt":
            old.unlink()
    for name, body in parts.items():
        (out / name).write_text("\n".join(body) + "\n")
        print(f"{name}: {sum(1 for x in body if x.startswith('sbatch '))} jobs")
    (out / "README.txt").write_text(w.readme())
    (out / "settings.json").write_text(json.dumps(dict(commit=w.commit, clone_fuse=w.clone_fuse, clone_ja=w.clone_ja,
                                                       pin_h100=w.pin_h100, pin_a100=w.pin_a100), indent=2) + "\n")
    return 0


# ---------------- check ----------------


def fill(text, rnd):
    """Each placeholder takes the round's choice of its class."""
    def one(m):
        token = m.group(0)
        for pattern, choices in CHOICES:
            if re.fullmatch(pattern, token):
                return choices[rnd % len(choices)]
        return token
    return PLACEHOLDER.sub(one, text)


def rounds():
    return max(len(c) for _, c in CHOICES)


def sbatch_options(toks):
    """(options, script index) of an sbatch command split by shlex."""
    opts, i = {}, 1
    while i < len(toks) and toks[i].startswith("-"):
        t = toks[i]
        if t.startswith("--") and "=" in t:
            k, v = t.split("=", 1)
        elif t in ("-p", "-A", "-J", "-o", "-w", "-d", "-t", "-c"):
            k, v = t, toks[i + 1]
            i += 1
        else:
            k, v = t, True
        opts[k] = v
        i += 1
    return opts, i


def parse_sbatch(line):
    """(options, environment, script, arguments) of one sbatch line."""
    toks = shlex.split(line)
    opts, i = sbatch_options(toks)
    env = dict(kv.split("=", 1) for kv in str(opts.get("--export", "ALL")).split(",")[1:])
    return opts, env, toks[i], toks[i + 1:]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_driver(repo):
    return load_module(Path(repo) / "benchmarks/fuse/ceiling_probe.py", "ceiling_probe_check")


def gate_argv(script, arm, args, env, sf):
    """The driver's arguments as the gate script builds them, then the line's own (later flags win)."""
    extra = ["--code-repo", "/home/tae/boltz-cp", "--run-root", env.get("CEILING_RUN_ROOT", "/x"), "--csv", ""]
    if script.endswith("ceiling_gate_ja.sh"):
        extra += ["--model-dir", "/home/tae/alphafold3-weights", "--inputs-dir", "/home/tae/sf_data/inputs"]
        extra += ["--streamfold-python", "/py"] if sf else ["--allow-non-h100"]
    elif sf:
        extra += ["--streamfold-python", "/py"]
    elif env.get("CEILING_GPU", "H100") != "H100":
        extra += ["--allow-non-h100"]
    return ["--arm", arm] + extra + list(args)


class Checker:
    def __init__(self, repo, dry, pin_h100, settings, only=None):
        self.repo, self.dry, self.pin_h100 = Path(repo).resolve(), dry, pin_h100
        self.only = only
        self.settings = settings
        self.mod = load_driver(repo)
        self.errors, self.lines, self.driver_runs, self.dry_runs = [], 0, 0, 0
        self.pairs = []
        self.lengths = set()
        self.seen = {}
        self.commands = {}
        self.bit_runs = {}

    def driver(self, argv, hours_, where):
        """Parse the driver's arguments, and with --dry-run run it against fake ceilings."""
        key = tuple(argv)
        if key in self.seen:
            return self.seen[key]
        buf = io.StringIO()
        err = None
        old_argv = sys.argv
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                sys.argv = ["ceiling_probe.py"] + argv
                self.mod.parse_args()
                self.driver_runs += 1
                if self.dry:
                    for ceiling in (3000, 5000, 8000, 11000):
                        with tempfile.TemporaryDirectory() as tmp:
                            sys.argv = (["ceiling_probe.py"] + argv + ["--dry-run", "--fake-ceiling", str(ceiling),
                                        "--time-budget-s", str(int(hours_ * 3600)), "--run-root", tmp])
                            rc = self.mod.main()
                            self.dry_runs += 1
                            if rc not in (0, 7):
                                err = f"dry run exit {rc} at fake ceiling {ceiling}"
                                break
                            for summary in Path(tmp).glob("*/summary_*.json"):
                                for probe in json.loads(summary.read_text())["probes"]:
                                    if probe["outcome"] != "not_run":
                                        self.lengths.add((probe["N"], where))
        except SystemExit as e:
            if e.code not in (0, None):
                err = f"exit {e.code}: {buf.getvalue().strip().splitlines()[-1:]}"
        finally:
            sys.argv = old_argv
        self.seen[key] = err
        return err

    def probe_command(self, argv, n):
        """The official_model.py command that the driver runs for these arguments at n tokens: a dry Runner's own
        command, so the flags are those that a probe gets."""
        key = (tuple(argv), n)
        if key not in self.commands:
            old_argv = sys.argv
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    sys.argv = ["ceiling_probe.py"] + argv + ["--dry-run", "--fake-ceiling", str(n)]
                    a = self.mod.parse_args()
                runner = self.mod.Runner(a)
                with tempfile.TemporaryDirectory() as tmp:
                    cmd, _, _ = runner.command(n, runner.settings["steps"], "", None, Path(tmp), Path(tmp) / "s.json",
                                               Path(tmp) / "batch.pkl.zst")
            finally:
                sys.argv = old_argv
            self.commands[key] = cmd
        return self.commands[key]

    def check_whole(self, where, opts, argv, arm, gargs, n):
        """A run with the whole-run offload: a Tier 1 form of it, the flags that official_model.py gets, and --mem for
        the pinned pair grids at n tokens, the longest input that the run may reach."""
        tag = whole_tag(arm)
        if tag is None:
            self.errors.append(f"{where}: {arm} is no Tier 1 configuration ({'; '.join(WHOLE_IDS)})")
            return
        phases = next(p for t, _, p in WHOLE_RUN if t == tag)   # the phases of its host grids
        cmd = self.probe_command(argv, n)
        wrong = flag_errors(tag, cmd)
        if wrong:
            self.errors.append(f"{where}: the driver runs {tag} {', '.join(wrong)} (official_model.py: {' '.join(cmd)})")
        need, got = host_need(n, phases), mem_gib(opts.get("--mem", ""))
        if got is None or got < need:
            self.errors.append(f"{where}: --mem={opts.get('--mem')} is below the {need:.0f} GiB that {tag} needs in host "
                               f"memory at {n} tokens, {host_gib(n, phases):.1f} GiB of them its pinned pair grids")

    def timing_runs(self, args, env, cluster):
        """The gate arguments of each run of a tier1_timing.sh line, from its own dry run."""
        run_env = {k: v for k, v in os.environ.items() if not k.startswith(("TIMING_", "SF_", "CEILING_"))}
        run_env.update({k: str(v) for k, v in env.items() if k.startswith(("TIMING_", "CEILING_GPU"))})
        run_env.update(TIMING_DRY_RUN="1", TIMING_CLUSTER=cluster, BOLTZ_CP_REPO="/clone")
        done = subprocess.run(["bash", str(self.repo / "benchmarks/fuse/tier1_timing.sh"), *args], env=run_env,
                              capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            return None, done.stdout.strip() or done.stderr.strip()
        runs = []
        for row in done.stdout.splitlines():
            toks = shlex.split(row)
            runs.append((toks[2], toks[3], toks[4:]))     # gate script, ID, arguments
        return runs, None

    def bits_folds(self, args, env, cluster):
        """(configuration, fold_target.py arguments) of each fold of a bits.sh line, from its own dry run."""
        key = (tuple(args), tuple(sorted(env.items())), cluster)
        if key not in self.bit_runs:
            self.bit_runs[key] = self._bits_folds(args, env, cluster)
        return self.bit_runs[key]

    def _bits_folds(self, args, env, cluster):
        run_env = {k: v for k, v in os.environ.items() if not k.startswith(("BITS_", "SF_", "CEILING_"))}
        run_env.update({k: str(v) for k, v in env.items() if k.startswith(("BITS_", "CEILING_GPU"))})
        run_env.update(BITS_DRY_RUN="1", BITS_CLUSTER=cluster, BOLTZ_CP_REPO="/clone")
        done = subprocess.run(["bash", str(self.repo / "benchmarks/accuracy/bits.sh"), *args], env=run_env,
                              capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            return None, done.stdout.strip() or done.stderr.strip()
        folds = []
        for row in done.stdout.splitlines():
            toks = shlex.split(row)
            if toks[0] == "fold":
                fargs = toks[3:]
                folds.append((Path(fargs[fargs.index("--out") + 1]).stem, fargs))
        return folds, None

    def check_bits(self, where, opts, env, args, cluster):
        """A bit check: its pairs, and the flags and host memory of each fold with the whole-run offload."""
        pairs = env.get("BITS_PAIRS", "store:recompute").split("+")
        unknown = [p for p in pairs if p not in BITS_WHOLE]
        if unknown:
            self.errors.append(f"{where}: BITS_PAIRS holds {unknown}, not pairs of {list(BITS_WHOLE)}")
            return
        folds, err = self.bits_folds(args, env, cluster)
        if err:
            self.errors.append(f"{where}: bits.sh dry run: {err}")
            return
        n = max(int(a) for a in args)
        for config, fargs in folds:
            tag = BITS_WHOLE_TAG.get(config)
            if tag is None:
                continue
            wrong = flag_errors(tag, fargs)
            if wrong:
                self.errors.append(f"{where}: the bit check folds {tag} {', '.join(wrong)} (fold_target.py "
                                   f"{' '.join(fargs)})")
            phases = next(p for t, _, p in WHOLE_RUN if t == tag)
            need, got = host_need(n, phases), mem_gib(opts.get("--mem", ""))
            if got is None or got < need:
                self.errors.append(f"{where}: --mem={opts.get('--mem')} is below the {need:.0f} GiB that {tag} needs "
                                   f"in host memory at {n} tokens")

    def check(self, qdir):
        complexes = {n for _, n in COMPLEXES}
        for throttle, (cluster, parts, _gate, _pins) in THROTTLES.items():
            if self.only and throttle not in self.only:
                continue
            for rnd in range(rounds()):
                names, self.pairs = {}, []
                texts = [(p, (qdir / p).read_text().splitlines()) for p in parts if (qdir / p).exists()]
                missing = [p for p in parts if not (qdir / p).exists()]
                if missing and rnd == 0:
                    self.errors.append(f"{throttle}: missing parts {missing}")
                flat = [(p, no, raw) for p, rows in texts for no, raw in enumerate(rows, 1)]
                if rnd == 0:
                    self.check_head(throttle, [(p, no, raw) for p, no, raw in flat
                                               if raw.strip() and not raw.lstrip().startswith("#")])
                for idx, (part, no, raw) in enumerate(flat):
                    where = f"[{rnd}] {part}:{no}"
                    line = fill(raw, rnd)
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    if line.strip().startswith("@"):
                        m = re.fullmatch(r"\s*@(await|after|require)\s+(\S+)\s*", line)
                        if line.strip() == "@drain":
                            continue
                        if not m:
                            self.errors.append(f"{where}: unknown directive {line}")
                            continue
                        if m.group(2) not in names:
                            self.errors.append(f"{where}: @{m.group(1)} {m.group(2)} names no earlier -J of the queue")
                        nxt = next((x for _, _, x in flat[idx + 1:] if x.strip() and not x.lstrip().startswith("#")),
                                   None)
                        if m.group(1) == "await" and (nxt is None or not nxt.startswith("sbatch ")):
                            self.errors.append(f"{where}: @await is not followed by an sbatch line")
                        continue
                    if rnd == 0:
                        self.lines += 1
                    self.check_line(line, where, cluster, names, complexes)
                for where, partner in self.pairs:
                    if partner not in names:
                        self.errors.append(f"{where}: a unified-memory time run whose StreamFold job {partner} is "
                                           "not in the queue")
        bad = sorted({(n, w) for n, w in self.lengths if n not in MANIFEST and n not in complexes})
        for n, w in bad[:20]:
            self.errors.append(f"{w}: the dry run probes N={n}, which is no Tier 1 input")
        # one line per error: a round repeats the errors that its choices do not change
        self.errors = list(dict.fromkeys(re.sub(r"^\[\d+\] ", "", e) for e in self.errors))
        return self.errors

    def check_head(self, throttle, rows):
        """Stop rule 1: after any @drain, the queue opens with a bit check of each GPU type that it runs, each check
        followed by @require on it."""
        def gpu_of(raw):
            m = re.search(r"--gres=gpu:([A-Za-z0-9_]+):", raw)
            return m.group(1) if m else None

        i, checks, compared = 0, {}, {}
        while i < len(rows) and rows[i][2].strip() == "@drain":
            i += 1
        while i < len(rows) and "/accuracy/bits.sh " in rows[i][2]:
            name = job_name(rows[i][2])
            if i + 1 >= len(rows) or rows[i + 1][2].strip() != f"@require {name}":
                self.errors.append(f"{rows[i][0]}:{rows[i][1]}: the bit check {name} is not followed by "
                                   f"@require {name}")
                return
            lengths = {int(x) for x in rows[i][2].split("/accuracy/bits.sh ", 1)[1].split()}
            pairs = parse_sbatch(rows[i][2])[1].get("BITS_PAIRS", "store:recompute").split("+")
            checks.setdefault(gpu_of(rows[i][2]), set()).update(lengths)
            compared.setdefault(gpu_of(rows[i][2]), set()).update((n, p) for n in lengths for p in pairs)
            i += 2
        if not checks:
            self.errors.append(f"{throttle}: the queue does not open with a bit check and @require (stop rule 1)")
            return
        runs = {gpu_of(raw) for _, _, raw in rows[i:] if raw.startswith("sbatch ")}
        for gpu in sorted(runs | set(checks), key=str):
            if gpu not in checks:
                self.errors.append(f"{throttle}: no bit check of the {gpu} at the head of the queue (stop rule 1)")
            elif checks[gpu] != set(BITS_LENGTHS):
                self.errors.append(f"{throttle}: the bit checks of the {gpu} cover {sorted(checks[gpu])}, not "
                                   f"{list(BITS_LENGTHS)}")
            else:
                for n in BITS_LENGTHS:
                    missing = [p for p in BITS_PAIRS.get(gpu, BITS_MODES) if (n, p) not in compared[gpu]]
                    if missing:
                        self.errors.append(f"{throttle}: the bit checks of the {gpu} at {n} tokens do not compare "
                                           f"{missing} (stop rule 1)")

    def check_line(self, line, where, cluster, names, complexes):
        if PLACEHOLDER.search(re.sub(r"\{\{job:[^}]+\}\}", "", line)):
            self.errors.append(f"{where}: unfilled placeholder: {line[:120]}")
            return
        toks = shlex.split(line)
        if toks[0] != "sbatch":
            self.errors.append(f"{where}: not an sbatch line")
            return
        opts, i = sbatch_options(toks)
        if "--comment" in opts:
            self.errors.append(f"{where}: sets --comment, which the throttle adds")
        script, args = toks[i], toks[i + 1:]
        clone = self.settings["clone_fuse" if cluster == "fuse" else "clone_ja"]
        rel = script[len(clone) + 1:] if script.startswith(clone + "/") else None
        if rel not in SCRIPTS:
            self.errors.append(f"{where}: {script} is not a gate, timing or bit-check script of the worktree {clone}")
            return
        if not (self.repo / rel).is_file():
            self.errors.append(f"{where}: no {rel} in {self.repo}")
        name = opts.get("-J")
        if name in names:
            self.errors.append(f"{where}: job name {name} repeats {names[name]}")
        names.setdefault(name, where)
        for ref in re.findall(r"\{\{job:([^}]+)\}\}", line):
            if ref not in names:
                self.errors.append(f"{where}: {{{{job:{ref}}}}} names no earlier line")
        if str(opts.get("--dependency", "")).startswith("afterok") and opts.get("--kill-on-invalid-dep") != "yes":
            self.errors.append(f"{where}: afterok without --kill-on-invalid-dep=yes")
        part = opts.get("-p")
        if part not in LIMIT_H or hours(opts["--time"]) > LIMIT_H[part]:
            self.errors.append(f"{where}: partition {part}, --time {opts.get('--time')} beyond its limit")
        if opts.get("--open-mode") != "append":
            self.errors.append(f"{where}: no --open-mode=append, so a requeued try empties the log")
        env = dict(kv.split("=", 1) for kv in opts["--export"].split(",")[1:])
        if env.get("CEILING_COMMIT") != self.settings["commit"]:
            self.errors.append(f"{where}: CEILING_COMMIT is not the commit")
        if env.get("BOLTZ_CP_REPO") != clone:
            self.errors.append(f"{where}: BOLTZ_CP_REPO is not the worktree {clone}")
        root = env.get("CEILING_RUN_ROOT") or env.get("TIMING_ROOT") or env.get("BITS_ROOT")
        log = str(opts.get("-o", ""))
        if not root or "$(date" in root or "%Y" in root or not log.startswith("/") or not log.endswith("%j.out"):
            self.errors.append(f"{where}: no fixed run folder and log")
        if not env.get("SF_MONITOR_DIR"):
            self.errors.append(f"{where}: no SF_MONITOR_DIR, so the card and node go unrecorded")
        gres = opts.get("--gres", "")
        gtype = gres.split(":")[1] if gres.count(":") == 2 else None
        timing = rel.endswith("tier1_timing.sh")
        bits = rel.endswith("/accuracy/bits.sh")
        shared = "TIMING_ALLOW_SHARED" in env
        inputs = INPUTS[cluster]
        if timing and env.get("TIMING_INPUTS") != inputs:
            self.errors.append(f"{where}: TIMING_INPUTS is {env.get('TIMING_INPUTS')}, not {inputs}")
        if bits and env.get("BITS_INPUTS") != inputs:
            self.errors.append(f"{where}: BITS_INPUTS is {env.get('BITS_INPUTS')}, not {inputs}")
        if not timing and not bits:
            given = args[args.index("--inputs-dir") + 1] if "--inputs-dir" in args else None
            if given != inputs or "--no-prepare" not in args:
                self.errors.append(f"{where}: a gate line reads --inputs-dir {inputs} with --no-prepare, so no job "
                                   "featurises an input")
        pinned_bus = env.get("SF_REQUIRE_PCI_BUS")
        if cluster == "fuse":
            want = env.get("CEILING_GPU", "H100")
            if gtype != want or opts.get("--nodelist") != "fuse1" or part != "Star":
                self.errors.append(f"{where}: --gres {gres}, --nodelist and -p against CEILING_GPU {want}")
            unified = any(a in args[:1] for a in UNIFIED_IDS)
            # the IDs that the line runs: a gate line's first argument, or each run of tier1_timing.sh, ID[:PHASES][@INPUT]
            run_ids = {a.split("@", 1)[0].split(":", 1)[0] for a in args[2:]} if timing else set(args[:1])
            if gtype == "H100":
                # a run that copies between host and GPU, such as a peak check of the whole-run offload, needs the pin
                must = (self.pin_h100 == "all" or (timing and not shared) or bits or unified
                        or bool(run_ids & set(OFFLOAD_IDS)))
                if must and pinned_bus != H100_BUS:
                    self.errors.append(f"{where}: an H100 line off the card of record (SF_REQUIRE_PCI_BUS={H100_BUS})")
            elif pinned_bus:
                self.errors.append(f"{where}: a pin on a card that is not the H100")
        else:
            if gtype != "a100" or opts.get("-A") != "a100" or part != "a100" or opts.get("--nodelist") != "octave":
                self.errors.append(f"{where}: an ja line needs -p a100 -A a100 --nodelist=octave --gres=gpu:a100:1")
            pin = self.settings.get("pin_a100")
            if timing and not shared and pin and pinned_bus != pin:
                self.errors.append(f"{where}: an A100 timing line off the timing card (SF_REQUIRE_PCI_BUS={pin})")
            if pinned_bus and not (timing and not shared):
                self.errors.append(f"{where}: a pin on an A100 line that times nothing")
        hours_ = hours(opts["--time"])
        if bits:
            if not args or not all(a.isdigit() and int(a) in MANIFEST for a in args):
                self.errors.append(f"{where}: bits.sh N... with Tier 1 lengths")
            if cluster == "fuse" and env.get("CEILING_GPU", "H100") != gtype:
                self.errors.append(f"{where}: CEILING_GPU against --gres {gres}")
            self.check_bits(where, opts, env, args, cluster)
            return
        if timing:
            if not (len(args) >= 3 and args[1].isdigit()):
                self.errors.append(f"{where}: tier1_timing.sh N REPEATS ID...")
                return
            runs, err = self.timing_runs(args, env, cluster)
            if err:
                self.errors.append(f"{where}: tier1_timing.sh dry run: {err}")
                return
            ids = [arm for _, arm, _ in runs]
            if not shared and any(a in UNIFIED_IDS for a in ids):
                # decision rule 4: unified memory is a time at equal length, beside StreamFold in the same job. On
                # the A100 (1 h jobs) the StreamFold run has its own job on the same pinned card, next in the queue.
                if not any(a.startswith("S") for a in ids):
                    if cluster == "ja" and "-off" in str(name) and pinned_bus:
                        self.pairs.append((where, str(name).replace("-off", "-sf")))
                    elif cluster == "ja" and "-off" in str(name):
                        self.errors.append(f"{where}: an A100 time pair across two jobs on an unpinned card "
                                           "(--pin-a100)")
                    else:
                        self.errors.append(f"{where}: a unified-memory time run with no StreamFold run in its job")
                if gtype == "4090" and int(args[0]) >= 3072 and env.get("TIMING_RUNS") != "cold":
                    self.errors.append(f"{where}: two unified-memory runs at {args[0]} on the 4090 exceed 8 h; "
                                       "use TIMING_RUNS=cold")
            gate = "ceiling_gate_ja.sh" if cluster == "ja" else "ceiling_gate_fuse.sh"
            for script_, arm, gargs in runs:
                if not script_.endswith(gate):
                    self.errors.append(f"{where}: a timing run calls {script_}")
                run_env = dict(env, CEILING_RUN_ROOT=env["TIMING_ROOT"])
                argv = gate_argv(gate, arm, gargs, run_env, arm in SF_IDS or arm.startswith("S"))
                err = self.driver(argv, hours_, where)
                if err:
                    self.errors.append(f"{where}: timing run {arm} {' '.join(gargs)}: {err}")
                elif arm in WHOLE_IDS:
                    self.check_whole(where, opts, argv, arm, gargs, int(args[0]))
            return
        arm, gargs = args[0], args[1:]
        if arm in UNIFIED_IDS:
            self.errors.append(f"{where}: a unified-memory run is a time result; run it with tier1_timing.sh beside "
                               "a StreamFold run")
        sf = arm.startswith("S")
        if sf and "--allocator" not in gargs:
            # D2: PyTorch's default allocator runs for store and recompute mode at 1 sample only
            samples = gargs[gargs.index("--samples") + 1] if "--samples" in gargs else "1"
            if arm not in ("S", "S-recompute") or samples != "1":
                self.errors.append(f"{where}: PyTorch's default allocator for {arm} at {samples} samples (D2)")
        argv = gate_argv(rel, arm, gargs, env, sf)
        err = self.driver(argv, hours_, where)
        if err:
            self.errors.append(f"{where}: driver: {err}")
        elif arm in WHOLE_IDS:
            self.check_whole(where, opts, argv, arm, gargs, top_length(gargs))


def check(args):
    qdir = Path(args.out)
    settings = json.loads((qdir / "settings.json").read_text())
    c = Checker(args.repo, args.dry_run, args.pin_h100 or settings.get("pin_h100", "all"), settings, args.throttle)
    errors = c.check(qdir)
    print(f"{c.lines} sbatch lines in {len(args.throttle or THROTTLES)} throttle queues, {rounds()} rounds of "
          "placeholder choices; "
          f"{c.driver_runs} driver argument sets parsed"
          + (f", {c.dry_runs} dry runs against fake ceilings, {len({n for n, _ in c.lengths})} distinct probe "
             "lengths, all Tier 1 inputs" if args.dry_run and not errors else "")
          + f"; {len(errors)} errors")
    for e in errors[:60]:
        print("  ", e)
    return 1 if errors else 0


# ---------------- simulate ----------------


def simulate(args):
    """Each throttle's queue through the real throttle against the fake controller of the tests."""
    repo = Path(args.repo).resolve()
    qdir = Path(args.out)
    fake = load_module(repo / "tests/fakeslurm.py", "fakeslurm")
    throttle = repo / "benchmarks/cluster/throttle_submit.sh"
    ends = dict(x.split("=", 1) for x in (args.end or []))
    failures = 0
    for name, (cluster, parts, gate, pins) in THROTTLES.items():
        if args.throttle and name not in args.throttle:
            continue
        text = "".join(fill((qdir / p).read_text(), 0) for p in parts if (qdir / p).exists())
        with tempfile.TemporaryDirectory(prefix="bv2sim.") as tmp:
            d = Path(tmp)
            bin_dir = fake.make_bin(d)
            (d / "q.txt").write_text(text)
            env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", FAKE_DIR=str(d), USER="tae",
                       THROTTLE_USER="tae", THROTTLE_POLL_S="0.2", THROTTLE_RETRY_S="1", THROTTLE_LOCK_DIR=str(d / "locks"),
                       THROTTLE_GATE_GPU="1" if gate else "0")
            for key in ("THROTTLE_PIN_INDEX", "THROTTLE_REQUIRE", "THROTTLE_PENDING", "THROTTLE_AWAIT_UNKNOWN"):
                env.pop(key, None)
            if pins:
                env["THROTTLE_PIN_INDEX"] = pins
            if cluster == "fuse":
                env.update(FAKE_GRES="gpu:H100:2,gpu:4090:2", FAKE_BUSES="0=27:00.0,1=38:00.0")
            else:
                # octave's map of Slurm index to bus from the job records; indices 4 to 6 hold 81, c1 and e1:00.0
                # in an order that no record shows
                env.update(FAKE_GRES="gpu:a100:8", FAKE_BUSES="0=61:00.0,1=41:00.0,2=01:00.0,3=25:00.0,4=81:00.0,"
                                                               "5=c1:00.0,6=e1:00.0,7=a1:00.0")
            script = {k: v for k, v in ends.items() if f" -J {k} " in text}
            if any(n.startswith("bv2u-E-docker-") for n in re.findall(r" -J (\S+)", text)):
                script.setdefault("bv2u-E-docker-8704", "TIMEOUT")   # the H100 chain ends at a time limit at 8704
            if script:
                (d / "end_states").write_text("".join(f"{k} {v}\n" for k, v in script.items()))
            other = earlier = None
            # another user holds the card of record at first, until after @drain has passed
            if cluster == "fuse" and name != "fuse 4090":
                other = subprocess.run(["fakectl", "other", "H100", "RUNNING", "0"], env=env, capture_output=True,
                                       text=True, check=True).stdout.strip()
            if cluster == "ja" and gate:   # and the A100 timing card
                other = subprocess.run(["fakectl", "other", "a100", "RUNNING", "0", "octave"], env=env,
                                       capture_output=True, text=True, check=True).stdout.strip()
            if "@drain" in text:   # a job of an earlier part is still in the queue, so @drain must wait
                earlier = subprocess.run(["sbatch", "--parsable", "-J", "earlier", "--dependency=afterok:1", "x.sh"],
                                         env=env, capture_output=True, text=True, check=True).stdout.strip()
                (d / "calls.log").unlink()
            stop = threading.Event()

            def cycle():
                k = 0
                while not stop.is_set():
                    subprocess.run(["fakectl", "cycle"], env=env, capture_output=True, timeout=30)
                    k += 1
                    for job, at in ((earlier, 15), (other, 30)):
                        if job and k == at:
                            subprocess.run(["fakectl", "finish", job], env=env, capture_output=True, timeout=30)
                    stop.wait(0.3)

            loop = threading.Thread(target=cycle, daemon=True)
            loop.start()
            t0 = time.time()
            done = subprocess.run(["bash", str(throttle), "q.txt", "10"], cwd=d, env=env, capture_output=True,
                                  text=True, timeout=3600)
            stop.set()
            loop.join(timeout=10)
            failures += report(name, d, text, done, time.time() - t0, script)
    print(f"== queue simulations: {failures} failed")
    return 1 if failures else 0


def report(name, d, text, done, seconds, ends):
    """Compare what reached sbatch with the queue; print one line; return 1 on a problem."""
    lines = [x for x in text.splitlines() if x.startswith("sbatch ")]
    calls = [json.loads(x)["argv"] for x in (d / "calls.log").read_text().splitlines()] \
        if (d / "calls.log").exists() else []
    sub = [x.split("\t") for x in (d / "q.txt.submitted").read_text().splitlines()] \
        if (d / "q.txt.submitted").exists() else []
    failed = (d / "q.txt.failed").read_text().splitlines() if (d / "q.txt.failed").exists() else []
    skipped = [f for f in failed if "\tskipped: " in f]
    by_no = {int(no): cmd for _, _, no, cmd in sub}
    problems = []
    tags = [a for c in calls for a in c if a.startswith("--comment=")]
    if len(tags) != len(set(tags)):
        problems.append("a tag repeats: a line reached sbatch twice")
    qlines = text.splitlines()
    # a @require on a job that did not complete stops the queue there: the later lines must not run
    stop_at = next((no for no, raw in enumerate(qlines, 1)
                    if raw.startswith("@require ") and ends.get(raw.split()[1], "COMPLETED") != "COMPLETED"), None)
    ids = {}
    calls_left = list(calls)
    for no, raw in enumerate(qlines, 1):
        if not raw.startswith("sbatch "):
            continue
        name_ = job_name(raw)
        if stop_at and no > stop_at:
            if no in by_no:
                problems.append(f"line {no} ({name_}) ran after the @require of line {stop_at} failed")
            continue
        if no not in by_no:
            if not any(f"\t{no}\tskipped: " in f for f in skipped):
                problems.append(f"line {no} ({name_}) was neither submitted nor skipped")
            continue
        jid = next(s[1] for s in sub if int(s[2]) == no)
        ids[name_] = jid
        want = [re.sub(r"\{\{job:([^}]+)\}\}", lambda m: ids.get(m.group(1), "?"), a) for a in shlex.split(raw)[1:]]
        got = calls_left.pop(0) if calls_left else []
        got = [a for a in got if a != "--parsable" and not a.startswith("--comment=")]
        if got != want:
            problems.append(f"line {no}: sbatch got {got[:8]}..., want {want[:8]}...")
    requeues = int((d / "requeues").read_text()) if (d / "requeues").exists() else 0
    if requeues:
        problems.append(f"{requeues} pinned jobs landed on the other card and went back to the queue")
    chains = {}
    for n in re.findall(r" -J (bv2u-[A-Za-z0-9-]+-\d+) ", text):
        chains.setdefault(n.rsplit("-", 1)[0], []).append(n)
    got_skip = [job_name(f) for f in skipped]
    want_skip = []
    for prefix, members in chains.items():
        cut = next((n for n in members if ends.get(n, "COMPLETED") != "COMPLETED"), None)
        if cut:
            want_skip += [n for n in members if int(n.rsplit("-", 1)[1]) > int(cut.rsplit("-", 1)[1])]
    if not stop_at and got_skip != want_skip:
        problems.append(f"the unified chains skipped {got_skip}, not {want_skip}")
    log = done.stdout
    waits = sorted({w for w in ("@drain: waiting", "@after", "@await", "@require", "pinned GPU index") if w in log})
    want_rc = 1 if stop_at else 0
    print(f"{name}: throttle exit {done.returncode} in {seconds:.0f} s; {len(lines)} sbatch lines, {len(sub)} "
          f"submitted, {len(skipped)} skipped by @await, {len(calls)} sbatch calls, {requeues} guard requeues; "
          f"waits seen: {', '.join(waits) or 'none'}"
          + (f"; stopped at the @require of line {stop_at}" if stop_at else "") + f"; problems: {len(problems)}")
    for p in problems[:8]:
        print("    ", p)
    other_failed = [f for f in failed if "\tskipped: " not in f]
    if other_failed:
        problems.append(f"{len(other_failed)} lines failed")
        print("     failed:", other_failed[:3])
    return 1 if problems or done.returncode != want_rc else 0


# ---------------- inputs ----------------


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def queue_inputs(paths, cluster):
    """(named synthetic lengths, named complexes, problems) of the sbatch lines in the queue files."""
    lengths, complexes, problems, skipped = set(), set(), [], 0
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.txt")) if p.is_dir() else [p]
    for f in files:
        for no, raw in enumerate(f.read_text().splitlines(), 1):
            if not raw.startswith("sbatch "):
                continue
            where = f"{f.name}:{no}"
            if PLACEHOLDER.search(raw):
                skipped += 1
                continue
            _, env, script, args = parse_sbatch(raw)
            if script.endswith("tier1_timing.sh"):
                if env.get("TIMING_INPUTS") != INPUTS[cluster]:
                    problems.append(f"{where}: TIMING_INPUTS {env.get('TIMING_INPUTS')}, not {INPUTS[cluster]}")
                n = int(args[0])
                for tok in args[2:]:   # ID[@INPUT][=N]: a run with "=N" runs at N (tier1_timing.sh:170-177)
                    tok, _, n_run = tok.partition("=")
                    if "@" in tok:
                        complexes.add((tok.split("@", 1)[1], int(n_run or n)))
                    else:
                        lengths.add(int(n_run or n))
            elif script.endswith("/accuracy/bits.sh"):
                if env.get("BITS_INPUTS") != INPUTS[cluster]:
                    problems.append(f"{where}: BITS_INPUTS {env.get('BITS_INPUTS')}, not {INPUTS[cluster]}")
                lengths |= {int(a) for a in args}
            else:
                given = args[args.index("--inputs-dir") + 1] if "--inputs-dir" in args else None
                if given != INPUTS[cluster] or "--no-prepare" not in args:
                    problems.append(f"{where}: --inputs-dir {given} {'with' if '--no-prepare' in args else 'without'}"
                                    f" --no-prepare, not {INPUTS[cluster]} with it")
                if "--lengths" in args:
                    lengths |= {int(x) for x in args[args.index("--lengths") + 1].split(",")}
                for flag in ("--start-len", "--known-fit", "--known-fail"):
                    if flag in args:
                        lengths.add(int(args[args.index(flag) + 1]))
    if skipped:
        problems.append(f"{skipped} sbatch lines still hold placeholders: fill them before the throttle reads them")
    return lengths, complexes, problems, len(files)


def inputs(args):
    """Every input that the filled queues may read exists in the cluster's folder with the sums file's SHA-256."""
    folder = Path(args.inputs_dir or INPUTS[args.cluster])
    sums_path = Path(args.sums) if args.sums else folder / SUMS[args.cluster]
    lengths, complexes, problems, nfiles = queue_inputs(args.queue, args.cluster)
    sums = {}
    if sums_path.is_file():
        for row in sums_path.read_text().splitlines():
            if row.strip():
                sums[row[66:].strip().removeprefix("./")] = row[:64]
    else:
        problems.append(f"no sums file {sums_path}")
    known = {n for _, n in COMPLEXES}
    for n in sorted(lengths - set(MANIFEST) - known):
        problems.append(f"a queue names N={n}, which is no Tier 1 input")
    want = [f"query_only_official_n{n}_{AF3_REV12}.pkl.zst" for n in MANIFEST]   # a search may probe any of them
    for name, n in sorted(complexes):
        if (name, n) not in COMPLEXES:
            problems.append(f"a queue names the complex {name} at {n}, which is not one of {list(COMPLEXES)}")
        want.append(f"complexes/{name}/{name}_seed-1_batch.pkl.zst")
    checked = 0
    for rel in want:
        path = folder / rel
        if rel not in sums:
            problems.append(f"{rel}: no line in {sums_path.name}")
        elif not path.is_file():
            problems.append(f"{rel}: missing in {folder}")
        elif file_sha256(path) != sums[rel]:
            problems.append(f"{rel}: its SHA-256 differs from {sums_path.name}")
        else:
            checked += 1
    print(f"{nfiles} queue files on {args.cluster}: {len(lengths)} lengths and {len(complexes)} complexes named; "
          f"{checked} of {len(want)} inputs in {folder} match {sums_path.name}; {len(problems)} problems")
    for p in problems[:40]:
        print("  ", p)
    return 1 if problems else 0


# ---------------- collect ----------------

LINK_RE = re.compile(r"(\d+) samples, (\d+) busy, .*expected generation (\S+) x(\S+); (\d+) busy samples below it")


def same_phases(run_phases, summary_phases, own):
    """Whether a run of tier1_timing.sh (its PHASES, joined by ".", empty for the configuration's own, ``own`` from
    own_phases) and a probe summary (settings.offload_whole_phases: None without the whole-run offload, else the
    phases it ran) name the same phases. Two forms of one ID in one repeat, such as S-offload-whole with every phase
    and after the trunk, then join only their own records."""
    want = set(filter(None, (run_phases or "").split(".")))
    got = set(summary_phases or ())
    return want == got or (not want and got == set(own))


def collect(args):
    """One row per timing run: the probe record joined with its run record and its link check. ``args.rule_a``
    (True, or a set of job IDs) recounts the busy samples of the RTX 4090 runs under rule A (``rule_a_counts``)."""
    rule_a = getattr(args, "rule_a", None)
    mod = load_driver(Path(__file__).resolve().parents[2])
    root = Path(args.root)
    head = list(mod.CSV_COLUMNS) + ["repeat", "run kind", "run exit", "link ok", "link", "timing root",
                                    "accepted", "reason"]
    accepted, rejected = [], []
    for tsv in sorted(root.rglob("runs_*.tsv")):
        job = tsv.stem.split("_", 1)[1]
        troot = tsv.parent
        with open(tsv, newline="") as f:
            runs = list(csv.DictReader(f, delimiter="\t"))
        for run in runs:
            recs = []
            for summary in sorted((troot / f"rep{run['repeat']}").glob(f"*/summary_*_j{job}.json")):
                data = json.loads(summary.read_text())
                if data.get("arm") == run["id"] and data.get("input") == run["input"] and \
                        same_phases(run.get("phases"), (data.get("settings") or {}).get("offload_whole_phases"),
                                    own_phases(mod, run["id"])):
                    recs += [r for r in data.get("probes", []) if str(r.get("N")) == run["N"]]
            m = LINK_RE.search(run.get("link", ""))
            busy = int(m.group(2)) if m else 0
            link_ok, rule = run.get("link_ok") == "yes", ""
            if (any("4090" in (r.get("gpu") or "") for r in recs) if rule_a is True
                    else bool(rule_a) and job in rule_a):
                counted = rule_a_counts(troot / "monitor" / f"gpu_{job}.csv", run, m)
                if counted is not None:
                    busy, link_ok = counted
                    rule = " (P0, or P2 at 50% use or more: rule A)"
            reason = ""
            if not link_ok:
                reason = ("a busy sample fell below the card's link" if busy or not m else "no busy sample") + rule
            elif run["id"] in UNIFIED_IDS and busy == 0:
                reason = "a unified-memory run with no busy sample, so its link is unknown" + rule
            elif run["id"] in UNIFIED_IDS and any("H100" in (r.get("gpu") or "") for r in recs) and \
                    not (m and m.group(3) == "5" and m.group(4) == "16"):
                reason = "a unified-memory run on the H100 not checked against generation 5 x16"
            tail = [run["repeat"], run["kind"], run["exit"], run.get("link_ok", ""), run.get("link", ""), str(troot)]
            if not recs:
                rejected.append([run["id"], run["N"], "no probe record"] + [""] * (len(mod.CSV_COLUMNS) - 3) + tail
                                + ["no", reason or "no probe record"])
                continue
            for rec in recs:
                row = mod.csv_row(rec) + tail + ["no" if reason else "yes", reason]
                (rejected if reason else accepted).append(row)
    out = Path(args.out)
    for path, rows in ((out, accepted), (out.with_name(f"{out.stem}_rejected{out.suffix}"), rejected)):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
    print(f"{len(accepted)} rows accepted into {out}, {len(rejected)} rejected into "
          f"{out.with_name(f'{out.stem}_rejected{out.suffix}')}")
    return 0


def rule_a_counts(monitor, run, link):
    """The busy samples of an RTX 4090 run under the gate's rule A, and whether all of them reach the expected link.

    A busy sample is one at P0 or P2 with 50% use or more. On the RTX 4090 a loaded card sits at P2, and the link
    lines of the gate's jobs count P0 only. The run's window is its rows (samples_from, samples_to] of
    the job's monitor CSV (job_monitor.sh:90-94,121), and the expected link is the one that its link line names.
    Returns None when the monitor CSV is missing, so the run keeps the job's own link check."""
    if not monitor.is_file():
        return None
    with open(monitor, newline="") as f:
        win = list(csv.DictReader(f, skipinitialspace=True))[int(run["samples_from"]):int(run["samples_to"])]
    busy = [r for r in win if r["pstate"].strip() in ("P0", "P2") and float(r["utilization.gpu"]) >= 50]
    known = bool(link) and link.group(3).isdigit() and link.group(4).isdigit()
    low = [r for r in busy if not known or int(r["pcie.link.gen.current"]) < int(link.group(3))
           or int(r["pcie.link.width.current"]) < int(link.group(4))]
    return len(busy), not low and (known or not busy)


SUMMARY_RE = re.compile(r"SUMMARY (n(\d+) ([\w-]+) against ([\w-]+)): (\d+)/(\d+) arrays bit identical; "
                        r"atom positions max abs diff (\S+)")
FOLD_RE = re.compile(r"gpu (NVIDIA .+?)  commit (\w+) .*?seed (\d+) .*?recycles (\d+)  samples (\d+)  steps (\d+)"
                     r" .*?allocator (\S+)")
BITS_NAMES = {"store": "store mode", "recompute": "recompute mode",
              "recompute-offload-whole": "recompute mode with the whole-run offload",
              "store-offload-whole": "store mode with the whole-run offload",
              "store-offload-whole-after": "store mode with the whole-run offload after the trunk"}
BITS_COLUMNS = ["input", "tokens", "seed", "reference", "candidate", "arrays", "identical_arrays",
                "atom_positions_max_abs_diff_angstrom", "gpu", "commit", "job", "trunk_passes", "samples", "steps",
                "allocator", "summary_label"]
# The gap gate's Records rule asks each row for its card, node and input. --provenance adds them as the last columns:
# the bus of the job's nvidia-smi line (benchmarks/accuracy/bits.sh:132), the node of its job line (benchmarks/accuracy/bits.sh:110) and the
# batch_sha256 of its bits_<job>.tsv. Without it, the columns and every byte of the earlier files stay.
BITS_PROVENANCE_COLUMNS = ["pci_bus", "node", "input_sha256"]
BITS_JOB_RE = re.compile(r"^== job \d+ on (\S+?):", re.M)
BITS_GPU_RE = re.compile(r"^\d+, NVIDIA [^,]+, GPU-[\w-]+, ([0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]), ", re.M)


def bits_provenance(root, job, text):
    """(bus, node, {(N, reference, candidate): batch_sha256}) of one bit check, from its log ``text`` and its
    bits_<job>.tsv under ``root``. A requeued job appends to its log, so the last job line names the node of the run.
    A value that the job did not record stays empty."""
    nodes, buses = BITS_JOB_RE.findall(text), BITS_GPU_RE.findall(text)
    shas = {}
    for tsv in sorted(root.rglob(f"bits_{job}.tsv")):
        with open(tsv, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                shas[(r["N"], r["reference"], r["candidate"])] = r.get("batch_sha256") or ""
    return " ".join(dict.fromkeys(buses)), nodes[-1] if nodes else "", shas


def collect_bits(args):
    """One row per pair and length of each bit check (bits.sh): its SUMMARY line, whose array counts must
    equal those of the check's compare_<job>.csv."""
    root, rows = Path(args.root), []
    for log in sorted(root.rglob("slurm-*.out")):
        text = log.read_text(errors="replace")
        summaries, fold = list(SUMMARY_RE.finditer(text)), FOLD_RE.search(text)
        if not summaries:
            continue
        job = log.stem.split("-", 1)[1]
        compares = list(root.rglob(f"compare_{job}.csv"))
        if not fold or len(compares) != 1:
            print(f"FAIL: {log} has no fold line or not one compare_{job}.csv")
            return 1
        counts = {}
        with open(compares[0], newline="") as f:
            for r in csv.DictReader(f):
                total, same = counts.get(r["label"], (0, 0))
                counts[r["label"]] = (total + 1, same + (r["status"] == "identical"))
        gpu, commit, seed, recycles, samples, steps, allocator = fold.groups()
        bus, node, shas = bits_provenance(root, job, text) if args.provenance else ("", "", {})
        for m in summaries:
            label, n, ref, cand, same, total, diff = m.groups()
            if counts.get(label) != (int(total), int(same)):
                print(f"FAIL: {label} of job {job}: SUMMARY says {same}/{total}, {compares[0].name} {counts.get(label)}")
                return 1
            rows.append([f"n{n}", n, seed, BITS_NAMES.get(ref, ref), BITS_NAMES.get(cand, cand), total, same,
                         float(diff), gpu, commit, job, int(recycles) + 1, samples, steps, allocator, label]
                        + ([bus, node, shas.get((n, ref, cand), "")] if args.provenance else []))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BITS_COLUMNS + (BITS_PROVENANCE_COLUMNS if args.provenance else []))
        w.writerows(rows)
    print(f"{len(rows)} bit-check rows into {args.out}")
    return 0

# Below the collector, so that the lines of the notes' citations above stay put.
def own_phases(driver, arm):
    """The phases of the whole-run offload that configuration ``arm`` runs with an empty PHASES: the driver's arm_phases
    of its ARMS entry, such as the diffusion phase alone of S-recompute-sampler-bands, else every phase. OpenDDE's port
    adds its structural phase to AF3's five."""
    return driver.arm_phases(driver.ARMS.get(arm, {}))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write", help="write the queue files")
    w.add_argument("out")
    w.add_argument("--commit", required=True, help="the commit every job runs (CEILING_COMMIT)")
    w.add_argument("--clone-fuse", help="default /mnt/fuse4_data/tae/checkouts/bv2t1_<sha8>")
    w.add_argument("--clone-ja", help="default /home/tae/checkouts/bv2t1_<sha8>")
    w.add_argument("--pin-h100", choices=("all", "time"), default="all",
                   help="all: every H100 line on the card of record; time: only bit, timing, unified and offload lines")
    w.add_argument("--pin-a100", default=A100_BUS,
                   help=f"the PCI bus of the A100 timing card (default {A100_BUS}, Slurm's GPU index 0), or none")
    c = sub.add_parser("check", help="check every line of the queue files")
    c.add_argument("out")
    c.add_argument("--dry-run", action="store_true", help="also run the driver as a dry run on every argument set")
    c.add_argument("--repo", default=str(REPO), help="the checkout whose scripts the lines run (default this one)")
    c.add_argument("--pin-h100", choices=("all", "time"), help="default: as written (settings.json)")
    c.add_argument("--throttle", action="append", choices=sorted(THROTTLES), help="only this throttle (repeatable)")
    s = sub.add_parser("simulate", help="run the queues through the throttle against the fake controller")
    s.add_argument("out")
    s.add_argument("--repo", default=str(REPO))
    s.add_argument("--throttle", action="append", choices=sorted(THROTTLES),
                   help="only this throttle (repeatable), for example 'fuse timing'")
    s.add_argument("--end", action="append", metavar="NAME=STATE",
                   help="the job named NAME ends with STATE, for example bv2bits-h100=FAILED (repeatable)")
    i = sub.add_parser("inputs", help="check on a cluster that the filled queues' inputs exist with their SHA-256")
    i.add_argument("queue", nargs="+", help="filled queue files, or folders of them")
    i.add_argument("--cluster", choices=("fuse", "ja"), required=True)
    i.add_argument("--inputs-dir", help="default the cluster's Tier 1 folder")
    i.add_argument("--sums", help="default SHA256SUMS on fuse and SHA256SUMS_20261002 on ja, in the inputs folder")
    k = sub.add_parser("collect", help="join the timing runs with their probe records and their link checks")
    k.add_argument("root", help="a run root of the timing jobs, such as /mnt/fuse4_data/tae/run/bv2t1_<sha8>")
    k.add_argument("--out", required=True, help="the CSV of accepted rows; rejected ones go to <stem>_rejected.csv")
    k.add_argument("--rule-a", action="store_true",
                   help="count a sample of an RTX 4090 run at P2 with 50%% use or more as busy (the gate's rule A)")
    b = sub.add_parser("collect-bits", help="one row per pair and length of each bit check")
    b.add_argument("root", help="a run root of the bit checks, such as /mnt/fuse4_data/tae/run/bv2t1_<sha8>/bits")
    b.add_argument("--out", required=True, help="the CSV of the rows")
    b.add_argument("--provenance", action="store_true",
                   help="add the bus, the node and the input SHA-256 of each row (the gap gate's file)")
    a = p.parse_args()
    if a.command == "write" and not re.fullmatch(r"[0-9a-f]{7,40}", a.commit):
        p.error("--commit is a commit hash")
    if a.command == "write" and a.pin_a100 != "none" and not re.fullmatch(r"[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]",
                                                                          a.pin_a100):
        p.error("--pin-a100 is a bus such as 61:00.0, or none")
    if a.command == "simulate" and any("=" not in x for x in a.end or []):
        p.error("--end is NAME=STATE")
    if shutil.which("bash") is None and a.command in ("check", "simulate"):
        p.error("check and simulate need bash")
    return {"write": write, "check": check, "simulate": simulate, "inputs": inputs, "collect": collect,
            "collect-bits": collect_bits}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
