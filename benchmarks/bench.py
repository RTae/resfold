#!/usr/bin/env python3
"""Resolve and rerun one benchmark configuration."""

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

# Backend entrypoints, relative to the checkout.
BACKENDS = {
    # StreamFold and official AF3: the length-ceiling gate of each cluster and its driver
    "ceiling": {"fuse": "benchmarks/fuse/ceiling_gate_fuse.sh", "ja": "benchmarks/fuse/ceiling_gate_ja.sh",
                "driver": "benchmarks/fuse/ceiling_probe.py",
                "collector": "benchmarks/fuse/ceiling_probe.py writes <run root>/<label>/summary_*.json"},
    # the native programs of the comparison, on fuse only
    "native": {"fuse": "benchmarks/tier2/ceiling.sh", "driver": "tools/tier2_reference/ceiling.py",
               "collector": "tools/tier2_reference/collect.py"},
    "bench": {"self": "benchmarks/bench.py"},
}

NOT_COVERED = {
    "time": "benchmarks/README.md#measure-a-comparison",
    "bits": "benchmarks/accuracy/README.md#benchmark",
    "accuracy": "benchmarks/accuracy/README.md#how-to-run",
}
NATIVE_HOWTO = "benchmarks/tier2/README.md#preprocess-data"

# StreamFold's names: mode= and offload=, with chain=, give the run ID of the list (configuration)
MODES = ("store", "recompute", "auto")
# The phase labels of a retired ID, as config= named them, and the ID of the same run now (ceiling_probe.py RETIRED)
RETIRED_PHASES = {
    ("S-offload-whole", "diffusion.confidence"): "S-offload-pair-diffusion-confidence",
    ("S-offload-whole", "diffusion.confidence.template.trunk"): "S-offload-pair-trunk-diffusion-confidence-chainnone",
    ("S-recompute-offload-whole", "diffusion.confidence.template.trunk"):
        "S-recompute-offload-pair-trunk-diffusion-confidence-chainnone",
    ("S-recompute-offload-whole", "diffusion.confidence"): "S-recompute-offload-pair-diffusion-confidence",
    **{(f"{port}-S-offload-whole", after): f"{port}-S-offload-pair-diffusion-confidence"
       for port, after in (("Boltz2", "diffusion.confidence"), ("OF3p2", "diffusion.confidence"),
                           ("OpenDDE", "structural.diffusion.confidence"))},
}
OFFICIAL = {"card": "C-docker", "unified": "E-docker"}   # the benchmark runs official AF3 with DeepMind's Docker flag
NATIVE = {   # name -> the ID of the native program; config= picks another ID of the same program
    "native-boltz2": "Boltz2-cueq",
    "native-openfold3-p2": "OF3p2-cueq-ds",
    "native-opendde": "OpenDDE-cueq",   # native OpenDDE 1.2.0, a reference of the benchmark's part 4
    # the ports in store mode; config= names recompute mode and the whole-run offload, such as
    # config=OF3p2-S-recompute-offload-pair-trunk-diffusion-confidence, through ceiling.sh
    "openfold3": "OF3p2-S",
    "boltz2": "Boltz2-S",
    "opendde": "OpenDDE-S",
    "lmi4boltz": "LMI4Boltz",
    "bioir-boltz2": "BioIR-Boltz2",
    "bioir-openfold3-p2": "BioIR-OF3p2",
    "megafold": "MegaFold-random",
    "openfold3-pr318": "OF3p2-pr318",   # OpenFold3's memory PRs and native v0.5.0, gate part 9
    "openfold3-pr321": "OF3ob-pr321",
    "native-openfold3-0.5.0": "OF3ob-cueq",
}
RESERVED: tuple[str, ...] = ()   # the bare names of later StreamFold ports
MODELS = ("af3", "official-af3") + tuple(NATIVE) + RESERVED
# the samples that a native variant ran with: LMI4Boltz-chunk ran at 1 sample (ceiling_probe.py, its ARMS comment)
CONFIG_SAMPLES = {"LMI4Boltz-chunk": 1}
# Copies between host and GPU without an offload list: auto mode may take an offload rung (tier1_queues.py:179), and
# LMI4Boltz moves tensors itself (tools/tier2_reference/queues.py:26), and native OpenDDE's confidence head moves
# each sample's PAE and PDE logits to the host (tools/opendde_reference/adapter.py). The OpenFold3 port's confidence
# heads copy each sample's PAE and PDE logits to host memory (src/models/openfold3/heads.py:153-158). The Boltz-2
# port's heads do the same (src/models/boltz2/heads.py:330,:345). OpenFold3's PRs #318 and #321 and native v0.5.0
# offload their confidence heads in the low_mem preset (gate part 9). Each such run takes the gen-5 card, as does
# every configuration whose offload list holds an item (host_copy). A port's configuration of a list holds the pair
# grid in host memory, and its --offload lives in entry_args.
# Gate 11's OpenDDE port build moves each sample's PAE and PDE logits to host memory in every mode, as the other ports
# do (src/models/opendde/heads.py, confidence head, ``pae.cpu()``), so OpenDDE-S and OpenDDE-S-recompute copy too.
HOST_COPY_IDS = ("S-auto", "LMI4Boltz", "LMI4Boltz-chunk", "OpenDDE-cueq", "OF3p2-S", "OF3p2-S-recompute", "Boltz2-S",
                 "Boltz2-S-recompute", "OpenDDE-S", "OpenDDE-S-recompute", "OF3p2-pr318", "OF3ob-pr321", "OF3ob-cueq")
PHASE_LABEL = re.compile(r"(.+)-phases([a-z]*(?:\.[a-z]+)*)")   # a label of the whole-run offload's flags

TIER1_INPUTS = {"fuse": "/mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002",   # tier1_queues.py FUSE_IN, JA_IN
                "ja": "/home/tae/sf_data/tier1_inputs"}
# None keeps the configuration's own value (ceiling_probe.py ARMS). The streamfold preset is the protocol of the
# memory runs at N=1024 and of length searches, which use expandable segments without a warm-up.
# tier1 is the 5-sample search of tier1_queues.py's
# h100_2, and tier2 the settings of tools/tier2_reference/af3_time.py SETTINGS, each on the Tier 1 batches. warm names
# the kinds that run a warm second forward, and fresh adds empty caches and no XLA dump, in memory runs only: the
# Tier 2 peaks of StreamFold and official AF3 come from its time runs (benchmarks/fuse/tier1_timing.sh:115-121).
PRESETS = {
    "streamfold": dict(samples=None, recycles=None, steps=None, profile=None, allocator="expandable",
                       warm=("streamfold",), fresh=False),
    "tier1": dict(samples=5, recycles=2, steps=20, profile="official", allocator="expandable", warm=(), fresh=False),
    "tier2": dict(samples=5, recycles=3, steps=200, profile="official", allocator="expandable",
                  warm=("streamfold", "official"), fresh=True),
}
NATIVE_MAX_LEN = 12288   # tools/tier2_reference/queues.py MAX_LEN: the converted inputs stop there
NATIVE_SEARCH_MEM = {"LMI4Boltz": "480G", "LMI4Boltz-chunk": "480G"}   # queues.py HOST_MEM_SEARCH, plan_chunk
RTX_TIMING = 4    # tier1_queues.py RTX_TIMING: the RTX 4090 runs about 3.7 times slower than the H100 PCIe

CARDS = {   # on= -> (cluster, (node, card-table key), CEILING_GPU or None)
    "fuse-h100": ("fuse", ("fuse1", "h100"), None),
    "fuse-4090": ("fuse", ("fuse1", "rtx4090"), "4090"),
    "ja-a100": ("ja", ("octave", "a100"), None),
}
CHECKOUTS = {"fuse": "/mnt/fuse4_data/tae/checkouts", "ja": "/home/tae/checkouts"}
LOGS = {"fuse": "/mnt/fuse4_data/tae/run/bench", "ja": "/home/tae/run/bench"}
HOME_REPO = "/home/tae/boltz-cp"
JOB_PY = f"{HOME_REPO}/.venv/bin/python"   # the PY of every job (benchmarks/cluster/gpu_env.sh:33)
TIME_LIMIT = {"fuse": {"memory": "02:00:00", "length": "08:00:00"}, "ja": {"memory": "01:00:00"}}
MAX_HOURS = {"fuse": 8, "ja": 1}   # Star and a100
PLAIN = re.compile(r"[A-Za-z0-9_./:,=%@+-]+")   # the words that queue_to_chain.sh accepts
KEY_VALUE = re.compile(r"([a-z][a-z-]*)=(.*)")
OPTIONS = ("model", "mode", "offload", "chain", "memory", "config", "measure", "n", "settings", "samples", "passes",
           "steps", "allocator", "input", "repeats", "on", "commit", "time")


class BenchError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise BenchError(2, f"{message}\nvalid options: {', '.join(OPTIONS)} (as KEY=VALUE or --KEY VALUE), "
                            "--list, --explain")


def build_parser():
    p = Parser(prog="bench.py", description=__doc__.split("\n\n")[0], add_help=True)
    p.add_argument("--model", choices=MODELS, default="af3")
    p.add_argument("--mode", choices=("store", "recompute", "auto"))
    p.add_argument("--offload", help="af3: one offload list, such as pair:diffusion+confidence (default none)")
    p.add_argument("--chain", choices=("all", "none"), help="af3: none turns off the chained passes of the pair in "
                   "host memory in the trunk (default all)")
    p.add_argument("--memory", choices=("card", "unified"))
    p.add_argument("--config", help="a configuration ID of the same program, for a variant")
    p.add_argument("--measure", choices=("memory", "length", "time", "bits", "accuracy"), default="memory")
    p.add_argument("--n", help="lengths, comma-separated; for length, the start of the search")
    p.add_argument("--settings", choices=tuple(PRESETS))
    p.add_argument("--samples", type=int)
    p.add_argument("--passes", type=int, help="trunk passes; P passes are P-1 recycles")
    p.add_argument("--steps", type=int)
    p.add_argument("--allocator", choices=("expandable", "default"))
    p.add_argument("--input", help="synthetic for StreamFold and official AF3; a folder of converted inputs for a "
                                   "native program")
    p.add_argument("--repeats", type=int)
    p.add_argument("--on", choices=tuple(CARDS), default="fuse-h100")
    p.add_argument("--commit", help="40 hex digits on a remote branch (default HEAD)")
    p.add_argument("--time", help="the job's time limit, HH:MM:SS")
    p.add_argument("--submit", help=argparse.SUPPRESS)
    p.add_argument("--list", action="store_true", help="print every name and its configuration ID")
    p.add_argument("--explain", action="store_true", help="print the ID, settings, backend and collector")
    return p


def normalize(argv):
    """KEY=VALUE becomes --KEY VALUE."""
    out = []
    for word in argv:
        m = KEY_VALUE.fullmatch(word)
        out += [f"--{m.group(1)}", m.group(2)] if m and not word.startswith("-") else [word]
    return out


def load_probe(repo):
    """ceiling_probe.py of the checkout, with the offload list and AF3's rules as ``offload_list`` and ``AF3_RULES``:
    the list by name and the rules by path, as a model package's ``__init__.py`` imports torch. Both import the standard
    library only."""
    path = Path(repo) / BACKENDS["ceiling"]["driver"]
    spec = importlib.util.spec_from_file_location("bench_ceiling_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from src.runtime import offload_list

    rules = Path(offload_list.__file__).resolve().parents[1] / "models" / "af3" / "offload_rules.py"
    spec = importlib.util.spec_from_file_location("bench_af3_offload_rules", rules)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    module.offload_list, module.AF3_RULES = offload_list, loaded.RULES
    return module


def has_item(spec):
    """True when a configuration's offload list holds an item, so the run copies between host and GPU."""
    return spec.get("offload", "none") != "none"


def checkout(environ):
    """The checkout that holds bench.py. Slurm runs a spooled copy, so a job finds it by its --chdir."""
    for candidate in (HERE, Path.cwd(), environ.get("BOLTZ_CP_REPO")):
        if candidate and (Path(candidate) / BACKENDS["bench"]["self"]).is_file():
            return Path(candidate).resolve()
    raise BenchError(2, "no checkout holds benchmarks/bench.py: run it from a checkout")


def lengths(text):
    try:
        values = [int(x) for x in text.split(",")]
    except ValueError:
        raise BenchError(2, f"n is a comma-separated list of lengths, not {text}") from None
    if not values or min(values) < 1:
        raise BenchError(2, f"n is a comma-separated list of positive lengths, not {text}")
    return values


def configuration(a, arms, probe):
    """(ID, backend, --offload-whole-phases or None) of the options. ``probe`` is ceiling_probe.py (load_probe)."""
    if a.model in RESERVED:
        raise BenchError(2, f"model {a.model} is not ported: the bare name is kept for its StreamFold port. "
                            f"The native programs are {', '.join(NATIVE)}")
    if a.model != "af3" and (a.mode is not None or a.offload is not None or a.chain is not None):
        raise BenchError(2, "mode, offload and chain apply to StreamFold (model=af3) only")
    if a.model != "official-af3" and a.memory == "unified":
        raise BenchError(2, "memory=unified applies to model=official-af3 only")
    if a.model == "af3":
        if a.config is not None:
            if a.mode is not None or a.offload is not None or a.chain is not None:
                raise BenchError(2, "config names the whole configuration: leave mode, offload and chain out")
            config, phases = split_phases(a.config, arms)
            arm = family(config, arms, lambda s: s["kind"] == "streamfold", a.model)
            if arms[arm].get("retired"):
                raise BenchError(2, f"config {arm} spells the whole-run offload's flags, which the offload list "
                                    f"replaces: its configuration is {arms[arm]['retired']}")
            return arm, "ceiling", phases
        return streamfold_arm(a, arms, probe), "ceiling", None
    if a.model == "official-af3":
        if a.config is None:
            return OFFICIAL[a.memory or "card"], "ceiling", None
        arm = family(a.config, arms, lambda s: s["kind"] == "official", a.model)
        unified = "unified" in arms[arm].get("memory", "")
        if a.memory is not None and (a.memory == "unified") != unified:
            raise BenchError(2, f"config {arm} runs with memory={'unified' if unified else 'card'}")
        return arm, "ceiling", None
    program = arms[NATIVE[a.model]]["native_program"]
    config, phases = split_phases(a.config, arms) if a.config else (NATIVE[a.model], None)
    arm = family(config, arms, lambda s: s.get("native_program") == program, a.model)
    if arms[arm].get("retired"):
        raise BenchError(2, f"config {arm} spells the whole-run offload's flags, which the offload list replaces: its "
                            f"configuration is {arms[arm]['retired']}")
    return arm, "native", phases


def streamfold_arm(a, arms, probe):
    """The ID of ``mode=`` and ``offload=`` with ``chain=``: the run ID of the list, which AF3's rules check
    (load_probe). Raises BenchError for a list that the rules refuse or that no configuration runs."""
    mode = a.mode or "store"
    try:
        offload = probe.offload_list.parse(a.offload, probe.AF3_RULES, mode=mode, chain=a.chain)
    except probe.offload_list.OffloadError as exc:
        raise BenchError(2, f"mode={mode} offload={a.offload or 'none'}: {exc}") from None
    arm = probe.offload_list.run_id("", mode, offload)
    if arms.get(arm, {}).get("kind") != "streamfold" or arms[arm].get("retired"):
        ids = sorted(k for k, v in arms.items() if v["kind"] == "streamfold" and not v.get("retired"))
        raise BenchError(2, f"mode={mode} offload={offload.text} is {arm}, which no configuration of ceiling_probe.py "
                            f"runs; its IDs are {', '.join(ids)}")
    return arm


def split_phases(config, arms):
    """(ID, None) of a config= value. A label with -phases<names joined by .>, of the whole-run offload's flags, exits
    2 and names the ID of the same run (RETIRED_PHASES), as does a retired ID (configuration)."""
    m = PHASE_LABEL.fullmatch(config)
    if m is None or m.group(1) not in arms:
        return config, None
    new = RETIRED_PHASES.get((m.group(1), m.group(2)))
    raise BenchError(2, f"config {config} spells the whole-run offload's flags, which the offload list replaces: "
                        + (f"its configuration is {new}" if new else "no offload list runs these phases"))


def family(arm, arms, belongs, model):
    ids = sorted(k for k, v in arms.items() if belongs(v))
    if arm not in ids:
        raise BenchError(2, f"config {arm} is not a configuration of {model}; its IDs are {', '.join(ids)}")
    return arm


def resolve(argv, environ=None):
    """The configuration, the job script's arguments and the settings of one bench command line."""
    environ = os.environ if environ is None else environ
    a = build_parser().parse_args(normalize(argv))
    if a.submit is not None:
        raise BenchError(2, "bench never submits (decision 80): run the sbatch line that it prints")
    if a.measure in NOT_COVERED:
        raise BenchError(2, f"measure={a.measure} has no backend yet: follow {NOT_COVERED[a.measure]}")
    repo = checkout(environ)
    probe = load_probe(repo)
    arms = probe.ARMS
    arm, backend, phases = configuration(a, arms, probe)
    spec = arms[arm]
    cluster, _, gpu = CARDS[a.on]
    if cluster not in BACKENDS[backend]:
        raise BenchError(2, f"{arm} runs on fuse only, not on={a.on}")
    if cluster == "ja" and a.measure == "length":
        raise BenchError(2, "a search does not fit the 1 h limit of the a100 partition: the A100 records ran one "
                            "length in each job with no warm-up, so run measure=memory settings=tier1 with one n "
                            "in each job")
    if a.repeats not in (None, 1):
        raise BenchError(2, "memory and length run once; repeats belong to time")

    gate = [arm]
    if a.measure == "memory":
        if a.n is None:
            raise BenchError(2, "measure=memory needs n, the lengths")
        gate += ["--lengths", ",".join(map(str, lengths(a.n))), "--no-confirm"]
    elif a.n is not None:
        start = lengths(a.n)
        if len(start) != 1:
            raise BenchError(2, "measure=length takes one n, the start of the search")
        gate += ["--start-len", str(start[0])]

    native = backend == "native"
    if native:
        if a.settings not in (None, "tier2"):
            raise BenchError(2, f"the native programs run at their own Tier 2 settings, not settings={a.settings}")
        if a.passes is not None or a.steps is not None or a.allocator is not None:
            raise BenchError(2, "a native program takes samples only; its passes, steps and allocator are its own")
        if a.input in (None, "synthetic"):
            raise BenchError(2, f"input names the folder of converted inputs of {arm}: see {NATIVE_HOWTO}")
        samples = a.samples if a.samples is not None else CONFIG_SAMPLES.get(arm, spec["samples"])
        memory = a.measure == "memory"     # a native peak takes the time runs' two forwards (benchmarks/fuse/tier1_timing.sh:115-121)
        settings = dict(samples=samples, recycles=spec["recycles"], steps=spec["steps"], profile=spec["profile"],
                        allocator=None, warmup=memory, fresh=memory, inputs=a.input, preset="tier2")
        if samples != spec["samples"]:
            gate += ["--samples", str(samples)]
        gate += ["--inputs-dir", a.input]
        gate += ["--no-xla-dump", "--warmup", "--fresh-caches", "--no-prepare"] if memory else \
            ["--no-prepare", "--max-len", str(NATIVE_MAX_LEN)]
    else:
        if a.input not in (None, "synthetic"):
            raise BenchError(2, "StreamFold and official AF3 rerun the synthetic inputs only; the complexes keep "
                                f"their record commands in {NOT_COVERED['time']}")
        preset = a.settings or "streamfold"
        p = PRESETS[preset]
        streamfold = spec["kind"] == "streamfold"
        if a.allocator is not None and not streamfold:
            raise BenchError(2, "allocator applies to StreamFold only; official AF3 runs XLA's allocator")
        if a.passes is not None and a.passes < 1:
            raise BenchError(2, "passes is 1 or more")
        memory = a.measure == "memory"
        # D, DeepMind's defaults, runs its own counts (ceiling_probe.py:230); a preset sets a comparison ID's only
        counts = spec if spec["profile"] != "comparison" else p
        settings = dict(samples=a.samples if a.samples is not None else counts["samples"] or spec["samples"],
                        recycles=a.passes - 1 if a.passes is not None else
                        (counts["recycles"] if counts["recycles"] is not None else spec["recycles"]),
                        steps=a.steps if a.steps is not None else counts["steps"] or spec["steps"],
                        profile=p["profile"] or spec["profile"],
                        allocator=(a.allocator or p["allocator"]) if streamfold else None,
                        warmup=memory and spec["kind"] in p["warm"], fresh=memory and p["fresh"],
                        inputs=TIER1_INPUTS[cluster] if p["profile"] else None,
                        preset=preset)
        for key in ("samples", "recycles", "steps"):
            if settings[key] < (0 if key == "recycles" else 1):
                raise BenchError(2, f"{key} is out of range")
            if settings[key] != spec[key]:
                gate += [f"--{key}", str(settings[key])]
        if settings["allocator"] == "expandable":
            gate += ["--allocator", "expandable"]
        if settings["fresh"] and not streamfold:
            gate.append("--no-xla-dump")
        if settings["warmup"]:
            gate.append("--warmup")
        if settings["fresh"]:
            gate.append("--fresh-caches")
        if settings["inputs"]:
            gate += ["--feature-profile", settings["profile"], "--inputs-dir", settings["inputs"], "--no-prepare"]
    if gpu == "4090" and not native:
        gate += ["--timing-factor", str(RTX_TIMING)]

    unified = "unified" in spec.get("memory", "")
    host_copy = has_item(spec) or unified or arm in HOST_COPY_IDS
    return dict(args=a, arm=arm, program=spec["program"], backend=backend, cluster=cluster, gpu=gpu, gate=gate,
                script=BACKENDS[backend][cluster], settings=settings, phases=phases, host_copy=host_copy,
                unified=unified, repo=repo)


def exec_argv(res):
    """The command that a job runs: the job script of the cluster and its arguments."""
    return ["bash", str(res["repo"] / res["script"])] + res["gate"]


def job_env(res, environ, commit):
    env = dict(environ)
    env["BOLTZ_CP_REPO"] = str(res["repo"])
    env["CEILING_COMMIT"] = commit
    env.pop("CEILING_RUN_ROOT", None)      # the job script's default run root, never a record folder
    if res["gpu"]:
        env["CEILING_GPU"] = res["gpu"]
    else:
        env.pop("CEILING_GPU", None)
    return env


def git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def commit_of(res):
    """The commit of the line: 40 hex digits that a remote branch holds."""
    commit = res["args"].commit or git(res["repo"], "rev-parse", "HEAD")
    if not commit or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise BenchError(2, f"commit is 40 hex digits, not {commit}")
    return commit


def on_remote(res, commit):
    return bool(git(res["repo"], "branch", "-r", "--contains", commit))


def bench_words(res, commit):
    """bench's own arguments on the line, as KEY=VALUE, with the card and the commit."""
    a = res["args"]
    words = [f"{key}={getattr(a, key)}" for key in OPTIONS
             if key not in ("on", "commit", "time") and getattr(a, key) is not None]
    return words + [f"on={a.on}", f"commit={commit}"]


def job_time(res):
    a, cluster = res["args"], res["cluster"]
    limit = a.time or TIME_LIMIT[cluster][a.measure]
    m = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", limit)
    if not m or int(m.group(2)) > 59 or int(m.group(3)) > 59:
        raise BenchError(2, f"time is HH:MM:SS, not {limit}")
    if int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) > MAX_HOURS[cluster] * 3600:
        raise BenchError(2, f"time {limit} passes the {MAX_HOURS[cluster]} h limit of the partition on {cluster}")
    return limit


def sbatch_line(res, commit):
    from benchmarks.cluster.node_cards import head

    cluster = res["cluster"]
    clone = HOME_REPO   # a job runs the code that /home/tae/boltz-cp holds: no per-commit checkout
    # unified memory grows XLA's pool into host memory (ceiling_gate_fuse.sh:83-87)
    mem = "320G" if res["unified"] else "192G" if res["host_copy"] or res["backend"] == "native" else "96G"
    if res["backend"] == "native" and res["args"].measure == "length":
        mem = NATIVE_SEARCH_MEM.get(res["arm"], mem)     # LMI4Boltz copies pair-sized tensors to host memory
    node, card = CARDS[res["args"].on][1]
    if res["args"].on == "fuse-h100" and not res["host_copy"]:
        card = "h100-gen2"
    try:
        prefix = head(node, card, mem).split()
    except ValueError as error:
        raise BenchError(2, str(error)) from error
    export = prefix.pop() + f",PY={JOB_PY}"
    words = [*prefix, "--cpus-per-task=8", f"--time={job_time(res)}"]
    name = f"bench-{res['arm']}" + (f"-n{res['gate'][2].split(',')[0]}" if res["args"].measure == "memory" else "-len")
    words += ["-J", name, "-o", f"{LOGS[cluster]}/slurm-%j.out", f"--chdir={clone}", export,
              f"{clone}/{BACKENDS['bench']['self']}", *bench_words(res, commit)]
    bad = [w for w in words if not PLAIN.fullmatch(w)]
    if bad:
        raise BenchError(2, f"the line must hold plain words (queue_to_chain.sh:16-18), not {' '.join(bad)}")
    return " ".join(words), clone


def explain(res, commit):
    s = res["settings"]
    rows = [("ID", res["arm"]), ("program", res["program"]), ("backend", res["backend"]),
            ("job script", res["script"]), ("collector", BACKENDS[res["backend"]]["collector"]),
            ("settings", f"{s['preset']}: {s['samples']} samples, {s['recycles'] + 1} trunk passes, "
                         f"{s['steps']} steps, profile {s['profile']}, allocator {s['allocator'] or 'its own'}, "
                         f"warm-up {'yes' if s['warmup'] else 'no'}, empty caches {'yes' if s['fresh'] else 'no'}, "
                         f"inputs {s['inputs'] or 'the gate default'}"),
            ("job runs", " ".join(exec_argv(res))), ("commit", commit)]
    for key, value in rows:
        print(f"{key}: {value}")


def list_name(probe, arm, spec):
    """``af3 mode=M offload=L`` with ``chain=none`` for a StreamFold ID that those options give, else None."""
    if spec["kind"] != "streamfold" or spec.get("retired") or spec.get("mode") not in MODES:
        return None
    try:
        offload = probe.offload_list.parse(spec.get("offload"), probe.AF3_RULES, mode=spec["mode"],
                                           chain=spec.get("chain"))
    except probe.offload_list.OffloadError:
        return None
    if probe.offload_list.run_id("", spec["mode"], offload) != arm:   # another setting, such as S-torch-kernels
        return None
    return f"af3 mode={spec['mode']} offload={offload.text}" + (" chain=none" if offload.chain == "none" else "")


def list_names(probe):
    """(name, ID) of every name, in a fixed order. ``probe`` is ceiling_probe.py (load_probe)."""
    arms = probe.ARMS
    rows = [(name, k) for k, v in arms.items() if (name := list_name(probe, k, v))]
    named = {arm for _, arm in rows}
    rows += [(f"af3 config={k}", k) for k, v in arms.items() if v["kind"] == "streamfold" and k not in named
             and not v.get("retired")]
    rows += [(f"official-af3 memory={m}", arm) for m, arm in OFFICIAL.items()]
    rows += [(f"official-af3 config={k}", k) for k, v in arms.items()
             if v["kind"] == "official" and k not in OFFICIAL.values()]
    for name, arm in NATIVE.items():
        rows.append((name, arm))
        program = arms[arm]["native_program"]
        rows += [(f"{name} config={k}", k) for k, v in arms.items() if v.get("native_program") == program and k != arm
                 and not v.get("retired")]
    return rows + [(name, "not ported") for name in RESERVED]


def run_job(argv, env):    # tests replace it
    os.execvpe(argv[0], argv, env)


def run_again(python, argv):    # tests replace it
    os.execv(python, [python, str(Path(__file__).resolve()), *argv])


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    argv = sys.argv[1:] if argv is None else list(argv)
    python = environ.get("PY")
    if environ.get("SLURM_JOB_ID") and python and os.path.realpath(python) != os.path.realpath(sys.executable):
        run_again(python, argv)   # the job's Python, which the line exports (sbatch_line)
        return 0
    try:
        if "--list" in argv:
            for name, arm in list_names(load_probe(checkout(environ))):
                print(f"{name}\t{arm}")
            return 0
        res = resolve(argv, environ)
        if res["args"].explain:
            explain(res, res["args"].commit or git(res["repo"], "rev-parse", "HEAD") or "unknown")
            return 0
        if environ.get("SLURM_JOB_ID"):
            if shutil.which("nvidia-smi") is None:
                raise BenchError(3, "no CUDA in this job: nvidia-smi is missing")
            commit = commit_of(res)
            cmd = exec_argv(res)
            print(f"bench: a rerun, not of record: {res['arm']} in the job script's default run root, no CSV row. "
                  f"Runs: {' '.join(cmd)}", flush=True)
            run_job(cmd, job_env(res, environ, commit))
            return 0
        commit = commit_of(res)
        if not on_remote(res, commit):
            raise BenchError(2, f"commit {commit} is on no remote branch: push it first")
        line, _ = sbatch_line(res, commit)
        print(f"# on {res['cluster']}: the job runs the code in {HOME_REPO}, so pull {commit} there first; "
              f"mkdir -p {LOGS[res['cluster']]}", file=sys.stderr)
        print(line)
        return 0
    except BenchError as error:
        print(f"bench: {error}", file=sys.stderr)
        return error.code



if __name__ == "__main__":
    sys.exit(main())
