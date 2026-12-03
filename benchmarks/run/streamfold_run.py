"""Measure one model configuration on one input and write its record."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Every path to another script, relative to the checkout. A move of a script changes this one table.
SCRIPTS = {
    "record": "benchmarks/run/record.py",
    "af3": "benchmarks/run/official_model.py",
    "boltz2": "benchmarks/run/boltz2_model.py",
    "compare_outputs": "benchmarks/accuracy/compare_outputs.py",
    "attention_kernel": "benchmarks/run/attention_kernel.py",
    "trace_to_curve": "benchmarks/run/trace_to_curve.py",
}
INPUT_FILES = {"af3": "af3_batch.pkl.zst", "boltz2": "boltz2_input/batch.npz"}   # in a prepared folder
FORMATS = {"af3": "official_model", "boltz2": "boltz2_model"}   # the converter of each driver's status (record.py)
WEIGHTS = {"af3": "STREAMFOLD_AF3_WEIGHTS", "boltz2": "STREAMFOLD_BOLTZ2_WEIGHTS"}
ALLOCATORS = {"expandable": "expandable_segments:True", "default": "expandable_segments:False"}
ALLOCATOR_VARIABLES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")   # src/runtime/allocator.py's VARIABLES
# Each model's offload rules, loaded by path: a model package's __init__.py imports torch, and the front runs without
# it. Each rules file imports src.runtime.offload_list, which imports the standard library only.
RULES_FILES = {"af3": "src/models/af3/offload_rules.py", "boltz2": "src/models/boltz2/offload_rules.py"}
TRIMUL_BAND = 256       # recompute mode's band (src/models/af3/modes.py:92)
PREFIX = {"af3": "", "boltz2": "Boltz2"}   # the prefix of each model's run IDs (offload_list.run_id)
NCU_METRICS = ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
               "sm__throughput.avg.pct_of_peak_sustained_elapsed",
               "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed")
NCU_RANGE = "sf::phase:trunk/"   # the trunk phase's NVTX range, a push and pop range
# The sets of --ncu-set. sm-occupancy, for gate 18 (note/6-archive/18-idle-sm-time-gate.md, Settings):
# the active-SM fraction and the occupancy of each kernel.
NCU_SETS = {"sm-occupancy": {"sections": ("LaunchStats", "Occupancy"),
                             "metrics": ("sm__cycles_active.avg", "sm__cycles_elapsed.avg", "gpu__time_duration.sum")}}
NCU_CHIP = "gh100"   # the chip of the H100 of record, whose metric names a set must hold
GRAPH_TRACE = "node"   # nsys --cuda-graph-trace by default: each kernel of a CUDA graph
# nsys's GPU metrics options by the spelling of its help: --gpu-metrics-devices in 2024.2 and later,
# --gpu-metrics-device before, as the parked bottleneck job reads them (benchmarks/profiling/profile_job.sh on branch
# profiling-bottleneck)
GPU_METRICS = ((r"--gpu-metrics-devices\b", ("--gpu-metrics-devices=cuda-visible", "--gpu-metrics-frequency=20000")),
               (r"--gpu-metrics-device\b", ("--gpu-metrics-device=all", "--gpu-metrics-frequency=20000")))
# The option changes that promise the same output bits of af3 on one card, and why. Each one holds when the run bucket
# is a multiple of 16. Any other change, such as the BF16 diffusion cache against float32, and any change of boltz2,
# promises nothing, and the run only reports the comparison. The offload's promise also rests on the bits of its template
# output product in bands, which its band tests showed on the H100 only, in bands of 128 rows. On another card the rule
# still promises them, so a difference there ends as bits_differ (exit 6): the banded product rounds differently there.
OFFLOAD_BITS = ("the bands of the pair in host memory keep the bits of the fixed-tile product "
                "(benchmarks/run/official_model.py:21-26), and its template output product in bands of 128 rows keeps "
                "them where the band tests pass, the H100 (src/models/af3/templates.py:306-310)")
# Today's launch against the default of src/ops/triangle.py: the order and the key mask's layout change no value.
ATTENTION_BITS = ("the launch order and the key mask's layout of triangle attention change no value "
                  "(src/kernels/flash_attention.py:87-89, src/ops/triangle.py:31-37)")
SAME_BITS_OPTIONS = {
    "offload": "; ".join((OFFLOAD_BITS, "the pair in ordinary host memory changes no number "
                          "(benchmarks/run/fold_target.py:21-22)", "the logits in host memory give the samples of "
                          "store mode with the pair in host memory (tests/core/models/af3/test_host_logits.py:247)",
                          "the MSA in host memory comes back bit for bit (src/runtime/host_grid.py:48)",
                          "operand b in host memory runs each tile of triangle multiplication through the band's kernel "
                          "calls, which promises the band's bits (src/runtime/pair_stream.py:27-33)",
                          "the template sum in host memory starts from stored zeros and comes back bit for bit "
                          "(src/runtime/host_grid.py:48)")),
    "chain": OFFLOAD_BITS,
    "sampler_bands": OFFLOAD_BITS,
    "prefetch_depth": "every prefetch depth keeps the bands and their order (src/runtime/residency.py:83-84)",
    "mode": "recompute mode's bands give store mode's bits on the Triton contraction (benchmarks/run/fold_target.py:21-23)",
    **dict.fromkeys(("attention_kernel", "attention_batch_group", "attention_key_mask", "attention_kernel_scope"),
                    ATTENTION_BITS),
    "template_slots": ("template slots with the same bits give the same output through the same operations, and each "
                       "run of equal slots adds its output once for each slot, in slot order "
                       "(src/models/af3/templates.py:234-276,295-300)"),
}
# The flat atom lists of af3's atom modules, the default first: a copy of src/models/af3/features.py's ATOM_LAYOUTS, as
# the front imports no torch
ATOM_LAYOUTS = ("padded", "packed")
TRACE = "memory_history.pickle"   # --memory-history: the trace of one phase, whose name tags the reader's files
TRACE_PHASES = ("trunk", "diffusion", "confidence")   # the phases of --memory-history-phase, trunk by default
SAVE_OUTPUTS = "save_outputs=true"   # the option of a run that keeps its arrays, which collect.py keeps apart
# The settings that two runs of one comparison must share
SAME_INPUT = ("model", "samples", "trunk_passes", "steps", "seed", "precision", "kernels", "weights")


def load(key):
    spec = importlib.util.spec_from_file_location(f"streamfold_run_{key}", REPO / SCRIPTS[key])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if str(REPO) not in sys.path:   # the rules import src.runtime.offload_list, and the names src.kernels.constants
    sys.path.insert(0, str(REPO))
record = load("record")
attention = load("attention_kernel")   # the names of --attention-kernel; it imports no torch
from src.runtime import offload_list  # noqa: E402  (after the path; it imports the standard library only)


def load_rules(model):
    """The offload rules of ``model`` (RULES_FILES), loaded by path."""
    spec = importlib.util.spec_from_file_location(f"streamfold_run_{model}_rules", REPO / RULES_FILES[model])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RULES


RULES = {model: load_rules(model) for model in RULES_FILES}


class Refused(Exception):
    """A run that the command declines before any driver starts."""


def build_parser():
    parser = argparse.ArgumentParser(prog="streamfold run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(INPUT_FILES), required=True)
    parser.add_argument("--mode", choices=("store", "recompute"), required=True)
    offload_list.add_arguments(parser, RULES["af3"])   # every flag; the rules of --model check them (offload_of)
    parser.add_argument("--diffusion-cache", choices=("float32", "bf16"), default="float32")
    parser.add_argument("--template-slots", choices=("each", "once"), default="each",
                        help="af3: once embeds each run of equal template slots once, with the bits of each")
    parser.add_argument("--memory-history", action="store_true",
                        help="af3: trace one phase's allocations and list the live blocks at its peak")
    parser.add_argument("--memory-history-phase", choices=TRACE_PHASES,
                        help="the phase that --memory-history traces (default: trunk)")
    parser.add_argument("--attention-kernel", default=attention.DEFAULT,
                        help=f"triangle attention's flash kernel: {attention.NAMES}")
    parser.add_argument("--attention-tile", default=attention.tiles()[0],
                        help=f"af3: triangle attention's flash tile: {' or '.join(attention.tiles())}")
    parser.add_argument("--atom-layout", choices=ATOM_LAYOUTS, default=ATOM_LAYOUTS[0],
                        help="af3: the flat atom list of the atom modules: padded, as official AF3, or packed, the "
                        "real atoms")
    parser.add_argument("--input", type=Path, required=True, help="a prepared folder, or a batch file")
    parser.add_argument("--crop", type=int, help="the prepared crop of N tokens of the --input folder")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--passes", type=int, default=4, help="trunk passes, one more than the recycles")
    parser.add_argument("--steps", type=int, default=200, help="at least 2 for boltz2; otherwise at least 1")
    parser.add_argument("--seed", type=int, help="boltz2 only: the seed of its draws (default 1)")
    parser.add_argument("--warmup", type=int, choices=(0, 1), default=1,
                        help="1 runs a cold forward before the timed ones; 0 times the cold forward alone")
    parser.add_argument("--repeats", type=int, default=1, help="the timed warm forwards")
    parser.add_argument("--allocator", choices=sorted(ALLOCATORS), default="expandable")
    parser.add_argument("--weights", help="the weights file, or random (default: $STREAMFOLD_AF3_WEIGHTS or "
                        "$STREAMFOLD_BOLTZ2_WEIGHTS)")
    parser.add_argument("--save-outputs", action="store_true", help="keep the timed forward's arrays")
    parser.add_argument("--same-bits-as", type=Path, metavar="RUN", help="compare the arrays with this run's")
    parser.add_argument("--keep-outputs", action="store_true", help="keep the arrays after --same-bits-as")
    parser.add_argument("--profile", choices=("nsys", "ncu"))
    parser.add_argument("--kernel-filter", metavar="REGEX", help="ncu: the kernels to profile, by name")
    parser.add_argument("--launch-count", type=int, default=100, help="ncu: the launches to profile")
    parser.add_argument("--nvtx-range", metavar="RANGE", help=f"ncu: the NVTX range to profile (default {NCU_RANGE})")
    parser.add_argument("--ncu-set", choices=sorted(NCU_SETS), help="ncu: the sections and metrics to read in place of "
                        "the default metrics")
    parser.add_argument("--graph-trace", choices=("node", "graph"),
                        help=f"nsys: trace each kernel of a CUDA graph, or each graph (default {GRAPH_TRACE})")
    parser.add_argument("--gpu-metrics", action="store_true", help="nsys: sample the card's SM and engine shares")
    parser.add_argument("--tool", help="the profiler's path (default: nsys or ncu on PATH)")
    parser.add_argument("--timeout", type=float, help="seconds before the run ends as a time limit")
    parser.add_argument("--skip-above", type=int, metavar="N", help="record a skip when the input has more tokens")
    parser.add_argument("--search", choices=("probe", "check"), help="the length search's kind of run")
    parser.add_argument("--repeat", type=int, help="the repeat of this run in its job")
    parser.add_argument("--order", type=int, help="the order of this run in its job")
    parser.add_argument("--out", type=Path, required=True, help="the run's folder")
    parser.add_argument("--dry-run", action="store_true", help="print the driver's command and run nothing")
    return parser


def check_arguments(parser, args):
    if args.passes < 1 or args.samples < 1 or args.steps < 1 or args.repeats < 1:
        parser.error("--passes, --samples, --steps and --repeats are 1 or more")
    if args.model == "boltz2" and args.steps < 2:
        parser.error("--steps must be at least 2 for boltz2")
    if args.memory_history_phase and not args.memory_history:
        parser.error("--memory-history-phase belongs to --memory-history")
    if args.kernel_filter and args.profile != "ncu":
        parser.error("--kernel-filter belongs to --profile ncu")
    if args.profile == "ncu" and not args.kernel_filter:
        parser.error("--profile ncu needs --kernel-filter, as ncu replays each kernel it profiles")
    if (args.nvtx_range or args.ncu_set) and args.profile != "ncu":
        parser.error("--nvtx-range and --ncu-set belong to --profile ncu")
    if (args.graph_trace or args.gpu_metrics) and args.profile != "nsys":
        parser.error("--graph-trace and --gpu-metrics belong to --profile nsys")
    if args.keep_outputs and not args.same_bits_as:
        parser.error("--keep-outputs belongs to --same-bits-as")
    if (args.out / record.RECORD).exists():
        parser.error(f"{args.out} holds a record already: a record stands for one run")


def trace_phase(args):
    """The phase that ``--memory-history`` traces."""
    return args.memory_history_phase or TRACE_PHASES[0]


def offload_of(args):
    """The checked offload list of ``--offload`` and its settings for ``--model`` (offload_list.from_args). Raises
    Refused, with the rule's message, for a list or a setting that the model's rules refuse."""
    try:
        return offload_list.from_args(args, RULES[args.model], mode=args.mode)
    except offload_list.OffloadError as exc:
        raise Refused(f"{args.model}: {exc}") from None


def configuration_id(model, mode, offload):
    """The run ID of a configuration (offload_list.run_id): ``S``, ``S-recompute``,
    ``S-offload-pair-diffusion-confidence`` and so on, with ``Boltz2-`` before a Boltz-2 ID."""
    return offload_list.run_id(PREFIX[model], mode, offload)


def resolve_input(args):
    """The batch file of ``--model`` and the input group of the record. Raises Refused for a missing file."""
    source = args.input
    if source.is_file():
        if args.crop is not None:
            raise Refused(f"--crop takes a prepared folder, and {source} is a file")
        return source, record.input_group(source, args.model)
    folder = source if args.crop is None else source / "crops" / f"n{args.crop}"
    if not folder.is_dir():
        raise Refused(f"no prepared {'crop ' + str(args.crop) + ' in ' if args.crop is not None else 'input '}"
                      f"{source}: run benchmarks/inputs/prepare_inputs.sh for it first")
    batch = folder / INPUT_FILES[args.model]
    if not batch.is_file():
        raise Refused(f"{folder} holds no {INPUT_FILES[args.model]} for --model {args.model}")
    return batch, {**record.input_group(folder, args.model, crop=args.crop), "batch_file": str(batch)}


def weights_of(args):
    chosen = args.weights or os.environ.get(WEIGHTS[args.model])
    if not chosen:
        raise Refused(f"name the weights: --weights FILE, --weights random, or ${WEIGHTS[args.model]}")
    if chosen != "random" and not Path(chosen).is_file():
        raise Refused(f"no weights file {chosen}")
    return chosen


def refuse_unsupported(args):
    """Raise Refused for an option that the driver of ``--model`` cannot run (the module docstring)."""
    try:
        attention.batch_group(args.attention_kernel)
        attention.check_tile(args.attention_tile)
    except ValueError as exc:
        raise Refused(str(exc)) from None
    if args.attention_tile != attention.tiles()[0] and args.model != "af3":
        raise Refused(f"--attention-tile {args.attention_tile}: the {args.model} driver takes no flash tile")
    if args.atom_layout != ATOM_LAYOUTS[0] and args.model != "af3":
        raise Refused(f"--atom-layout {args.atom_layout}: the {args.model} driver takes no atom layout")
    if args.warmup == 0 and args.repeats > 1:
        raise Refused("--repeats above 1 needs --warmup 1: without it the first timed forward is the cold one")
    if args.model == "boltz2":
        if args.diffusion_cache != "float32":   # a cache would change the port's numbers, a port change of its own
            raise Refused("--diffusion-cache bf16: the Boltz-2 port has no BF16 cache")
    elif args.seed is not None:
        raise Refused("--seed: official_model.py takes no seed")
    offload_of(args)   # the rules of the driver's own parser (offload_list.parse), before it starts
    if args.template_slots != "each" and args.model != "af3":
        raise Refused(f"--template-slots {args.template_slots}: the {args.model} driver embeds every template slot")
    if args.memory_history and args.model != "af3":
        raise Refused(f"--memory-history: the {args.model} driver records no allocator trace")
    if args.memory_history and args.profile:
        raise Refused("--memory-history with --profile: the trace and the profiler each change the run")


def tool_text(cmd):
    """What ``cmd`` prints on both streams, or an empty string when it cannot run."""
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout + done.stderr


def gpu_metrics_words(tool):
    """The GPU metrics options of this nsys, by the spelling of its help (:data:`GPU_METRICS`). Raises Refused when
    the help names neither spelling."""
    text = tool_text([tool, "profile", "--help"])
    for pattern, words in GPU_METRICS:
        if re.search(pattern, text):
            return list(words)
    raise Refused(f"--gpu-metrics: the help of {tool} profile names no GPU metrics option")


def check_ncu_set(tool, name):
    """Raise Refused unless this ncu lists each section and metric of the set ``name`` for :data:`NCU_CHIP`.
    ``--query-metrics`` lists base names, so a metric's rollup, such as ``.avg``, is cut before the match."""
    chosen = NCU_SETS[name]
    metrics = {line.split()[0] for line in tool_text([tool, "--query-metrics", "--chip", NCU_CHIP]).splitlines()
               if line.split()}
    sections = {line.split()[0] for line in tool_text([tool, "--list-sections"]).splitlines() if line.split()}
    missing = [m for m in chosen["metrics"] if m.split(".")[0] not in metrics]
    missing += [f"section {s}" for s in chosen["sections"] if s not in sections]
    if missing:
        raise Refused(f"--ncu-set {name}: {tool} lists no {', '.join(missing)} for the chip {NCU_CHIP}")


def profile_settings(args, gpu_metrics):
    """The record's ``run.profile_settings``: the options of the profiler that this run passes, or None."""
    if args.profile == "nsys":
        return {"graph_trace": args.graph_trace or GRAPH_TRACE, "gpu_metrics": " ".join(gpu_metrics) or None}
    if args.profile == "ncu":
        return {"nvtx_range": args.nvtx_range or NCU_RANGE, "ncu_set": args.ncu_set,
                "kernel_filter": args.kernel_filter, "launch_count": args.launch_count}
    return None


def driver_command(args, batch, weights, out, *, gpu_metrics=()):
    """The driver's argument list and the variables that its environment adds. ``gpu_metrics`` holds the nsys
    options of ``--gpu-metrics`` (:func:`gpu_metrics_words`)."""
    offload = offload_of(args)
    status = str(out / "status.json")
    env = {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATORS[args.allocator], "PYTHONPATH": str(REPO)}
    if args.warmup:   # the cold forward starts with empty compile caches of its own
        env.update(TRITON_CACHE_DIR=str(out / "cache" / "triton"), CUDA_CACHE_PATH=str(out / "cache" / "cuda"))
    cmd = [sys.executable, str(REPO / SCRIPTS[args.model]), "--batch", str(batch), "--mode", args.mode,
           "--recycles", str(args.passes - 1), "--steps", str(args.steps), "--samples", str(args.samples),
           "--status-json", status]
    if weights != "random":
        cmd += ["--weights", weights]
    if args.warmup == 0:
        cmd.append("--no-warmup")
    if args.model == "af3":
        cmd += ["--kernels", "triton", "--band", "128", "--cuda-graph"]
        if args.mode == "recompute" or "trunk" in offload.phases("pair"):
            cmd += ["--trimul-band", str(TRIMUL_BAND)]
        if args.diffusion_cache != "float32":
            cmd += ["--diffusion-cache", args.diffusion_cache]
        if args.template_slots != "each":
            cmd += ["--template-slots", args.template_slots]
        if args.memory_history:
            cmd += ["--memory-history", str(out / TRACE), "--memory-history-phase", trace_phase(args)]
        if args.profile:   # the phase ranges; boltz2's driver opens them in its capture forward itself
            env["SF_NVTX_PHASES"] = "1"
            env["SF_NVTX_MARKS"] = "1"   # the ranges of the denoiser calls and of a block's tracks (nvtx_marks.py)
    else:
        cmd += ["--precision", "native", "--seed", str(1 if args.seed is None else args.seed), "--device", "cuda"]
    if args.repeats > 1:
        env["SF_TIMED_FORWARDS"] = str(args.repeats)
    if args.profile:
        env["SF_NSYS_CAPTURE"] = "1"
    if args.attention_kernel != attention.DEFAULT:
        cmd += ["--attention-kernel", args.attention_kernel]
    if args.attention_tile != attention.tiles()[0]:
        cmd += ["--attention-tile", args.attention_tile]
    if args.atom_layout != ATOM_LAYOUTS[0]:
        cmd += ["--atom-layout", args.atom_layout]
    if args.save_outputs or args.same_bits_as:
        cmd += ["--save-outputs", str(out / "outputs.npz")]
    if offload.flags() != ["--offload", offload_list.NONE]:   # the list and its settings, as one word each
        cmd += offload.flags()
    if args.profile == "nsys":
        cmd = [args.tool, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
               f"--cuda-graph-trace={args.graph_trace or GRAPH_TRACE}", *gpu_metrics,
               "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--force-overwrite=true",
               "-o", str(out / "profile"), *cmd]
    elif args.profile == "ncu":
        env["TMPDIR"] = str(out / "tmp")
        counters = ["--metrics", ",".join(NCU_METRICS)]
        if args.ncu_set:
            chosen = NCU_SETS[args.ncu_set]
            counters = [*(word for section in chosen["sections"] for word in ("--section", section)),
                        "--metrics", ",".join(chosen["metrics"]), "--cache-control", "none", "--clock-control", "none"]
        cmd = [args.tool, "--profile-from-start", "off", "--nvtx", "--nvtx-include", args.nvtx_range or NCU_RANGE,
               "--kernel-name", f"regex:{args.kernel_filter}", "--launch-count", str(args.launch_count),
               *counters, "--export", str(out / "profile"), "--force-overwrite", *cmd]
    return cmd, env


def layout_fields(name):
    """The fields of a configuration that name the atom layout ``name``: none for the padded default, so a padded
    configuration stays that of the records from before the switch."""
    return {} if name == ATOM_LAYOUTS[0] else {"atom_layout": name}


def configuration(args, weights):
    offload = offload_of(args)
    options = [f"diffusion_cache={args.diffusion_cache}"] if args.diffusion_cache != "float32" else []
    if args.attention_kernel != attention.DEFAULT:   # options hold the name, and collect.py's columns its launch
        options += [f"attention_kernel={args.attention_kernel}", f"attention_kernel_scope={attention.SCOPE}"]
    options += [f"{k}={v}" for k, v in attention.tile_fields(args.attention_tile).items()]   # none for the default
    options += [f"{k}={v}" for k, v in layout_fields(args.atom_layout).items()]   # none for the padded default
    # the switch as the records from before the list name it: 1 in bands, 0 whole
    template = None if args.template_output is None else int(args.template_output == "bands")
    if template is not None:
        options.append(f"template_output_in_bands={template}")
    if args.template_slots != "each":
        options.append(f"template_slots={args.template_slots}")
    if args.memory_history:   # the traced phase's seconds hold the trace's cost
        options.append(f"memory_history={trace_phase(args)}")
    if args.save_outputs or args.same_bits_as:   # the kept arrays can raise af3's confidence peak (official_model.py)
        options.append(SAVE_OUTPUTS)
    return {"program": "ours", "model": args.model, "configuration": configuration_id(args.model, args.mode, offload),
            "mode": args.mode, "offload": offload.text, "chain": offload.chain, "sampler_bands": offload.sampler_bands,
            "prefetch_depth": offload.prefetch, "options": ";".join(options),
            "diffusion_cache": args.diffusion_cache, **attention.fields(args.attention_kernel),
            **attention.tile_fields(args.attention_tile), **layout_fields(args.atom_layout),
            "template_output_in_bands": template,
            "template_slots": args.template_slots if args.model == "af3" else None,
            "samples": args.samples, "trunk_passes": args.passes, "steps": args.steps,
            "seed": (1 if args.seed is None else args.seed) if args.model == "boltz2" else None,
            "precision": "official" if args.model == "af3" else "native", "kernels": "triton",
            "cuda_graph": args.model == "af3", "allocator": args.allocator, "xla_flags": None,
            "weights": "random" if weights == "random" else str(Path(weights).resolve()),
            "warmup": args.warmup, "repeats": args.repeats}


def bits_promise(reference, config, run_bucket):
    """Whether the change from ``reference``'s configuration to ``config`` promises the same bits, and why."""
    changed = sorted(k for k in set(reference) | set(config)
                     if k not in ("configuration", "options", "warmup", "repeats")
                     and reference.get(k) != config.get(k))
    if not changed:
        return True, "the same configuration"
    other = [k for k in changed if k not in SAME_BITS_OPTIONS or config.get("model") != "af3"]
    if other:
        return False, f"{', '.join(other)} changed, and no rule promises the same bits"
    if run_bucket is None or run_bucket % 16:
        return False, f"the rules hold at a run bucket that is a multiple of 16, not {run_bucket}"
    return True, "; ".join(sorted({SAME_BITS_OPTIONS[k] for k in changed}))


def first_of_pair(args):
    """The folder of the first run of this run's pair, which collect.py keys the pair by: the run's own folder with
    ``--save-outputs``, RUN with ``--same-bits-as RUN``, else None. measure_all.sh gives both variants of a pair this
    folder, also when they run two lists. The raw string, as the collector compares the records' strings only."""
    if args.same_bits_as:
        return str(args.same_bits_as)
    return str(args.out) if args.save_outputs else None


def check_reference(args, config, inputs, identity):
    """The reference run of ``--same-bits-as``, after the checks that make the comparison mean something."""
    ref_path = args.same_bits_as / record.RECORD
    if not ref_path.is_file() or not (args.same_bits_as / "outputs.npz").is_file():
        raise Refused(f"--same-bits-as {args.same_bits_as} holds no record and outputs.npz")
    reference = record.read(ref_path)
    if reference["outcome"].get("status") not in record.WITH_VALUES:
        raise Refused(f"--same-bits-as {args.same_bits_as} did not fit")
    differ = [k for k in SAME_INPUT if reference["configuration"].get(k) != config.get(k)]
    if reference["input"].get("batch_file") != inputs.get("batch_file"):
        differ.append("input")
    if differ:
        raise Refused(f"--same-bits-as {args.same_bits_as} differs in {', '.join(differ)}")
    ours = (identity.get("gpu_uuid"), identity.get("pci_bus"))
    theirs = (reference["provenance"].get("gpu_uuid"), reference["provenance"].get("pci_bus"))
    if None in ours or None in theirs or ours != theirs:
        raise Refused(f"--same-bits-as needs one known card on both sides: {theirs} there, {ours} here")
    return reference


def compare(args, rec, reference):
    """Compare the arrays with the reference's, add the same-bits values, and set ``bits_differ`` where the bits
    rule promises the same bits and they differ."""
    keys, rows, identical, worst, worst_key = load("compare_outputs").compare(
        args.same_bits_as / "outputs.npz", args.out / "outputs.npz")
    ref_id = reference["run"].get("run_id")
    scope = f"against {args.same_bits_as}"
    rec["values"] += [
        record.value("same_bits", "identical_arrays", identical, "arrays", record.SAME_BITS, scope=scope,
                     reference_run_id=ref_id),
        record.value("same_bits", "arrays", len(keys), "arrays", record.SAME_BITS, scope=scope,
                     reference_run_id=ref_id),
        record.value("same_bits", "max_abs_diff", worst, "1", record.SAME_BITS, scope=f"{scope}, in {worst_key}",
                     reference_run_id=ref_id)]
    promise, why = bits_promise(reference["configuration"], rec["configuration"], rec["input"].get("run_bucket"))
    rec["outcome"].update(bits_promise=promise, bits_rule=why,
                          differing_arrays=[r["array"] for r in rows if r["status"] != "identical"])
    if promise and identical != len(keys):
        rec["outcome"].update(status="bits_differ", failure_class="bits_differ",
                              failure_line=f"{len(keys) - identical} of {len(keys)} arrays differ where {why}")
    if not args.keep_outputs:
        (args.out / "outputs.npz").unlink()


def package_versions():
    from importlib import metadata

    try:
        torch = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch = None
    cuda = torch.split("+cu", 1)[1] if torch and "+cu" in torch else None
    return {"torch": torch, "cuda": cuda}


def read_trace(out, phase):
    """Run ``trace_to_curve.py --peak-frames`` on OUT's trace of ``phase``. Returns the record's ``run.trace``: the
    pickle, the reader, its files that exist, its log and its exit code. A run that wrote no pickle runs no
    reader."""
    trace = {"phase": phase, "pickle": None, "reader": SCRIPTS["trace_to_curve"], "files": [], "log": None,
             "exit_code": None}
    if not (out / TRACE).is_file():
        return trace
    log = out / "trace.log"
    with open(log, "w") as handle:
        done = subprocess.run([sys.executable, str(REPO / SCRIPTS["trace_to_curve"]), str(out / TRACE), "--out-dir",
                               str(out), "--tag", phase, "--peak-frames"], stdout=handle, stderr=subprocess.STDOUT)
    names = (f"curve_{phase}.csv.gz", f"phases_{phase}.json", f"peak_frames_{phase}.json")
    trace.update(pickle=TRACE, files=[name for name in names if (out / name).is_file()], log=log.name,
                 exit_code=done.returncode)
    print(f"trace reader: exit {done.returncode}, {', '.join(trace['files']) or 'no files'} (log {log})")
    return trace


def finish(rec, out):
    record.write(rec, out)
    print(f"record {out / record.RECORD}: {rec['outcome']['status']}"
          + (f" ({rec['outcome'].get('failure_line')})" if rec["outcome"]["status"] != "fit" else ""))
    return record.exit_code(rec)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    check_arguments(parser, args)
    run = {"runner": "streamfold run", "driver": SCRIPTS[args.model], "search": args.search, "repeat": args.repeat,
           "order_in_job": args.order, "pair_first": first_of_pair(args)}
    groups = {"run": run, "configuration": {"program": "ours", "model": args.model, "mode": args.mode},
              "input": {"input": str(args.input), "crop": args.crop}}
    try:
        refuse_unsupported(args)
        batch, groups["input"] = resolve_input(args)
        weights = weights_of(args)
        groups["configuration"] = config = configuration(args, weights)
        if args.profile:
            args.tool = args.tool or shutil.which(args.profile)
            if not args.tool or not Path(args.tool).exists():
                raise Refused(f"--profile {args.profile}: the tool is not installed or not on PATH")
            print(f"profiler {args.tool} ({record.tool_version(args.tool)})", file=sys.stderr)
        gpu_metrics = gpu_metrics_words(args.tool) if args.gpu_metrics else []
        if args.ncu_set:
            check_ncu_set(args.tool, args.ncu_set)
        tokens = groups["input"].get("tokens")
        if args.skip_above is not None and tokens is None:
            raise Refused(f"--skip-above: {args.input} names no token count in a manifest")
        if args.skip_above is not None and tokens > args.skip_above:
            if args.dry_run:
                print(f"skip: {groups['input']['input']} holds {tokens} tokens, above {args.skip_above}")
                return 0
            rec = record.refusal(f"{tokens} tokens, above --skip-above {args.skip_above}", groups)
            rec["outcome"].update(status="skipped", failure_class=None, failure_phase=None)
            return finish(rec, args.out)
        cmd, env_add = driver_command(args, batch, weights, args.out, gpu_metrics=gpu_metrics)
        if args.dry_run:
            print(" ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env_add.items())) + " " + shlex.join(cmd))
            return 0
        if not record.cuda_visible():   # a login node has no GPU
            raise Refused(record.NO_CUDA)
        reference = None
        if args.same_bits_as:
            reference = check_reference(args, config, groups["input"], record.card_identity())
    except Refused as exc:
        if args.dry_run:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return record.EXIT_CODES["refused"]
        return finish(record.refusal(str(exc), groups), args.out)

    env = {k: v for k, v in os.environ.items() if k not in ALLOCATOR_VARIABLES}
    env.update(env_add)
    if "TMPDIR" in env_add:
        Path(env_add["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    groups["provenance"] = package_versions()
    run["report"] = f"profile.{args.profile}-rep" if args.profile else None
    run["profile_settings"] = profile_settings(args, gpu_metrics)
    rec = record.measure(cmd, fmt=FORMATS[args.model], out=args.out, env=env, timeout=args.timeout,
                         profiled=args.profile or "none", tool=args.tool, groups=groups,
                         cache=env.get("TRITON_CACHE_DIR") if args.warmup else None)
    if reference is not None and rec["outcome"]["status"] == "fit":
        compare(args, rec, reference)
    if args.memory_history:
        rec["run"]["trace"] = read_trace(args.out, trace_phase(args))
    return finish(rec, args.out)


if __name__ == "__main__":
    sys.exit(main())
