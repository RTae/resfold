"""Time one AF3 forward phase by phase, with an optional warm-up.

Each phase synchronizes at its boundaries and resets its allocated and reserved peaks.
The first forward includes compilation and graph capture; timed forwards use the same draws.
Saving outputs retains the distogram through confidence and can increase that phase's peak.
Allocator traces and event/profiler forwards are separate evidence from unprofiled timing.

See README.md for inputs, execution options and measurement protocols.
"""

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

# Set the allocator before torch loads.
if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import pickle
import re
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import attention_kernel
import memory_marks
import numpy as np
import nvtx_marks
import torch
from gate_status import (
    EXIT_MEMORY,
    EXIT_NONFINITE,
    ceiling_rules,
    classify,
    commit,
    gib_or_none,
    memory_stats_or_none,
    pool_summary,
    refuse,
    write_status,
)

from src.models.af3 import (
    OfficialAF3Config,
    PrecisionPolicy,
    load_official_params,
    random_official_params,
    templates,
)
from src.models.af3.buckets import crop_outputs, pad_inputs, run_bucket
from src.models.af3.features import ATOM_LAYOUTS, batch_from_arrays
from src.models.af3.model import Model
from src.models.af3.modes import ModeError, add_mode_arguments, auto_table, mode_request, resolve_on_device
from src.models.af3.residency import (
    residency_from_offload,
    run_keywords,
    template_output_in_bands,
    with_decision,
)
from src.models.af3.trunk import TEMPLATE_SLOTS
from src.runtime.allocator import allocator_in_effect
from src.runtime.memory import close_pair, restore_pair
from src.runtime.modes import device_memory_gib
from src.runtime.offload_events import Recorder, get_recorder, set_recorder
from src.runtime.policy import FastPolicy


def load_batch(path):
    import zstandard

    with zstandard.open(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("format_version") != 1:
        raise ValueError(f"unsupported batch cache format in {path}")
    return payload


def padded_batch(arrays, exact_bucket=False):
    """``(arrays, bucket, run, draws)``: the batch ``arrays`` padded to the bucket that StreamFold runs
    (:func:`src.models.af3.buckets.run_bucket`), its input bucket, the run bucket and the sampling keys of the run.
    A padded run draws the input bucket's noise (``draw_tokens``), so the real tokens get the unpadded run's
    numbers. Both drivers decide the mode at ``run`` and crop the outputs back to ``bucket``. ``exact_bucket``
    keeps the input bucket."""
    bucket = int(np.asarray(arrays["seq_mask"]).shape[0])
    run = bucket if exact_bucket else run_bucket(bucket)
    draws = {"draw_tokens": bucket} if run != bucket else {}
    return pad_inputs(arrays, bucket, run), bucket, run, draws


def token_count(arrays):
    """The token count of the batch ``arrays`` without the bucket's padding: its ``seq_length``, which the confidence
    scores read too (``src/models/af3/model.py:506``). None for a batch without one."""
    return int(np.asarray(arrays["seq_length"])) if "seq_length" in arrays else None


def slot_runs(arrays):
    """The lengths of the runs of equal template slots of the batch ``arrays`` (``templates.template_slot_runs``), in
    the dtypes that the model gets them. None for a batch without template slots."""
    if not all(key in arrays for key in templates.TEMPLATE_SLOT_KEYS):
        return None
    slots = batch_from_arrays({key: arrays[key] for key in templates.TEMPLATE_SLOT_KEYS})
    return templates.template_slot_runs(*(slots[key] for key in templates.TEMPLATE_SLOT_KEYS))


def flatten(tree, prefix=""):
    """``{'a': {'b': t}}`` as ``{'a/b': array}``. BF16 becomes float32, as the official runner casts it."""
    out = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}/"))
            continue
        tensor = torch.as_tensor(value).detach()
        if tensor.dtype in (torch.bfloat16, torch.float16):
            tensor = tensor.to(torch.float32)
        out[name] = tensor.cpu().numpy()
    return out


def output_arrays(output, run, bucket, identifier):
    """The host arrays of ``output``, the tree of ``Model.__call__``: flattened (:func:`flatten`), cut back from the run
    bucket ``run`` to the input bucket ``bucket``, and the weights' ``identifier`` as ``__identifier__``. Both drivers
    write these arrays (:func:`save_outputs`)."""
    arrays = crop_outputs(flatten(output), run, bucket)  # write_mmcif.py reads the input bucket
    arrays["__identifier__"] = np.frombuffer(identifier or b"", dtype=np.uint8)
    return arrays


def save_outputs(path, arrays):
    """Write ``arrays`` to the ``.npz`` at ``path`` through a temporary file, so a partial file never takes its name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def dump_history(path, base, phase_marks=None):
    """Dump the recorded allocator trace with the reserved and allocated bytes at recording start.

    ``phase_marks`` (``history_record``) goes in as ``streamfold_history_phases`` when given.
    """
    try:
        snapshot = torch.cuda.memory._snapshot()
        snapshot["streamfold_history_base"] = base
        if phase_marks is not None:
            snapshot["streamfold_history_phases"] = phase_marks
        with open(path, "wb") as handle:
            pickle.dump(snapshot, handle)
        print(f"memory history: {path}")
    except Exception as exc:  # the dump must not turn a fit into a failure
        print(f"memory history not written: {exc}")
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)


def device_name():
    """The GPU's name, or None when a failed CUDA context refuses the read."""
    try:
        return torch.cuda.get_device_name()
    except Exception:
        return None


def unix_us():
    """Unix time in microseconds, the clock of the allocator trace's ``time_us``.

    c10 maps its cycle counter to nanoseconds since the Unix epoch (``c10/util/ApproximateClock.h:123-124``
    in the installed torch), and its ``measurePair`` reads ``std::chrono::system_clock``, the clock
    ``time.time_ns()`` reads. The snapshot stores that time in microseconds.
    """
    return time.time_ns() // 1000


def switch_on(environ, name):
    """A switch of the speed gate that is 1 or unset: True for 1, False when unset. Raises ValueError otherwise."""
    text = environ.get(name)
    if text is not None and text != "1":
        raise ValueError(f"{name} is 1 or unset, not {text!r}")
    return text == "1"


def read_switches(environ):
    """The speed gate's switches from ``environ`` (the docstring's "Switches"). Raises ValueError for a bad value."""
    text = environ.get("SF_TIMED_FORWARDS")
    if text is not None and not re.fullmatch(r"[1-9][0-9]*", text):
        raise ValueError(f"SF_TIMED_FORWARDS is a whole number of 1 or more, not {text!r}")
    return SimpleNamespace(timed_forwards=1 if text is None else int(text), timed_set=text is not None,
                           offload_events=switch_on(environ, "SF_OFFLOAD_EVENTS"),
                           nvtx_phases=switch_on(environ, "SF_NVTX_PHASES"),
                           nvtx_marks=switch_on(environ, "SF_NVTX_MARKS"),
                           nsys_capture=switch_on(environ, "SF_NSYS_CAPTURE"))


# The variables of the prefetch depth and of the template module's output product, which --prefetch and
# --template-output replace (decision 16 a), and the flag of each. An old job line that sets one stops before the
# batch loads, so it never runs with the flag's default.
OLD_VARIABLES = (("SF_PREFETCH_DEPTH", "--prefetch"),   # old spelling, kept for the check across the rename
                 ("SF_TEMPLATE_OUTPUT_IN_BANDS", "--template-output"))   # old spelling, kept for the check across the rename


def refuse_old_variables(environ):
    """Raises ValueError, whose message names the flag, when ``environ`` holds a variable of :data:`OLD_VARIABLES`,
    with any value. ``fold_target.py`` calls it too."""
    for name, flag in OLD_VARIABLES:
        if name in environ:
            raise ValueError(f"{name} is no longer read: pass {flag} beside --offload, and unset {name}")


NVTX_PHASES = False   # SF_NVTX_PHASES: main sets it from the switches


class Phases:
    def __init__(self):
        self.rows = []
        self.name = None
        self.label = ""   # the failure stage's prefix, such as "warmup "
        self.pools = {}
        # With --memory-history-phase all: one dict per phase, its start and stop on the trace's clock.
        self.marks = None
        # With --memory-history-phase confidence: the stage marks of the traced phase (memory_marks.py).
        self.stage_marks = None

    def start(self, name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        recorder = get_recorder()
        if recorder is not None:  # SF_OFFLOAD_EVENTS: the copy and wait events of this phase
            recorder.phase(name)
        if NVTX_PHASES:
            torch.cuda.nvtx.range_push(f"sf::phase:{name}")
        self.name, self.t0 = name, time.perf_counter()
        if self.marks is not None:
            # Read after the synchronize, so every allocation counted here is in the trace before this time.
            self.marks.append({"phase": name, "start_us": unix_us(),
                               "start_allocations": torch.cuda.memory_stats().get("allocation.all.allocated", 0),
                               "stop_us": None})

    def stop(self):
        torch.cuda.synchronize()
        if NVTX_PHASES:
            torch.cuda.nvtx.range_pop()
        stop_us = unix_us()
        self.rows.append((self.name, time.perf_counter() - self.t0, torch.cuda.max_memory_allocated() / 2**30,
                          torch.cuda.max_memory_reserved() / 2**30))
        if self.marks is None:
            self.pools[self.name] = pool_summary()  # at the phase end, not at its peak
            return
        stats = torch.cuda.memory_stats()
        self.marks[-1].update(stop_us=stop_us, stop_allocations=stats.get("allocation.all.allocated", 0),
                              requested_peak_bytes=stats.get("requested_bytes.all.peak", 0),
                              allocated_peak_bytes=stats.get("allocated_bytes.all.peak", 0),
                              reserved_peak_bytes=stats.get("reserved_bytes.all.peak", 0))
        # pool_summary builds a snapshot of the whole trace so far. That takes host time between two phases,
        # which the timeline would show as a pause, so the whole-forward trace skips it.
        self.pools[self.name] = None


def start_history(args, phases, phase):
    """Start the trace when ``--memory-history-phase`` names ``phase``. The memory held before it is a base.

    ``trunk``, ``diffusion`` and ``confidence`` trace one phase only, so the trace stays small. ``all`` traces the
    whole forward from the trunk start, and ``main`` dumps it once the forward returns.
    """
    if not (args.memory_history and phases.record_history and args.memory_history_phase == phase):
        return None
    stats = torch.cuda.memory_stats()
    # The trace's alloc and free events carry requested sizes, so a replay of live bytes starts from
    # requested_bytes. The allocation count ties a phase boundary to a place in the trace.
    phases.history_base = {"reserved_bytes": torch.cuda.memory_reserved(),
                           "allocated_bytes": torch.cuda.memory_allocated(),
                           "requested_bytes": stats.get("requested_bytes.all.current", 0),
                           "allocations": stats.get("allocation.all.allocated", 0)}
    torch.cuda.memory._record_memory_history(max_entries=8_000_000 if phase == "all" else 2_000_000)
    return args.memory_history


def history_record(phases):
    """``streamfold_history_phases`` of a trace: the run's settings, the counters at the dump, and the phase marks
    of a whole-forward trace, None for a trace of one phase.

    A phase that failed keeps ``stop_us`` None. The end counters let ``trace_to_curve.py`` check that the
    trace holds every allocation and that its replay ends at the allocator's own byte count.
    """
    record = {"origin_us": phases.marks[0]["start_us"] if phases.marks else None,
              "marks": phases.marks, "stage_marks": phases.stage_marks,
              "config": getattr(phases, "history_config", None), "end": None}
    try:
        stats = torch.cuda.memory_stats()
        record["end"] = {"allocations": stats.get("allocation.all.allocated", 0),
                         "requested_bytes": stats.get("requested_bytes.all.current", 0),
                         "requested_peak_bytes": stats.get("requested_bytes.all.peak", 0)}
    except Exception as exc:  # a failed CUDA context can refuse a counter read, and the trace must still be dumped
        record["end_error"] = f"{type(exc).__name__}: {exc}"
    return record


def forward(model, batch, args, phases, mode_sampling, outputs=None, gathers=None):
    """One whole forward. ``mode_sampling`` holds the sampling keywords of the mode (``residency.run_keywords``), and
    the model adds those of its preset (``Model.sample_diffusion``).
    ``outputs``, a dict, receives the tree of ``Model.__call__``: the samples, the distogram, the confidence outputs
    and the scores. Without it the calls are the same and the distogram is dropped at once. ``gathers`` are the run's
    atom gathers of the packed layout (``Model.atom_gathers``), which the trunk and the sampler both read. The padded
    layout has none, and its calls pass none."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    atoms = {} if gathers is None else {"gathers": gathers}
    phases.start("trunk")
    start_history(args, phases, "all")  # the whole forward; main dumps it after the forward
    history = start_history(args, phases, "trunk")
    embeddings = model.run_trunk(batch, num_recycles=args.recycles, generator=generator, **atoms)
    if history:
        dump_history(history, phases.history_base, history_record(phases))
        phases.history_base = None   # dumped: a later failure must not write over it
    phases.stop()
    phases.start("diffusion")
    history = start_history(args, phases, "diffusion")
    samples = model.sample_diffusion(batch, embeddings, num_steps=args.steps, num_samples=args.samples,
                                     generator=generator, cuda_graph=args.cuda_graph,
                                     batch_samples=args.samples > 1, release_cache=not args.no_release_cache,
                                     **mode_sampling, **atoms)
    if history:
        dump_history(history, phases.history_base, history_record(phases))
        phases.history_base = None
    phases.stop()
    phases.start("confidence")
    history = start_history(args, phases, "confidence")
    if history:   # the stage marks of the traced phase, for the status and the trace
        phases.stage_marks = []
    with memory_marks.marks(phases.stage_marks):   # None marks nothing
        # A no-op unless pair:diffusion moved the pair to the host. A pinned pair item keeps it there.
        restore_pair(embeddings, "cuda")
        confidence = model.confidence_heads(batch, embeddings, samples["atom_positions"])
        if outputs is None:
            model.distogram_head(batch, embeddings)
            close_pair(embeddings)  # the distogram was the pair's last read
            model.confidence_scores(batch, confidence)
        else:   # --save-outputs: the same calls, and the tree of Model.__call__ (src/models/af3/model.py:560-562)
            outputs.update({"diffusion_samples": samples, "distogram": model.distogram_head(batch, embeddings),
                            **confidence})
            close_pair(embeddings)
            outputs.update(model.confidence_scores(batch, confidence))
    if history:
        dump_history(history, phases.history_base, history_record(phases))
        phases.history_base = None
    phases.stop()
    return samples


def first_forward_fields(phases, seconds):
    """The status keys of the first forward of the process (``--no-warmup`` runs none: None each)."""
    if seconds is None or not phases.rows:
        return dict(first_forward_s=None, first_forward_phase_seconds=None, first_forward_allocated_gib=None,
                    first_forward_reserved_gib=None)
    return dict(first_forward_s=seconds, first_forward_phase_seconds={r[0]: r[1] for r in phases.rows},
                first_forward_allocated_gib=max(r[2] for r in phases.rows),
                first_forward_reserved_gib=max(r[3] for r in phases.rows))


def build_parser():
    parser = argparse.ArgumentParser(description="Time the whole StreamFold forward on an official AlphaFold 3 "
                                     "batch, phase by phase, and report its peak memory.")
    parser.add_argument("--batch", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--kernels", choices=["triton", "torch", "reference"], default="triton")
    parser.add_argument("--attention-kernel", type=attention_kernel.argument, default=attention_kernel.DEFAULT,
                        help=f"triangle attention's flash kernel: {attention_kernel.NAMES}")
    parser.add_argument("--attention-tile", type=attention_kernel.tile_argument, default=attention_kernel.tiles()[0],
                        help=f"triangle attention's flash tile: {' or '.join(attention_kernel.tiles())}")
    parser.add_argument("--atom-layout", choices=ATOM_LAYOUTS, default=ATOM_LAYOUTS[0],
                        help="the flat atom list of the atom modules: padded, 24 slots per token as official AF3, "
                        "or packed, the real atoms")
    parser.add_argument("--recycles", type=int, default=2)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--band", type=int, default=128)
    add_mode_arguments(parser, default="store")
    parser.add_argument("--trimul-contraction", choices=("cublas", "triton"), default="triton",
                        help="triton sums in one order for every band, so its bands give the bits of one band")
    parser.add_argument("--template-slots", choices=TEMPLATE_SLOTS, default="each",
                        help="once embeds each run of equal template slots once, with the bits of each")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--no-tf32", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true", help="replay the denoiser call from a CUDA graph")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--exact-bucket", action="store_true",
                        help="run a bucket above 5120 at its own size, without the padding to a multiple of 128")
    parser.add_argument("--status-json", help="write the gates' status file here (gate_status.py)")
    parser.add_argument("--save-outputs", metavar="PATH",
                        help="write the first timed forward's outputs to this .npz, as fold_target.py writes them")
    parser.add_argument("--memory-history-phase", choices=("trunk", "diffusion", "confidence", "all"),
                        default="diffusion",
                        help="the timed phase that --memory-history traces, or all for the whole timed forward "
                        "with its phase boundaries (benchmarks/run/trace_to_curve.py reads it)")
    parser.add_argument("--memory-history", help="record the allocator trace of one timed phase and "
                        "dump it to this pickle")
    parser.add_argument("--no-release-cache", action="store_true",
                        help="do not empty the allocator cache in the diffusion phase, the control for the "
                        "cache-release saving")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    request = mode_request(args, parser)
    status_path = Path(args.status_json) if args.status_json else None
    if status_path:
        status_path.unlink(missing_ok=True)  # a file left by an earlier run must not stand for this one
    if args.attention_kernel != attention_kernel.DEFAULT and args.kernels != "triton":
        parser.error(f"--attention-kernel {args.attention_kernel} needs --kernels triton, whose flash kernel it orders")
    if args.attention_tile != attention_kernel.tiles()[0] and (args.kernels != "triton" or args.fp32):
        parser.error(f"--attention-tile {args.attention_tile} needs --kernels triton and 16-bit inputs, not --fp32")
    try:
        refuse_old_variables(os.environ)   # before CUDA starts: an old variable exits 2
        switches = read_switches(os.environ)  # before CUDA starts: a bad value exits 2
        # The residency of the offload list and its settings (src/models/af3/residency.py)
        residency = residency_from_offload(request.offload)
        kernel_fields = {**attention_kernel.apply(args.attention_kernel, args.kernels),
                         **attention_kernel.apply_tile(args.attention_tile, args.kernels)}
    except ValueError as exc:
        parser.error(str(exc))
    # Every status names the list and its settings: the depth, 1 without --prefetch, and the template output product.
    offload_fields = {"offload": request.offload.text, "chain": request.offload.chain,
                      "sampler_bands": request.offload.sampler_bands}
    depth_fields = {"prefetch_depth": residency.copy.prefetch_depth}
    template_bands = template_output_in_bands(residency)   # without the template phase the whole product runs: None
    if template_bands is not None:   # --template-output: the template functions read the switch when they run
        templates.TEMPLATE_OUTPUT_IN_BANDS = template_bands
    template_fields = {"template_output_in_bands": template_bands, "template_slots": args.template_slots}
    layout_fields = {"atom_layout": args.atom_layout}   # every status names the flat atom list, the default's too
    trunk_offload = residency.pinned("pair", "trunk")   # the trunk's band rings, which the events forward records
    global NVTX_PHASES
    NVTX_PHASES = switches.nvtx_phases
    if switches.nvtx_marks:   # the ranges stay for the whole process
        nvtx_marks.install()
    allocator = allocator_in_effect()  # after the unlink: a bad setting must not leave an old status behind
    rules = ceiling_rules() if status_path else None
    # The settings that the memory tables must cover (memory_model.json "protocol"). The pair is BF16 under
    # the official precision with the fused kernels (config.py:72), and float32 otherwise.
    run_protocol = dict(kernels=args.kernels, precision="fp32" if args.fp32 else "official", band_rows=args.band,
                        cuda_graph=args.cuda_graph, release_cache=not args.no_release_cache)
    pair_itemsize = pair_bytes(args.kernels, args.fp32)
    # The reference and torch kernels have no fused triangle multiplication, so no band applies to them.
    contraction = args.trimul_contraction if args.kernels == "triton" else None
    if request.requested == "auto":
        try:
            # before the weights load
            auto_table(args.samples, allocator=allocator, gpu=device_name(), protocol=run_protocol)
        except ModeError as exc:
            refuse(status_path, str(exc), mode_requested="auto", samples=args.samples, gpu=device_name(),
                   torch=torch.__version__, allocator=allocator, **offload_fields, **depth_fields, **template_fields,
                   **kernel_fields, **layout_fields)
    torch.set_float32_matmul_precision("highest" if args.no_tf32 else "high")

    payload = load_batch(args.batch)
    tokens = token_count(payload["batch"])
    arrays, num_tokens, bucket_run, draws = padded_batch(payload["batch"], args.exact_bucket)
    template_fields["template_slot_runs"] = slot_runs(arrays)   # on the host, before the batch moves
    batch = batch_from_arrays(arrays, device="cuda")
    del arrays
    params = load_official_params(args.weights) if args.weights else random_official_params(seed=0)
    params = params.to(device="cuda")
    # The mode is decided now: the weights and the batch are on the GPU, and nothing else is.
    try:
        decision = resolve_on_device(request, bucket_run, args.samples, allocator=allocator,
                                     protocol=run_protocol, trimul_contraction=contraction,
                                     pair_itemsize=pair_itemsize)
    except ModeError as exc:
        refuse(status_path, str(exc), mode_requested=request.requested, num_tokens=num_tokens, tokens=tokens,
               run_bucket=bucket_run, samples=args.samples, gpu=device_name(), torch=torch.__version__, allocator=allocator,
               **offload_fields, **depth_fields, **template_fields, **kernel_fields, **layout_fields)
    mode_fields = decision.record()
    residency = with_decision(residency, decision)   # a rung of auto may take the diffusion offload
    # The Model takes the residency, and its sampler the residency's sampling keywords (Model.sample_diffusion).
    trimul_band_rows, mode_sampling, diffusion_cache = run_keywords(decision, request, residency)
    mode_sampling.update(draws)
    lean = not mode_sampling["cache_pair_logits"]
    policy = PrecisionPolicy("fp32" if args.fp32 else "official")
    fast = None
    if args.kernels != "reference":
        fast = fast_policy(args.kernels, policy.trunk_dtype, args.band,
                           trimul_band_rows, args.trimul_contraction)
    # The official config: the MSA stack samples 1024 rows however many the batch holds, as official AF3
    # does (evoformer.py:53), so a one-row batch still runs a 1024-row MSA stack.
    model = Model(params, OfficialAF3Config(), policy, fast_policy=fast, residency=residency,
                  atom_layout=args.atom_layout, template_slots=args.template_slots)
    try:   # one set of atom gathers for every forward, cut outside the timed ones: none in the padded layout
        gathers = model.atom_gathers(batch)
    except ValueError as exc:
        refuse(status_path, str(exc), mode_requested=request.requested, num_tokens=num_tokens, tokens=tokens,
               run_bucket=bucket_run, samples=args.samples, gpu=device_name(), torch=torch.__version__, allocator=allocator,
               **offload_fields, **depth_fields, **template_fields, **kernel_fields, **layout_fields)
    print(f"gpu {torch.cuda.get_device_name()}  N={num_tokens}  run_bucket={bucket_run}  kernels={args.kernels}  "
          f"precision={'fp32' if args.fp32 else 'official'}  recycles={args.recycles}  steps={args.steps}  "
          f"samples={args.samples}  band={args.band}  trimul_band={trimul_band_rows}  "
          f"trimul_contraction={args.trimul_contraction}  tf32={not args.no_tf32}  "
          f"cuda_graph={args.cuda_graph}  mode={decision.mode}  offload={request.offload.text}  "
          f"chain={request.offload.chain}  sampler_bands={request.offload.sampler_bands}  "
          f"offload_pair={decision.offload}  diffusion_cache={diffusion_cache}  "
          f"prefetch_depth={depth_fields['prefetch_depth']}  "
          f"template_output_in_bands={template_fields['template_output_in_bands']}  "
          f"template_slots={args.template_slots}  template_slot_runs={template_fields['template_slot_runs']}  "
          f"atom_layout={args.atom_layout}"
          + ("" if gathers is None else f" ({gathers.token_atoms_to_queries.shape[0]} atom subsets)")
          + f"  allocator={allocator}  batch={payload.get('feature_profile')}  "
          f"weights={'released' if args.weights else 'random'}")
    print(decision.summary())
    print(f"attention launch: {kernel_fields}")
    phases = Phases()
    warmup = Phases()
    warmup.label = "warmup "
    phases.record_history, warmup.record_history = bool(args.memory_history), False
    phases.history_base = None
    whole_trace = bool(args.memory_history) and args.memory_history_phase == "all"
    if whole_trace:
        phases.marks = []
    if args.memory_history:   # the settings of every trace (history_record)
        phases.history_config = dict(
            num_tokens=num_tokens, tokens=tokens, run_bucket=bucket_run, kernels=args.kernels, precision="fp32" if args.fp32 else "official",
            recycles=args.recycles, steps=args.steps, samples=args.samples, band=args.band,
            trimul_band=trimul_band_rows, trimul_contraction=args.trimul_contraction, tf32=not args.no_tf32,
            cuda_graph=args.cuda_graph, mode=decision.mode, mode_requested=decision.requested,
            bit_identical_to_store=decision.bit_identical_to_store, lean=lean,
            offload_pair=decision.offload, **offload_fields, diffusion_cache=diffusion_cache,
            release_cache=not args.no_release_cache, warmup=not args.no_warmup, **depth_fields, **template_fields,
            **kernel_fields, **layout_fields,
            batch=payload.get("feature_profile"), weights="released" if args.weights else "random",
            gpu=torch.cuda.get_device_name(), device=torch.cuda.current_device(), torch=torch.__version__,
            allocator=allocator, pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
            commit=commit(), slurm_job=os.environ.get("SLURM_JOB_ID"))
    first = None
    current = warmup  # the Phases of the forward that runs, which a failure names
    timed = []        # (seconds, Phases) of each timed forward
    try:
        with torch.no_grad():
            if not args.no_warmup:
                t_first = time.perf_counter()
                forward(model, batch, args, warmup, mode_sampling, gathers=gathers)
                torch.cuda.synchronize()
                first = time.perf_counter() - t_first
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated() / 2**30
            current = phases
            outputs = {} if args.save_outputs else None
            t0 = time.perf_counter()
            samples = forward(model, batch, args, phases, mode_sampling, outputs, gathers=gathers)
            total = time.perf_counter() - t0
            after = device_memory_gib()  # right after the forward, before any later work
            if whole_trace:  # before any later GPU work, such as the finiteness check, joins the trace
                dump_history(args.memory_history, phases.history_base, history_record(phases))
            timed.append((total, phases))
            if outputs is not None:   # --save-outputs: to the host, so no output array stays into a later forward
                saved = output_arrays(outputs, bucket_run, num_tokens, params.identifier)
                del outputs
            for k in range(2, switches.timed_forwards + 1):  # SF_TIMED_FORWARDS: the later timed forwards
                current = Phases()
                current.record_history, current.label = False, f"timed forward {k} "
                torch.cuda.empty_cache()
                t_k = time.perf_counter()
                forward(model, batch, args, current, mode_sampling, gathers=gathers)
                timed.append((time.perf_counter() - t_k, current))
            if switches.offload_events and trunk_offload:  # one events forward, which times no record
                current = Phases()
                current.record_history, current.label = False, "events forward "
                torch.cuda.empty_cache()
                recorder = Recorder()
                set_recorder(recorder)
                try:
                    forward(model, batch, args, current, mode_sampling, gathers=gathers)
                    torch.cuda.synchronize()
                finally:
                    set_recorder(None)
                events = recorder.summary()
                events_phases = {r[0]: r[1] for r in current.rows}
            if switches.nsys_capture:  # one more warm forward, the capture range of nsys
                current = Phases()
                current.record_history, current.label = False, "capture forward "
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                t_capture = time.perf_counter()
                forward(model, batch, args, current, mode_sampling, gathers=gathers)
                capture = dict(seconds=time.perf_counter() - t_capture,
                               phase_seconds={r[0]: r[1] for r in current.rows})
                torch.cuda.profiler.stop()
    except Exception as exc:
        # The frames of the failed call still hold their tensors, so the counters show the failure.
        # The counters were reset at the phase start, so the finished phases' peaks count too.
        failed = current if current.name is not None else warmup
        stage = f"{failed.label}{failed.name}"
        alloc_now = gib_or_none(torch.cuda.max_memory_allocated)
        res_now = gib_or_none(torch.cuda.max_memory_reserved)
        # A finished phase can hold the peak, so peak_phase names the phase of the largest peak and failed_phase the
        # phase that failed. A failed status without failed_phase is older, and its peak_phase names the phase that
        # failed. The failed phase's peaks span its start to the failure only, without the request that failed.
        finished = {r[0]: (r[2], r[3]) for r in failed.rows if r[0] != failed.name}
        peaks = {**{name: a for name, (a, _) in finished.items()},
                 **({failed.name: alloc_now} if alloc_now is not None else {})}
        peak_phase = max(peaks, key=peaks.get, default=None)
        alloc = peaks.get(peak_phase)
        res = max([r for _, r in finished.values()] + ([res_now] if res_now is not None else []), default=None)
        print(f"FAILED in phase {stage}: {alloc_now} GiB peak allocated, {res_now} GiB peak reserved since the "
              f"phase start")
        for name, sec, a_gib, r_gib in failed.rows:
            print(f"  finished {name:12s} {sec:9.3f} s {a_gib:10.4f} {r_gib:10.4f}")
        if status_path is None:
            if isinstance(exc, torch.OutOfMemoryError):
                raise SystemExit(2) from None
            raise
        failure_class, line = classify(exc, rules)
        memory = failure_class in rules.MEMORY_CLASSES
        write_status(status_path, status="oom" if memory else "error", failure_class=failure_class,
                     stage=stage, first_error_line=line, allocated_peak_gib=alloc, reserved_peak_gib=res,
                     peak_phase=peak_phase, failed_phase=failed.name, failed_phase_allocated_gib=alloc_now,
                     failed_phase_reserved_gib=res_now,
                     finished_phase_allocated_gib={name: a for name, (a, _) in finished.items()},
                     finished_phase_reserved_gib={name: r for name, (_, r) in finished.items()},
                     warmup=not args.no_warmup, memory_stats=memory_stats_or_none(),
                     pools_at_failure=pool_summary(), phase_pools=failed.pools, num_tokens=num_tokens,
                     tokens=tokens, run_bucket=bucket_run,
                     samples=args.samples, gpu=device_name(), torch=torch.__version__, allocator=allocator,
                     **mode_fields, lean=lean, offload_pair=decision.offload, **offload_fields,
                     diffusion_cache=diffusion_cache, trimul_band=trimul_band_rows, **depth_fields, **template_fields,
                     **kernel_fields, **layout_fields,
                     **({} if phases.stage_marks is None else {"stage_marks": phases.stage_marks}))
        if args.memory_history and phases.history_base is not None and failed is phases:
            dump_history(args.memory_history, phases.history_base, history_record(phases))
        if not memory:
            raise  # an unclassified crash exits 1 with its traceback
        traceback.print_exc()
        print(f"FAILED: {failure_class} in the {stage} phase: {line}\nstatus {status_path}")
        raise SystemExit(EXIT_MEMORY) from None
    if first is not None:
        print(f"first forward (cold with empty compile caches): {first:.3f} s, peak "
              f"{max(r[2] for r in warmup.rows):.4f} GiB allocated, {max(r[3] for r in warmup.rows):.4f} GiB reserved")
    print(f"resident before the forward: {base:.4f} GiB allocated")
    print(f"{'phase':12s} {'seconds':>9s} {'peak alloc GiB':>15s} {'peak reserved GiB':>18s}")
    for name, sec, alloc, res in phases.rows:
        print(f"{name:12s} {sec:9.3f} {alloc:15.4f} {res:18.4f}")
    print(f"{'whole run':12s} {total:9.3f} {max(r[2] for r in phases.rows):15.4f} "
          f"{max(r[3] for r in phases.rows):18.4f}")
    for k, (seconds, rows) in enumerate(timed[1:], 2):
        print(f"timed forward {k}: {seconds:.3f} s, "
              + ", ".join(f"{name} {sec:.3f} s" for name, sec, _, _ in rows.rows))
    extra = {}
    if phases.stage_marks is not None:   # --memory-history-phase confidence
        extra["stage_marks"] = phases.stage_marks
    if switches.timed_set:
        extra["timed_forwards"] = [dict(seconds=seconds, phase_seconds={r[0]: r[1] for r in rows.rows})
                                   for seconds, rows in timed]
    if switches.offload_events and trunk_offload:
        extra.update(offload_events=events, offload_events_phase_seconds=events_phases)
        for name, sums in events.items():
            print(f"offload events {name:10s} copy {sums['copy_s']:.3f} s, stalls {sums['stall_s']:.3f} s, "
                  f"ring ends {sums['ring_end_wait_s']:.3f} s, host waits {sums['host_wait_s']:.3f} s, "
                  f"page-locking {sums['page_lock_s']:.3f} s, {sums['loads']} loads, {sums['stores']} stores")
    if switches.nsys_capture:
        extra["nsys_capture"] = capture
        print(f"captured forward: {capture['seconds']:.3f} s")
    if args.save_outputs:   # before the status, so a status names only a file that exists
        save_outputs(args.save_outputs, saved)
        extra["outputs"] = args.save_outputs
        print(f"wrote {args.save_outputs}")
    positions = samples["atom_positions"]
    finite = bool(torch.isfinite(positions).all())
    print(f"positions finite: {finite}  shape {tuple(positions.shape)}")
    print(f"device after the forward: total {after['total_gib']:.4f} GiB  free {after['free_gib']:.4f} GiB  "
          f"outside PyTorch {after['nontorch_gib']:.4f} GiB (at the mode decision: "
          f"{decision.device_nontorch_gib:.4f} GiB)")
    if status_path:
        peak = max(phases.rows, key=lambda r: r[2])
        write_status(status_path, status="fit" if finite else "error", failure_class=None if finite else "other",
                     stage="forward", first_error_line=None if finite else "non-finite atom positions",
                     allocated_peak_gib=peak[2], reserved_peak_gib=max(r[3] for r in phases.rows),
                     coords_finite=finite, peak_phase=peak[0], compile_s=None, execute_s=total,
                     phase_seconds={r[0]: r[1] for r in phases.rows},
                     phase_allocated_gib={r[0]: r[2] for r in phases.rows},
                     phase_reserved_gib={r[0]: r[3] for r in phases.rows}, phase_pools=phases.pools,
                     resident_gib=base, num_tokens=num_tokens, tokens=tokens, run_bucket=bucket_run, **mode_fields,
                     lean=lean,
                     offload_pair=decision.offload, **offload_fields, diffusion_cache=diffusion_cache,
                     cuda_graph=args.cuda_graph,
                     trimul_band=trimul_band_rows, **depth_fields, **template_fields, **kernel_fields, **layout_fields,
                     trimul_contraction=args.trimul_contraction,
                     steps=args.steps, recycles=args.recycles, samples=args.samples,
                     warmup=not args.no_warmup, **first_forward_fields(warmup, first),
                     gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                     allocator=allocator, device_total_gib=after["total_gib"],
                     device_free_after_gib=after["free_gib"], nontorch_gib=after["nontorch_gib"],
                     memory_stats=memory_stats_or_none(), **extra)
    if not finite:
        raise SystemExit(EXIT_NONFINITE)


# --kernels torch, the S8 arm of the gap gate without the fused kernels (added 2026-10-14): FastPolicy's PyTorch
# reference backend with the same bands and dtype as --kernels triton. Its triangle multiplication ignores the band and
# the contraction (src/kernels/triangle_multiplication.py:99,116-118), so it runs in one band over the whole grid.


def pair_bytes(kernels, fp32):
    """The bytes of one pair entry: BF16 under the official precision with a FastPolicy, and float32 otherwise."""
    return 2 if kernels in ("triton", "torch") and not fp32 else 4


def fast_policy(kernels, dtype, band_rows, trimul_band_rows, trimul_contraction):
    """The FastPolicy of ``--kernels``: the Triton or the PyTorch backend, or none for ``reference``."""
    if kernels == "reference":
        return None
    return FastPolicy(backend=kernels, dtype=dtype, band_rows=band_rows, trimul_band_rows=trimul_band_rows,
                      trimul_contraction=trimul_contraction)


if __name__ == "__main__":
    main()
