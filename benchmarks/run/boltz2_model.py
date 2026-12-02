"""Fold a saved native Boltz-2 batch and record synchronized phase times and memory peaks.

Batch and runner-contract interfaces share the existing loader and checkpoint checks.
Native precision uses a BF16 pair and float32 single track; fp32 uses the PyTorch reference.
Repeated forwards reuse the seed's MSA and sampler draws. Each phase resets its peak counters.
The runner contract retains each forward and reports its first timed forward at the top level.

See README.md for inputs, execution options and profiling switches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = next(path for path in Path(__file__).resolve().parents if (path / "pyproject.toml").is_file())
PACKAGE = Path(os.environ.get("B2_PACKAGE_ROOT") or REPO).resolve()  # the checkout whose package folds
sys.path.insert(0, str(PACKAGE))
HERE = Path(__file__).resolve().parent   # benchmarks/run/, which holds gate_status too
sys.path.insert(0, str(HERE))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import attention_kernel  # noqa: E402
import gate_status  # noqa: E402
import numpy as np  # noqa: E402
import op_marks  # noqa: E402
import torch  # noqa: E402

from src.models.boltz2 import diffusion as dm  # noqa: E402
from src.models.boltz2 import model as b2model  # noqa: E402
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.models.boltz2.weights import load_params, random_params  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402

try:
    from src.models.boltz2.offload_rules import RULES as OFFLOAD_RULES  # noqa: E402
    from src.runtime import offload_list  # noqa: E402
except ImportError:  # a package of B2_PACKAGE_ROOT from before the offload list, which runs --offload none only
    OFFLOAD_RULES = offload_list = None

GIB = 2**30
CONFIG = Boltz2Config()  # tests swap in a reduced config with reduced random weights
PHASES = ("embedding", "trunk", "diffusion", "confidence")
NSYS_CAPTURE = "SF_NSYS_CAPTURE"   # official_model.py's switch of the capture forward
OUTPUT_KEYS = ("sample_atom_coords", "pdistogram", "s", "z", "pbfactor", "plddt", "pde", "pae", "complex_plddt",
               "complex_iplddt", "complex_pde", "complex_ipde", "ptm", "iptm", "confidence_score")
POSITIONS = "diffusion_samples/atom_positions"  # the name compare_outputs.py reads (compare_outputs.py:20)
LOGITS = ("pae_logits", "pde_logits")  # [samples, N, N, 64] each, too large to save at 2048 tokens
# The batch keys that the port (src/models/boltz2/) and this driver read, with and without a template. The port reads
# ``template_force`` with ``get``, and a batch without a forced template has none. It reads ``contact_threshold`` only
# with contact constraints, which check_supported refuses first (src/models/boltz2/model.py:117-122), so it is not here.
READ_KEYS = frozenset({
    "asym_id", "atom_pad_mask", "atom_to_token", "contact_conditioning", "contact_pair_index", "cyclic_period",
    "deletion_mean", "deletion_value", "entity_id", "frames_idx", "has_deletion", "method_feature", "modified",
    "mol_type", "msa", "msa_mask", "msa_paired", "profile", "ref_atom_name_chars", "ref_charge", "ref_element",
    "ref_pos", "ref_space_uid", "res_type", "residue_index", "sym_id", "template_ca", "template_cb", "template_force",
    "template_frame_rot", "template_frame_t", "template_mask", "template_mask_cb", "template_mask_frame",
    "template_restype", "token_bonds", "token_index", "token_pad_mask", "token_to_rep_atom", "type_bonds",
    "visibility_ids"})
# The batch inputs over the token pairs that the port reads, ``[N, N, c]``. With the trunk phase they stay in pageable
# host memory (:func:`host_batch_inputs`), as OpenFold3's do (src/models/openfold3/offload.py:104-111). The port reads
# the bonds one band of rows at a time (src/models/boltz2/embedders.py:125-130), and :class:`HostRows` copies each
# band to the device. Of the contact classes it reads the shape of a band and the class test, which runs in host
# memory (embedders.py:85-87,95-97). A contact constraint stops the fold first (src/models/boltz2/model.py:117-122).
BAND_INPUTS = ("token_bonds", "type_bonds")
PAIR_INPUTS = ("contact_conditioning", *BAND_INPUTS)


class HostRows:
    """A batch input in host memory. Indexing copies the rows asked for to ``device`` as a new tensor, which the port
    frees with the band that reads it, as OpenFold3's ``trunk.input_rows`` copies a band
    (src/models/openfold3/trunk.py:113-117)."""

    def __init__(self, value: torch.Tensor, device):
        self.value, self.device = value, device

    def __getitem__(self, index) -> torch.Tensor:
        return self.value[index].to(self.device, copy=True)


def load_batch(path, device, host=()) -> dict:
    """The ``feat/`` arrays of a saved native batch that the port reads (:data:`READ_KEYS`), on ``device``. The other
    arrays stay in the file, such as the distogram target ``disto_target`` ``[N, N, 1, 64]``. The arrays of ``host``
    stay in host memory, those of :data:`BAND_INPUTS` behind :class:`HostRows`."""
    with np.load(path) as data:
        keys = [k for k in data.files if k.startswith("feat/") and k.removeprefix("feat/") in READ_KEYS]
        feats = {k.removeprefix("feat/"): torch.from_numpy(data[k].copy()) for k in keys}
    return {key: (HostRows(value, device) if key in BAND_INPUTS else value) if key in host else value.to(device)
            for key, value in feats.items()}


def host_batch_inputs(args) -> tuple[str, ...]:
    """The batch inputs that stay in host memory: with the pair in host memory in the trunk, :data:`PAIR_INPUTS`, else
    none."""
    trunk = args.offload_list is not None and "trunk" in args.offload_list.phases("pair")
    return PAIR_INPUTS if trunk else ()


class Phases:
    """Seconds and peaks of each phase of one forward: ``mark(name)`` ends the phase ``name``. ``probe(stage,
    sample)`` records the allocated memory and the peak since the phase start at a stage of the confidence module,
    and ``probe_diffusion(stage)`` at a stage of the diffusion phase."""

    def __init__(self, device):
        self.device, self.rows, self.probe_rows, self.diffusion_rows = device, {}, [], []
        self._start()

    def _allocated(self):
        return torch.cuda.memory_allocated(self.device) / GIB if self.device.type == "cuda" else None

    def _start(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start_allocated = self._allocated()
        self.t0 = time.perf_counter()

    def _probe_row(self, stage) -> dict:
        peak = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak = torch.cuda.max_memory_allocated(self.device) / GIB
        return {"stage": stage, "allocated_gib": self._allocated(), "peak_allocated_gib": peak}

    def probe(self, stage, sample):
        self.probe_rows.append({**self._probe_row(stage), "sample": sample})

    def probe_diffusion(self, stage):
        self.diffusion_rows.append(self._probe_row(stage))

    def mark(self, name):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peaks = (torch.cuda.max_memory_allocated(self.device) / GIB,
                     torch.cuda.max_memory_reserved(self.device) / GIB)
        else:
            peaks = (None, None)
        self.rows[name] = {"seconds": time.perf_counter() - self.t0, "allocated_gib": peaks[0],
                           "reserved_gib": peaks[1], "start_allocated_gib": self.start_allocated}
        print(f"PHASE {name} seconds={self.rows[name]['seconds']:.2f} allocated_gib={peaks[0]} "
              f"reserved_gib={peaks[1]}", flush=True)
        self._start()

    def peak(self, key):
        values = [row[key] for row in self.rows.values() if row[key] is not None]
        return max(values) if values else None


def forward(params, feats, args, device, on_phase=None):
    """One fold. ``on_phase(name)``, when given, follows the phase mark at the end of each phase."""
    g = torch.Generator().manual_seed(args.seed)
    msa_indices = b2model.msa_indices_for_passes(feats, args.recycles + 1, g)
    draws = dm.SamplerDraws(generator=torch.Generator(device=device).manual_seed(args.seed))
    phases = Phases(device)
    hook = phases.mark if on_phase is None else lambda name: (phases.mark(name), on_phase(name))
    start = time.perf_counter()
    out = b2model.fold(params, feats, recycling_steps=args.recycles, sampling_steps=args.steps,
                       samples=args.samples, msa_indices=msa_indices, draws=draws, mode=args.mode,
                       precision=b2model.Boltz2Precision(args.precision, args.kernels), config=CONFIG,
                       **args.fold_offload,   # the list (check_arguments)
                       phase_hook=hook, confidence_probe=phases.probe if args.probe_confidence else None,
                       **({"diffusion_probe": phases.probe_diffusion} if args.probe_diffusion else {}))
    return out, phases, time.perf_counter() - start


def commits() -> dict:
    """The commit of the package that folds, and of this driver when it imports the package from another checkout."""
    if PACKAGE == REPO:
        return {"commit": gate_status.commit()}
    try:
        package = subprocess.run(["git", "-C", str(PACKAGE), "describe", "--always", "--dirty", "--abbrev=7"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        package = "unknown"
    return {"commit": package, "driver_commit": gate_status.commit(), "package_root": str(PACKAGE)}


def nvtx_phase(name):
    """The NVTX range ``sf::phase:<name>`` of one phase, a push and pop range as ``official_model.py``'s ``Phases``
    opens it, which nsys traces and ncu's ``--nvtx-include`` reads."""
    return torch.cuda.nvtx.range(f"sf::phase:{name}")


def batch_failure(exc, stage, status, settings) -> bool:
    """Write the status of a ``--batch`` fold that raised ``exc`` in ``stage``, and say whether it was a memory
    failure."""
    failure_class, line = gate_status.classify(exc, gate_status.ceiling_rules())
    memory = failure_class != "other"
    if status is not None:
        gate_status.write_status(status, status="oom" if memory else "error", failure_class=failure_class,
                                 stage=stage, first_error_line=line, **settings)
    print(f"FAILED stage={stage} class={failure_class}: {line}", file=sys.stderr, flush=True)
    return memory


def logit_digests(out) -> dict:
    """The SHA-256 of the bytes of each of ``LOGITS``, with its shape and dtype. A logit array on the device is copied
    to the host once; one already there is hashed in place."""
    digests = {}
    for key in LOGITS:
        array = out[key].detach().contiguous().cpu().numpy()
        digests[key] = {"sha256": hashlib.sha256(memoryview(array)).hexdigest(), "shape": list(array.shape),
                        "dtype": str(array.dtype)}
        print(f"LOGITS {key} sha256={digests[key]['sha256']} shape={digests[key]['shape']}", flush=True)
    return digests


def package_lists() -> bool:
    """Whether the package that folds takes an offload list: the rules and ``residency_from_offload``. A package of
    ``B2_PACKAGE_ROOT`` from before the list has neither, and the driver folds it with ``--offload none`` only."""
    return OFFLOAD_RULES is not None and hasattr(b2model, "residency_from_offload")


def attention_backend(args) -> str:
    """The backend of triangle attention's flash kernel in this run: that of the fold's policy."""
    return b2model.Boltz2Precision(args.precision, args.kernels).policy().backend


def offload_settings(args) -> dict:
    """The offload list's record in the status file, in the AF3 driver's names (``official_model.py``), the
    triangle multiplication's band that the list sets (``b2model.trimul_band_rows``, ``None`` for one band), and the
    batch inputs that stay in host memory, as the OpenFold3 driver records them (``openfold3_model.py``)."""
    offload = args.offload_list
    return {"offload": offload.text if offload else "none", "chain": offload.chain if offload else None,
            "sampler_bands": offload.sampler_bands if offload else False,
            "trimul_band_rows": b2model.trimul_band_rows(offload) if offload else None,
            "host_batch_inputs": list(host_batch_inputs(args))}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--batch", help="a saved native batch (the smoke); or --input-file, the runner contract")
    parser.add_argument("--weights")
    parser.add_argument("--mode", choices=dm.TOKEN_BIAS_MODES, default="store")
    parser.add_argument("--precision", choices=b2model.PRECISIONS, default="native")
    parser.add_argument("--kernels", choices=("triton", "torch"), help="override the precision's kernels")
    parser.add_argument("--attention-kernel", type=attention_kernel.argument, default=attention_kernel.DEFAULT,
                        help=f"triangle attention's flash kernel: {attention_kernel.NAMES}")
    parser.add_argument("--recycles", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200, help="at least 2 diffusion steps")
    parser.add_argument("--samples", type=int, default=5)
    if package_lists():
        offload_list.add_arguments(parser, OFFLOAD_RULES)
    else:   # a package from before the list: the flags, to refuse every list but none (check_arguments)
        parser.add_argument("--offload", default=None)
        parser.add_argument("--chain", default=None)
    parser.add_argument("--probe-confidence", action="store_true",
                        help="record the memory at each stage of the confidence module in the status file")
    parser.add_argument("--probe-diffusion", action="store_true",
                        help="record the memory at each stage of the diffusion phase in the status file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--status-json", help="write the gates' status file here (gate_status.py)")
    parser.add_argument("--save-outputs", help="write the timed forward's outputs here, for compare_outputs.py")
    arm = parser.add_argument_group("the runner contract of the benchmark arms (tools/tier2_reference/runner.py)")
    arm.add_argument("--input-file", type=Path, help="the Tier 2 control's converted input of one length")
    arm.add_argument("--batch-root", type=Path, help="the folder whose batch/bench_n<tokens>.npz native made of it")
    arm.add_argument("--output-dir", type=Path)
    arm.add_argument("--weights-dir", type=Path, help="the folder of boltz2_conf.state_dict.pt")
    arm.add_argument("--warmup", action="store_true", help="a first forward before the timed one")
    arm.add_argument("--matmul-precision", choices=("highest", "high"), default="highest",
                     help="PyTorch's float32 matmul precision; high runs the cuBLAS float32 products and the token "
                          "transformer's pair-bias projection in TF32 (a diagnostic arm)")
    arm.add_argument("--dry-run", action="store_true", help="check the input, the batch and the weights, fold nothing")
    return parser


def check_arguments(parser, args):
    """One interface per run: the smoke's --batch, or the runner contract's --input-file. Sets ``args.offload_list``,
    the checked list (None for a package from before it), and ``args.fold_offload``, the keyword of ``fold`` that runs
    it."""
    if args.steps < 2:
        parser.error("--steps must be at least 2 for Boltz-2")
    args.offload_list, args.fold_offload = None, {}
    if not package_lists():
        if args.offload not in (None, "none") or args.chain is not None:
            parser.error(f"the package of {PACKAGE} (B2_PACKAGE_ROOT) has no offload list, so it runs --offload none "
                         "only: drop --offload and --chain")
    else:
        # The list, which the port's rules and its residency check (src/models/boltz2/model.py). The driver sets no
        # prefetch depth, so the fold keeps its default copy plan.
        try:
            args.offload_list = offload_list.from_args(args, OFFLOAD_RULES, mode=args.mode)
            b2model.residency_from_offload(args.offload_list)
            args.fold_offload = {"offload": args.offload_list}
        except ValueError as exc:   # offload_list.OffloadError among them
            parser.error(str(exc))
    if args.attention_kernel != attention_kernel.DEFAULT and attention_backend(args) != attention_kernel.TRITON:
        parser.error(f"--attention-kernel {args.attention_kernel} needs the Triton kernels, whose flash kernel it "
                     "orders: drop --precision fp32 and --kernels torch")
    if (args.batch is None) == (args.input_file is None):
        parser.error("give --batch (the smoke) or --input-file (the runner contract), not both")
    contract = ("batch_root", "output_dir", "weights_dir", "warmup", "dry_run")
    if args.batch is not None and (any(getattr(args, key) for key in contract) or args.matmul_precision != "highest"):
        parser.error("--batch-root, --output-dir, --weights-dir, --warmup, --matmul-precision and --dry-run belong to "
                     "--input-file")
    if args.batch is not None:   # the AF3 driver's switches (the module docstring)
        try:
            args.timed_forwards = op_marks.timed_forwards()
            args.nsys_capture = op_marks.switch(NSYS_CAPTURE)
        except ValueError as exc:
            parser.error(str(exc))
    if args.input_file is not None:
        if args.weights or args.save_outputs or args.no_warmup:
            parser.error("--input-file takes --weights-dir, --output-dir and --warmup, not --weights, "
                         "--save-outputs or --no-warmup")
        missing = [f"--{key.replace('_', '-')}" for key in ("batch_root", "output_dir", "weights_dir")
                   if getattr(args, key) is None]
        if not args.dry_run and args.status_json is None:
            missing.append("--status-json")
        if missing:
            parser.error(f"--input-file needs {', '.join(missing)}")
        try:
            args.timed_forwards = op_marks.timed_forwards()
            args.op_marks = op_marks.marks_mode(args.warmup, args.timed_forwards)   # 1, smoke or off
            args.profile_window = op_marks.switch(op_marks.PROFILE_WINDOW)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def main(argv=None) -> int:
    parser = build_parser()
    args = check_arguments(parser, parser.parse_args(argv))
    try:
        args.kernel_fields = attention_kernel.apply(args.attention_kernel, attention_backend(args))
    except ValueError as exc:
        parser.error(str(exc))
    if args.input_file is not None:
        return run_arm(args)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    status = Path(args.status_json) if args.status_json else None
    if status is not None and status.exists():
        status.unlink()
    settings = {"model": "boltz2", "mode": args.mode,
                **offload_settings(args), "precision": args.precision, "recycles": args.recycles,
                "steps": args.steps, "samples": args.samples, "allocator": allocator_in_effect(),
                **commits(), "weights": "released" if args.weights else "random", **args.kernel_fields}
    print("SETTINGS", settings, flush=True)
    params = load_params(args.weights) if args.weights else random_params(args.seed)
    params = params.to(device)
    feats = load_batch(args.batch, device, host_batch_inputs(args))
    stage, first = "load", None
    try:
        if not args.no_warmup:
            stage = "first_forward"
            first_phases, first_s = forward(params, feats, args, device)[1:]  # drops the first forward's outputs
            first = {"first_forward_s": first_s, "first_forward_phase_seconds":
                     {k: v["seconds"] for k, v in first_phases.rows.items()},
                     "first_forward_allocated_gib": first_phases.peak("allocated_gib"),
                     "first_forward_reserved_gib": first_phases.peak("reserved_gib")}
            print(f"FIRST_FORWARD seconds={first_s:.2f}", flush=True)
        if device.type == "cuda":  # as benchmarks/run/official_model.py:543-544 does before its timed forward
            torch.cuda.empty_cache()
        stage = "forward"
        out, phases, seconds = forward(params, feats, args, device)
    except RuntimeError as exc:
        if batch_failure(exc, stage, status, settings):
            return gate_status.EXIT_MEMORY
        raise
    coords = out["sample_atom_coords"]
    finite = bool(torch.isfinite(coords).all())
    allocated, reserved = phases.peak("allocated_gib"), phases.peak("reserved_gib")
    peak_phase = max(phases.rows, key=lambda k: phases.rows[k]["allocated_gib"] or 0)
    print(f"FORWARD seconds={seconds:.2f} allocated_peak_gib={allocated} reserved_peak_gib={reserved} "
          f"peak_phase={peak_phase} coords_finite={finite}", flush=True)
    digests = logit_digests(out) if args.probe_confidence else None
    if args.save_outputs:
        arrays = {k: out[k].float().cpu().numpy() for k in OUTPUT_KEYS}
    del out, coords   # the first timed forward's outputs are on the host now; none stays into a later forward
    timed, extra = [(seconds, phases)], {}
    try:
        for k in range(2, args.timed_forwards + 1):   # SF_TIMED_FORWARDS: the later timed forwards
            stage = f"timed forward {k}"
            if device.type == "cuda":
                torch.cuda.empty_cache()
            later_phases, later_s = forward(params, feats, args, device)[1:]   # drops the outputs
            timed.append((later_s, later_phases))
            print(f"TIMED_FORWARD {k} seconds={later_s:.2f}", flush=True)
        if args.nsys_capture:   # one more forward, the capture range of nsys and ncu, with the phase ranges
            stage = "capture forward"
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
            torch.cuda.profiler.start()
            try:
                with op_marks.PhaseRanges(PHASES, nvtx_phase) as ranges:
                    capture_phases, capture_s = forward(params, feats, args, device, ranges)[1:]
            finally:
                torch.cuda.profiler.stop()
            extra["nsys_capture"] = {"seconds": capture_s, "phase_seconds": {
                name: row["seconds"] for name, row in capture_phases.rows.items()}}
            print(f"CAPTURE_FORWARD seconds={capture_s:.2f}", flush=True)
    except RuntimeError as exc:
        if batch_failure(exc, stage, status, settings):
            return gate_status.EXIT_MEMORY
        raise
    if op_marks.TIMED_FORWARDS in os.environ:   # as official_model.py writes timed_forwards: only when the switch is set
        extra["timed_forwards"] = [{"seconds": s, "phase_seconds": {name: row["seconds"] for name, row in p.rows.items()}}
                                   for s, p in timed]
    if args.save_outputs:
        Path(args.save_outputs).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_outputs, **arrays, **{POSITIONS: arrays["sample_atom_coords"]})
    if status is not None:
        gate_status.write_status(status, status="fit" if finite else "error",
                                 failure_class=None if finite else "other", stage=None,
                                 allocated_peak_gib=allocated, reserved_peak_gib=reserved, coords_finite=finite,
                                 peak_phase=peak_phase, execute_s=seconds,
                                 phase_seconds={k: v["seconds"] for k, v in phases.rows.items()},
                                 phases=phases.rows, **(first or {}), **settings,
                                 **({"confidence_probe": phases.probe_rows, "logit_sha256": digests}
                                    if args.probe_confidence else {}),
                                 **({"diffusion_probe": phases.diffusion_rows} if args.probe_diffusion else {}),
                                 **extra)
    return 0 if finite else gate_status.EXIT_NONFINITE



# ---- the runner contract of the benchmark arms ------------------------------------------------------------------------

PROGRAM = "streamfold-boltz2"
WEIGHTS_FILE = "boltz2_conf.state_dict.pt"
MEMORY_CLASSES = ("framework_oom", "outside_allocator")  # as tools/tier2_reference/runner.py:176,191 counts them
LARGE_OUTPUTS, LARGE_OUTPUT_TOKENS = ("z", "pdistogram"), 2048  # 2 GiB and 1 GiB at 2048 tokens; 18 GiB at 6000
ASSETS = REPO / "tools" / "bioir_reference" / "assets_fuse_boltz2.json"  # the reference's checked assets
TF32 = {   # what runs in TF32 at each --matmul-precision (the module docstring)
    "highest": "none",
    "high": "cuBLAS float32 products and the token transformer's pair-bias projection",
}


def bench_input(input_file, batch_root) -> dict:
    """The checked Tier 2 record of ``input_file`` and the batch that native made of it, or ValueError."""
    from tools.tier2_reference.inputs import sha256

    path = Path(input_file).resolve()
    record = json.loads((path.parent / "metadata.json").read_text())
    if record.get("program") != "boltz2" or Path(record["input_file"]) != path:
        raise ValueError(f"{path} is not the converted Boltz-2 input that its record names")
    for file_key, hash_key in (("input_file", "input_sha256"), ("msa_file", "msa_sha256")):
        if sha256(record[file_key]) != record[hash_key]:
            raise ValueError(f"converted input SHA-256 mismatch: {record[file_key]}")
    batch = Path(batch_root) / "batch" / f"bench_n{record['tokens']}.npz"
    meta = json.loads(batch.with_suffix(".json").read_text())
    # the depth of the reference's alignment, from its checked file, as the featurizer counts it
    # (tools/parity/boltz2/batch.py:99). A query-only alignment holds the query alone
    rows = Path(record["msa_file"]).read_text().count(">")
    assets, manifest = meta.get("assets") or {}, json.loads(ASSETS.read_text())
    files = {record["input_file"]: record["input_sha256"], record["msa_file"]: record["msa_sha256"]}
    checks = {"files": (meta.get("files"), files), "tokens": (meta.get("tokens"), record["tokens"]),
              "sequence_sha256": (meta.get("sequence_sha256"), record["sequence_sha256"]),
              "msa_rows": (meta.get("msa_rows"), rows),
              **({"query_only_depth": (rows, 1)} if record.get("alignment") == "query-only" else {}),
              "ccd_sha256": (assets.get("ccd"), manifest["ccd"]["sha256"]),
              "mol_dir_sha256": (assets.get("mol_dir"), manifest["verification"]["molecule_tree_sha256"]),
              "checkpoint_sha256": (assets.get("checkpoint"), manifest["checkpoint"]["sha256"]),
              "npz_sha256": (meta.get("npz_sha256"), sha256(batch))}
    differ = [key for key, (got, want) in checks.items() if got is None or got != want]
    if differ:
        raise ValueError(f"the batch {batch} differs from the input {path} in {', '.join(differ)}")
    facts = {key: meta.get(key) for key in ("tokens", "atoms", "msa_rows", "sequence_sha256", "npz_sha256", "seed",
                                            "assets", "chemistry_read")}
    return {"record": record, "batch": str(batch), "batch_facts": facts}


def outputs_of(out, tokens) -> dict:
    """The arrays that compare_outputs.py compares, without the pair and the distogram above 2048 tokens."""
    keys = [k for k in OUTPUT_KEYS if tokens <= LARGE_OUTPUT_TOKENS or k not in LARGE_OUTPUTS]
    arrays = {k: out[k].float().cpu().numpy() for k in keys}
    return {**arrays, POSITIONS: arrays["sample_atom_coords"]}


def forward_row(phases, seconds, finite=None) -> dict:
    return {"execute_s": seconds, "allocated_peak_gib": phases.peak("allocated_gib"),
            "reserved_peak_gib": phases.peak("reserved_gib"), "coords_finite": finite, "phases": phases.rows}


def failed_row(device) -> dict:
    """The row of a forward that raised, with the peaks since the last reset, the start of its failing phase. The
    runner records a failing forward's peaks the same way (tools/tier2_reference/measurement.py:65-68)."""
    cuda = device.type == "cuda"
    return {"execute_s": None, "coords_finite": False, "phases": {},
            "allocated_peak_gib": torch.cuda.max_memory_allocated(device) / GIB if cuda else None,
            "reserved_peak_gib": torch.cuda.max_memory_reserved(device) / GIB if cuda else None}


def run_arm(args) -> int:
    """One run under the runner contract: the checks before CUDA, the forwards, the status and the outputs."""
    from tools.tier2_reference import runner

    torch.set_float32_matmul_precision(args.matmul_precision)
    status_path = Path(args.status_json) if args.status_json else None
    if status_path is not None and status_path.exists():
        status_path.unlink()
    weights = Path(args.weights_dir) / WEIGHTS_FILE
    requested = {"model": "boltz2", "samples": args.samples, "recycles": args.recycles, "steps": args.steps,
                 "seed": args.seed, "warmup": args.warmup}
    policy = b2model.Boltz2Precision(args.precision, args.kernels).policy()
    settings = {"mode": args.mode, "precision": args.precision, "kernels": policy.backend,
                "float32_matmul_precision": args.matmul_precision,
                "tf32": TF32[args.matmul_precision], **offload_settings(args), **args.kernel_fields}
    status = {"memory_counter": "PyTorch CUDA caching allocator",
              "memory_interval": "maximum across the forwards' phase peaks, each phase from a reset at its start; "
                                 "the batch load and the output copy are outside",
              "forwards": [], "weights": str(weights)}
    stage, rows, device, pending = "input", [], torch.device(args.device), False
    try:
        # stop rule 6 of the gate: every input and weight check before CUDA and before any forward
        found = bench_input(args.input_file, args.batch_root)
        status.update(converted_input=found["record"], batch=found["batch"], batch_facts=found["batch_facts"])
        if not weights.is_file():
            raise FileNotFoundError(f"no state dict {weights}")
        weight_record = json.loads(weights.with_suffix(".json").read_text())
        status.update(weights_sha256=weight_record["state_dict_sha256"],
                      checkpoint={"path": weight_record["release"], "sha256": weight_record["release_sha256"]})
        if args.dry_run:
            print(json.dumps(dict(program=PROGRAM, requested=requested, **settings, input=found,
                                  weights=status["weights"], weights_sha256=status["weights_sha256"],
                                  checkpoint=status["checkpoint"]), indent=2, default=str))
            return 0
        stage = "load"
        params = load_params(weights)  # its SHA-256 check runs on the CPU, before CUDA starts
        if device.type == "cuda":
            status.update(runner.device_identity(torch))
        params = params.to(device)
        feats = load_batch(found["batch"], device, host_batch_inputs(args))
        forwards = 1 + args.timed_forwards if args.warmup else 1
        for index in range(forwards):
            stage = "first_forward" if args.warmup and index == 0 else "forward"
            if index and device.type == "cuda":  # as benchmarks/run/official_model.py:543-544 does before its timed forward
                torch.cuda.empty_cache()
            pending = True
            with op_marks.marks_if(op_marks.marks_on(args.op_marks, index), "boltz2"):
                out, phases, seconds = forward(params, feats, args, device)
            finite = bool(torch.isfinite(out["sample_atom_coords"]).all())
            rows.append(forward_row(phases, seconds, finite))
            pending = False
            op_marks.save_forward(args.op_marks, rows[-1], index, args.output_dir,   # SF_OP_MARKS=smoke only
                                  lambda path: np.savez(path, **outputs_of(out, found["record"]["tokens"])))
            print(f"FORWARD {index + 1}/{forwards} seconds={seconds:.2f} allocated_peak_gib={rows[-1]['allocated_peak_gib']} "
                  f"reserved_peak_gib={rows[-1]['reserved_peak_gib']} coords_finite={finite}", flush=True)
            if index < forwards - 1:
                del out
        stage = "outputs"
        timed = rows[int(args.warmup)]   # the first timed forward
        if all(row["coords_finite"] for row in rows):
            outputs = Path(args.output_dir) / "outputs.npz"
            outputs.parent.mkdir(parents=True, exist_ok=True)
            np.savez(outputs, **outputs_of(out, found["record"]["tokens"]))
            status.update(status="fit", failure_class=None, stage=None, first_error_line=None, coords_finite=True,
                          outputs=str(outputs))
            # the output record of native's adapter (tools/boltz2_reference/adapter.py:243,341-342), from the real
            # output and the batch's own token mask
            status["output"] = {"samples": int(out["sample_atom_coords"].shape[0]),
                                "token_count": int(feats["token_pad_mask"].sum().item())}
            if args.profile_window:
                stage, out = "profile_window", None
                status["profile_window"] = window(params, feats, args, device)
        else:
            status.update(status="error", failure_class="other", stage=stage, coords_finite=False,
                          first_error_line="non-finite coordinates (stop rule 2)")
        status.update(peak_phase=max(timed["phases"], key=lambda k: timed["phases"][k]["allocated_gib"] or 0),
                      phases=timed["phases"])
    except BaseException as exc:
        if pending:
            rows.append(failed_row(device))
        failure_class, line = gate_status.classify(exc, gate_status.ceiling_rules())
        status.update(status="oom" if failure_class in MEMORY_CLASSES else "error", failure_class=failure_class,
                      stage=stage, first_error_line=line, coords_finite=False)
        print(f"FAILED stage={stage} class={failure_class}: {line}", file=sys.stderr, flush=True)
        if args.dry_run:
            raise
    first = rows[0] if rows else {}
    status.update(
        allocated_peak_gib=max((row["allocated_peak_gib"] for row in rows if row["allocated_peak_gib"] is not None),
                               default=None),
        reserved_peak_gib=max((row["reserved_peak_gib"] for row in rows if row["reserved_peak_gib"] is not None),
                              default=None),
        first_forward_s=first.get("execute_s"),
        execute_s=rows[min(int(args.warmup), len(rows) - 1)]["execute_s"] if rows else None,
        first_forward_allocated_gib=first.get("allocated_peak_gib"),
        first_forward_reserved_gib=first.get("reserved_peak_gib"),
        execute_seconds=[row["execute_s"] for row in rows], forwards=rows,
        memory_stats=gate_status.memory_stats_or_none())
    packages = runner.versions()
    packages["triton"], packages["torch_cuda"] = triton_version(), torch.version.cuda
    # the settings that the fold ran, in the layout of native's adapter (tools/boltz2_reference/adapter.py:154,
    # 249-253), which the collector reads (tools/tier2_reference/collect.py:305-310). The port runs no CUDA graph
    status["resolved_settings"] = {"cli": {"seed": args.seed}, "runtime": {
        "trunk_passes": args.recycles + 1, "cuda_graph": False,
        "predict_args": {"recycling_steps": args.recycles, "sampling_steps": args.steps,
                         "diffusion_samples": args.samples}}}
    status.update(program=PROGRAM, requested=requested, **settings, versions=packages,
                  allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), code_version=gate_status.commit(),
                  job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    status = json.loads(json.dumps(status, default=str))
    gate_status.write_status(status_path, **status)
    print("TIER2_STATUS " + json.dumps(status), flush=True)
    if status["status"] == "fit":
        return 0
    if status["failure_class"] in MEMORY_CLASSES:
        return gate_status.EXIT_MEMORY
    return gate_status.EXIT_NONFINITE if (status["first_error_line"] or "").startswith("non-finite") else 1


def window(params, feats, args, device) -> dict:
    """The profile window after the timed forwards (``op_marks.profile``): one fold at ``op_marks.WINDOW``'s recycles
    and steps, on a copy of ``args``, as the run's settings keep their values. It adds no row to ``forwards``."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    settings = argparse.Namespace(**{**vars(args), **op_marks.WINDOW})
    return op_marks.profile(lambda on_phase: forward(params, feats, settings, device, on_phase), model="boltz2",
                            phases=PHASES, out_dir=args.output_dir, label=PROGRAM, samples=args.samples)


def triton_version():
    try:
        import triton
    except ImportError:
        return None
    return triton.__version__


if __name__ == "__main__":
    sys.exit(main())
