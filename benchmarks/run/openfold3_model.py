"""Fold a native OpenFold3 batch and record synchronized phase times and memory peaks.

Batch and runner-contract interfaces retain their release, checkpoint and feature checks.
Native precision enables TF32 for cuBLAS and pair-bias projections, not fused trunk kernels.
Repeated forwards reuse the seed and release prior outputs before measuring the next forward.
Output digests cover arrays omitted from the saved output because of their size.

See README.md for inputs, execution options and profiling switches.
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = Path(os.environ.get("OF3_PACKAGE_ROOT") or REPO).resolve()  # the checkout whose package folds
if sys.path[:1] != [str(PACKAGE)]:
    sys.path.insert(0, str(PACKAGE))
HERE = Path(__file__).resolve().parent   # benchmarks/run/, which holds gate_status too
sys.path.insert(0, str(HERE))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import attention_kernel  # noqa: E402
import numpy as np  # noqa: E402
import op_marks  # noqa: E402
import torch  # noqa: E402
from gate_status import (  # noqa: E402
    EXIT_MEMORY,
    EXIT_NONFINITE,
    GIB,
    ceiling_rules,
    classify,
    commit,
    memory_stats_or_none,
    write_status,
)

from src.models.openfold3.config import PREVIEW2, RELEASES, OpenFold3Config, PrecisionPolicy  # noqa: E402
from src.models.openfold3.heads import check_supported  # noqa: E402
from src.models.openfold3.model import fold  # noqa: E402
from src.models.openfold3.trunk import Draws, unbatch  # noqa: E402
from src.models.openfold3.weights import load_params  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402

try:
    from src.models.openfold3.offload import residency_from_offload as package_residency  # noqa: E402
    from src.models.openfold3.offload_rules import RULES as OFFLOAD_RULES  # noqa: E402
    from src.runtime import offload_list  # noqa: E402
except ImportError:  # a package from before the offload list (OF3_PACKAGE_ROOT), which runs --offload none only
    package_residency = OFFLOAD_RULES = offload_list = None
from src.runtime.policy import FastPolicy  # noqa: E402

DEFAULT_TRIMUL_BAND = 256
PHASES = ("trunk", "diffusion", "heads")   # the order of fold's on_phase (src/models/openfold3/model.py:95,107,114)
HOST_LOGITS = ("pae_logits", "pde_logits")  # [samples, N, N, 64] each, which heads.confidence_heads keeps on the host
POSITIONS = "diffusion_samples/atom_positions"  # the name compare_outputs.py reads (compare_outputs.py:20)
RESOLVED_PRECISION = {
    "native": "float32; fused trunk kernels and flash attention in IEEE float32; cuBLAS products and pair-bias "
              "projections in TF32",
    "fp32": "float32, TF32 off",
    "bf16": "trunk stacks in BF16 on the fused kernels; the rest float32, TF32 off",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--batch", type=Path, help="a featurized batch (the smoke); or --input-file, the runner contract")
    p.add_argument("--weights", type=Path)
    p.add_argument("--release", default="preview2", choices=sorted(RELEASES))
    p.add_argument("--mode", default="store", choices=["store", "recompute"])
    p.add_argument("--precision", default="native", choices=["native", "fp32", "bf16"])
    p.add_argument("--recycles", type=int, default=OpenFold3Config.num_recycles)
    p.add_argument("--samples", type=int, default=OpenFold3Config.num_samples)
    p.add_argument("--steps", type=int, default=OpenFold3Config.diffusion_steps)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trimul-band", type=int, default=None,
                   help=f"rows per triangle multiplication band, 0 for one band (default {DEFAULT_TRIMUL_BAND} in "
                        "recompute mode, one band in store mode)")
    if OFFLOAD_RULES is not None:
        offload_list.add_arguments(p, OFFLOAD_RULES)
    else:   # a package from before the list: the flags, to refuse every list but none (below)
        p.add_argument("--offload", default=None)
        p.add_argument("--chain", default=None)
    p.add_argument("--repeat", type=int, default=1, help="forwards with the same seed: 2 gives a cold and a warm one")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-heads", action="store_true", help="stop after the sampler")
    p.add_argument("--probe-confidence", action="store_true",
                   help="record the memory at each stage of the confidence heads in the status file")
    p.add_argument("--out", type=Path)
    p.add_argument("--out-skip-large", action="store_true",
                   help="leave the [N, N] outputs (LARGE_OUTPUTS) out of --out; --probe-confidence hashes every output")
    p.add_argument("--status", type=Path)
    arm = p.add_argument_group("the runner contract of the benchmark arms (tools/tier2_reference/runner.py:35-56)")
    arm.add_argument("--input-file", type=Path, help="the converted input of BioIR OpenFold3 at one length")
    arm.add_argument("--batch-root", type=Path, help="the folder whose batch/bench_n<tokens>.npz native made of it")
    arm.add_argument("--output-dir", type=Path)
    arm.add_argument("--weights-dir", type=Path, help="the folder of the release's checkpoint")
    arm.add_argument("--warmup", action="store_true", help="a first forward before the timed one")
    arm.add_argument("--status-json", type=Path)
    arm.add_argument("--dry-run", action="store_true", help="check the input, the batch and the weights, fold nothing")
    args = p.parse_args(argv)
    args.offload_list, args.fold_offload = None, {}
    if OFFLOAD_RULES is None:
        if args.offload not in (None, "none") or args.chain is not None:
            p.error(f"the package at {PACKAGE} has no offload list, so it runs --offload none only: drop --offload and "
                    "--chain")
    else:
        # The list, which the port's rules and its residency check (src/models/openfold3/offload.py). The driver sets
        # no prefetch depth, so the fold keeps its default copy plan.
        try:
            args.offload_list = offload_list.from_args(args, OFFLOAD_RULES, mode=args.mode)
            package_residency(args.offload_list)
            args.fold_offload = {"offload": args.offload_list}
        except ValueError as exc:   # offload_list.OffloadError among them
            p.error(str(exc))
    if "trunk" in pair_phases(args) and args.precision == "bf16":
        p.error("the pair in host memory in the trunk is a float32 pair: use --precision native or fp32")
    contract = ("input_file", "batch_root", "output_dir", "weights_dir", "warmup", "status_json", "dry_run")
    if args.input_file is None:
        if args.batch is None or args.weights is None:
            p.error("give --batch and --weights (the smoke), or --input-file (the runner contract)")
        if any(getattr(args, key) for key in contract):
            p.error("--batch-root, --output-dir, --weights-dir, --warmup, --status-json and --dry-run belong to "
                    "--input-file")
        return args
    if args.batch or args.weights or args.out or args.out_skip_large or args.status or args.repeat != 1 \
            or args.no_heads:
        p.error("--input-file takes --weights-dir, --output-dir, --warmup and --status-json, not --batch, --weights, "
                "--out, --out-skip-large, --status, --repeat or --no-heads")
    if args.release != PREVIEW2.name:
        p.error("the benchmark arms run preview2, the model of BioIR OpenFold3 (owner decision 118)")
    missing = [f"--{key.replace('_', '-')}" for key in ("batch_root", "output_dir", "weights_dir")
               if getattr(args, key) is None]
    if not args.dry_run and args.status_json is None:
        missing.append("--status-json")
    if missing:
        p.error(f"--input-file needs {', '.join(missing)}")
    try:
        args.timed_forwards = op_marks.timed_forwards()
        args.op_marks = op_marks.marks_mode(args.warmup, args.timed_forwards)   # 1, smoke or off
        args.profile_window = op_marks.switch(op_marks.PROFILE_WINDOW)
    except ValueError as exc:
        p.error(str(exc))
    return args


def load_batch(path: Path, device) -> dict:
    """The batch of ``tools/parity/openfold3/batch.py`` without its batch axis, every array as a tensor."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: torch.from_numpy(np.array(data[key])) for key in data.files if key != "meta"}
    return {key: value.to(device) for key, value in unbatch(arrays).items()}


def commits() -> dict:
    """The commit of the package that folds, and of this driver when ``OF3_PACKAGE_ROOT`` names another checkout."""
    if PACKAGE == REPO:
        return {"commit": commit()}
    try:
        package = subprocess.run(["git", "-C", str(PACKAGE), "describe", "--always", "--dirty", "--abbrev=7"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        package = "unknown"
    return {"commit": package, "driver_commit": commit(), "package_root": str(PACKAGE)}


def takes_confidence_probe() -> bool:
    """Whether the package's ``fold`` takes ``confidence_probe``. A package without the probe marks folds without
    them, so one driver folds both sides of a comparison."""
    return "confidence_probe" in inspect.signature(fold).parameters


def digest_rows(digests: dict) -> dict:
    """``output_digests`` as the status file's rows, with a ``LOGITS`` line for each of ``HOST_LOGITS`` in the log."""
    rows = {key: {"dtype": dtype, "shape": list(shape), "sha256": sha} for key, (dtype, shape, sha) in digests.items()}
    for key in HOST_LOGITS:
        if key in rows:
            print(f"LOGITS {key} sha256={rows[key]['sha256']} shape={rows[key]['shape']}", flush=True)
    return rows


def output_digests(out: dict) -> dict:
    """The dtype, shape and SHA-256 of the bytes of every output, so that repeats compare every array bit for bit
    without keeping a copy of the outputs on the device."""
    rows = {}
    for key, value in out.items():
        array = value.detach().cpu().contiguous()
        rows[key] = (str(array.dtype), tuple(array.shape),
                     hashlib.sha256(array.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return rows


def pair_phases(args) -> tuple:
    """The phases of the list's pair item, none without one or without a list."""
    return args.offload_list.phases("pair") if args.offload_list is not None else ()


def host_batch_inputs(args) -> tuple:
    """The batch inputs that stay in host memory: with the pair in host memory in the trunk, the inputs over the token
    pairs (``offload.PAIR_INPUTS``), else none."""
    if "trunk" not in pair_phases(args):
        return ()
    from src.models.openfold3.offload import PAIR_INPUTS  # a package with the trunk phase has it
    return PAIR_INPUTS


def batch_on_device(batch: dict, args) -> dict:
    """The batch on the run's device, except the inputs of :func:`host_batch_inputs` (``offload.place_batch``)."""
    if not host_batch_inputs(args):
        return {key: value.to(args.device) for key, value in batch.items()}
    from src.models.openfold3.offload import place_batch
    return place_batch(batch, args.device, args.offload_list)


def offload_settings(args) -> dict:
    """The offload fields of the settings and the status file, as the AF3 driver writes them, and the batch inputs
    that stay in host memory."""
    offload = args.offload_list
    return {"offload": offload.text if offload else "none", "chain": offload.chain if offload else None,
            "sampler_bands": offload.sampler_bands if offload else False,
            "host_batch_inputs": list(host_batch_inputs(args))}


def offload_keywords(args) -> dict:
    """The ``fold`` keyword of the list, ``offload``, none for a package from before it, which folds the other modes."""
    return dict(args.fold_offload)


def backend_for(args) -> str:
    """The kernels of the run: Triton on a GPU, the reference backend on the CPU."""
    return "triton" if args.device.startswith("cuda") else "torch"


def policy_for(args) -> FastPolicy:
    """The policy of the run. Triangle multiplication runs in bands of ``DEFAULT_TRIMUL_BAND`` rows in recompute mode
    and in the offload's trunk phase, where one band would copy the whole grid to the GPU, and as one band otherwise.
    The Triton contraction keeps its bits in any band that is a multiple of 16 (``src/runtime/pair_stream.py``)."""
    band = args.trimul_band
    if band is None:
        trunk_phase = "trunk" in pair_phases(args)
        band = DEFAULT_TRIMUL_BAND if args.mode == "recompute" or trunk_phase else 0
    dtype = PrecisionPolicy(args.precision).trunk_dtype
    return FastPolicy(backend=backend_for(args), dtype=dtype, trimul_band_rows=band or None)


class Phases:
    """Wall time and the allocated and reserved peaks of each phase of one forward. ``probe(stage, sample)`` records
    the allocated memory and the peak since the phase start at a stage of the confidence heads."""

    def __init__(self, cuda: bool):
        self.cuda, self.rows, self.start, self.start_allocated, self.probe_rows = cuda, {}, None, None, []

    def _allocated(self):
        return torch.cuda.memory_allocated() / GIB if self.cuda else None

    def begin(self):
        self._sync()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        self.start_allocated = self._allocated()
        self.start = time.perf_counter()

    def __call__(self, name: str):
        self._sync()
        row = {"seconds": time.perf_counter() - self.start, "start_allocated_gib": self.start_allocated}
        if self.cuda:
            row["allocated_peak_gib"] = torch.cuda.max_memory_allocated() / GIB
            row["reserved_peak_gib"] = torch.cuda.max_memory_reserved() / GIB
            torch.cuda.reset_peak_memory_stats()
        self.rows[name] = row
        self.start_allocated = self._allocated()
        self.start = time.perf_counter()

    def probe(self, stage: str, sample):
        self._sync()
        peak = torch.cuda.max_memory_allocated() / GIB if self.cuda else None
        self.probe_rows.append({"stage": stage, "sample": sample, "allocated_gib": self._allocated(),
                                "peak_allocated_gib": peak})

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.input_file is not None:
        return run_arm(args)
    release = RELEASES[args.release]
    cuda = args.device.startswith("cuda")
    settings = dict(release=release.name, mode=args.mode, precision=args.precision,
                    resolved_precision=RESOLVED_PRECISION[args.precision] if cuda else "float32 on the CPU",
                    recycles=args.recycles,
                    samples=args.samples, steps=args.steps, seed=args.seed, device=args.device,
                    allocator=allocator_in_effect(), batch=str(args.batch), weights=str(args.weights),
                    **offload_settings(args), **attention_kernel.in_effect(backend_for(args)), **commits())
    if args.status:
        args.status.unlink(missing_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = PrecisionPolicy(args.precision).allow_tf32
    torch.backends.cudnn.allow_tf32 = PrecisionPolicy(args.precision).allow_tf32
    stage = "load"
    runs = []
    out = first_digests = None
    identical = True
    try:
        params = load_params(args.weights, release=release)
        batch = load_batch(args.batch, "cpu")
        if not args.no_heads:
            check_supported(release, batch)  # on the CPU, before the weights and the batch reach the GPU
        params, batch = params.to(args.device), batch_on_device(batch, args)
        settings.update(tokens=int(batch["token_mask"].shape[0]), atoms=int(batch["atom_mask"].shape[0]),
                        msa_rows=int(batch["msa"].shape[0]), policy=repr(policy_for(args)))
        print(json.dumps(settings), flush=True)
        for repeat in range(args.repeat):
            stage = f"forward_{repeat}"
            out = None  # free the earlier forward's outputs, so that they do not count in this run's peak
            phases = Phases(cuda)
            generator = torch.Generator(device=args.device).manual_seed(args.seed)
            phases.begin()
            start = time.perf_counter()
            probing = args.probe_confidence and takes_confidence_probe()
            probe = {"confidence_probe": phases.probe} if probing else {}
            out = fold(params, batch, policy=policy_for(args), mode=args.mode, num_recycles=args.recycles,
                       num_samples=args.samples, steps=args.steps, draws=Draws(generator=generator),
                       heads=not args.no_heads, on_phase=phases, **probe, **offload_keywords(args))
            if cuda:
                torch.cuda.synchronize()
            runs.append({"forward_s": time.perf_counter() - start, "phases": phases.rows})
            if args.probe_confidence:
                runs[-1]["confidence_probe"] = phases.probe_rows if probing else None
            if cuda:
                runs[-1]["allocated_peak_gib"] = max(row.get("allocated_peak_gib") for row in phases.rows.values())
                runs[-1]["reserved_peak_gib"] = max(row.get("reserved_peak_gib") for row in phases.rows.values())
            digests = output_digests(out)
            if first_digests is None:
                first_digests = digests
            else:
                identical = identical and digests == first_digests
            print(f"FORWARD {repeat} {json.dumps(runs[-1])}", flush=True)
    except Exception as exc:  # the status contract classifies every failure
        traceback.print_exc()
        failure, line = classify(exc, ceiling_rules())
        if args.status:
            write_status(args.status, status="failed", failure_class=failure, stage=stage, first_error_line=line,
                         settings=settings, runs=runs)
        return EXIT_MEMORY if failure in ("framework_oom", "outside_allocator") else 1
    positions = out["atom_positions_predicted"]
    finite = bool(torch.isfinite(positions).all())
    peaks = [row.get("allocated_peak_gib") for run in runs for row in run["phases"].values()]
    reserved = [row.get("reserved_peak_gib") for run in runs for row in run["phases"].values()]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: value.detach().float().cpu().numpy() for key, value in out.items()
                  if not (args.out_skip_large and key in LARGE_OUTPUTS)}
        np.savez(args.out, **arrays, **{POSITIONS: arrays["atom_positions_predicted"]})
    if args.status:
        write_status(args.status, status="fit" if finite else "nonfinite", stage="done", coords_finite=finite,
                     allocated_peak_gib=max(peaks) if cuda else None,
                     reserved_peak_gib=max(reserved) if cuda else None, repeats_bit_identical=identical,
                     settings=settings, runs=runs,
                     **({"output_sha256": digest_rows(first_digests)} if args.probe_confidence else {}))
    print(f"DONE coords_finite={finite}", flush=True)
    return 0 if finite else EXIT_NONFINITE


# ---- the runner contract of the benchmark arms ------------------------------------------------------------------------

PROGRAM = "streamfold-openfold3"
MEMORY_CLASSES = ("framework_oom", "outside_allocator")  # as tools/tier2_reference/runner.py:176,191 counts them
# pae and pde hold 5 x N^2 x 64 float32 values each, 1.3 GiB at 1024 tokens and 21 GiB at 4096. The smokes, which
# benchmarks/tier2/port_ok.sh compares bit for bit, run at 1024 tokens and keep every array
LARGE_OUTPUTS, LARGE_OUTPUT_TOKENS = ("zij_trunk", "distogram_logits", "pae_logits", "pde_logits"), 1024
ASSETS = REPO / "tools" / "bioir_reference" / "assets_fuse_openfold3_preview2.json"  # the reference's checked assets


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def files_digest(paths) -> str:
    """The batch tool's SHA-256 of its input files, ``array_digest({}, files)`` of tools/parity/openfold3/_common.py:
    each file's name and bytes in order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"file|{Path(path).name}|".encode())
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def bench_input(input_file, batch_root, release=PREVIEW2) -> dict:
    """The checked Tier 2 record of ``input_file`` and the batch that native 0.4.3 made of it, or ValueError."""
    path = Path(input_file).resolve()
    record = json.loads((path.parent / "metadata.json").read_text())
    if record.get("program") != "openfold3-p2" or Path(record["input_file"]) != path:
        raise ValueError(f"{path} is not the converted OpenFold3 preview2 input that its record names")
    for file_key, hash_key in (("input_file", "input_sha256"), ("msa_file", "msa_sha256")):
        if sha256(record[file_key]) != record[hash_key]:
            raise ValueError(f"converted input SHA-256 mismatch: {record[file_key]}")
    batch = Path(batch_root) / "batch" / f"bench_n{record['tokens']}.npz"
    with np.load(batch, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
    files = [record["input_file"], record["msa_file"]]
    input_digest = files_digest(files)
    if meta.get("input_files") != files:
        from tools.input_relocation import previous_input_identity

        previous = previous_input_identity(record)
        if previous is not None and meta.get("input_files") == previous["input_files"]:
            files, input_digest = previous["input_files"], previous["files_digest"]
    manifest = json.loads(ASSETS.read_text())
    checks = {"input_files": (meta.get("input_files"), files), "input_sha256": (meta.get("input_sha256"),
                                                                                 input_digest),
              "tokens": (meta.get("token_count"), record["tokens"]),
              "native_version": (meta.get("native_version"), release.native_version),
              "checkpoint_sha256": (meta.get("checkpoint_sha256"), release.sha256),
              "manifest_checkpoint_sha256": (manifest["checkpoint"]["sha256"], release.sha256),
              "ccd_sha256": ((meta.get("ccd") or {}).get("sha256"), manifest["ccd"]["sha256"]),
              "msa_masked_real": (meta.get("msa_masked_real"), 0)}
    differ = [key for key, (got, want) in checks.items() if got is None or got != want]
    if differ:
        raise ValueError(f"the batch {batch} differs from the input {path} in {', '.join(differ)}")
    facts = {key: meta.get(key) for key in ("token_count", "atom_count", "msa_rows", "native_version",
                                            "native_commit", "checkpoint_sha256", "input_sha256", "tools_commit")}
    facts.update(npz_sha256=sha256(batch), ccd_sha256=meta["ccd"]["sha256"])
    return {"record": record, "batch": str(batch), "batch_facts": facts}


def outputs_of(out, tokens) -> dict:
    """The arrays that compare_outputs.py compares, without the pair outputs above ``LARGE_OUTPUT_TOKENS``."""
    arrays = {key: value.detach().float().cpu().numpy() for key, value in out.items()
              if tokens <= LARGE_OUTPUT_TOKENS or key not in LARGE_OUTPUTS}
    return {**arrays, POSITIONS: arrays["atom_positions_predicted"]}


def failed_row(cuda: bool) -> dict:
    """The row of a forward that raised, with the peaks since the last reset, the start of its failing phase, as the
    runner records them (tools/tier2_reference/measurement.py:65-68)."""
    return {"execute_s": None, "coords_finite": False, "phases": {},
            "allocated_peak_gib": torch.cuda.max_memory_allocated() / GIB if cuda else None,
            "reserved_peak_gib": torch.cuda.max_memory_reserved() / GIB if cuda else None}


def run_arm(args) -> int:
    """One run under the runner contract: every check before CUDA, the forwards, the status and the outputs."""
    from tools.tier2_reference import runner

    release = RELEASES[args.release]
    cuda = args.device.startswith("cuda")
    status_path = args.status_json
    if status_path is not None:
        status_path.unlink(missing_ok=True)
    weights = Path(args.weights_dir) / release.checkpoint
    requested = {"model": "openfold3", "samples": args.samples, "recycles": args.recycles, "steps": args.steps,
                 "seed": args.seed, "warmup": args.warmup}
    settings = {"mode": args.mode, "precision": args.precision, "release": release.name,
                "resolved_precision": RESOLVED_PRECISION[args.precision] if cuda else "float32 on the CPU",
                "policy": repr(policy_for(args)), **offload_settings(args),
                **attention_kernel.in_effect(backend_for(args))}
    status = {"memory_counter": "PyTorch CUDA caching allocator",
              "memory_interval": "maximum across the forwards' phase peaks, each phase from a reset at its start; "
                                 "the batch load and the output copy are outside",
              "forwards": [], "weights": str(weights)}
    stage, rows, pending = "input", [], False
    torch.backends.cuda.matmul.allow_tf32 = PrecisionPolicy(args.precision).allow_tf32
    torch.backends.cudnn.allow_tf32 = PrecisionPolicy(args.precision).allow_tf32
    try:
        # every input and weight check before CUDA and before any forward
        found = bench_input(args.input_file, args.batch_root, release)
        status.update(converted_input=found["record"], batch=found["batch"], batch_facts=found["batch_facts"],
                      weights_sha256=release.sha256, checkpoint={"path": str(weights), "sha256": release.sha256})
        # stop rule 8's two values, at the top of the status as BioIR writes them (collect.py, of3_input)
        status.update(ccd_in_use={"sha256": found["batch_facts"]["ccd_sha256"]},
                      msa_depth=found["batch_facts"]["msa_rows"])
        if not weights.is_file():
            raise FileNotFoundError(f"no checkpoint {weights}")
        sidecar = weights.with_name(weights.name + ".sha256")  # the download's record, beside each file
        if sidecar.is_file() and sidecar.read_text().split()[0] != release.sha256:
            raise ValueError(f"{sidecar} names another checkpoint than {release.name}'s")
        batch = load_batch(Path(found["batch"]), "cpu")
        check_supported(release, batch)
        if args.dry_run:
            print(json.dumps(dict(program=PROGRAM, requested=requested, **settings, input=found,
                                  weights=status["weights"], checkpoint=status["checkpoint"]), indent=2, default=str))
            return 0
        stage = "load"
        params = load_params(weights, release=release)  # its SHA-256 check runs on the CPU, before CUDA starts
        if cuda:
            status.update(runner.device_identity(torch))
        params, batch = params.to(args.device), batch_on_device(batch, args)
        forwards = 1 + args.timed_forwards if args.warmup else 1
        for index in range(forwards):
            stage = "first_forward" if args.warmup and index == 0 else "forward"
            out = None  # free the earlier forward's outputs, so that they do not count in this run's peak
            if index and cuda:
                torch.cuda.empty_cache()
            pending = True
            phases = Phases(cuda)
            generator = torch.Generator(device=args.device).manual_seed(args.seed)
            phases.begin()
            start = time.perf_counter()
            with op_marks.marks_if(op_marks.marks_on(args.op_marks, index), "openfold3"):
                out = fold(params, batch, policy=policy_for(args), mode=args.mode, num_recycles=args.recycles,
                           num_samples=args.samples, steps=args.steps, draws=Draws(generator=generator),
                           on_phase=phases, **offload_keywords(args))
            if cuda:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            finite = bool(torch.isfinite(out["atom_positions_predicted"]).all())
            phase_rows = {name: {"seconds": row["seconds"], "allocated_gib": row.get("allocated_peak_gib"),
                                 "reserved_gib": row.get("reserved_peak_gib")} for name, row in phases.rows.items()}
            peak = [row["allocated_gib"] for row in phase_rows.values() if row["allocated_gib"] is not None]
            reserved = [row["reserved_gib"] for row in phase_rows.values() if row["reserved_gib"] is not None]
            rows.append({"execute_s": seconds, "allocated_peak_gib": max(peak, default=None),
                         "reserved_peak_gib": max(reserved, default=None), "coords_finite": finite,
                         "phases": phase_rows})
            pending = False
            op_marks.save_forward(args.op_marks, rows[-1], index, args.output_dir,   # SF_OP_MARKS=smoke only
                                  lambda path: np.savez(path, **outputs_of(out, found["record"]["tokens"])))
            print(f"FORWARD {index + 1}/{forwards} {json.dumps(rows[-1])}", flush=True)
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
            status["output"] = {"samples": int(out["atom_positions_predicted"].shape[0]),
                                "token_count": int(batch["token_mask"].sum().item())}
            if args.profile_window:
                stage, out = "profile_window", None
                if cuda:
                    torch.cuda.empty_cache()
                status["profile_window"] = op_marks.profile(
                    lambda on_phase: window_fold(params, batch, args, cuda, on_phase), model="openfold3",
                    phases=PHASES, out_dir=args.output_dir, label=PROGRAM, samples=args.samples)
        else:
            status.update(status="error", failure_class="other", stage=stage, coords_finite=False,
                          first_error_line="non-finite coordinates")
        status.update(peak_phase=max(timed["phases"], key=lambda k: timed["phases"][k]["allocated_gib"] or 0),
                      phases=timed["phases"])
    except BaseException as exc:
        if pending:
            rows.append(failed_row(cuda))
        failure_class, line = classify(exc, ceiling_rules())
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
        memory_stats=memory_stats_or_none())   # the length driver's fallback after a failure (ceiling_probe.py)
    packages = runner.versions()
    packages["triton"] = triton_version()
    # the settings that the fold ran, in the layout of native's adapter (tools/boltz2_reference/adapter.py:154,
    # 249-253), which the collector reads (tools/tier2_reference/collect.py:305-310). The port runs no CUDA graph
    status["resolved_settings"] = {"cli": {"seed": args.seed}, "runtime": {
        "trunk_passes": args.recycles + 1, "cuda_graph": False,
        "predict_args": {"recycling_steps": args.recycles, "sampling_steps": args.steps,
                         "diffusion_samples": args.samples}}}
    # the raw setting, as the Boltz-2 port and native's adapters write it; the collector names it (collect.py, ALLOCATOR)
    status.update(program=PROGRAM, requested=requested, **settings, versions=packages,
                  allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), code_version=commit(), job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    status = json.loads(json.dumps(status, default=str))
    write_status(status_path, **status)
    print("TIER2_STATUS " + json.dumps(status), flush=True)
    if status["status"] == "fit":
        return 0
    if status["failure_class"] in MEMORY_CLASSES:
        return EXIT_MEMORY
    return EXIT_NONFINITE if (status["first_error_line"] or "").startswith("non-finite") else 1


def window_fold(params, batch, args, cuda, on_phase):
    """The profile window's fold (``op_marks.profile``): the run's settings at ``op_marks.WINDOW``'s recycles and
    steps. ``on_phase(name)`` follows the phase mark at the end of each phase. It adds no row to ``forwards``."""
    phases = Phases(cuda)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    phases.begin()

    def mark(name):
        phases(name)
        on_phase(name)
    fold(params, batch, policy=policy_for(args), mode=args.mode, num_recycles=op_marks.WINDOW["recycles"],
         num_samples=args.samples, steps=op_marks.WINDOW["steps"], draws=Draws(generator=generator), on_phase=mark)


def triton_version():
    try:
        import triton
    except ImportError:
        return None
    return triton.__version__


if __name__ == "__main__":
    sys.exit(main())
