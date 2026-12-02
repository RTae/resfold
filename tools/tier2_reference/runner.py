#!/usr/bin/env python3
"""Run one native Tier 2 program using the length gate's status contract."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path[1:1] = [str(REPO / "benchmarks"), str(REPO / "benchmarks" / "run")]

from tools.boltz2_reference import adapter as boltz_adapter  # noqa: E402
from tools.tier2_reference.inputs import sha256, verify_input  # noqa: E402
from tools.tier2_reference.sources import activate_source  # noqa: E402

BIOIR = "bioir-boltz2"
BIOIR_OF3 = "bioir-openfold3-preview2"
OPENFOLD3_P2 = "openfold3-p2"   # native OpenFold3 0.4.3, the control of BioIR OpenFold3 preview2
DEFAULTS = {
    # the only programs that this runner starts, with their standalone counts; main refuses every other name
    "lmi4boltz": dict(model="boltz2", samples=1, recycles=3, steps=200),
    "boltz2": dict(model="boltz2", samples=1, recycles=3, steps=200),
    BIOIR: dict(model="boltz-2", samples=5, recycles=3, steps=200),
    BIOIR_OF3: dict(model="openfold3", samples=5, recycles=3, steps=200),
    OPENFOLD3_P2: dict(model="of3-p2-155k", samples=5, recycles=3, steps=200),
}
# The programs that load the checkpoint of an asset manifest and keep every cache under --cache-root
MANIFEST_PROGRAMS = {BIOIR: "BioIR", BIOIR_OF3: "BioIR", OPENFOLD3_P2: "native OpenFold3 preview2"}


def parse_args(program):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_weights_arguments(parser)   # --weights-dir, and --weights-seed for MegaFold (end of the module)
    parser.add_argument("--asset-manifest", type=Path,
                        help="BioIR and native OpenFold3 preview2: the local assets and their SHA-256")
    parser.add_argument("--cache-root", type=Path,
                        help="BioIR and native OpenFold3 preview2: one folder outside /home for every cache")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="BioIR Boltz-2 only: BioIR's default CUDA graph of the diffusion module")
    parser.add_argument("--model")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--recycles", type=int, help="additional trunk passes; three means four passes")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--status-json", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="print native arguments without importing model code")
    args = parser.parse_args()
    args.program = program
    for key, default in DEFAULTS[args.program].items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.samples < 1 or args.steps < 1 or args.recycles < 0:
        parser.error("samples and steps must be positive, recycles must be nonnegative")
    if args.cuda_graph and program != BIOIR:
        # Eager in every other arm. Only the graph arm of the gate's part "OpenFold3 preview2 and the BioIR CUDA
        # graph" runs BioIR Boltz-2 with BioIR's default graph (benchmarks/fuse/ceiling_probe.py, BioIR-Boltz2-graph)
        parser.error("--cuda-graph applies to BioIR Boltz-2 only")
    if program in MANIFEST_PROGRAMS:
        if args.weights_dir is not None or args.model != DEFAULTS[program]["model"]:
            parser.error(f"{MANIFEST_PROGRAMS[program]} loads the model of its asset manifest, so it takes no "
                         "--weights-dir or --model")
        if not args.dry_run and (args.asset_manifest is None or args.cache_root is None):
            parser.error(f"--asset-manifest and --cache-root are required for a {MANIFEST_PROGRAMS[program]} run")
    elif args.asset_manifest is not None or args.cache_root is not None:
        parser.error("--asset-manifest and --cache-root apply to BioIR and native OpenFold3 preview2 only")
    elif program not in SEEDED_PROGRAMS:
        args.weights_dir = args.weights_dir or Path("/mnt/fuse4_data/tae/weights/programs") / args.program
    if not args.dry_run and args.status_json is None:
        parser.error("--status-json is required for a measured run")
    return check_seeded(parser, args)


def versions():
    result = {}
    for package in ("torch", "boltz", "cuequivariance-torch", "cuequivariance-ops-torch-cu12"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def device_identity(torch):
    """Read the CUDA-visible card, not nvidia-smi's first physical card."""
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    result = subprocess.run(
        ["nvidia-smi", f"--id={uuid}", "--query-gpu=name,uuid,pci.bus_id,driver_version",
         "--format=csv,noheader"], check=True, capture_output=True, text=True)
    values = [value.strip() for value in result.stdout.strip().split(",")]
    if len(values) != 4:
        raise RuntimeError("nvidia-smi did not identify the CUDA-visible card")
    return dict(zip(("gpu", "gpu_uuid", "pci_bus", "driver"), values))


def main(program):
    # Protenix and Chai-1 left Tier 2, so they have no runner here (tools/tier2_reference/sources.py). MegaFold
    # runs seeded random weights, for length, memory and time only (the gate's part of 2026-10-07).
    if program not in DEFAULTS:
        raise ValueError(f"Unsupported or parked native runner program: {program}")
    args = parse_args(program)
    adapter = native_adapter(program)   # boltz_adapter, or MegaFold's adapter (end of the module)
    requested = {key: getattr(args, key) for key in ("model", "samples", "recycles", "steps", "seed", "warmup")}
    if args.dry_run:
        paths = {key: getattr(args, key) and str(getattr(args, key)) for key in ("asset_manifest", "cache_root")}
        if program in (BIOIR, BIOIR_OF3):
            from tools.bioir_reference.adapter import resolve_settings

            plan = dict(settings=resolve_settings(program, args.samples, args.recycles, args.steps, args.seed,
                                                  args.cuda_graph), **paths)
        elif program in OPENFOLD3_WRAPPERS:
            runner_settings = OPENFOLD3_WRAPPERS[program]().runner_settings

            plan = dict(runner_yaml=runner_settings(args), **paths)
        else:
            plan = adapter.dry_plan(args)
        print(json.dumps(dict(program=args.program, requested=requested, **plan), indent=2))
        return 0

    from gate_status import ceiling_rules, classify, commit, write_status

    from tools.tier2_reference.measurement import Measurement

    measurement = None
    metadata = {}
    try:
        if program in (BIOIR, BIOIR_OF3):
            # BioIR checks its own input, source pins, platform and assets (tools/bioir_reference/adapter.py)
            from tools.bioir_reference.adapter import execute as bioir_execute
            from tools.bioir_reference.dispatch import Dispatch, GraphDispatch
            from tools.bioir_reference.platform import offline_process

            # Every cache goes under one folder before CUDA starts and before BioIR reads its cache settings
            offline_process(args.cache_root)
            measurement = Measurement(args.warmup)
            metadata.update(bioir_execute(args, measurement, GraphDispatch() if args.cuda_graph else Dispatch()))
        elif program in OPENFOLD3_WRAPPERS:
            # Each OpenFold3 wrapper checks its own source, assets, input, kernels and checkpoint keys
            from tools.bioir_reference.platform import offline_process
            p2_execute = OPENFOLD3_WRAPPERS[program]().execute

            offline_process(args.cache_root)       # every cache under one folder, before CUDA starts
            measurement = Measurement(args.warmup)
            metadata.update(p2_execute(args, measurement))
        else:
            input_record = verify_input(args.input_file, args.program)
            metadata["converted_input"] = input_record
            source = activate_source(program)
            args.source_root = Path(source["path"])
            metadata["native_source"] = source
            measurement = Measurement(args.warmup)
            # The adapter imports its program before CUDA properties lazily initialize PyTorch's allocator.
            # Native Boltz-2 and LMI4Boltz both run boltz.main, and LMI chooses its allocator at import.
            # MegaFold sets none, and it reads its data by relative paths from its source folder.
            adapter.import_native(args)
            metadata.update(device_identity(measurement.torch))
            native = adapter.execute(args, measurement)
            metadata.update(native)
        if metadata.get("weights") and not metadata.get("weights_sha256"):
            metadata["weights_sha256"] = sha256(metadata["weights"])
        status = measurement.status()
    except BaseException as exc:
        if measurement is not None:
            metadata.update(measurement.metadata)
        status = measurement.status() if measurement is not None else {}
        if measurement is None or measurement.error is None:
            failure_class, line = classify(exc, ceiling_rules())
            status.update(status="oom" if failure_class in ("framework_oom", "outside_allocator") else "error",
                          failure_class=failure_class, first_error_line=line, stage="native runner",
                          coords_finite=False)
    status.update(metadata)
    packages = versions()
    packages.update(metadata.get("versions", {}))
    status.update(program=args.program, requested=requested, versions=packages,
                  allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), code_version=commit(),
                  job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    # BioIR's resolved configuration holds torch dtypes, which JSON cannot hold
    status = json.loads(json.dumps(status, default=str))
    write_status(args.status_json, **status)
    print("TIER2_STATUS " + json.dumps(status, default=str), flush=True)
    if status["status"] == "fit":
        return 0
    return 3 if status.get("failure_class") in ("framework_oom", "outside_allocator") else 1


# MegaFold builds random weights for its 1x1 model: memory/time only.
# Its default workload is 5 samples, 4 trunk passes and 200 steps.
MEGAFOLD = "megafold"
SEEDED_PROGRAMS = {MEGAFOLD: "MegaFold"}   # the programs that build random weights from --weights-seed
DEFAULTS[MEGAFOLD] = dict(model="megafold_1x1", samples=5, recycles=3, steps=200)


def add_weights_arguments(parser):
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--weights-seed", type=int,
                        help="MegaFold only: the seed of its random weights, which it builds instead of loading any")
    # The probe of MegaFold's command-line batch (owner, 2026-10-07): one forward of a batch of copies
    parser.add_argument("--one-batch", action="store_true",
                        help="MegaFold only: fold the samples as one batch of copies in one forward, as MegaFold's "
                             "command line does, in place of one forward of one copy for each sample")


def check_seeded(parser, args):
    """Refuse the weight arguments of other programs. MegaFold takes --weights-seed and its own model alone, and its
    paths become absolute, as its adapter changes to MegaFold's source folder before the import."""
    if args.program not in SEEDED_PROGRAMS:
        if args.weights_seed is not None:
            parser.error("--weights-seed applies to MegaFold only")
        if args.one_batch:
            parser.error("--one-batch applies to MegaFold only")
        return args
    name = SEEDED_PROGRAMS[args.program]
    if args.weights_dir is not None or args.model != DEFAULTS[args.program]["model"]:
        parser.error(f"{name} builds random weights for the model of its 1x1 configuration, so it takes no "
                     "--weights-dir or --model")
    if args.weights_seed is None:
        parser.error(f"{name} needs --weights-seed, the seed of its random weights")
    for key in ("input_file", "output_dir", "status_json"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).absolute())
    return args


def native_adapter(program):
    """The adapter of a native program that this runner starts through its own source: MegaFold's, or Boltz-2's for
    native Boltz-2 and LMI4Boltz. BioIR and native OpenFold3 preview2 have their own branches in main."""
    if program == MEGAFOLD:
        from tools.megafold_reference import adapter as megafold_adapter

        return megafold_adapter
    return boltz_adapter


# OpenDDE uses released weights. Nine recycles mean ten total trunk passes.
# parse_args selects its existing weights folder.
OPENDDE = "opendde"
DEFAULTS[OPENDDE] = dict(model="opendde", samples=5, recycles=9, steps=200)
_native_adapter = native_adapter


def native_adapter(program):  # noqa: F811
    """The adapter of a native program that this runner starts through its own source: OpenDDE's, else as above."""
    if program == OPENDDE:
        from tools.opendde_reference import adapter as opendde_adapter

        return opendde_adapter
    return _native_adapter(program)


# OpenFold3 preview2/release/PR wrappers share runner_settings and execute.
# pr.py selects the pinned PR head and profile from args.program.
def _openfold3_p2():
    from tools.openfold3_reference import p2

    return p2


def _openfold3_pr():
    from tools.openfold3_reference import pr

    return pr


OPENFOLD3_PR318 = "openfold3-pr318"   # PR #318 with the preview2 checkpoint, in its sweetspot
OPENFOLD3_PR321 = "openfold3-pr321"   # PR #321 with the OpenBind checkpoint and its low_mem preset
OPENFOLD3_WRAPPERS = {OPENFOLD3_P2: _openfold3_p2, OPENFOLD3_PR318: _openfold3_pr, OPENFOLD3_PR321: _openfold3_pr}
DEFAULTS[OPENFOLD3_PR318] = dict(model="of3-p2-155k", samples=5, recycles=3, steps=200)
DEFAULTS[OPENFOLD3_PR321] = dict(model="of3-ob-2025-06-30-174k", samples=5, recycles=3, steps=200)
MANIFEST_PROGRAMS[OPENFOLD3_PR318] = "OpenFold3 PR #318"
MANIFEST_PROGRAMS[OPENFOLD3_PR321] = "OpenFold3 PR #321"
# Native OpenFold3 v0.5.0 with the OpenBind checkpoint and #321's runner settings, the release control of #321 (owner
# decision 212). pr.py runs it too, with release.py's checks of the tag and the version.
OPENFOLD3_OB_RELEASE = "openfold3-ob-0.5.0"
OPENFOLD3_WRAPPERS[OPENFOLD3_OB_RELEASE] = _openfold3_pr
DEFAULTS[OPENFOLD3_OB_RELEASE] = dict(model="of3-ob-2025-06-30-174k", samples=5, recycles=3, steps=200)
MANIFEST_PROGRAMS[OPENFOLD3_OB_RELEASE] = "native OpenFold3 v0.5.0"
