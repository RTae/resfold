"""MegaFold at Tier 2's settings with seeded random weights, in the shared Tier 2 runner (upstream MegaFold, MIT license).

The part "MegaFold at Tier 2's settings and LMI4Boltz at 1 sample" of
note/6-archive/benchmark-v2-gate/03-tier-2.md sets it. MegaFold names no released trained
checkpoint, so each run builds the model of its 1x1 configuration with MegaFold's own random initialisation from one
seed, and its results cover length, memory and time only. The runner (tools/tier2_reference/runner.py) checks the
converted input and the source pin, puts the source on the import path and refuses a CPU run
(tools/tier2_reference/measurement.py:16-17). Then this adapter:

1. changes to MegaFold's source folder, as MegaFold reads its chemical component data by a relative path
   (benchmarks-models/megafold/megafold/inputs.py:203-213), and imports MegaFold. Its package imports its app, command line, configs,
   inputs, model and trainer (benchmarks-models/megafold/megafold/__init__.py).
2. sets MegaFold's parallel settings to one process, as the MSA module and the pairformer read them
   (benchmarks-models/megafold/megafold/model/megafold.py:1236,1507), and replaces MegaFold's logging method with the version of the
   MegaFold fork of the profiling runs. The pinned method asks for the process rank, which fails without a process
   group (benchmarks-models/megafold/megafold/model/megafold.py:10022-10024).
3. seeds PyTorch, NumPy and Python with WEIGHTS_SEED and builds the model on the CPU from the model section of
   benchmarks-models/megafold/configs/megafold_1x1.yaml, with its constraint embeddings off, as the command line passes no constraints
   (benchmarks-models/megafold/megafold/model/megafold.py:8980-8983). It records the SHA-256 of the weights, then moves the model to the
   GPU in evaluation mode. It checks that MegaFold's Triton attention kernel imported
   (benchmarks-models/megafold/megafold/model/attention.py:44-48) and that the model selects it (benchmarks-models/megafold/configs/megafold_1x1.yaml:34,
   benchmarks-models/megafold/megafold/model/megafold.py:8265,9436).
4. builds the input once, outside the timed calls, with MegaFold's own conversion: megafold_input_to_pdb_input with
   the alignment folder (benchmarks-models/megafold/megafold/inputs.py:2409-2447), no template search
   (benchmarks-models/megafold/megafold/inputs.py:3977-3986), then MegaFold's featuriser and collation. The forward then adds one blank
   template slot (benchmarks-models/megafold/megafold/model/megafold.py:9161-9168). It refuses an input whose token count differs, whose
   alignment holds more than one row, or whose alignment did not come from the converted file.
5. times each call of SAMPLES forwards of one copy, as MegaFold's evaluation draws its samples
   (benchmarks-models/megafold/megafold/trainer.py:1693-1706), with num_recycling_steps = recycles + 1, as MegaFold's trunk loop runs
   num_recycling_steps passes (benchmarks-models/megafold/megafold/model/megafold.py:9133-9139). Each forward runs MegaFold's inference
   precision: BF16 inputs and BF16 autocast (benchmarks-models/megafold/megafold/cli.py:60-64,343), with the sampler and the heads
   outside autocast (benchmarks-models/megafold/configs/megafold_1x1.yaml:42-46). The runner keeps each sample's coordinates and
   confidence logits on the GPU until the call ends, as MegaFold's evaluation keeps its samples' outputs on the GPU by
   default (samples_on_cpu, benchmarks-models/megafold/megafold/trainer.py:264,1266). It reseeds the samplers before each call, so the
   cold and the warm call draw the same samples. Each forward must call MegaFold's Triton attention kernel. It counts the denoiser calls of each forward:
   MegaFold's sampler adds a second-order correction to every step but the last, so 200 steps make 399 calls
   (benchmarks-models/megafold/megafold/model/megafold.py:2959-2974). The collector checks that count.

With the runner's --one-batch, each call is instead one forward of a batch of SAMPLES copies, as MegaFold's command
line folds its samples (benchmarks-models/megafold/megafold/cli.py:337-351): the input is built once for each copy, as the command line
builds it, and collated into one batch. This is the probe of the command line's batch (owner, 2026-10-07).

The record holds the random weights (seed, SHA-256, counts, config), the settings, the input, the kernel and denoiser
calls of each forward, the time and the peaks after each forward, and the output. Peaks reset once per call
(tools/tier2_reference/measurement.py:35-36), so the peaks after each forward are running peaks of the call.
After the last call the source check runs again, as a file that a run left in MegaFold's source would fail the next
run's check.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import random
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
MODEL = "megafold_1x1"
CONFIG = "configs/megafold_1x1.yaml"            # relative to MegaFold's source folder
WEIGHTS_SEED = 20260921                          # the seed of official AF3's random parameters (ceiling_probe.py:948)
GIB = 2**30
# MegaFold reads these switches at import (benchmarks-models/megafold/megafold/tensor_typing.py:98,125,134,139-140). The first three change
# its forward: type checks, a debug validation and DeepSpeed's checkpointing. A run with any of them set is refused.
REFUSED_SWITCHES = ("TYPECHECK", "DEBUG", "DEEPSPEED_CHECKPOINTING")
RECORDED_SWITCHES = (*REFUSED_SWITCHES, "USE_NIM", "IS_GITHUB_CI")
VERSIONS = ("torch", "triton", "deepspeed", "numpy", "liger-kernel", "colt5-attention", "frame-averaging-pytorch",
            "einops", "rdkit", "beartype", "jaxtyping", "environs")
SOURCE_FILES = ("megafold/model/megafold.py", "megafold/model/attention.py",
                "megafold/model/FusedEvoAttention/evoattention.py", "megafold/inputs.py", CONFIG)
PRECISION = ("BF16 inputs and BF16 autocast; the sampler, the confidence head and the distogram head run without "
             "autocast (megafold_1x1.yaml:42-46)")
SAMPLER = ("second order: each step but the last calls the denoiser twice, so a sample of S steps makes 2 S - 1 calls "
           "(benchmarks-models/megafold/megafold/model/megafold.py:2959-2974)")


def copies_per_forward(args) -> int:
    """The copies of the input in each forward: SAMPLES with --one-batch, else one."""
    return args.samples if getattr(args, "one_batch", False) else 1


def resolve_settings(args) -> dict:
    """MegaFold's settings for one run, from the runner's arguments, without any import."""
    copies = copies_per_forward(args)
    sampling = (f"one forward of a batch of {copies} copies, as MegaFold's command line draws its samples"
                if copies > 1 else "one forward of one copy for each sample, as MegaFold's evaluation draws its samples")
    return dict(
        model=MODEL, config=CONFIG, weights=dict(kind="random", seed=args.weights_seed, constraints=None),
        samples=args.samples, forwards_per_call=args.samples // copies, copies_per_forward=copies,
        sampling=sampling,
        num_recycling_steps=args.recycles + 1, trunk_passes=args.recycles + 1, num_sample_steps=args.steps,
        denoiser_calls_per_sample=2 * args.steps - 1, sampler=SAMPLER,
        seed=args.seed, warmup=bool(args.warmup), cuda_graph=False, precision=PRECISION, template_slots=1,
        use_optimized_evo="triton", return_confidence_head_logits=True, return_distogram_head_logits=False,
        outputs="each sample's coordinates and confidence logits kept on the GPU until the call ends")


def dry_plan(args) -> dict:
    """The dry run's plan of the shared runner."""
    return dict(settings=resolve_settings(args))


def import_native(args) -> None:
    """Import MegaFold from its pinned source folder, after the runner refused a CPU run."""
    switches = {key: os.environ.get(key) for key in RECORDED_SWITCHES}
    if any(switches[key] for key in REFUSED_SWITCHES):
        raise RuntimeError(f"MegaFold's switches {switches} change its forward: unset {', '.join(REFUSED_SWITCHES)}")
    if not os.environ.get("CUDA_HOME"):
        # DeepSpeed reads CUDA_HOME at import on a GPU node. The launcher loads CUDA 12.8 (benchmarks/programs/megafold/cuda.sh)
        raise RuntimeError("MegaFold's import needs CUDA_HOME: run it through benchmarks/tier2/ceiling.sh")
    source = Path(args.source_root).resolve()
    os.chdir(source)
    import megafold  # noqa: F401  the package imports its app, command line, configs, inputs, model and trainer
    import megafold.model.attention
    import megafold.model.megafold
    import megafold.tensor_typing as tensor_typing

    for module in (megafold, megafold.model.megafold, megafold.model.attention):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"MegaFold imported from outside its pinned source: {module.__file__}")
    if tensor_typing.should_typecheck or tensor_typing.IS_DEBUGGING:
        raise RuntimeError("MegaFold's type checks or debug validation are on, which change its forward")


def weights_digest(model) -> dict:
    """The SHA-256 of every tensor of the model's state, in its order, with each name, type and shape."""
    import torch

    digest = hashlib.sha256()
    dtypes = {}
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        dtypes[str(value.dtype)] = dtypes.get(str(value.dtype), 0) + 1
    return dict(sha256=digest.hexdigest(), tensors=sum(dtypes.values()), tensor_dtypes=dtypes,
                parameters=sum(p.numel() for p in model.parameters()))


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions() -> dict:
    result = {}
    for name in VERSIONS:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def seed_all(seed, torch, np) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # every device's generator too


def rank_safe_print(self, *values, **keywords):
    """The logging method of the MegaFold fork of the profiling runs. dist.get_rank() raises when there is no process
    group, and a run of one process creates none."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(*values, **keywords)


def read_input(path) -> dict:
    """The converted input (tools/tier2_reference/inputs.py, convert_megafold): one protein chain, its ID and its
    alignment folder, which must be the input's own folder."""
    spec = json.loads(Path(path).read_text())
    if set(spec) != {"input_id", "proteins", "msa_dir"} or len(spec["proteins"]) != 1:
        raise ValueError(f"{path}: expected one protein chain, its input_id and its msa_dir")
    if Path(spec["msa_dir"]).resolve() != Path(path).resolve().parent:
        raise ValueError(f"{path}: its alignment folder {spec['msa_dir']} is not the input's own folder")
    return spec


def execute(args, measurement) -> dict:
    """Build the model, run the timed calls and return the record. measurement times each call."""
    import megafold.data.msa_parsing as msa_parsing
    import megafold.model.attention as attention
    import numpy as np
    import torch
    from megafold.configs import MegaFoldConfig
    from megafold.distributed.parallel_info import get_parallel_info, set_parallel_info
    from megafold.inputs import (
        MegaFoldInput,
        collate_inputs_to_batched_atom_input,
        maybe_transform_to_atom_input,
        megafold_input_to_pdb_input,
    )
    from megafold.model.FusedLayernormLinear.fused_layernorm_linear import LayernormLinear
    from megafold.model.FusedTransition.fused_transition import FusedTransition
    from megafold.model.megafold import MegaFold
    from megafold.utils.model_utils import dict_to_device, dict_to_float_dtype

    from tools.megafold_reference.preflight import source_identity

    if not torch.cuda.is_available():
        raise RuntimeError("MegaFold's Tier 2 run requires CUDA; a CPU fallback is forbidden")
    source = Path(args.source_root).resolve()
    if Path.cwd().resolve() != source:
        raise RuntimeError(f"MegaFold must run from its source folder {source}, not {Path.cwd()}")
    spec = read_input(args.input_file)
    phases, runtime, calls, output = {}, {}, [], {}
    triton_calls, denoiser_calls = [0], [0]
    measurement.metadata.update({
        "program": args.program, "model": MODEL, "settings": resolve_settings(args),
        "versions": {**versions(), "torch_cuda": torch.version.cuda},
        "source_identity": {name: file_sha256(source / name) for name in SOURCE_FILES},
        "megafold_switches": {key: os.environ.get(key) for key in RECORDED_SWITCHES},
        "cuda_home": os.environ.get("CUDA_HOME"), "runtime": runtime, "calls": calls, "output": output,
        "phases": phases,
    })

    with ExitStack() as stack:
        if get_parallel_info() is None:
            set_parallel_info({"sp_size": 1, "sp_rank": 0})
        runtime["parallel_info"] = dict(get_parallel_info())
        if runtime["parallel_info"] != {"sp_size": 1, "sp_rank": 0}:
            raise RuntimeError(f"MegaFold's parallel settings are not one process: {runtime['parallel_info']}")
        stack.enter_context(patch.object(MegaFold, "print", rank_safe_print))
        kernel = attention.TritonEvoformer
        if kernel is None:
            raise RuntimeError("MegaFold's Triton attention kernel did not import (megafold/model/attention.py:44-48)")

        def counted_kernel(*values, **keywords):
            triton_calls[0] += 1
            return kernel(*values, **keywords)

        stack.enter_context(patch.object(attention, "TritonEvoformer", counted_kernel))

        # 3. The random weights, built on the CPU from one seed
        start = time.perf_counter()
        seed_all(args.weights_seed, torch, np)
        config = MegaFoldConfig.from_yaml_file(CONFIG, "model")
        config.constraints = None
        model = config.create_instance()
        phases["model_build_s"] = time.perf_counter() - start
        if model.use_optimized_evo != "triton" or model.constraints is not None:
            raise RuntimeError(f"MegaFold's model selects kernel {model.use_optimized_evo!r} and constraints "
                               f"{model.constraints!r}, not 'triton' and none")
        start = time.perf_counter()
        weights = weights_digest(model)
        phases["weights_sha256_s"] = time.perf_counter() - start
        measurement.metadata["random_weights"] = dict(
            seed=args.weights_seed, **weights, config=CONFIG, config_sha256=file_sha256(source / CONFIG),
            initialisation="MegaFold's own, from MegaFoldConfig.create_instance")
        start = time.perf_counter()
        model = model.cuda().eval()
        torch.cuda.synchronize()
        phases["to_gpu_s"] = time.perf_counter() - start
        runtime.update(use_optimized_evo=model.use_optimized_evo, training=model.training,
                       layernorm_linear_modules=sum(isinstance(m, LayernormLinear) for m in model.modules()),
                       fused_transition_modules=sum(isinstance(m, FusedTransition) for m in model.modules()),
                       atoms_per_window=model.w)
        # The denoiser calls of each forward. MegaFold's sampler (its class ElucidatedAtomDiffusion) calls the denoiser
        # through this method once per step, and once more for the second-order correction of every step but the last
        # (benchmarks-models/megafold/megafold/model/megafold.py:2931,2959-2974). The record counts them, and no count refuses a forward.
        sampler = type(model.edm)
        denoise = sampler.preconditioned_network_forward

        def counted_denoiser(self, *values, **keywords):
            denoiser_calls[0] += 1
            return denoise(self, *values, **keywords)

        stack.enter_context(patch.object(sampler, "preconditioned_network_forward", counted_denoiser))
        runtime.update(sampler=sampler.__name__, second_order_correction=bool(getattr(model.edm, "karras_formulation",
                                                                                      False)))

        # 4. The input, built once on the CPU with MegaFold's own conversion
        start = time.perf_counter()
        pdb_input = megafold_input_to_pdb_input(MegaFoldInput(proteins=spec["proteins"], input_id=spec["input_id"]),
                                                msa_dir=spec["msa_dir"], inference=True)
        pdb_input.max_num_template_tokens = 0     # no template search: the forward adds one blank slot
        parsed = []
        parse = msa_parsing.parse_a3m

        def counted_parse(a3m_string, msa_type, *values, **keywords):
            msa = parse(a3m_string, msa_type, *values, **keywords)
            parsed.append(dict(msa_type=msa_type, rows=len(msa.sequences)))
            return msa

        copies = copies_per_forward(args)     # one copy, or the command line's batch of SAMPLES copies
        with patch.object(msa_parsing, "parse_a3m", counted_parse):
            atom_inputs = [maybe_transform_to_atom_input(pdb_input, raise_exception=True) for _ in range(copies)]
        batched = collate_inputs_to_batched_atom_input(atom_inputs, atoms_per_window=model.w)
        features = batched.dict()
        phases["featurization_s"] = time.perf_counter() - start
        lens = features["molecule_atom_lens"]
        msa = features.get("msa")
        runtime.update(token_count=int(lens.shape[-1]), atom_count=int(lens[0].sum()), copies_per_forward=copies,
                       padded_atoms=int(features["atom_inputs"].shape[-2]), parsed_alignments=parsed,
                       msa_rows=None if msa is None else int(msa.shape[1]),
                       template_features=features.get("templates") is not None,
                       token_constraints=features.get("token_constraints") is not None)
        if runtime["token_count"] != len(spec["proteins"][0]):
            raise RuntimeError(f"MegaFold's input holds {runtime['token_count']} tokens, not "
                               f"{len(spec['proteins'][0])}")
        if parsed != [dict(msa_type="protein", rows=1)] * copies or runtime["msa_rows"] != 1:
            raise RuntimeError(f"MegaFold's alignment is not the converted query-only file: parsed {parsed}, "
                               f"{runtime['msa_rows']} rows")
        if runtime["template_features"] or runtime["token_constraints"]:
            raise RuntimeError("MegaFold's input holds template features or token constraints")

        # 5. The timed calls: SAMPLES forwards of one copy each, or one forward of the batch with --one-batch
        atom_dict = None

        def prepare():
            nonlocal atom_dict
            atom_dict = None
            start = time.perf_counter()
            seed_all(args.seed, torch, np)
            atom_dict = dict_to_float_dtype(dict_to_device(batched.dict(), device=model.device), dtype=torch.bfloat16)
            torch.cuda.synchronize()
            phases["input_preparation_s"] = phases.get("input_preparation_s", 0.0) + time.perf_counter() - start

        def call():
            forwards = []
            calls.append(forwards)
            samples, kept = [], []    # kept: each sample's confidence logits, on the GPU until the call ends
            with torch.no_grad():
                for index in range(args.samples // copies):
                    before, denoiser_before = triton_calls[0], denoiser_calls[0]
                    start = time.perf_counter()
                    positions, logits = model.forward(**atom_dict, return_loss=False,
                                                      return_confidence_head_logits=True,
                                                      num_sample_steps=args.steps,
                                                      num_recycling_steps=args.recycles + 1)
                    kept.append(logits)       # as MegaFold's evaluation keeps them (trainer.py:264,1266)
                    torch.cuda.synchronize()
                    forwards.append(dict(
                        forward=index + 1, seconds=time.perf_counter() - start, triton_calls=triton_calls[0] - before,
                        denoiser_calls=denoiser_calls[0] - denoiser_before,
                        allocated_peak_gib=torch.cuda.max_memory_allocated() / GIB,
                        reserved_peak_gib=torch.cuda.max_memory_reserved() / GIB,
                        allocated_gib=torch.cuda.memory_allocated() / GIB,
                        reserved_gib=torch.cuda.memory_reserved() / GIB))
                    if triton_calls[0] == before:
                        raise RuntimeError(f"MegaFold's forward {index + 1} made no call of its Triton attention "
                                           "kernel")
                    # one [1, atoms, 3] sample for each copy of the forward
                    samples.extend(positions.split(1) if torch.is_tensor(positions) else [positions])
            return samples

        def coordinates(samples):
            if len(samples) != args.samples or any(
                    not torch.is_tensor(s) or s.ndim != 3 or s.shape[0] != 1 or s.shape[-1] != 3 for s in samples):
                raise RuntimeError(f"MegaFold must give one [1, atoms, 3] sample from each of its {args.samples} "
                                   "forwards")
            stacked = torch.cat(samples)
            if stacked.shape[1] != runtime["padded_atoms"]:
                raise RuntimeError(f"MegaFold's samples hold {stacked.shape[1]} atoms, not "
                                   f"{runtime['padded_atoms']}")
            output.update(samples=int(stacked.shape[0]), coordinate_shape=list(stacked.shape),
                          token_count=runtime["token_count"], atom_count=runtime["atom_count"])
            return stacked

        measurement.run(call, coordinates, prepare=prepare)
        runtime["triton_calls"] = [[f["triton_calls"] for f in forwards] for forwards in calls]
        runtime["denoiser_calls"] = [[f["denoiser_calls"] for f in forwards] for forwards in calls]
    after = source_identity(REPO)          # a file left in MegaFold's source fails the next run's check
    runtime["source_clean_after_run"] = after["commit"]
    return measurement.metadata
