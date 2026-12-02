"""In-process Boltz-2/LMI4Boltz CLI adapters (upstream Boltz, MIT license).

Hook points follow pinned Boltz 2.2.1 and LMI 1.0.0 predict_step and native writer.
LMI's feature offload and chunk schedule remain owned by its implementation.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import math
import os
import random
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tools.tier2_reference.inputs import sha256


def command_args(args) -> list[str]:
    """Build the exact native invocation without importing any GPU packages."""
    if args.program not in {"boltz2", "lmi4boltz"} or args.model != "boltz2":
        raise ValueError("Boltz lite adapters require program boltz2/lmi4boltz and model boltz2")
    return [
        "predict", str(args.input_file),
        "--out_dir", str(args.output_dir),
        "--cache", str(args.weights_dir),
        "--model", args.model,
        "--recycling_steps", str(args.recycles),
        "--sampling_steps", str(args.steps),
        "--diffusion_samples", str(args.samples),
        "--seed", str(args.seed),
        "--output_format", "mmcif",
    ]


def _identity(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _versions() -> dict:
    result = {}
    for name in (
        "boltz", "torch", "pytorch-lightning", "triton", "cuequivariance",
        "cuequivariance-torch", "cuequivariance-ops-torch-cu12", "cuequivariance-ops-cu12",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    provenance = importlib.metadata.distribution("boltz").read_text("direct_url.json")
    result["boltz_direct_url"] = json.loads(provenance) if provenance else None
    return result


def execute(args, measurement) -> dict:
    """Run the native CLI and measure only predict_step in its native AMP context."""
    import importlib

    import boltz.main as native
    import boltz.model.layers.triangular_attention.attention as attention
    import boltz.model.layers.triangular_mult as multiplication
    import boltz.model.modules.confidencev2 as confidence
    import gemmi
    import numpy as np
    import torch
    import yaml
    from boltz.model.models.boltz2 import Boltz2

    from tools.tier2_reference.measurement import Swallowed

    argv = command_args(args)
    source_cli = (Path(args.source_root) / "src" / "boltz" / "main.py").resolve()
    if Path(inspect.getfile(native)).resolve() != source_cli:
        raise RuntimeError(f"Native boltz import is outside the pinned source: {inspect.getfile(native)}")
    sources = {"cli": _identity(source_cli),
               "model": _identity(Path(inspect.getfile(Boltz2))),
               "triangular_mult": _identity(Path(inspect.getfile(multiplication))),
               "triangle_attention": _identity(Path(inspect.getfile(attention)))}
    if not torch.cuda.is_available():
        raise RuntimeError("Boltz lite execution requires CUDA; CPU fallback is forbidden")
    input_file = Path(args.input_file).resolve()
    results_dir = Path(args.output_dir) / f"boltz_results_{input_file.stem}"
    if results_dir.exists():
        raise FileExistsError(f"Refusing stale native output directory: {results_dir}")
    cache = Path(args.weights_dir).expanduser().resolve()
    # The native downloader checks all four, even without affinity prediction.
    for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar", "mols"):
        path = cache / name
        if not path.exists() or (path.is_file() and path.stat().st_size == 0):
            raise FileNotFoundError(f"Offline Boltz cache requires {path}")
    if not (cache / "mols").is_dir():
        raise NotADirectoryError(cache / "mols")
    checkpoint = _identity(cache / "boltz2_conf.ckpt")

    # Validate the provided offline inputs. Do not turn missing MSAs into single-sequence runs.
    with input_file.open() as handle:
        specification = yaml.safe_load(handle)
    expected_tokens = 0
    token_count_known = True
    for item in specification["sequences"]:
        kind, sequence = next(iter(item.items()))
        ids = sequence["id"]
        copies = len(ids) if isinstance(ids, list) else 1
        if kind in {"protein", "dna", "rna"}:
            expected_tokens += len(sequence["sequence"]) * copies
            if kind == "protein":
                msa = sequence.get("msa")
                if not msa or msa == "empty" or not Path(msa).is_file():
                    raise FileNotFoundError(f"Protein {ids} requires an existing offline MSA file: {msa}")
        elif kind == "ligand" and "ccd" in sequence:
            ccd = sequence["ccd"]
            expected_tokens += (len(ccd) if isinstance(ccd, list) else 1) * copies
        else:
            token_count_known = False
    if specification.get("properties"):
        raise ValueError("Tier 2 lite structure runs do not include native affinity prediction")

    with native.predict.make_context("predict", argv[1:]) as context:
        cli_settings = dict(context.params)
    if cli_settings["use_msa_server"] or cli_settings["no_kernels"]:
        raise RuntimeError("Offline native GPU-kernel execution is required")
    is_lmi = args.program == "lmi4boltz"
    forward_signature = inspect.signature(Boltz2.forward)
    if is_lmi != ("chunk_size_threshold" in forward_signature.parameters):
        raise RuntimeError(f"Installed boltz model does not match requested program {args.program}")
    try:
        import cuequivariance_torch.primitives.triangle as triangle
    except ImportError as error:
        raise RuntimeError("Native Boltz GPU triangle kernels require cuEquivariance") from error

    counts = {
        f"cueq.{name}{suffix}": 0
        for name in ("triangle_attention", "triangle_multiplicative_update")
        for suffix in ("", ".accelerated_dispatches", ".torch_fallback", ".torch_fallback_dispatches")
    }
    runtime = {}
    layer_settings = {}
    kernel_inputs = {}
    phase_seconds = {"parameter_load_s": 0.0, "featurization_s": 0.0, "dump_s": 0.0,
                     "warmup_snapshot_s": 0.0, "input_preparation_s": 0.0}
    calls = 0
    output_metadata = {}
    swallowed = Swallowed()      # errors that the confidence head prints and replaces with zeros
    # Keep live provenance even when the native CLI swallows or propagates an OOM.
    measurement.metadata.update({
        "program": args.program, "model": args.model, "argv": argv,
        "versions": {**_versions(), "torch_cuda": torch.version.cuda},
        "checkpoint": checkpoint, "source_identity": sources,
        "checkpoint_release_urls": list(native.BOLTZ2_URL_WITH_FALLBACK),
        "resolved_settings": {"cli": cli_settings, "runtime": runtime},
        "counts": counts, "actual_kernel_inputs": kernel_inputs,
        "output": output_metadata, "phases": phase_seconds,
        "native_torch_triangle_fallbacks_preserved": True,
    })

    def bump(name):
        counts[name] = counts.get(name, 0) + 1

    def counted_kernel(name, original):
        def invoke(*values, **keywords):
            tensors = [value for value in (*values, *keywords.values()) if torch.is_tensor(value)]
            if not tensors or not tensors[0].is_cuda:
                raise RuntimeError(f"cuEquivariance {name} did not receive CUDA input")
            fallback_key = f"cueq.{name}.torch_fallback"
            before_fallback = counts.get(fallback_key, 0)
            output = original(*values, **keywords)
            bump(f"cueq.{name}")
            accelerated = counts.get(fallback_key, 0) == before_fallback
            path = "accelerated" if accelerated else "torch_fallback"
            bump(f"cueq.{name}.{path}_dispatches")
            input_key = f"{name}.{path}"
            if input_key not in kernel_inputs:
                kernel_inputs[input_key] = [
                    {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
                    for value in tensors
                ]
            return output
        return invoke

    def counted_fallback(name, original):
        def invoke(*values, **keywords):
            bump(f"cueq.{name}.torch_fallback")
            return original(*values, **keywords)
        return invoke

    def counted_layer(label, original, require_kernel=True):
        signature = inspect.signature(original)
        def invoke(self, *values, **keywords):
            bound = signature.bind(self, *values, **keywords)
            bound.apply_defaults()
            settings = {key: value for key, value in bound.arguments.items()
                        if key.startswith("chunk") or key in {"use_kernels", "triangle_mult_gate_nchunks"}}
            encoded = json.dumps(settings, sort_keys=True)
            layer_settings.setdefault(label, {})[encoded] = settings
            if "use_kernels" in settings:
                bump(f"{label}.use_kernels={bool(settings['use_kernels'])}")
            else:
                bump(label)
            if require_kernel and not settings.get("use_kernels", False):
                raise RuntimeError(f"Native {label} selected a non-cuEquivariance triangle path")
            return original(self, *values, **keywords)
        return invoke

    original_load = Boltz2.load_from_checkpoint
    def load_model(cls, checkpoint_path, *values, **keywords):
        if Path(checkpoint_path).resolve() != Path(checkpoint["path"]):
            raise RuntimeError(f"Unexpected native checkpoint: {checkpoint_path}")
        start = time.perf_counter()
        try:
            model = original_load(checkpoint_path, *values, **keywords)
        finally:
            phase_seconds["parameter_load_s"] += time.perf_counter() - start
        runtime["load_overrides"] = {key: value for key, value in keywords.items()
                                     if key not in {"map_location"}}
        return model

    def timed_phase(name, original):
        def invoke(*values, **keywords):
            start = time.perf_counter()
            try:
                return original(*values, **keywords)
            finally:
                phase_seconds[name] += time.perf_counter() - start
        return invoke

    original_step = Boltz2.predict_step
    def predict_step(self, batch, *values, **keywords):
        nonlocal calls
        calls += 1
        if calls != 1 or len(batch["record"]) != 1:
            raise RuntimeError("Tier 2 lite requires exactly one native input and predict_step")
        predict_args = dict(self.predict_args)
        requested = {"recycling_steps": args.recycles, "sampling_steps": args.steps,
                     "diffusion_samples": args.samples}
        if any(predict_args[key] != value for key, value in requested.items()):
            raise RuntimeError(f"Native resolved prediction settings differ: {predict_args}")
        if not self.use_kernels or self.training:
            raise RuntimeError("Expected native evaluation mode with GPU triangle kernels enabled")
        tokens = int(batch["token_pad_mask"].sum().item())
        atoms = int(batch["atom_pad_mask"].sum().item())
        initial_devices = {key: str(value.device) for key, value in batch.items() if torch.is_tensor(value)}
        runtime["initial_feature_devices"] = initial_devices
        if token_count_known and tokens != expected_tokens:
            raise RuntimeError(f"Native input token count {tokens} differs from requested {expected_tokens}")
        runtime.update({
            "predict_args": predict_args, "use_kernels": bool(self.use_kernels),
            "trunk_passes": predict_args["recycling_steps"] + 1,
            "recycling_convention": "additional passes; native range(recycling_steps + 1)",
            "trainer_precision": str(self.trainer.precision),
            "precision_plugin": type(self.trainer.precision_plugin).__name__,
            "autocast_enabled": torch.is_autocast_enabled("cuda"),
            "autocast_dtype": str(torch.get_autocast_dtype("cuda")),
            "grad_enabled": torch.is_grad_enabled(), "inference_mode": torch.is_inference_mode_enabled(),
            "token_count": tokens, "atom_count": atoms, "record_id": batch["record"][0].id,
        })
        if runtime["grad_enabled"]:
            raise RuntimeError("Native predict_step is outside its no-grad/inference context")

        # LMI pops features and replaces GPU values with CPU values. Preserve CPU data,
        # not original GPU references, so its native offload still releases those tensors.
        snapshot = None
        devices = {}
        if args.warmup:
            start = time.perf_counter()
            def save(value, key):
                if torch.is_tensor(value):
                    devices[key] = value.device
                    return value.detach().to("cpu", copy=True)
                if isinstance(value, dict):
                    return {k: save(v, (*key, k)) for k, v in value.items()}
                if isinstance(value, list):
                    return [save(v, (*key, i)) for i, v in enumerate(value)]
                if isinstance(value, tuple):
                    return tuple(save(v, (*key, i)) for i, v in enumerate(value))
                return value
            snapshot = save(batch, ())
            torch.cuda.synchronize()
            phase_seconds["warmup_snapshot_s"] = time.perf_counter() - start
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        pass_index = 0
        def prepare():
            nonlocal pass_index
            start = time.perf_counter()
            if pass_index:
                def restore(value, key):
                    if torch.is_tensor(value):
                        return value.to(devices[key], copy=True)
                    if isinstance(value, dict):
                        return {k: restore(v, (*key, k)) for k, v in value.items()}
                    if isinstance(value, list):
                        return [restore(v, (*key, i)) for i, v in enumerate(value)]
                    if isinstance(value, tuple):
                        return tuple(restore(v, (*key, i)) for i, v in enumerate(value))
                    return value
                batch.clear()
                batch.update(restore(snapshot, ()))
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])
            torch.cuda.synchronize()
            phase_seconds["input_preparation_s"] += time.perf_counter() - start
            pass_index += 1

        def forward():
            before = dict(counts)
            result = original_step(self, batch, *values, **keywords)
            if not isinstance(result, dict):
                raise RuntimeError("Native Boltz predict_step returned no prediction dictionary")
            if result.get("exception"):
                raise torch.cuda.OutOfMemoryError("Boltz predict_step swallowed a native CUDA out-of-memory error")
            runtime.setdefault("replaced_errors", []).extend(swallowed.check())
            if not is_lmi:
                for name in ("triangle_attention", "triangle_multiplicative_update"):
                    key = f"cueq.{name}.accelerated_dispatches"
                    if counts.get(key, 0) <= before.get(key, 0):
                        raise RuntimeError(
                            f"Native forward executed no accelerated cuEquivariance {name}; "
                            "all dispatches used Torch fallback or the primitive was absent"
                        )
            runtime["final_feature_devices"] = {
                key: str(value.device) for key, value in batch.items() if torch.is_tensor(value)
            }
            runtime["removed_feature_keys"] = sorted(set(initial_devices) - set(batch))
            return result

        def coordinates(result):
            coords = result.get("coords")
            if not torch.is_tensor(coords) or coords.ndim != 3 or coords.shape[0] != args.samples or coords.shape[-1] != 3:
                raise RuntimeError("Native Boltz coordinates must have shape [requested samples, padded atoms, 3]")
            masks = result.get("masks")
            token_masks = result.get("token_masks")
            if (not torch.is_tensor(masks) or tuple(masks.shape) != (1, coords.shape[1])
                    or int(masks.sum().item()) != atoms or not torch.is_tensor(token_masks)
                    or int(token_masks.sum().item()) != tokens):
                raise RuntimeError("Native output masks do not match the complete input")
            output_metadata.update({"coordinate_shape": list(coords.shape), "samples": int(coords.shape[0]),
                                    "token_count": tokens, "atom_count": atoms})
            return coords

        return measurement.run(forward, coordinates, prepare=prepare)

    from boltz.data.write.writer import BoltzWriter
    cli_start = time.perf_counter()
    with ExitStack() as stack:
        # Preserve native short/unsupported-subshape fallbacks and count them
        # separately. A wrapper invocation alone does not prove acceleration.
        for name, module_name, fallback_name in (
            ("triangle_attention", "cuequivariance_ops_torch.triangle_attention", "_triangle_attention_torch"),
            ("triangle_multiplicative_update", "cuequivariance_ops_torch.triangle_multiplicative_update", "_tri_mul_torch"),
        ):
            backend = importlib.import_module(module_name)
            original = getattr(backend, fallback_name, None)
            if not callable(original):
                raise RuntimeError(f"Cannot distinguish native kernel/fallback paths: missing {module_name}.{fallback_name}")
            stack.enter_context(patch.object(backend, fallback_name, counted_fallback(name, original)))
            sources[module_name] = _identity(Path(inspect.getfile(backend)))
        for name in ("triangle_attention", "triangle_multiplicative_update"):
            original = getattr(triangle, name, None)
            if not callable(original):
                raise RuntimeError(f"cuEquivariance is missing required callable {name}")
            stack.enter_context(patch.object(triangle, name, counted_kernel(name, original)))
        for cls, label in ((attention.TriangleAttention, "triangle_attention"),
                           (multiplication.TriangleMultiplicationOutgoing, "trimul_outgoing"),
                           (multiplication.TriangleMultiplicationIncoming, "trimul_incoming")):
            stack.enter_context(patch.object(cls, "forward", counted_layer(label, cls.forward, not is_lmi)))
        if is_lmi:
            from boltz.model.layers.outer_product_mean import OuterProductMean
            from boltz.model.layers.transition import Transition
            for cls, label in ((Transition, "transition"), (OuterProductMean, "outer_product_mean")):
                stack.enter_context(patch.object(cls, "forward", counted_layer(label, cls.forward, False)))
        stack.enter_context(patch.object(Boltz2, "load_from_checkpoint", classmethod(load_model)))
        stack.enter_context(patch.object(Boltz2, "predict_step", predict_step))
        stack.enter_context(patch.object(confidence, "print", swallowed.print, create=True))
        stack.enter_context(patch.object(native, "process_inputs", timed_phase("featurization_s", native.process_inputs)))
        stack.enter_context(patch.object(BoltzWriter, "write_on_batch_end", timed_phase("dump_s", BoltzWriter.write_on_batch_end)))
        native.cli.main(args=argv, prog_name="boltz", standalone_mode=False)
    cli_wall = time.perf_counter() - cli_start
    if calls != 1:
        raise RuntimeError("Native CLI skipped the required prediction")

    record_id = runtime["record_id"]
    structures = [results_dir / "predictions" / record_id / f"{record_id}_model_{i}.cif"
                  for i in range(args.samples)]
    for path in structures:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Native CLI did not write every requested structure: {path}")
        structure = gemmi.read_structure(str(path))
        positions = [atom.pos for model in structure for chain in model for residue in chain for atom in residue]
        if len(positions) != output_metadata["atom_count"] or not all(
            math.isfinite(value) for position in positions for value in (position.x, position.y, position.z)
        ):
            raise RuntimeError(f"Native structure has missing or nonfinite atom coordinates: {path}")

    metadata = measurement.metadata
    metadata.update({
        "actual_layer_settings": {key: list(value.values()) for key, value in layer_settings.items()},
        "kernel_count_semantics": "successful primitive dispatches are split into accelerated and native Torch fallback dispatches",
        "kernel_use": {
            name: {"dispatch_calls": counts[f"cueq.{name}"],
                   "accelerated_calls": counts[f"cueq.{name}.accelerated_dispatches"],
                   "torch_fallback_calls": counts[f"cueq.{name}.torch_fallback"]}
            for name in ("triangle_attention", "triangle_multiplicative_update")
        },
        "structures": [str(path.resolve()) for path in structures],
        "phases": {**phase_seconds, "cli_wall_s": cli_wall},
        "phase_regions": {"featurization_s": "native process_inputs only; dataloader setup is outside forward",
                          "parameter_load_s": "native Boltz2.load_from_checkpoint",
                          "dump_s": "native BoltzWriter.write_on_batch_end"},
        "warmup_policy": ("same loaded model; restore CPU feature snapshot and native RNG state before each measured call"
                          if args.warmup else "one native forward with its original batch and RNG state"),
        "preparation_excluded_from_forward": True,
        "native_batch_mutation": "LMI pops r_set_to_rep_atom/disto_target and offloads feature tensors to CPU" if is_lmi else "native predict_step feature dictionary",
        "offload_policy": "native LMI implementation, unmodified" if is_lmi else "native Boltz-2 implementation, unmodified",
        "cueq_env": {key: os.environ.get(key) for key in ("CUEQ_DEFAULT_CONFIG", "CUEQ_DISABLE_AOT_TUNING")},
    })
    return metadata


# The two calls of the shared runner that each adapter of a native program gives (tools/tier2_reference/runner.py).
# They sit at the end of the module, so that the line numbers that the notes cite above stay put.
def dry_plan(args) -> dict:
    """The dry run's plan: the exact native invocation, without importing any GPU package."""
    return dict(native_argv=command_args(args))


def import_native(args) -> None:
    """Import boltz.main after the runner refused a CPU run and before CUDA properties lazily initialize PyTorch's
    allocator. LMI4Boltz chooses its allocator at import (benchmarks-models/lmi4boltz/src/boltz/main.py:15-16), and that choice stays."""
    import boltz.main  # noqa: F401
