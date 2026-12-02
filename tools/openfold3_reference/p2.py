#!/usr/bin/env python3
"""Native OpenFold3 0.4.3 with the preview2 checkpoint: the control of BioIR OpenFold3 preview2 (upstream OpenFold3,
Apache 2.0).

The length driver starts this file in the control's own environment (benchmarks/fuse/ceiling_probe.py, arm
OF3p2-cueq-ds). It runs the shared Tier 2 runner (tools/tier2_reference/runner.py), which writes the status file.

    p2.py --input-file Q.json --output-dir O --asset-manifest M --cache-root C --status-json S [--warmup]
    p2.py --key-check --asset-manifest M --cache-root C      # on the CPU, after the install: the checkpoint's keys

The wrapper runs `run_openfold predict` of the environment's clone of OpenFold3 0.4.3 in this process
(benchmarks-models/bioir/3rdparty/openfold-3/openfold3/run_openfold.py:84-188). It times only the native forward, `self(batch)` in the
predict step (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/projects/of3_all_atom/runner.py:934), with the shared measurement.
That is one cold forward and, with --warmup, one warm forward of the same model, after the batch and the random state
are restored. The confidence scores and the writer stay native and run after the interval (runner.py:936-939).

It adds these checks, each a stop rule of the gate's part "OpenFold3 preview2 and the BioIR CUDA graph"
(note/6-archive/benchmark-v2-gate/03-tier-2.md):

- Kernels (stop rule 3). Every forward runs cuEquivariance triangle attention and triangle multiplication on their
  accelerated paths, and DeepSpeed's Evoformer attention, each at least once. Every PyTorch fallback is counted.
  DeepSpeed's kernel must be prebuilt, so no forward compiles it, and it must match a float32 reference before the
  first forward, at the head width that the control sends it (EVOFORMER_CHECKS).
- Checkpoint (stop rule 4). Its keys and shapes equal those of the 0.4.3 model, but for the version tensor.
- Replaced failures (stop rule 5). The predict step catches every error and writes nothing (runner.py:942-961). The
  wrapper raises the error again after the run, so a memory failure counts as one. The chunk tuner's caught trials
  (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/utils/chunk_utils.py:362-368) are counted, and they fail nothing.
- Same input (stop rule 8). Biotite reads the approved components.bcif, and the alignment reaches the model as 2 rows.
  The data loader runs in this process (num_workers 0), as its forkserver workers would not inherit the pin
  (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/data/framework/data_module.py:183-201).
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
# Direct execution adds this directory first. Only the repository's own packages may come from the checkout.
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.datapath import check_data_path  # noqa: E402
from tools.tier2_reference.sources import NESTED_SOURCES  # noqa: E402

PROGRAM = "openfold3-p2"
SOURCE = NESTED_SOURCES[PROGRAM]
VERSION_TENSOR = "model.version_tensor"     # absent from the preview2 checkpoint, which the native load allows
CHUNK_SIZE = 1024                           # the predict preset's ceiling, which BioIR's recipe locks
REQUIRED = ("cueq.triangle_attention.accelerated", "cueq.triangle_multiplication.accelerated",
            "deepspeed.evoformer_attention")
PACKAGES = ("openfold3", "torch", "pytorch-lightning", "deepspeed", "cuequivariance", "cuequivariance-torch",
            "cuequivariance-ops-torch-cu12", "cuequivariance-ops-cu12", "triton", "biotite", "numpy", "nvidia-cutlass")


def runner_settings(args: Any) -> dict[str, Any]:
    """The runner YAML of `run_openfold predict`: BioIR's lock of its open-source baseline, with this run's counts.

    The kernels follow benchmarks-models/bioir/.agents/skills/bench-perf-oss/models/of3.md:83-106 and OpenFold3's own example
    (benchmarks-models/bioir/3rdparty/openfold-3/docs/source/kernels.md:21-35). The counts equal 0.4.3's defaults
    (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/projects/of3_all_atom/config/model_config.py:176-184).
    """
    return {
        "experiment_settings": {"mode": "predict", "seeds": [args.seed], "use_msa_server": False,
                                "use_templates": False},
        "model_update": {"presets": ["predict"], "custom": {
            "settings": {"memory": {"eval": {"chunk_size": CHUNK_SIZE, "use_cueq_triangle_kernels": True,
                                             "use_deepspeed_evo_attention": True,
                                             "use_triton_triangle_kernels": False}}},
            "architecture": {"shared": {"num_recycles": args.recycles, "diffusion": {
                "no_full_rollout_samples": args.samples, "no_full_rollout_steps": args.steps}}}}},
        # In this process, so that the pin of Biotite's chemical component file holds while the features are built
        "data_module_args": {"num_workers": 0},
        "pl_trainer_args": {"accelerator": "gpu", "devices": 1, "precision": "32-true"},
        # The structures only: full confidence files grow with the square of the length and serve no record here
        "output_writer_settings": {"structure_format": "cif", "write_full_confidence_scores": False},
    }


def compare_keys(model: dict[str, tuple], checkpoint: dict[str, tuple]) -> dict[str, Any]:
    """Stop rule 4: the checkpoint holds every key of the model with its shape, and nothing else.

    Only the version tensor may be missing (benchmarks-models/bioir/.agents/skills/bench-perf-oss/models/of3.md:59,72-75). The native
    load judges this by the text of its load error alone (experiment_runner.py:683-698 of OpenFold3 0.4.3).
    """
    missing = sorted(set(model) - set(checkpoint))
    extra = sorted(set(checkpoint) - set(model))
    shapes = sorted(key for key in set(model) & set(checkpoint) if tuple(model[key]) != tuple(checkpoint[key]))
    return dict(ok=set(missing) <= {VERSION_TENSOR} and not extra and not shapes, model_keys=len(model),
                checkpoint_keys=len(checkpoint), missing=missing[:20], extra=extra[:20], shape_mismatch=shapes[:20])


def shapes_of(state_dict: dict[str, Any]) -> dict[str, tuple]:
    return {key: tuple(getattr(value, "shape", ())) for key, value in state_dict.items()}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def clone_identity(prefix: str | Path | None = None) -> dict[str, Any]:
    """The environment's clone of OpenFold3 0.4.3: at the pinned commit, which its tag names, with no change."""
    clone = Path(prefix or sys.prefix) / "src" / "openfold-3"
    if not (clone / ".git").exists():
        raise FileNotFoundError(f"No clone of OpenFold3 {SOURCE['release']} at {clone}. "
                                "benchmarks/programs/openfold3/install_p2.sh makes it")
    head = _git(clone, "rev-parse", "HEAD")
    if head != SOURCE["commit"] or _git(clone, "rev-parse", f"{SOURCE['release']}^{{commit}}") != head:
        raise RuntimeError(f"{clone} is not OpenFold3 {SOURCE['release']} at {SOURCE['commit']}")
    if _git(clone, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{clone} holds modified files")
    return {**{key: SOURCE[key] for key in ("release", "url", "model", "commit")}, "path": str(clone)}


def import_openfold3(source: dict[str, Any]) -> Any:
    """Import OpenFold3 from the clone, and refuse any other copy.

    The repository's own openfold3 folder holds release 0.5.0, or nothing in a job checkout. Without an __init__.py
    at its top, it would still win the import as a namespace package over the editable install, whose finder comes
    after the path's own. Then OpenFold3's __init__ would never run. So the clone goes first on the path.
    """
    loaded = sys.modules.get("openfold3")
    if loaded is not None and getattr(loaded, "__file__", None) is None:
        raise RuntimeError(f"openfold3 was imported as a namespace package from {list(loaded.__path__)}")
    if source["path"] not in sys.path:
        sys.path.insert(0, source["path"])
    import openfold3

    origin = getattr(openfold3, "__file__", None)
    if origin is None or not Path(origin).resolve().is_relative_to(Path(source["path"]).resolve()):
        raise RuntimeError(f"OpenFold3 imported outside its pinned 0.4.3 clone: {origin}")
    return openfold3


def deepspeed_op() -> dict[str, Any]:
    """Load DeepSpeed's prebuilt Evoformer attention before any forward, and refuse one that a forward would compile.

    DeepSpeed loads its op at the first call (deepspeed/ops/deepspeed4science/evoformer_attn.py:22-24 of 0.19.2). An
    op that the install did not build compiles then, inside the first timed forward.
    """
    import torch
    from deepspeed.git_version_info import accelerator_name, installed_ops, torch_info, version
    from deepspeed.ops.deepspeed4science import DS4Sci_EvoformerAttention
    from deepspeed.ops.op_builder import EvoformerAttnBuilder

    if not installed_ops.get("evoformer_attn") or accelerator_name != "cuda" or torch_info.get("version") == "0.0":
        raise RuntimeError("DeepSpeed's Evoformer attention is not prebuilt for CUDA in this environment, so a forward "
                           "would compile it. benchmarks/programs/openfold3/install_p2.sh builds it")
    start = time.perf_counter()
    EvoformerAttnBuilder().load()
    load_s = time.perf_counter() - start
    errors = evoformer_errors(DS4Sci_EvoformerAttention, torch.device("cuda"))
    return dict(version=version, accelerator_name=accelerator_name, torch_info=torch_info,
                evoformer_attn_prebuilt=True, load_s=round(load_s, 3), functional_max_abs_errors=errors,
                functional_shapes=[list(shape) for shape in EVOFORMER_CHECKS], functional_tolerance=EVOFORMER_TOLERANCE)


# The functional check of DeepSpeed's kernel, [batch, rows, length, heads, width]. The first shape is BioIR's check
# (benchmarks-models/bioir/.agents/skills/bench-perf-oss/deepspeed-evoformer.md:170-209). The second holds the heads that the control
# sends to DeepSpeed: the token diffusion transformer's 16 float32 heads of width 48 (model_config.py:357-358 of
# OpenFold3 0.4.3). cuEquivariance hands them on as wider than 32 (primitives/attention.py:64-74,386-394), here with
# one row per sample. Atom attention never reaches DeepSpeed: CrossAttentionPairBias passes no DeepSpeed flag
# (attention_pair_bias.py:377-386,424-431). The install builds the kernel against other CUTLASS headers than BioIR's
# recipe (benchmarks/programs/openfold3/install_p2.sh), and a kernel built for another architecture or against other headers
# gives errors near 1. In BF16 against the float32 reference, the error lands near 7e-3 (deepspeed-evoformer.md:207).
EVOFORMER_CHECKS = ((1, 4, 64, 4, 32), (1, 5, 64, 16, 48))
EVOFORMER_TOLERANCE = 2e-2


def evoformer_errors(attention: Any, device: Any, shapes: tuple = EVOFORMER_CHECKS) -> dict[str, float]:
    """The largest error of the attention against a float32 reference at each shape. Refuse an error at or above the
    tolerance at any shape."""
    import torch

    errors = {}
    generator = torch.Generator(device=device).manual_seed(0)
    for batch, rows, length, heads, width in shapes:
        q, k, v = (torch.randn(batch, rows, length, heads, width, dtype=torch.bfloat16, device=device,
                               generator=generator) for _ in range(3))
        mask = torch.zeros(batch, rows, 1, 1, length, dtype=torch.bfloat16, device=device)
        mask[..., length // 2:] = -1e4
        pair = torch.randn(batch, 1, heads, length, length, dtype=torch.bfloat16, device=device, generator=generator)
        out = attention(q, k, v, [mask, pair])
        scores = (torch.einsum("bnqhd,bnkhd->bnhqk", q.float(), k.float()) / math.sqrt(width) + mask.float()
                  + pair.float())
        reference = torch.einsum("bnhqk,bnkhd->bnqhd", scores.softmax(-1), v.float())
        errors[f"{heads}x{width}"] = (out.float() - reference).abs().max().item()
        del q, k, v, mask, pair, out, scores, reference
    bad = {key: error for key, error in errors.items() if not error < EVOFORMER_TOLERANCE}
    if bad:
        raise RuntimeError(f"DeepSpeed's Evoformer attention differs from its float32 reference by {bad} "
                           f"(heads x width), at a tolerance of {EVOFORMER_TOLERANCE}")
    return errors


def versions() -> dict[str, Any]:
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


class Kernels:
    """Count each kernel call of OpenFold3 0.4.3 and each PyTorch fallback, per forward.

    OpenFold3 calls its kernel wrappers through module globals (openfold3/core/model/primitives/attention.py:432-455,
    openfold3/core/model/layers/triangular_multiplicative_update.py:1121-1135,1407-1420), and cuEquivariance calls
    its PyTorch fallbacks the same way (cuequivariance_ops_torch/triangle_attention.py:737 and
    triangle_multiplicative_update.py:377 of 0.10.0). So each patch sees every call. A cuEquivariance call is
    accelerated when no fallback ran inside it, as in tools/boltz2_reference/adapter.py:163-182.
    """

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.inputs: dict[str, list] = {}
        self.chunk_tuning: list[dict[str, Any]] = []

    def bump(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    def patches(self, stack: ExitStack) -> None:
        # import_module returns the module itself. The package cuequivariance_ops_torch exports a function of the
        # name triangle_attention (cuequivariance_ops_torch/__init__.py:33 of 0.10.0), so `import ... as` would bind
        # that function, which holds no _triangle_attention_torch. tools/boltz2_reference/adapter.py:356 does the same.
        cueq_attention = importlib.import_module("cuequivariance_ops_torch.triangle_attention")
        cueq_trimul = importlib.import_module("cuequivariance_ops_torch.triangle_multiplicative_update")
        trimul = importlib.import_module("openfold3.core.model.layers.triangular_multiplicative_update")
        attention = importlib.import_module("openfold3.core.model.primitives.attention")
        from openfold3.core.utils.chunk_utils import ChunkSizeTuner

        for module, name, key in ((cueq_attention, "_triangle_attention_torch", "cueq.triangle_attention.fallback"),
                                  (cueq_trimul, "_tri_mul_torch", "cueq.triangle_multiplication.fallback")):
            stack.enter_context(patch.object(module, name, self.counted(getattr(module, name), key)))
        for module, name, key in ((attention, "_cueq_triangle_attn", "cueq.triangle_attention"),
                                  (trimul, "_cueq_triangle_mult", "cueq.triangle_multiplication")):
            stack.enter_context(patch.object(module, name, self.accelerated(getattr(module, name), key)))
        for name, key in (("_deepspeed_evo_attn", "deepspeed.evoformer_attention"),
                          ("_triton_evo_attn", "triton.evoformer_attention"), ("_lma", "torch.lma_attention"),
                          ("_attention", "torch.attention")):
            stack.enter_context(patch.object(attention, name, self.counted(getattr(attention, name), key)))
        tune = ChunkSizeTuner._determine_favorable_chunk_size
        stack.enter_context(patch.object(ChunkSizeTuner, "_determine_favorable_chunk_size",
                                         staticmethod(self.tuned(tune))))

    @staticmethod
    def tensors(args: tuple, kwargs: dict) -> list:
        return [value for value in (*args, *kwargs.values()) if hasattr(value, "is_cuda")]

    def counted(self, original: Any, key: str) -> Any:
        def invoke(*args: Any, **kwargs: Any) -> Any:
            output = original(*args, **kwargs)
            self.bump(key)
            if key not in self.inputs:
                self.inputs[key] = [dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device))
                                    for value in self.tensors(args, kwargs)][:4]
            return output
        return invoke

    def accelerated(self, original: Any, key: str) -> Any:
        def invoke(*args: Any, **kwargs: Any) -> Any:
            tensors = self.tensors(args, kwargs)
            if not tensors or not tensors[0].is_cuda:
                raise RuntimeError(f"{key} did not receive CUDA input")
            before = self.counts.get(f"{key}.fallback", 0)
            output = original(*args, **kwargs)
            self.bump(key)
            self.bump(f"{key}.{'accelerated' if self.counts.get(f'{key}.fallback', 0) == before else 'torch'}")
            return output
        return invoke

    def tuned(self, original: Any) -> Any:
        """Record each search of the chunk tuner, with the trials that it caught and replaced by a smaller chunk."""
        def tune(fn: Any, args: Any, max_chunk_size: int) -> int:
            trials = []

            def trial(*values: Any, chunk_size: int, **keywords: Any) -> Any:
                try:
                    output = fn(*values, chunk_size=chunk_size, **keywords)
                except RuntimeError as error:
                    trials.append(dict(chunk_size=chunk_size, caught=f"{type(error).__name__}: "
                                                                      f"{(str(error).splitlines() or [''])[0][:200]}"))
                    raise
                trials.append(dict(chunk_size=chunk_size, caught=None))
                return output
            chosen = original(trial, args, max_chunk_size)
            self.chunk_tuning.append(dict(max_chunk_size=max_chunk_size, chosen=chosen, trials=trials))
            return chosen
        return tune

    def check(self, before: dict[str, int]) -> dict[str, int]:
        """The counts of one forward. Refuse a forward without every required kernel (stop rule 3)."""
        delta = {key: count - before.get(key, 0) for key, count in self.counts.items() if count != before.get(key, 0)}
        absent = [key for key in REQUIRED if delta.get(key, 0) < 1]
        if absent:
            raise RuntimeError(f"Native OpenFold3's forward ran no {', '.join(absent)} (stop rule 3 of the OpenFold3 "
                               "part)")
        return delta


def coordinates(result: Any, samples: int) -> Any:
    """Every raw sample of the forward, [batch 1, samples, atoms, 3] (OpenFold3 0.4.3's model.py:393-415,654-675)."""
    import torch

    _, output = result
    tensor = output.get("atom_positions_predicted")
    if not torch.is_tensor(tensor) or tensor.ndim != 4 or tuple(tensor.shape[:2]) != (1, samples) or (
            tensor.shape[-1] != 3):
        raise RuntimeError(f"Expected all {samples} raw samples in [1, samples, atoms, 3]")
    return tensor


def snapshot(value: Any, devices: dict, key: tuple = ()) -> Any:
    """A CPU copy of every tensor of the batch, as tools/boltz2_reference/adapter.py:265-282 makes one."""
    import torch

    if torch.is_tensor(value):
        devices[key] = value.device
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: snapshot(v, devices, (*key, k)) for k, v in value.items()}
    if isinstance(value, list):
        return [snapshot(v, devices, (*key, i)) for i, v in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(snapshot(v, devices, (*key, i)) for i, v in enumerate(value))
    return value


def restore(value: Any, devices: dict, key: tuple = ()) -> Any:
    import torch

    if torch.is_tensor(value):
        return value.to(devices[key], copy=True)
    if isinstance(value, dict):
        return {k: restore(v, devices, (*key, k)) for k, v in value.items()}
    if isinstance(value, list):
        return [restore(v, devices, (*key, i)) for i, v in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(restore(v, devices, (*key, i)) for i, v in enumerate(value))
    return value


def check_output_dir(path: Path) -> Path:
    path = check_data_path(Path(path).absolute(), "Prediction output", {"the project repository": REPO})
    if path.exists() and any(path.iterdir()):
        raise ValueError("Native prediction output directory must be empty")
    return path


def local_folders(cache_root: str | Path) -> dict[str, str]:
    """OpenFold3's own cache and temporary folders under the run's cache, never under /home.

    Without them, the inference config makes ~/.openfold3 (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/entry_points/
    validator.py:393-400), and OpenFold3 puts its temporary folders under the system's (openfold3/core/data/tools/
    utils.py:28-40).
    """
    root = Path(cache_root)
    folders = {"OPENFOLD_CACHE": root / "openfold3", "TMPDIR": root / "tmp"}
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({key: str(path) for key, path in folders.items()})
    tempfile.tempdir = None     # the next call reads TMPDIR again
    return {key: str(path) for key, path in folders.items()}


def execute(args: Any, measurement: Any) -> dict[str, Any]:
    """Run `run_openfold predict` once, with the measured forwards, and return the status fields of the run."""
    import numpy as np
    import yaml

    from tools.bioir_reference.adapter import (
        openfold3_atom_identity,
        openfold3_input_checks,
        pin_ccd,
        save_raw,
    )
    from tools.bioir_reference.assets import verify_assets
    from tools.bioir_reference.features import request_from_query_json
    from tools.tier2_reference.runner import device_identity

    torch = measurement.torch
    output_dir = check_output_dir(args.output_dir)
    folders = local_folders(args.cache_root)
    assets = verify_assets("bioir-openfold3-preview2", args.asset_manifest)   # the checkpoint and the CCD file
    _, input_record = request_from_query_json(args.input_file)                 # the checks of BioIR OpenFold3
    source = clone_identity()
    device = device_identity(torch)
    measurement.metadata.update(native_source=source, converted_input=input_record, assets=assets,
                                local_folders=folders, **device)
    ccd = pin_ccd(assets["ccd"]["path"])        # before OpenFold3 reads any residue
    import_openfold3(source)
    measurement.metadata["deepspeed_op"] = deepspeed_op()
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
    from openfold3.run_openfold import cli

    settings = runner_settings(args)
    runner_yaml = output_dir.parent / f"{output_dir.name}_runner.yml"
    runner_yaml.write_text(yaml.safe_dump(settings, sort_keys=False))
    argv = ["predict", "--query-json", str(Path(args.input_file).resolve()),
            "--inference-ckpt-path", assets["checkpoint"]["path"], "--runner-yaml", str(runner_yaml),
            "--use-msa-server", "false", "--use-templates", "false", "--output-dir", str(output_dir)]
    kernels = Kernels()
    state: dict[str, Any] = dict(calls=0, errors=[], forwards=[])
    runtime: dict[str, Any] = {}
    raw: dict[str, Any] = {}
    measurement.metadata.update(argv=argv, runner_yaml=settings, runtime=runtime, kernel_counts=kernels.counts,
                                kernel_forwards=state["forwards"], kernel_inputs=kernels.inputs,
                                chunk_tuning=kernels.chunk_tuning)

    original_load = InferenceExperimentRunner._warn_on_missing_version_tensor_in_load_statedict

    def load_state_dict(self: Any, state_dict: dict) -> Any:
        keys = compare_keys(shapes_of(self.lightning_module.state_dict()), shapes_of(state_dict))
        measurement.metadata["checkpoint_keys"] = keys
        if not keys["ok"]:
            raise RuntimeError(f"The checkpoint does not match the OpenFold3 0.4.3 model (stop rule 4): {keys}")
        return original_load(self, state_dict)

    original_log = OpenFold3AllAtom._log_predict_exception
    original_forward = OpenFold3AllAtom.forward

    def log_exception(self: Any, error: BaseException, query_id: Any) -> None:
        # The class and the first line only: the exception holds frames, and they hold GPU tensors
        state["errors"].append(dict(type=type(error).__name__, oom=isinstance(error, torch.OutOfMemoryError),
                                    line=(str(error).splitlines() or [""])[0][:1000]))
        return original_log(self, error, query_id)

    def forward(self: Any, batch: dict) -> Any:
        state["calls"] += 1
        if state["calls"] != 1 or len(batch["query_id"]) != 1:
            raise RuntimeError("The control runs exactly one query and one predict step")
        if list(batch["seed"]) != [args.seed]:
            raise RuntimeError(f"The predict step seeded {batch['seed']}, not {[args.seed]}")
        runtime.update(openfold3_input_checks(batch, ccd), trainer_precision=str(self.trainer.precision),
                       precision_plugin=type(self.trainer.precision_plugin).__name__,
                       float32_matmul_precision=torch.get_float32_matmul_precision(),
                       grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled(),
                       autocast_enabled=torch.is_autocast_enabled("cuda"),
                       parameter_dtypes=sorted({str(p.dtype) for p in self.parameters()}),
                       num_recycles=int(self.config.architecture.shared.num_recycles),
                       samples=int(self.config.architecture.shared.diffusion.no_full_rollout_samples),
                       steps=int(self.config.architecture.shared.diffusion.no_full_rollout_steps),
                       memory_eval=self.config.settings.memory.eval.to_dict(),
                       token_count=int(batch["token_mask"].sum().item()),
                       atom_count=int(batch["atom_mask"].sum().item()))
        if runtime["grad_enabled"] or (runtime["num_recycles"], runtime["samples"], runtime["steps"]) != (
                args.recycles, args.samples, args.steps):
            raise RuntimeError(f"Native resolved settings differ from the request: {runtime}")
        raw["identity"] = openfold3_atom_identity(batch)        # before the forward, which changes the batch
        raw["atom_mask"] = batch["atom_mask"].detach().float().cpu().numpy()
        devices: dict = {}
        saved = snapshot(batch, devices) if args.warmup else None
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        passes = [0]

        def prepare() -> None:
            # The forward pops a field and changes tensors of the batch (OpenFold3 0.4.3's model.py:667-670)
            if passes[0]:
                batch.clear()
                batch.update(restore(saved, devices))
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])
            passes[0] += 1

        def call() -> Any:
            before = dict(kernels.counts)
            result = original_forward(self, batch)
            state["forwards"].append(kernels.check(before))
            return result

        result = measurement.run(call, lambda value: coordinates(value, args.samples), prepare=prepare)
        raw["samples"] = coordinates(result, args.samples).detach().float().cpu().numpy()
        return result

    cli_start = time.perf_counter()
    with ExitStack() as stack:
        kernels.patches(stack)
        stack.enter_context(patch.object(InferenceExperimentRunner,
                                         "_warn_on_missing_version_tensor_in_load_statedict", load_state_dict))
        stack.enter_context(patch.object(OpenFold3AllAtom, "_log_predict_exception", log_exception))
        stack.enter_context(patch.object(OpenFold3AllAtom, "forward", forward))
        cli.main(args=argv, prog_name="run_openfold", standalone_mode=False)
    runtime["cli_wall_s"] = round(time.perf_counter() - cli_start, 3)
    runtime["after_forward_allocated_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    if measurement.error is not None:
        raise RuntimeError(f"the native forward failed: {measurement.error['first_error_line']}")
    if state["errors"]:
        error = state["errors"][0]
        raise (torch.OutOfMemoryError if error["oom"] else RuntimeError)(
            f"The native predict step caught and replaced an error: {error['type']}: {error['line']}")
    if "checkpoint_keys" not in measurement.metadata:
        raise RuntimeError("The native CLI loaded the checkpoint without the key check")
    if state["calls"] != 1:
        raise RuntimeError("The native CLI skipped the prediction")
    structures = check_structures(output_dir, args.samples, runtime["atom_count"])
    raw_path = output_dir / "coords_raw.npz"
    save_raw(raw_path, raw["samples"], raw["atom_mask"], raw["identity"])
    return {**measurement.metadata, "versions": {**versions(), "torch_cuda": torch.version.cuda},
            "structures": structures, "raw_coordinates": str(raw_path), "weights": assets["checkpoint"]["path"],
            "weights_sha256": assets["checkpoint"]["sha256"], "gpu_dispatch_verified": True}


def check_structures(output_dir: Path, samples: int, atoms: int) -> list[str]:
    """Every requested structure exists and holds every atom, each with finite coordinates."""
    import gemmi

    paths = sorted(output_dir.glob("*/seed_*/*_model.cif"))
    if len(paths) != samples:
        raise RuntimeError(f"The native writer wrote {len(paths)} structures, not {samples}")
    for path in paths:
        structure = gemmi.read_structure(str(path))
        positions = [atom.pos for model in structure for chain in model for residue in chain for atom in residue]
        if len(positions) != atoms or not all(math.isfinite(value) for position in positions
                                              for value in (position.x, position.y, position.z)):
            raise RuntimeError(f"Native structure has missing or nonfinite atom coordinates: {path}")
    return [str(path) for path in paths]


def key_check(asset_manifest: str | Path, cache_root: str | Path) -> dict[str, Any]:
    """Stop rule 4 on the CPU, as the install's last step: build the 0.4.3 model and compare the checkpoint's keys.

    It loads the checkpoint as the native inference setup does (experiment_runner.py:700-708 of OpenFold3 0.4.3).
    """
    from tools.bioir_reference.assets import verify_assets

    folders = local_folders(cache_root)
    assets = verify_assets("bioir-openfold3-preview2", asset_manifest)
    source = clone_identity()
    openfold3 = import_openfold3(source)
    from openfold3.core.utils.checkpoint_loading_utils import get_state_dict_from_checkpoint, load_checkpoint
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.entry_points.validator import InferenceExperimentConfig

    output = Path(folders["TMPDIR"]) / "key_check"
    settings = runner_settings(type("Args", (), dict(seed=1, recycles=3, samples=5, steps=200))())
    config = InferenceExperimentConfig(inference_ckpt_path=Path(assets["checkpoint"]["path"]), **settings)
    runner = InferenceExperimentRunner(config, None, None, False, False, output)
    model = runner.lightning_module
    state_dict, _ = get_state_dict_from_checkpoint(load_checkpoint(Path(assets["checkpoint"]["path"])),
                                                   init_from_ema_weights=True)
    keys = compare_keys(shapes_of(model.state_dict()), shapes_of(state_dict))
    return dict(status="ok" if keys["ok"] else "mismatch", checkpoint_keys=keys, source=source,
                openfold3_file=openfold3.__file__, assets=assets, versions=versions())


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--key-check"]:
        import argparse

        parser = argparse.ArgumentParser(description="the CPU key check of the install")
        parser.add_argument("--key-check", action="store_true")
        parser.add_argument("--asset-manifest", type=Path, required=True)
        parser.add_argument("--cache-root", type=Path, required=True)
        args = parser.parse_args(argv)
        result = key_check(args.asset_manifest, args.cache_root)
        print(json.dumps(result, indent=2, default=str))
        return 0 if result["status"] == "ok" else 1
    from tools.tier2_reference.runner import main as runner_main

    return runner_main(PROGRAM)


if __name__ == "__main__":
    raise SystemExit(main())
