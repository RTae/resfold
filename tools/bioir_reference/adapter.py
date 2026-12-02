"""Adapters for the two selected BioIR models. The Tier 2 runner runs BioIR Boltz-2 on the GPU."""

from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tools.bioir_reference.platform import ARMS

if TYPE_CHECKING:
    import torch

    from tools.bioir_reference.dispatch import Dispatch
    from tools.tier2_reference.measurement import Measurement


def resolve_settings(
    arm: str, samples: int = 5, recycles: int = 3, steps: int = 200, seed: int = 1, cuda_graph: bool = False,
) -> dict[str, Any]:
    """Recycling is additional passes in both models, not the total trunk count.

    benchmarks-models/bioir/bionemo_ir/_torch/modules/boltz/trunk.py:366
    benchmarks-models/bioir/bionemo_ir/models/openfold3/modeling.py:361-369
    """
    if arm not in ARMS:
        raise ValueError(f"Unsupported BioIR arm: {arm}")
    if any(type(value) is not int for value in (samples, recycles, steps, seed)):
        raise ValueError("Runtime counts and seed must be integers")
    if samples < 1 or recycles < 0 or steps < 1 or not 0 <= seed < 2**32:
        raise ValueError("Require positive samples/steps, nonnegative recycles and a uint32 seed")
    return {
        "arm": arm, "model_key": ARMS[arm], "trunk_passes": recycles + 1,
        "runtime_args": dict(recycling_steps=recycles, diffusion_samples=samples,
                             num_sampling_steps=steps, sampling_seed=seed),
        "precision_policy": "upstream get_pretrained_config, device-resolved mixed fp32/bf16",
        "cuda_graph_requested": bool(cuda_graph), "gpu_verified": False,
        "factory_defaults": dict(recycling_steps=3, diffusion_samples=1, num_sampling_steps=200),
    }


def coordinates(output: dict[str, Any], arm: str, samples: int) -> torch.Tensor:
    """Expose every raw diffusion sample to the shared finite-coordinate check."""
    import torch

    key = "coords" if ARMS[arm] == "boltz-2" else "atom_positions_predicted"
    tensor = output[key]
    if not torch.is_tensor(tensor) or tensor.ndim != 4 or tensor.shape[:2] != (1, samples):
        raise ValueError(f"Expected all {samples} raw samples in [1, samples, atoms, 3]")
    if tensor.shape[-1] != 3 or tensor.shape[-2] < 1:
        raise ValueError("Native output has no atom coordinates")
    return tensor


# BioIR codes each character of an atom name as ord(character) - 32, one-hot over 64 classes, and the code 0 (a space)
# ends the name (benchmarks-models/bioir/bionemo_ir/pipeline/utils/atom.py:27-29,36-63,68-97).
ATOM_NAME_OFFSET = 32


def atom_identity(features: dict[str, Any]) -> dict[str, Any]:
    """Name every padded atom row of the raw samples: its token, its atom name, and the residue and chain of the token.

    BioIR's writer keeps one sample only, the best by confidence, remapped into another atom layout
    (benchmarks-models/bioir/bionemo_ir/pipeline/models/boltz2/postprocessor.py:94-118). These arrays keep the atom rows of ``coords``,
    so a scorer finds the CA atom of each residue in all 5 samples of coords_raw.npz (ca_rows). They come from the
    CPU features, before any GPU work. A padding row has the token -1 and the name "".
    """
    import numpy as np

    def unbatched(key: str, ndim: int) -> np.ndarray:
        value = np.asarray(features[key])
        if value.ndim == ndim + 1 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != ndim:
            raise ValueError(f"Unexpected shape of the feature {key}: {value.shape}")
        return value

    to_token = unbatched("atom_to_token", 2)                # [atoms, tokens], one-hot
    chars = unbatched("ref_atom_name_chars", 3)             # [atoms, 4, 64], one-hot
    residue = unbatched("residue_index", 1)                 # [tokens], from 0
    chain = unbatched("asym_id", 1)                         # [tokens]
    if chars.shape[0] != to_token.shape[0] or not residue.shape[0] == chain.shape[0] == to_token.shape[1]:
        raise ValueError("The atom and token features disagree in size")
    token = to_token.argmax(axis=-1)       # one pass over the one-hot matrix, which is large at long inputs
    token = np.where(to_token[np.arange(token.size), token] > 0, token, -1).astype(np.int64)
    codes = np.where(chars.any(axis=-1), chars.argmax(axis=-1), 0)
    names = []
    for row in codes:
        name = ""
        for code in row:
            if code == 0:
                break
            name += chr(int(code) + ATOM_NAME_OFFSET)
        names.append(name)
    return {"atom_token": token, "atom_name": np.array(names, dtype="<U4"),
            "token_residue": residue.astype(np.int64), "token_chain": chain.astype(np.int64)}


def save_raw(path: str | Path, samples: Any, atom_mask: Any, identity: dict[str, Any]) -> None:
    """Write coords_raw.npz: every raw sample [1, samples, atoms, 3], the atom pad mask and the atom identity.

    No array needs pickle, so np.load(path) reads it with allow_pickle=False."""
    import numpy as np

    np.savez(path, coords=samples, atom_mask=atom_mask if atom_mask is not None else np.zeros(0),
             identity_matches_coords=np.array(identity["atom_token"].shape[0] == samples.shape[-2]), **identity)


def ca_rows(raw: Any) -> tuple[Any, Any, Any]:
    """The atom row of each residue's CA in coords_raw.npz, with its chain and its residue number from 1.

    It refuses a file whose identity does not match its coordinates, and a residue without exactly one CA atom.
    The rows come in chain and residue order, the order of polymer_ca in benchmarks/accuracy/score_structures.py.
    """
    import numpy as np

    if not bool(np.asarray(raw["identity_matches_coords"])):
        raise ValueError("The atom identity does not match the coordinates")
    token = np.asarray(raw["atom_token"])
    mask = np.asarray(raw["atom_mask"]).reshape(-1)
    real = (mask > 0) if mask.size == token.size else np.ones(token.size, dtype=bool)
    real &= token >= 0
    rows = np.flatnonzero(real & (np.asarray(raw["atom_name"]) == "CA"))
    if len(rows) != len(np.unique(token[real])) or len(np.unique(token[rows])) != len(rows):
        raise ValueError("Each residue needs exactly one CA atom")
    chain = np.asarray(raw["token_chain"])[token[rows]]
    number = np.asarray(raw["token_residue"])[token[rows]] + 1
    order = np.lexsort((number, chain))
    return rows[order], chain[order], number[order]


def pin_checkpoint(model_key: str, path: str, table: dict) -> str:
    """Point BioIR's lookup of a checkpoint by name at the verified file, and return the variable it set.

    While it builds the model, BioIR looks the checkpoint up again by name. That lookup reads only one
    environment variable or a staged folder (benchmarks-models/bioir/bionemo_ir/hubs/local.py:276-307), and offline_process
    empties both. Without this pin it falls through to the Hub, which the offline process refuses.
    """
    variable = table[model_key].env
    os.environ[variable] = str(path)
    return variable


def execute(args: Namespace, measurement: Measurement, guard: Dispatch) -> dict[str, Any]:
    """Load the released checkpoint, run the measured forwards on the GPU and write one structure.

    The Tier 2 runner (tools/tier2_reference/runner.py) calls this and writes the status file. ``guard`` counts
    BioIR's fused kernels in each forward and refuses a forward off the GPU (tools/bioir_reference/dispatch.py).
    This reuses Measurement.run, never the default FoldingEngine or build_processor.
    """
    import json

    from tools.bioir_reference.assets import verify_assets
    from tools.bioir_reference.features import prepare_features, request_from_native, request_from_query_json
    from tools.bioir_reference.platform import offline_process, platform_report, source_identity
    from tools.datapath import check_data_path
    from tools.tier2_reference.runner import device_identity

    offline_process(args.cache_root)
    source = source_identity(arm=args.program)
    platform = platform_report()
    if not platform["wheel_platform_compatible"] or not platform["dependencies_compatible"]:
        raise RuntimeError("BioIR requires the pinned Linux Python 3.12 platform and compatible dependencies")
    output_dir = check_data_path(Path(args.output_dir).absolute(), "Prediction output",
                                 {"the project repository": Path(source["path"]).parent})
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Native prediction output directory must be empty")
    assets = verify_assets(args.program, args.asset_manifest)
    reader = request_from_native if args.program == "bioir-boltz2" else request_from_query_json
    request, input_record = reader(args.input_file)
    settings = resolve_settings(args.program, args.samples, args.recycles, args.steps, args.seed, args.cuda_graph)
    torch = measurement.torch
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("BioIR native execution requires CUDA and verified driver >=580")
    device = device_identity(torch)
    if int(device["driver"].split(".", 1)[0]) < 580:
        raise RuntimeError("BioIR requires driver >=580. Do not use a forward-compatibility shim")
    # Imports and all model construction occur only after complete local preflight.
    import bionemo_ir
    from bionemo_ir.hubs import load_weights
    from bionemo_ir.hubs.local import LOCAL_CHECKPOINTS
    from bionemo_ir.registry import get_model_class, get_postprocessor

    model_key = settings["model_key"]
    pin_checkpoint(model_key, assets["checkpoint"]["path"], LOCAL_CHECKPOINTS)
    model_cls = get_model_class(model_key)
    config = model_cls.get_pretrained_config(model_key)
    metadata = {} if model_key == "openfold3" else {
        "ccd_path": assets["ccd"]["path"], "mol_dir": assets["mol_dir"]["path"],
    }
    ccd = pin_ccd(assets["ccd"]["path"]) if model_key == "openfold3" else None   # before any residue is read
    features = prepare_features(request, model_key, metadata, config, args.seed)
    # from the CPU features, so a fault here costs no GPU time
    identity = (atom_identity if model_key == "boltz-2" else openfold3_atom_identity)(features)
    if ccd is not None:
        measurement.metadata.update(openfold3_input_checks(features, ccd))
    # A missing local file cannot silently select HF or a random model.
    weights = load_weights(model_key, cache_path=assets["checkpoint"]["path"],
                           hub="local", local_files_only=True)
    if not weights:
        raise RuntimeError("The local pretrained checkpoint loader returned no weights")
    measurement.metadata.update(native_source=source, converted_input=input_record, assets=assets,
                                resolved_config=config.to_dict(), requested=settings,
                                module_origin=bionemo_ir.__file__,
                                versions={**platform["packages"], "torch_cuda": torch.version.cuda}, **device)
    # The guard wraps BioIR's kernel selectors before the model is built, as each module keeps its choice.
    with guard:
        model = model_cls(config=config, model_name=model_key, include_load_weights=False)
        model.load_weights(weights)
        del weights
        model.to("cuda").eval()
        if args.cuda_graph:
            # BioIR's default graph: no default= config, so the diffusion module keeps its own routine, with keys of
            # exact shape and eager above 1024 tokens (benchmarks-models/bioir/.agents/skills/bench-perf-oss/measurement.md:141-154)
            from bionemo_ir.configs import AcceleratedConfig

            optimized = model.optimize({"diffusion_module": AcceleratedConfig(backend="torch")})
            model = optimized[0] if isinstance(optimized, tuple) else optimized
        guard.model_ready(model)
        device_batch = {}

        def prepare():
            # Release the mutated previous GPU input before allocating the next one.
            device_batch.clear()
            for key, value in features.items():
                if torch.is_tensor(value):
                    device_batch[key] = value.to("cuda")
                else:
                    device_batch[key] = value
            device_batch.pop("__sampling_seed", None)

        try:
            with torch.inference_mode():
                output = measured_forwards(   # with BioIR's phase events when SF_PHASE_EVENTS=1
                    measurement, model, args,
                    lambda: guard.forward(lambda: model(device_batch, **settings["runtime_args"])), prepare)
                result = get_postprocessor(model_key)()(device_batch, output)
                # Every raw sample, after the measured forwards: the writer keeps one structure.
                samples = coordinates(output, args.program, args.samples).detach().float().cpu().numpy()
                masks = output.get("masks", features.get("atom_mask"))   # OpenFold3 keeps its mask in the features
                atom_mask = masks.detach().float().cpu().numpy() if torch.is_tensor(masks) else None
        finally:
            measurement.metadata["dispatch"] = guard.record()
    # Postprocessing and writing are outside the native-forward interval.
    from bionemo_ir.pipeline.processor.engine_proc import EngineProcessorConfig, _build_writer_stage
    from bionemo_ir.pipeline.stages.configs import WriterStageConfig

    writer_config = EngineProcessorConfig(model_source=model_key, metadata=metadata,
                                         writer_stage=WriterStageConfig(output_path=str(output_dir), format="cif"))
    writer = _build_writer_stage(writer_config, {"batch_size": 1, "concurrency": 1, "runtime_env": None})
    import asyncio

    row = asyncio.run(writer.fn(**writer.fn_constructor_kwargs,
                               compute_by_rows=True, drop_keys=[], expected_input_keys=[], update_row=True)
                      .udf_for_item({**result, "__record_id": request["input_id"]}))
    written = Path(row["output_path"])
    if not written.is_file() or written.stat().st_size == 0:
        raise RuntimeError("Native writer produced no structure")
    settings_path = output_dir / "resolved_settings.json"
    settings_path.write_text(json.dumps({"settings": settings, "config": config.to_dict()}, default=str, indent=2))
    raw_path = output_dir / "coords_raw.npz"
    save_raw(raw_path, samples, atom_mask, identity)
    return {**measurement.metadata, "settings": settings, "output_path": str(written), "raw_coordinates": str(raw_path),
            "weights": assets["checkpoint"]["path"], "weights_sha256": assets["checkpoint"]["sha256"],
            "gpu_dispatch_verified": True, **profile_window_status(model, args, settings, prepare, device_batch, output)}


# The parts that both OpenFold3 arms share. The native control (tools/openfold3_reference/p2.py) calls them too, so
# both arms check one chemical component file, one alignment depth and one atom naming.

# A query-only alignment reaches the model as two rows, the query row and the first row of the alignment file, both in
# native OpenFold3 0.4.3 (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/data/pipelines/sample_processing/msa.py:336-376)
# and in BioIR (benchmarks-models/bioir/bionemo_ir/pipeline/models/openfold3/feature_generators.py:450-454). The gate's part "OpenFold3
# preview2 and the BioIR CUDA graph", stop rule 8, requires the same depth in both arms.
EXPECTED_MSA_DEPTH = 2


def ccd_in_use() -> dict[str, Any]:
    """The chemical component file that Biotite reads now, and its SHA-256."""
    from biotite.structure.info import ccd

    from tools.tier2_reference.inputs import sha256

    path = Path(ccd._CCD_FILE).resolve()
    return {"path": str(path), "sha256": sha256(path) if path.is_file() else None}


def pin_ccd(path: str | Path) -> dict[str, Any]:
    """Point Biotite at the approved components.bcif before any residue is read, and return the file it reads.

    Both programs read every standard residue from Biotite's dictionary
    (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/data/primitives/structure/query.py:68,
    benchmarks-models/bioir/bionemo_ir/pipeline/models/openfold3/feature_context.py:118-120), and the two environments bundle two copies.
    The pin holds in this process only, so each program must build its features in this process.
    """
    import biotite.structure.info as info

    info.set_ccd_path(Path(path))
    return ccd_in_use()


def openfold3_input_checks(features: dict[str, Any], pinned: dict[str, Any]) -> dict[str, Any]:
    """Refuse OpenFold3 features that another chemical component file or another alignment depth built."""
    from tools.bioir_reference.assets import OPENFOLD3_P2_SHA256

    now = ccd_in_use()
    if now != pinned or now["sha256"] != OPENFOLD3_P2_SHA256["ccd"]:
        raise RuntimeError(f"Biotite read another chemical component file than the approved one: {now}")
    shape = list(features["msa_mask"].shape)    # [batch, rows, tokens]
    if len(shape) < 2 or shape[-2] != EXPECTED_MSA_DEPTH:
        raise RuntimeError(f"The alignment reached the model with the mask shape {shape}, not "
                           f"{EXPECTED_MSA_DEPTH} rows (stop rule 8 of the OpenFold3 part)")
    return {"ccd_in_use": now, "msa_depth": shape[-2], "msa_mask_shape": shape}


def openfold3_atom_identity(features: dict[str, Any]) -> dict[str, Any]:
    """atom_identity for OpenFold3's features, in both arms.

    OpenFold3 maps each atom to its token by an index, not a one-hot matrix, and numbers residues and chains from 1
    (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/data/pipelines/featurization/structure.py:148-158,189-192,
    benchmarks-models/bioir/bionemo_ir/pipeline/models/openfold3/feature_generators.py:92-96,138). The arrays keep atom_identity's
    layout: tokens, residues and chains from 0, and the token -1 and the name "" on a padding row. Atom names use
    the same code as in Boltz-2 (conformer.py:131-136 of OpenFold3, benchmarks-models/bioir/bionemo_ir/pipeline/utils/atom.py:36-49).
    """
    import numpy as np

    def unbatched(key: str, ndim: int) -> np.ndarray:
        value = features[key]
        value = np.asarray(value.detach().cpu() if hasattr(value, "detach") else value)
        if value.ndim == ndim + 1 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != ndim:
            raise ValueError(f"Unexpected shape of the feature {key}: {value.shape}")
        return value

    token = unbatched("atom_to_token_index", 1).astype(np.int64)    # [atoms]
    chars = unbatched("ref_atom_name_chars", 3)                       # [atoms, 4, 64], one-hot
    residue = unbatched("residue_index", 1).astype(np.int64) - 1      # [tokens], from 1 in OpenFold3
    chain = unbatched("asym_id", 1).astype(np.int64) - 1              # [tokens], from 1 in OpenFold3
    mask = unbatched("atom_mask", 1) > 0                              # [atoms]
    if not chars.shape[0] == mask.shape[0] == token.shape[0] or residue.shape != chain.shape:
        raise ValueError("The atom and token features disagree in size")
    if token[mask].size and (token[mask].min() < 0 or token[mask].max() >= residue.shape[0]):
        raise ValueError("An atom maps to a token outside the token features")
    token = np.where(mask, token, -1)
    codes = np.where(chars.any(axis=-1), chars.argmax(axis=-1), 0)
    names = []
    for real, row in zip(mask, codes):
        name = ""
        for code in row if real else ():
            if code == 0:
                break
            name += chr(int(code) + ATOM_NAME_OFFSET)
        names.append(name)
    return {"atom_token": token, "atom_name": np.array(names, dtype="<U4"),
            "token_residue": residue, "token_chain": chain}


# Gate 13 of the benchmark. It sits at the end of the module, so that the line numbers that the notes cite above
# stay put.
def phase_recorder(model: Any, program: str, event_factory: Any = None) -> Any:
    """BioIR's phase events on ``model`` with SF_PHASE_EVENTS=1 (gate 13 of the benchmark), the smoke's SmokeEvents
    with SF_PHASE_EVENTS=smoke, else None and no hook.

    The measurement reads the switch (tools/tier2_reference/measurement.py), and the hooks sit on the phase modules
    (tools/bioir_reference/phases.py).
    """
    from tools.tier2_reference.measurement import switches

    on = switches()
    if not on["phase_events"]:
        return None
    from tools.bioir_reference.phases import PhaseEvents

    return (SmokeEvents if on["phase_events_smoke"] else PhaseEvents)(model, program, event_factory=event_factory)


def measured_forwards(measurement: Measurement, model: Any, args: Namespace, forward: Any, prepare: Any) -> Any:
    """The measured forwards of execute: ``forward`` under the shared measurement, after ``prepare``, with BioIR's phase
    events when SF_PHASE_EVENTS=1 (phase_recorder). The dispatch guard has seen the model before the hooks go on. With
    SF_PROFILE_WINDOW=1 the event hooks come off after the measured forwards, so the window records no event. With
    SF_PHASE_EVENTS=smoke the smoke's forwards run instead (smoke_forwards)."""
    from tools.tier2_reference.measurement import switches

    recorder = phase_recorder(model, args.program)
    if isinstance(recorder, SmokeEvents):
        return smoke_forwards(measurement, recorder, args, forward, prepare)
    output = measurement.run(forward, lambda raw: coordinates(raw, args.program, args.samples), prepare=prepare,
                             recorder=recorder)
    if recorder is not None and switches()["profile_window"]:
        recorder.remove()
    return output


# The profile window's fold, as the ports' (benchmarks/run/op_marks.py, WINDOW): no recycle and 10 steps.
WINDOW_RUNTIME = {"recycling_steps": 0, "num_sampling_steps": 10}


def profile_window_status(model: Any, args: Namespace, settings: dict[str, Any], prepare: Any,
                          batch: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    """``{"profile_window": record}`` with SF_PROFILE_WINDOW=1, else ``{}`` and no work, so execute's result stays as
    it was.

    execute calls it last, after the raw samples are saved: ``prepare`` refills ``batch``, which the postprocessor has
    read. The window first empties ``output``, the last measured forward's prediction, whose GPU tensors execute no
    longer reads. OpenFold3's holds the trunk's pair grid and three pair logits on the GPU
    (benchmarks-models/bioir/bionemo_ir/models/openfold3/modeling.py:340,
    _torch/modules/openfold3/confidence.py:684,694,727,735). So the window folds with the memory of a measured
    forward, as Measurement.run releases the previous prediction before each forward. The window folds once more
    with ``runtime_args`` copied and set to WINDOW_RUNTIME, inside BioIR's window ranges
    (tools/bioir_reference/phases.py, WindowRanges), under profile_window (tools/tier2_reference/profile_window.py).
    It writes profile_<program>_kernels.tsv and profile_<program>_ranges.tsv into the output folder. The fold runs
    outside the dispatch guard's forwards, so the dispatch record keeps the measured forwards only. The record holds
    the window's settings, as the ports' does.

    The guard's stand-in for the print of BioIR Boltz-2's confidence module (tools/bioir_reference/dispatch.py:76)
    ends with the guard, so the fold puts in its own. BioIR replaces a failure of its TM-score block with zeros
    (benchmarks-models/bioir/bionemo_ir/_torch/modules/boltz/confidence.py:145-155), and a replaced memory failure
    then fails the window (tools/tier2_reference/measurement.py, Swallowed). A window that fails, or one with BioIR's
    CUDA graph, whose replay runs no hook, leaves its reason as ``error`` and does not fail the run, whose measured
    forwards are complete.
    """
    import sys

    from tools.tier2_reference.measurement import switches

    if not switches()["profile_window"]:
        return {}
    record = {"recycles": WINDOW_RUNTIME["recycling_steps"], "steps": WINDOW_RUNTIME["num_sampling_steps"],
              "samples": args.samples}
    if args.cuda_graph:
        record["error"] = "no window with --cuda-graph: a CUDA graph replay runs no module hook, so no range opens"
        return {"profile_window": record}
    try:
        import torch
        from bionemo_ir._torch.modules.boltz import confidence

        from tools.bioir_reference.phases import WindowRanges
        from tools.tier2_reference import profile_window as window
        from tools.tier2_reference.measurement import Swallowed

        runtime = {**settings["runtime_args"], **WINDOW_RUNTIME}

        def fold():
            swallowed, absent, original = Swallowed(), "print" not in vars(confidence), vars(confidence).get("print")
            confidence.print = swallowed.print
            try:
                with torch.inference_mode(), WindowRanges(model, args.program, window.mark, window.phase):
                    model(batch, **runtime)
            finally:
                if absent:
                    del confidence.print
                else:
                    confidence.print = original
            swallowed.check()     # a memory failure that BioIR replaced with zeros fails the window
        output.clear()
        prepare()
        if torch.cuda.is_available():
            torch.cuda.synchronize()     # the input copies end before the window starts
        record.update(window.profile_window(fold, out_dir=Path(args.output_dir).absolute(), label=args.program))
    except Exception as exc:     # the measured forwards are complete: the window's failure is its own record
        record["error"] = (f"{type(exc).__name__}: {exc}".splitlines() or [""])[0]
        print(f"PROFILE_WINDOW failed: {record['error']}", file=sys.stderr, flush=True)
    return {"profile_window": record}


# The smoke S0 of gate 13 (stop rule 2): with SF_PHASE_EVENTS=smoke and SF_TIMED_FORWARDS=2 the process folds a cold
# forward and two warm ones with one seed (resolve_settings, sampling_seed), and only the last carries the phase events.
# So the smoke compares two warm forwards, one without hooks and one with them, and the cold forward gives the spread
# of two forwards without hooks. A hook left behind by a faulty removal cannot reach an earlier forward.
SMOKE_FORWARDS = 3


class SmokeEvents:
    """The recorder of SF_PHASE_EVENTS=smoke: no hook in forwards 1 and 2, BioIR's phase events (PhaseEvents) in
    forward 3. Measurement.run calls ``begin`` before each forward and ``collect`` after it, so the hooks go on just
    before forward 3 and come off after it. A forward without hooks records ``None`` as its phases."""

    def __init__(self, model: Any, program: str, event_factory: Any = None) -> None:
        self.model, self.program, self.event_factory = model, program, event_factory
        self.instrumented: list[bool] = []    # one flag per forward that began
        self.events: Any = None

    def begin(self) -> None:
        from tools.bioir_reference.phases import PhaseEvents

        self.instrumented.append(len(self.instrumented) + 1 == SMOKE_FORWARDS)
        if self.instrumented[-1]:
            self.events = PhaseEvents(self.model, self.program, event_factory=self.event_factory)
            self.events.begin()

    def collect(self, seconds: float) -> dict[str, dict[str, float]] | None:
        if not self.instrumented[-1]:
            return None
        try:
            return self.events.collect(seconds)
        finally:
            self.remove()

    def remove(self) -> None:
        if self.events is not None:
            self.events.remove()


def smoke_forwards(measurement: Measurement, recorder: SmokeEvents, args: Namespace, forward: Any,
                   prepare: Any) -> Any:
    """The smoke's three forwards under the shared measurement (measured_forwards with SF_PHASE_EVENTS=smoke). Each
    forward's entry of ``forwards`` gets ``instrumented``, whether its phase events were on, and ``coords_raw``, the
    file coords_raw_<k>.npz in the output folder with its raw samples [1, samples, atoms, 3] as ``coords``, k from 1.
    The dispatch record keeps each forward's kernel counts (tools/bioir_reference/dispatch.py, Dispatch.forward).
    It refuses a measurement of another forward count."""
    import numpy as np

    if not measurement.warmup or 1 + measurement.timed_forwards != SMOKE_FORWARDS:
        raise ValueError(f"SF_PHASE_EVENTS=smoke folds {SMOKE_FORWARDS} forwards, a cold one and two warm ones: run "
                         "with --warmup and SF_TIMED_FORWARDS=2")
    kept = []

    def raw_samples(raw: Any) -> Any:
        tensor = coordinates(raw, args.program, args.samples)
        kept.append(tensor.detach().float().cpu().numpy())
        return tensor

    try:
        output = measurement.run(forward, raw_samples, prepare=prepare, recorder=recorder)
    finally:
        recorder.remove()
    out_dir = Path(args.output_dir).absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, (entry, samples, on) in enumerate(zip(measurement.runs, kept, recorder.instrumented), 1):
        path = out_dir / f"coords_raw_{k}.npz"
        np.savez(path, coords=samples)
        entry.update(instrumented=on, coords_raw=str(path))
    return output
