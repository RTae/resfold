"""The setup that the native Boltz-2 dump scripts of this folder share.

Each script runs native Boltz-2 (the ``boltz2`` submodule, Boltz v2.2.1 at cb04aec, MIT) on the CPU in
float32 and writes the ``.npz`` files that the parity tests of ``tests/core/models/boltz2/`` read. The scripts
call the native modules directly, outside Lightning, so no autocast wraps them. Under Lightning on the CPU,
``bf16-mixed`` would run everything in BF16, and every ``torch.autocast("cuda", enabled=False)`` island of
native would do nothing. Every dumped call checks that autocast is off.

Run each script as a file from the repository root of a job checkout, in the native environment::

    cd <checkout> && PYTHONPATH=<checkout> OMP_NUM_THREADS=8 \\
        /mnt/fuse4_data/tae/venvs/boltz2/bin/python tools/parity/boltz2/<group>.py [args]

Run order: ``batch.py`` first, as every other group reads its batches. Then ``ops.py`` and ``trunk.py``,
then ``diffusion.py`` and ``heads.py``, which read the trunk outputs, and ``model.py`` in any order.

Environment variables:

- ``BOLTZ2_CACHE``: the native cache with ``boltz2_conf.ckpt`` and ``mols/``, default
  ``/mnt/fuse4_data/tae/weights/programs/boltz2``.
- ``STREAMFOLD_BOLTZ2_REFERENCE_DIR``: the root that the scripts read stored groups from, default
  ``/mnt/fuse4_data/tae/streamfold-reference-boltz2``.
- ``STREAMFOLD_BOLTZ2_REFERENCE_OUT``: the root that the scripts write to, default the reading root.

A script writes ``<write root>/<group>/<case>.npz`` and a ``<case>.json`` beside it with the settings,
the versions and the draws.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.hashing import sha256  # noqa: E402

NATIVE_COMMIT = "cb04aeccdd480fd4db707f0bbafde538397fa2ac"
CACHE = Path(os.environ.get("BOLTZ2_CACHE", "/mnt/fuse4_data/tae/weights/bench_v2/boltz2"))
CHECKPOINT = CACHE / "boltz2_conf.ckpt"
REFERENCE_DIR = Path(os.environ.get("STREAMFOLD_BOLTZ2_REFERENCE_DIR", "/mnt/fuse4_data/tae/streamfold-reference-boltz2"))
OUT_DIR = Path(os.environ.get("STREAMFOLD_BOLTZ2_REFERENCE_OUT", str(REFERENCE_DIR)))
INPUTS = Path(__file__).resolve().parent / "inputs"
ASSETS = Path(__file__).resolve().with_name("assets_fuse_boltz2.json")
BOLTZ_SHA256 = {
    "checkpoint": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    "ccd": "2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4",
    "mols_tar": "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
}
GROUPS = ("batch", "ops", "trunk", "diffusion", "heads", "model")
# The parity settings: 2 trunk passes, 2 samples, 8 steps (plan 3.5).
RECYCLING_STEPS, SAMPLES, STEPS = 1, 2, 8


def manifest() -> dict:
    return json.loads((INPUTS / "manifest.json").read_text())


def structure_cases() -> list[str]:
    """The committed inputs that every model-level group dumps, in manifest order. The smoke batch is not one."""
    return [name for name, case in manifest()["cases"].items() if case.get("dump", True)]


def check_cases(requested, known) -> list[str]:
    """``requested`` as a list, or every known case for ``["all"]``. An unknown case refuses."""
    if not requested or list(requested) == ["all"]:
        return list(known)
    unknown = [case for case in requested if case not in known]
    if unknown:
        raise ValueError(f"unknown cases {unknown}, known: {', '.join(known)}")
    return list(requested)


def output_path(group: str, case: str, root: Path | None = None) -> Path:
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}")
    return Path(OUT_DIR if root is None else root) / group / f"{case}.npz"


def stored_path(group: str, case: str) -> Path:
    path = REFERENCE_DIR / group / f"{case}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run tools/parity/boltz2/{group}.py first")
    return path


def assert_no_autocast() -> None:
    for device in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device):
            raise RuntimeError(f"autocast is on for {device}: the dumps must run in float32")


def flatten(prefix: str, value, out: dict, skipped: list) -> None:
    """Every tensor inside ``value`` as ``out[prefix/...]``, with tuples, lists and dicts walked in order."""
    if isinstance(value, torch.Tensor):
        out[prefix] = value.detach().clone()
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            flatten(f"{prefix}/{i}", item, out, skipped)
    elif isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}/{key}", item, out, skipped)
    elif isinstance(value, (bool, int, float)) or value is None:
        out[prefix] = torch.tensor(np.nan if value is None else value)
    else:
        skipped.append(prefix)


class Capture:
    """Forward hooks on named submodules that save their inputs and outputs, keyed by call index.

    ``Capture(model, {"msa": "msa_module"})`` saves ``msa/<call>/args/<i>``, ``msa/<call>/kwargs/<name>``
    and ``msa/<call>/out``. A name in ``outputs_only`` saves its outputs alone. ``calls`` limits the saved
    calls of each name; the hook still counts the rest. A dict argument, the batch, is never saved again.
    """

    def __init__(self, model, names: dict[str, str], calls: int | None = None, outputs_only=()):
        self.model, self.names, self.calls, self.outputs_only = model, names, calls, set(outputs_only)
        self.arrays: dict[str, torch.Tensor] = {}
        self.skipped: list[str] = []
        self.counts = dict.fromkeys(names, 0)
        self._handles = []

    def _hook(self, label):
        def hook(module, args, kwargs, output):
            index = self.counts[label]
            self.counts[label] += 1
            if self.calls is None or index < self.calls:
                if label not in self.outputs_only:
                    for i, value in enumerate(args):
                        self._input(f"{label}/{index}/args/{i}", value)
                    for key, value in kwargs.items():
                        self._input(f"{label}/{index}/kwargs/{key}", value)
                flatten(f"{label}/{index}/out", output, self.arrays, self.skipped)
        return hook

    def _input(self, name, value):
        if isinstance(value, dict):
            self.skipped.append(name)
        else:
            flatten(name, value, self.arrays, self.skipped)

    def __enter__(self):
        for label, name in self.names.items():
            module = self.model.get_submodule(name)
            self._handles.append(module.register_forward_hook(self._hook(label), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return False


class DrawRecorder:
    """Record every value-changing native draw in call order (plan 3.4), and refuse any other kind.

    It wraps ``torch.randn`` and ``torch.randperm`` and saves each result. ``torch.rand`` feeds only the
    dropout masks, which eval mode multiplies by zero (``benchmarks-models/boltz2/src/boltz/model/layers/dropout.py:30-34``),
    so it is counted, not saved. A draw from ``randn_like``, ``normal``, ``multinomial`` or ``randint``
    raises, as native makes none at the parity settings.
    """

    RECORDED = ("randn", "randperm")
    COUNTED = ("rand",)
    REFUSED = ("randn_like", "rand_like", "normal", "multinomial", "randint", "bernoulli")

    def __init__(self):
        self.draws: list[tuple[str, torch.Tensor]] = []
        self.counts = dict.fromkeys(self.RECORDED + self.COUNTED, 0)
        self._stack = None

    def _recorded(self, name, original):
        def draw(*args, **kwargs):
            value = original(*args, **kwargs)
            self.counts[name] += 1
            self.draws.append((name, value.detach().clone()))
            return value
        return draw

    def _counted(self, name, original):
        def draw(*args, **kwargs):
            self.counts[name] += 1
            return original(*args, **kwargs)
        return draw

    @staticmethod
    def _refused(name):
        def draw(*args, **kwargs):
            raise RuntimeError(f"native drew with torch.{name}, which the parity harness does not record")
        return draw

    def __enter__(self):
        from unittest.mock import patch

        self._stack = contextlib.ExitStack()
        for name in self.RECORDED:
            self._stack.enter_context(patch.object(torch, name, self._recorded(name, getattr(torch, name))))
        for name in self.COUNTED:
            self._stack.enter_context(patch.object(torch, name, self._counted(name, getattr(torch, name))))
        for name in self.REFUSED:
            self._stack.enter_context(patch.object(torch, name, self._refused(name)))
        return self

    def __exit__(self, *exc):
        self._stack.close()
        return False

    def of(self, name: str) -> list[torch.Tensor]:
        return [value for kind, value in self.draws if kind == name]

    def expect(self, *, randperm: int, randn: int) -> None:
        """Refuse a run whose recorded draws are not the counts that the plan derives."""
        got = (len(self.of("randperm")), len(self.of("randn")))
        if got != (randperm, randn):
            raise RuntimeError(f"expected {randperm} randperm and {randn} randn draws, recorded {got}")

    def arrays(self) -> dict[str, torch.Tensor]:
        """``draw/<i>/<kind>`` in call order, so the port injects them in the same order."""
        return {f"draw/{i:03d}/{kind}": value for i, (kind, value) in enumerate(self.draws)}


def savez(group: str, case: str, arrays: dict, meta: dict | None = None, *, root: Path | None = None,
          compressed: bool = False) -> Path:
    """Write ``arrays`` (tensors or arrays) to ``<root>/<group>/<case>.npz`` and ``meta`` to ``<case>.json``."""
    path = output_path(group, case, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    converted = {key: (value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value))
                 for key, value in arrays.items()}
    writer = np.savez_compressed if compressed else np.savez
    writer(path, **converted)
    record = {"group": group, "case": case, "arrays": len(converted), "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
              **(meta or {})}
    path.with_suffix(".json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    return path


def load_npz(path: Path, prefix: str = "") -> dict[str, torch.Tensor]:
    """The arrays of ``path`` whose names start with ``prefix``, as tensors, with the prefix removed."""
    with np.load(path) as data:
        return {key[len(prefix):]: torch.from_numpy(data[key].copy()) for key in data.files if key.startswith(prefix)}


def load_batch(case: str) -> dict[str, torch.Tensor]:
    """The featurized batch of ``case`` that ``batch.py`` stored, as the native forward reads it."""
    return load_npz(stored_path("batch", case), "feat/")


def git_identity(path: Path) -> dict:
    """The commit and the state of the git tree that holds ``path``."""
    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def check_native_source() -> dict:
    """Refuse a ``boltz`` import from anything but a clean tree at the pin."""
    import boltz

    source = Path(boltz.__file__).resolve().parent
    identity = git_identity(source)
    if identity["commit"] != NATIVE_COMMIT or identity["dirty"]:
        raise RuntimeError(f"boltz imports from {source} at {identity}, expected a clean tree at {NATIVE_COMMIT}")
    return {"boltz_source": str(source), **identity}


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
    provenance_text = importlib.metadata.distribution("boltz").read_text("direct_url.json")
    result["boltz_direct_url"] = json.loads(provenance_text) if provenance_text else None
    return result


def _asset_record(role: str, data: dict[str, Any], expected: str) -> dict[str, Any]:
    path = Path(data.get("path", "")).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing local {role}: {path}. Automatic downloads are disabled")
    if data.get("access") != "existing-authorized" or not data.get("publisher"):
        raise PermissionError(f"{role} needs documented existing publisher-authorized access")
    if not re.fullmatch(r"[0-9a-f]{40}", data.get("publisher_revision", "")):
        raise ValueError(f"{role} needs a pinned publisher revision")
    digest = data.get("sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != expected:
        raise ValueError(f"{role} manifest differs from the checked release digest")
    if sha256(path) != digest:
        raise ValueError(f"{role} SHA-256 mismatch: {path}")
    return {**data, "path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def verify_molecules(archive: str | Path, mol_dir: str | Path) -> dict[str, Any]:
    """Compare every staged molecule with the verified tar, without extraction."""
    root = Path(mol_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing local molecule directory: {root}")
    records, seen = [], set()
    with tarfile.open(archive, "r:*") as handle:
        for member in handle:
            if member.isdir():
                continue
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts or not member.isfile():
                raise ValueError("Molecule archive contains an unsafe member")
            if relative.parts and relative.parts[0] == "mols":
                relative = Path(*relative.parts[1:])
            if str(relative) in seen:
                raise ValueError("Molecule archive contains duplicate members")
            seen.add(str(relative))
            target = (root / relative).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"Molecule archive member is missing or escapes its directory: {relative}")
            with handle.extractfile(member) as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if target.stat().st_size != member.size or sha256(target) != digest:
                raise ValueError(f"Molecule differs from the publisher archive: {relative}")
            records.append((str(relative), member.size, digest))
    if not records:
        raise ValueError("Molecule archive is empty")
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    if actual != seen:
        raise ValueError("Molecule directory has files absent from the publisher archive")
    tree_hash = hashlib.sha256(json.dumps(sorted(records), separators=(",", ":")).encode()).hexdigest()
    return {"path": str(root), "files": len(records), "tree_sha256": tree_hash, "archive_matched": True}


def verify_boltz2_assets(manifest: str | Path) -> dict[str, Any]:
    """Validate Boltz-2 checkpoint, CCD, and molecule directory against the asset manifest."""
    data = json.loads(Path(manifest).read_text())
    ckpt = data.get("checkpoint", {})
    path = Path(ckpt.get("path", ""))
    if not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {path}. Automatic downloads are disabled")
    if path.name != "boltz2_conf.ckpt":
        raise ValueError(f"Boltz-2 assets require boltz2_conf.ckpt, got {path.name}")
    if ckpt.get("publisher") != "boltz-community/boltz-2":
        raise PermissionError("Checkpoint provenance must name boltz-community/boltz-2")
    checked = {
        "checkpoint": _asset_record("checkpoint", ckpt, BOLTZ_SHA256["checkpoint"]),
        "ccd": _asset_record("ccd", data.get("ccd", {}), BOLTZ_SHA256["ccd"]),
        "mols_tar": _asset_record("mols_tar", data.get("mols_tar", {}), BOLTZ_SHA256["mols_tar"]),
    }
    checked["mol_dir"] = verify_molecules(checked["mols_tar"]["path"], data.get("mol_dir", ""))
    return checked


def checkpoint_identity(checkpoint: Path | None = None) -> dict:
    """The path, size and SHA-256 of the checkpoint. Anything but the release file refuses."""
    from tools.parity.boltz2.state_dict import RELEASE_SHA256

    identity = _identity(Path(CHECKPOINT if checkpoint is None else checkpoint))
    if identity["sha256"] != RELEASE_SHA256:
        raise RuntimeError(f"{identity['path']} has sha256 {identity['sha256']}, expected the release {RELEASE_SHA256}")
    return identity


def stored_inputs(case: str, groups) -> dict[str, str]:
    """``{path: sha256}`` of the stored ``.npz`` of ``case`` in each of ``groups``, the inputs that a group reads."""
    return {str(path): sha256(path) for path in (stored_path(group, case) for group in groups)}


def provenance(checkpoint: Path | None = None) -> dict:
    """The versions, the trees and the checkpoint of this run, for every ``<case>.json``."""
    return {"native": check_native_source(), "harness": git_identity(ROOT), "versions": _versions(),
            "checkpoint": checkpoint_identity(checkpoint), "threads": torch.get_num_threads(),
            "matmul_precision": torch.get_float32_matmul_precision()}


def load_model(checkpoint: Path | None = None, threads: int | None = None):
    """The native model as ``boltz predict`` loads it (``benchmarks-models/boltz2/src/boltz/main.py:1229-1325``), in eval and float32."""
    from boltz.main import Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgsV2
    from boltz.model.models.boltz2 import Boltz2

    torch.set_float32_matmul_precision("highest")
    if threads:
        torch.set_num_threads(threads)
    predict_args = {"recycling_steps": RECYCLING_STEPS, "sampling_steps": STEPS, "diffusion_samples": SAMPLES,
                    "max_parallel_samples": None, "write_confidence_summary": True, "write_full_pae": False,
                    "write_full_pde": False}
    model = Boltz2.load_from_checkpoint(
        CHECKPOINT if checkpoint is None else checkpoint, strict=True, map_location="cpu", ema=False,
        use_kernels=False, predict_args=predict_args,
        diffusion_process_args=asdict(Boltz2DiffusionParams(step_scale=1.5)),
        pairformer_args=asdict(PairformerArgsV2()),
        msa_args=asdict(MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True)),
        steering_args=asdict(BoltzSteeringParams()))
    model.eval()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("the native parameters must be float32")
    return model


def module_params(model, prefix: str) -> dict[str, torch.Tensor]:
    """The state-dict slice of the module ``prefix``, by full name, so a module test needs no checkpoint."""
    return {f"param/{key}": value for key, value in model.state_dict().items() if key.startswith(f"{prefix}.")}


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def run_cli(description: str, argv=None, *, cases=None):
    """The shared arguments: ``--case`` (repeatable, default all), ``--threads``."""
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--case", action="append", default=None, help="a case name, or 'all' (default)")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if cases is not None:
        args.case = check_cases(args.case, cases)
    return args
