"""Read the Boltz-2 confidence checkpoint (Boltz v2.2.1, cb04aec, MIT) without Lightning or omegaconf.

The release file ``boltz2_conf.ckpt`` is a Lightning checkpoint. Its ``hyper_parameters`` hold omegaconf
objects, so ``torch.load(weights_only=True)`` refuses it. ``tools/parity/boltz2/state_dict.py`` writes its
``state_dict`` once, in the native environment, as a plain dict of tensors, with a JSON sidecar that holds
the SHA-256 of both files. This reader checks that SHA-256, loads the plain file with ``weights_only=True``
and checks every name, shape and dtype against ``param_inventory.json``, as native loads strictly
(``benchmarks-models/boltz2/src/boltz/main.py:1314-1325``).

The released ``state_dict`` holds the EMA weights: ``callbacks['EMA']['ema_weights']`` equals it bit for
bit, and native predicts with ``ema=False`` (``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:1246-1255``).

At load the reader drops the buffer ``confidence_module.boundaries`` after a check against its native
value (``benchmarks-models/boltz2/src/boltz/model/modules/confidencev2.py:47``), checks that each AdaLN-zero gate stored
twice holds the same tensors (``benchmarks-models/boltz2/src/boltz/model/modules/transformersv2.py:159-165``), and runs the
repacks of ``bind.repack`` once.

Keep the weights and every file derived from them out of the repository.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from src.models.checkpoint import Params, ParamScope, inventory, sha256
from src.models.checkpoint import check_inventory as _check_keys

__all__ = [
    "BOUNDARIES_KEY", "Boltz2Params", "ParamScope", "RELEASE_SHA256", "inventory", "load_params", "random_params",
    "sha256", "sidecar_path",
]

RELEASE_SHA256 = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"
BOUNDARIES_KEY = "confidence_module.boundaries"
_INVENTORY = Path(__file__).with_name("param_inventory.json")
_DTYPES = {"float32": torch.float32}
# An AdaLN-zero gate registered twice: ``output_projection_linear`` and ``output_projection.0``.
_TWIN = re.compile(r"^(?P<module>.+)\.output_projection_linear\.(?P<leaf>weight|bias)$")
# Native draws these from N(0, 1) (``benchmarks-models/boltz2/src/boltz/model/modules/encodersv2.py:22-25``).
_FOURIER = re.compile(r"\.fourier_embed(ding)?\.proj\.(weight|bias)$")


def sidecar_path(path: str | Path) -> Path:
    """``boltz2_conf.state_dict.pt`` has its sidecar at ``boltz2_conf.state_dict.json``."""
    return Path(path).with_suffix(".json")


def _committed_inventory() -> dict[str, list]:
    return json.loads(_INVENTORY.read_text())


def native_boundaries() -> torch.Tensor:
    """``torch.linspace(2, max_dist, num_dist_bins - 1)`` with the release's 22 and 64."""
    return torch.linspace(2, 22, 63)


def twin_keys(keys) -> list[tuple[str, str]]:
    """Each ``(output_projection_linear.<leaf>, output_projection.0.<leaf>)`` pair among ``keys``."""
    keys = set(keys)
    pairs = []
    for key in sorted(keys):
        found = _TWIN.match(key)
        if found:
            twin = f"{found['module']}.output_projection.0.{found['leaf']}"
            if twin not in keys:
                raise KeyError(f"{key} has no twin {twin}")
            pairs.append((key, twin))
    return pairs


class Boltz2Params(Params):
    """The checkpoint's tensors by their native names, and the records that ``bind.repack`` built once."""

    model_name = "Boltz-2"


def _finish(state: dict[str, torch.Tensor], expected: dict[str, list], source_sha256: str | None) -> Boltz2Params:
    """The checks and the repacks that every parameter set goes through, released or random."""
    from src.models.boltz2.bind import repack

    _check_keys(state, expected)
    tensors = dict(state)
    if BOUNDARIES_KEY in tensors:
        boundaries = tensors.pop(BOUNDARIES_KEY)
        if not torch.equal(boundaries, native_boundaries()):
            raise ValueError(f"{BOUNDARIES_KEY} differs from torch.linspace(2, 22, 63)")
    for key, twin in twin_keys(tensors):
        if not torch.equal(tensors[key], tensors[twin]):
            raise ValueError(f"the AdaLN-zero twins {key} and {twin} differ")
    return Boltz2Params(tensors, repack(tensors), source_sha256)


def load_params(path: str | Path, *, expected: dict[str, list] | None = None) -> Boltz2Params:
    """Load the plain state dict at ``path`` after checking its SHA-256 against the sidecar.

    ``expected`` is the inventory to check against, by default ``param_inventory.json``.
    """
    path = Path(path)
    sidecar = sidecar_path(path)
    if not sidecar.is_file():
        raise FileNotFoundError(f"no sidecar {sidecar}: write the file with tools/parity/boltz2/state_dict.py")
    record = json.loads(sidecar.read_text())
    actual = sha256(path)
    if actual != record.get("state_dict_sha256"):
        raise ValueError(f"SHA-256 of {path} is {actual}, the sidecar records {record.get('state_dict_sha256')}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not all(isinstance(t, torch.Tensor) for t in state.values()):
        raise TypeError(f"{path} must hold a plain dict of tensors")
    return _finish(state, _committed_inventory() if expected is None else expected, actual)


def random_params(seed: int = 0, scale: float = 0.02, *, expected: dict[str, list] | None = None) -> Boltz2Params:
    """Random parameters with the release's names, shapes and dtypes, in the inventory's key order.

    A 1-D ``weight`` is a LayerNorm scale (ones), and a 1-D ``bias`` beside a 1-D ``weight`` its offset
    (zeros). ``boundaries`` takes its native value, and the Fourier projections N(0, 1) as native draws
    them. Every other tensor is ``scale * randn``, also where native starts from zeros, so a missed term
    shows in a test. Each AdaLN-zero twin is the same tensor, as in the release.
    """
    expected = _committed_inventory() if expected is None else expected
    generator = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for key, (shape, dtype) in expected.items():
        dt = _DTYPES[dtype]
        stem, _, leaf = key.rpartition(".")
        sibling = expected.get(f"{stem}.weight")
        if key == BOUNDARIES_KEY:
            tensor = native_boundaries()
        elif _FOURIER.search(key):
            tensor = torch.randn(shape, generator=generator)
        elif leaf == "weight" and len(shape) == 1:
            tensor = torch.ones(shape)
        elif leaf == "bias" and sibling is not None and len(sibling[0]) == 1:
            tensor = torch.zeros(shape)
        else:
            tensor = torch.randn(shape, generator=generator) * scale
        state[key] = tensor.to(dt)
    for key, twin in twin_keys(state):
        state[twin] = state[key]
    return _finish(state, expected, None)
