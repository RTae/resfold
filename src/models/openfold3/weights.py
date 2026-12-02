"""Read an OpenFold3 checkpoint (Apache 2.0) without OpenFold3: v0.5.0's OpenBind file or 0.4.3's preview2 file.

``config.OpenFold3Release`` names each file, its SHA-256 and its inventory. Both files are flat dicts of tensors, 4890
in OpenBind and 4935 in preview2, so ``torch.load(weights_only=True)`` reads them. Native loads it with
``weights_only=False`` (``benchmarks-models/openfold3/openfold3/core/utils/checkpoint_loading_utils.py:44-52``). This reader never does.
It checks the file's SHA-256 against the release, then every name, shape and dtype against ``param_inventory.json``,
as native refuses any mismatch (``benchmarks-models/openfold3/openfold3/entry_points/experiment_runner.py:751-775``).

At load it drops two kinds of tensor after a check:

* ``version_tensor``, the buffer ``[2, 0, 0]`` of v0.5.0 (``benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:50,116``),
  which preview2 does not store;
* the copy ``sample_diffusion.diffusion_module.*``: ``SampleDiffusion`` holds the same module as ``diffusion_module``
  (``model.py:104-111``), so the file stores every tensor twice. The reader checks each pair equal.

It then runs the repacks of ``bind.repack`` once. Keep the weights and every file derived from them out of the
repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.models import checkpoint
from src.models.checkpoint import check_inventory as _check_keys
from src.models.checkpoint import inventory, sha256
from src.models.openfold3.config import DEFAULT_RELEASE, V050, OpenFold3Release

__all__ = ["OpenFold3Params", "ParamScope", "RELEASE_SHA256", "TWIN_PREFIX", "VERSION", "inventory", "load_params",
           "random_params", "sha256"]

RELEASE_SHA256 = V050.sha256
VERSION_KEY = "version_tensor"
VERSION = (2.0, 0.0, 0.0)
TWIN_PREFIX = "sample_diffusion."
_DTYPES = {"float32": torch.float32}
# FourierEmbedding draws w ~ N(0, 1) and b ~ U(0, 1) from torch.Generator().manual_seed(42) and registers them as
# buffers (benchmarks-models/openfold3/openfold3/core/model/feature_embedders/input_embedders.py:578-597).
_FOURIER = ("diffusion_module.diffusion_conditioning.fourier_emb.w",
            "diffusion_module.diffusion_conditioning.fourier_emb.b")
FOURIER_SEED = 42


def _committed_inventory(release: OpenFold3Release = DEFAULT_RELEASE) -> dict[str, list]:
    return json.loads(Path(__file__).with_name(release.inventory).read_text())


def fourier_buffers() -> tuple[torch.Tensor, torch.Tensor]:
    """The native Fourier weights ``(w, b)`` of a model built with seed 42."""
    generator = torch.Generator().manual_seed(FOURIER_SEED)
    w = torch.nn.init.normal_(torch.empty(256), generator=generator)
    b = torch.nn.init.uniform_(torch.empty(256), generator=generator)
    return w, b


class OpenFold3Params(checkpoint.Params):
    """The checkpoint's tensors by their native names, without the twin copy, and the records of ``bind.repack``.
    It counts the elements of the records too, and it keeps its release."""

    model_name = "OpenFold3"

    def __init__(self, tensors: dict[str, torch.Tensor], packed: dict[str, dict[str, torch.Tensor]],
                 source_sha256: str | None = None, release: OpenFold3Release = DEFAULT_RELEASE):
        super().__init__(tensors, packed, source_sha256)
        self.release = release

    def has(self, key: str) -> bool:
        return key in self.tensors

    def scope(self, prefix: str) -> ParamScope:
        return ParamScope(self, prefix)

    def num_elements(self) -> int:
        return sum(t.numel() for t in self.tensors.values()) + sum(
            t.numel() for record in self.packed.values() for t in record.values())

    def to(self, device=None, dtype=None) -> OpenFold3Params:
        """A copy on ``device``. ``dtype`` casts every tensor when given, as all of them are floating."""
        def move(t):
            return t.to(device=device, dtype=dtype)
        packed = {name: {leaf: move(t) for leaf, t in record.items()} for name, record in self.packed.items()}
        return OpenFold3Params({key: move(t) for key, t in self.tensors.items()}, packed, self.source_sha256,
                               self.release)


class ParamScope(checkpoint.ParamScope):
    """The parameters under one module prefix, for example ``scope("pairformer_stack.blocks.3")``. :meth:`has` and
    :meth:`count` read which keys the checkpoint stores."""

    def has(self, sub: str) -> bool:
        return self.params.has(self.full(sub))

    def count(self, sub: str) -> int:
        """The number of numbered children ``<sub>.<k>`` of this scope."""
        stem = self.full(sub) + "."
        indices = {key[len(stem):].split(".", 1)[0] for key in self.params.tensors if key.startswith(stem)}
        indices |= {key[len(stem):].split(".", 1)[0] for key in self.params.packed if key.startswith(stem)}
        return len({i for i in indices if i.isdigit()})


def _finish(state: dict[str, torch.Tensor], expected: dict[str, list], source_sha256: str | None,
            release: OpenFold3Release) -> OpenFold3Params:
    """The checks and the repacks that every parameter set goes through, released or random."""
    from src.models.openfold3.bind import repack

    _check_keys(state, expected)
    tensors = dict(state)
    if VERSION_KEY in tensors:
        version = tensors.pop(VERSION_KEY)
        if tuple(version.tolist()) != VERSION:
            raise ValueError(f"{VERSION_KEY} is {version.tolist()}, OpenFold3 v0.5.0 stores {list(VERSION)}")
    for key in [key for key in tensors if key.startswith(TWIN_PREFIX)]:
        twin = tensors.pop(key)
        original = key.removeprefix(TWIN_PREFIX)
        if original not in tensors:
            raise KeyError(f"{key} has no original {original}")
        if not torch.equal(twin, tensors[original]):
            raise ValueError(f"the diffusion copies {key} and {original} differ")
    return repack(tensors, source_sha256, release)


_RELEASE_HASH = object()


def load_params(path: str | Path, *, release: OpenFold3Release = DEFAULT_RELEASE, expected_sha256=_RELEASE_HASH,
                expected: dict[str, list] | None = None) -> OpenFold3Params:
    """Load the checkpoint of ``release`` at ``path`` after checking its SHA-256.

    ``expected_sha256`` is the release's by default. ``None`` skips the check, for a test file only. ``expected`` is
    the inventory to check against, by default the release's.
    """
    path = Path(path)
    if expected_sha256 is _RELEASE_HASH:
        expected_sha256 = release.sha256
    actual = sha256(path) if expected_sha256 is not None else None
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"SHA-256 of {path} is {actual}, the release is {expected_sha256}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not all(isinstance(t, torch.Tensor) for t in state.values()):
        raise TypeError(f"{path} must hold a flat dict of tensors")
    return _finish(state, _committed_inventory(release) if expected is None else expected, actual, release)


def random_params(seed: int = 0, scale: float = 0.02, *, release: OpenFold3Release = DEFAULT_RELEASE,
                  expected: dict[str, list] | None = None) -> OpenFold3Params:
    """Random parameters with the release's names, shapes and dtypes.

    A 1-D ``weight`` is a LayerNorm scale (ones), and a 1-D ``bias`` beside a 1-D ``weight`` its offset (zeros).
    The Fourier buffers take their native values and ``version_tensor`` the release's. Every other tensor is
    ``scale * randn``, also where native starts from zeros, so a missed term shows in a test. Each twin is the same
    tensor as its original, as in the release.
    """
    expected = _committed_inventory(release) if expected is None else expected
    generator = torch.Generator().manual_seed(seed)
    fourier = dict(zip(_FOURIER, fourier_buffers(), strict=True))
    state: dict[str, torch.Tensor] = {}
    for key, (shape, dtype) in expected.items():
        if key.startswith(TWIN_PREFIX):
            continue
        stem, _, leaf = key.rpartition(".")
        sibling = expected.get(f"{stem}.weight")
        if key == VERSION_KEY:
            tensor = torch.tensor(VERSION)
        elif key in fourier:
            tensor = fourier[key]
        elif leaf == "weight" and len(shape) == 1:
            tensor = torch.ones(shape)
        elif leaf == "bias" and sibling is not None and len(sibling[0]) == 1:
            tensor = torch.zeros(shape)
        else:
            tensor = torch.randn(shape, generator=generator) * scale
        state[key] = tensor.to(_DTYPES[dtype])
    for key in expected:
        if key.startswith(TWIN_PREFIX):
            state[key] = state[key.removeprefix(TWIN_PREFIX)]
    return _finish(state, expected, None, release)
