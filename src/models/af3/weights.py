"""Read DeepMind's released AlphaFold 3 parameters without JAX.

The record layout follows ``alphafold3/model/params.py`` at revision c0f97ed (Apache 2.0). Each
record is a little-endian header of five int32 values, the lengths of the scope, name, dtype and
shape and the byte size of the buffer, followed by the scope, name and dtype strings, the shape,
and the C-order array buffer. The file is one zstandard stream of consecutive records.

The parameters are subject to DeepMind's AlphaFold 3 weights terms of use. Never commit, publish,
or share them, or any checkpoint converted from them.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import torch

__all__ = ["OfficialParams", "ParamScope", "iter_records", "load_official_params", "random_official_params"]

_HEADER = struct.Struct("<5i")
_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "int32": torch.int32,
    "uint8": torch.uint8,
}
META_SCOPE = "__meta__"


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.bin.zst"))
        if len(files) != 1:
            raise FileNotFoundError(f"expected exactly one *.bin.zst file in {path}, found {len(files)}")
        return files[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_exact(stream, size: int) -> bytes:
    chunks, remaining = [], size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def iter_records(path: str | Path):
    """Yield ``(scope, name, tensor)`` for every record, keeping the stored dtype."""
    if sys.byteorder != "little":
        raise RuntimeError("the reader assumes a little-endian host")
    try:
        import zstandard
    except ImportError as exc:
        raise RuntimeError("reading official weights needs the 'official' extra (zstandard)") from exc
    with _resolve(path).open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        while True:
            header = _read_exact(stream, _HEADER.size)
            if not header:
                return
            if len(header) != _HEADER.size:
                raise ValueError("truncated record header")
            scope_len, name_len, dtype_len, rank, nbytes = _HEADER.unpack(header)
            meta = _read_exact(stream, scope_len + name_len + dtype_len + 4 * rank)
            if len(meta) != scope_len + name_len + dtype_len + 4 * rank:
                raise ValueError("truncated record metadata")
            scope = meta[:scope_len].decode()
            name = meta[scope_len:scope_len + name_len].decode()
            dtype_name = meta[scope_len + name_len:scope_len + name_len + dtype_len].decode()
            shape = struct.unpack(f"<{rank}i", meta[scope_len + name_len + dtype_len:])
            if dtype_name not in _DTYPES:
                raise ValueError(f"unsupported dtype {dtype_name!r} in {scope}/{name}")
            buffer = bytearray(_read_exact(stream, nbytes))
            if len(buffer) != nbytes:
                raise ValueError(f"truncated array for {scope}/{name}")
            tensor = torch.frombuffer(buffer, dtype=_DTYPES[dtype_name]) if nbytes else torch.empty(
                0, dtype=_DTYPES[dtype_name])
            yield scope, name, tensor.reshape(shape)


class OfficialParams:
    """The official parameter tree, keyed by Haiku scope and parameter name."""

    def __init__(self, tree: dict[str, dict[str, torch.Tensor]], identifier: bytes | None = None):
        self.tree = tree
        self.identifier = identifier

    def get(self, scope: str, name: str) -> torch.Tensor:
        try:
            return self.tree[scope][name]
        except KeyError as exc:
            raise KeyError(f"no official parameter {scope}/{name}") from exc

    def num_tensors(self) -> int:
        return sum(len(leaves) for leaves in self.tree.values())

    def num_elements(self) -> int:
        return sum(t.numel() for leaves in self.tree.values() for t in leaves.values())

    def to(self, device=None, dtype=None) -> OfficialParams:
        """A copy on ``device``. ``dtype`` casts floating tensors only, when given."""
        def move(t):
            if dtype is not None and t.is_floating_point():
                t = t.to(dtype)
            return t.to(device) if device is not None else t
        tree = {scope: {name: move(t) for name, t in leaves.items()} for scope, leaves in self.tree.items()}
        return OfficialParams(tree, self.identifier)


def load_official_params(path: str | Path) -> OfficialParams:
    """Load every model tensor. The ``__meta__`` identifier is kept apart from the tree."""
    tree: dict[str, dict[str, torch.Tensor]] = {}
    identifier = None
    for scope, name, tensor in iter_records(path):
        if scope == META_SCOPE:
            identifier = bytes(tensor.numpy().tobytes())
            continue
        leaves = tree.setdefault(scope, {})
        if name in leaves:
            raise ValueError(f"duplicate parameter {scope}/{name}")
        leaves[name] = tensor
    if not tree:
        raise ValueError(f"no parameters found in {path}")
    return OfficialParams(tree, identifier)


class ParamScope:
    """The parameters of one module, and of one layer when the module sits in a layer stack.

    ``scope`` is the module's full Haiku scope, for example
    ``diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer``. ``get("sub/scope", "weights")``
    returns ``scope/sub/scope`` and, for a stacked module, slices out ``layer``. Stacked tensors of
    a ``(6, 4, ...)`` super-block stack take a tuple ``layer``.
    """

    def __init__(self, params: OfficialParams, scope: str, layer: int | tuple[int, ...] | None = None):
        self.params, self.scope, self.layer = params, scope.rstrip("/"), layer

    def child(self, sub: str, layer: int | tuple[int, ...] | None = None) -> ParamScope:
        return ParamScope(self.params, f"{self.scope}/{sub}", self.layer if layer is None else layer)

    def full_scope(self, sub: str = "") -> str:
        return f"{self.scope}/{sub}" if sub else self.scope

    def get(self, sub: str, name: str) -> torch.Tensor:
        tensor = self.params.get(self.full_scope(sub), name)
        if self.layer is None:
            return tensor
        index = self.layer if isinstance(self.layer, tuple) else (self.layer,)
        return tensor[index]


def random_official_params(seed: int = 0, scale: float = 0.02) -> OfficialParams:
    """Random parameters with the exact official scopes, shapes and dtypes.

    Shapes come from ``param_inventory.json``, which holds names, shapes and dtypes only, never
    values. LayerNorm scales are ones and offsets are zeros. Use it for tests and memory or speed
    benchmarks that need no trained weights.
    """
    inventory = json.loads((Path(__file__).with_name("param_inventory.json")).read_text())
    generator = torch.Generator().manual_seed(seed)
    tree: dict[str, dict[str, torch.Tensor]] = {}
    for scope, leaves in inventory.items():
        for name, (shape, dtype) in leaves.items():
            dt = _DTYPES[dtype]
            if name == "scale":
                tensor = torch.ones(shape, dtype=dt)
            elif name == "offset":
                tensor = torch.zeros(shape, dtype=dt)
            else:
                tensor = (torch.randn(shape, generator=generator) * scale).to(dt)
            tree.setdefault(scope, {})[name] = tensor
    return OfficialParams(tree, identifier=bytes(64))
