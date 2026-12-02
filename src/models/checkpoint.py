"""The checkpoint store that the PyTorch ports share: the file digest, the inventory check and the parameters.

Each port subclasses :class:`Params` in its ``weights.py`` and names its model in :attr:`Params.model_name`. The port
keeps its own reader: the release file, its SHA-256 check, the keys that it drops, the repacks of its ``bind.py`` and
its random parameters. Keep the weights and every file derived from them out of the repository.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

__all__ = ["ParamScope", "Params", "check_inventory", "inventory", "sha256"]


def sha256(path: str | Path) -> str:
    """The SHA-256 of the file at ``path`` in hex, read 1 MiB at a time."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(state: dict[str, torch.Tensor]) -> dict[str, list]:
    """``{key: [shape, dtype]}`` in the order of ``state``. A port's ``param_inventory.json`` holds this, never
    values."""
    return {key: [list(t.shape), str(t.dtype).removeprefix("torch.")] for key, t in state.items()}


def check_inventory(state: dict[str, torch.Tensor], expected: dict[str, list]) -> None:
    """Raises ``KeyError`` when ``state`` misses a key of ``expected``, an :func:`inventory`, or has a key that it does
    not name. The message names the first 8 keys of each kind. Raises ``ValueError`` for a shape or a dtype that
    differs."""
    missing = [key for key in expected if key not in state]
    extra = [key for key in state if key not in expected]
    if missing or extra:
        raise KeyError(f"the state dict does not match the inventory: missing {missing[:8]} ({len(missing)}), "
                       f"extra {extra[:8]} ({len(extra)})")
    wrong = [f"{key}: {list(t.shape)} {t.dtype}, expected {expected[key][0]} {expected[key][1]}"
             for key, t in state.items()
             if list(t.shape) != expected[key][0] or str(t.dtype).removeprefix("torch.") != expected[key][1]]
    if wrong:
        raise ValueError("shapes or dtypes differ from the inventory:\n" + "\n".join(wrong))


class Params:
    """A checkpoint's tensors by their native names, and the records that the port's ``bind.repack`` built once."""

    model_name = "model"  # the name in the error of a missing parameter

    def __init__(self, tensors: dict[str, torch.Tensor], packed: dict[str, dict[str, torch.Tensor]],
                 source_sha256: str | None = None):
        self.tensors, self.packed, self.source_sha256 = tensors, packed, source_sha256

    def get(self, key: str) -> torch.Tensor:
        try:
            return self.tensors[key]
        except KeyError as exc:
            raise KeyError(f"no {self.model_name} parameter {key}") from exc

    def scope(self, prefix: str) -> ParamScope:
        return ParamScope(self, prefix)

    def num_tensors(self) -> int:
        return len(self.tensors)

    def num_elements(self) -> int:
        return sum(t.numel() for t in self.tensors.values())

    def to(self, device=None, dtype=None) -> Params:
        """A copy on ``device``. ``dtype`` casts every tensor when given, as all of them are floating."""
        def move(t):
            return t.to(device=device, dtype=dtype)
        packed = {name: {leaf: move(t) for leaf, t in record.items()} for name, record in self.packed.items()}
        return type(self)({key: move(t) for key, t in self.tensors.items()}, packed, self.source_sha256)


class ParamScope:
    """The parameters under one module prefix, for example ``scope("pairformer_stack.blocks.3")``. A child scope has
    the class of its parent."""

    def __init__(self, params: Params, prefix: str):
        self.params, self.prefix = params, prefix.rstrip(".")

    def child(self, sub: str) -> ParamScope:
        return type(self)(self.params, self.full(sub))

    def full(self, sub: str = "") -> str:
        return f"{self.prefix}.{sub}" if sub and self.prefix else (sub or self.prefix)

    def get(self, sub: str) -> torch.Tensor:
        return self.params.get(self.full(sub))

    def packed(self, leaf: str, sub: str = "") -> torch.Tensor:
        """A record that ``bind.repack`` made for the module ``sub`` of this scope."""
        name = self.full(sub)
        try:
            return self.params.packed[name][leaf]
        except KeyError as exc:
            raise KeyError(f"no repacked {leaf!r} for {name}") from exc
