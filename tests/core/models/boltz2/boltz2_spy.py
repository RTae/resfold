"""A spy on the matrix products of the Boltz-2 port: the shape, strides and dtype of every ``F.linear``,
``torch.matmul`` and ``torch.bmm`` call that the port's own code makes.

The shared stacks, the fused transitions and the fixed-tile projection of the token logits are left out: their
Triton kernels act on each token pair on its own, so a band keeps the bits of the whole launch
(``src/runtime/pair_stream.py:14-25``, ``src/kernels/projection.py:1-20``), and the four-mode fold tests check them.
Their PyTorch references here are not the products that run on a GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from src.ops import attention as attention_ops
from src.ops import transition as transition_ops
from src.stacks import gpu, host

SHARED = ((gpu, ("msa_stack", "msa_iteration", "pairformer_stack", "pairformer_iteration")),
          (host, ("msa_stack", "msa_iteration", "pairformer_stack", "pairformer_iteration")),
          (attention_ops, ("project_pair_bias",)), (transition_ops, ("transition",)))


@dataclass(frozen=True)
class Product:
    """One product: ``rows`` is its output's shape without the last axis, ``shape`` and ``stride`` those of its input
    (the left operand of a ``matmul``), ``other`` the shape of its weight or right operand."""

    op: str
    rows: tuple
    shape: tuple
    stride: tuple
    dtype: torch.dtype
    other: tuple


class ProductSpy:
    """Records every product of the port's code while the test runs. ``n`` is the token count of the fold."""

    def __init__(self, monkeypatch, n: int):
        self.n, self.calls, self._paused = n, [], 0
        for name, module, attr in (("linear", F, "linear"), ("matmul", torch, "matmul"), ("bmm", torch, "bmm")):
            monkeypatch.setattr(module, attr, self._recorded(name, getattr(module, attr)))
        for module, names in SHARED:
            for name in names:
                monkeypatch.setattr(module, name, self._pause(getattr(module, name)))

    def _recorded(self, name, real):
        def product(x, other, *args, **kwargs):
            out = real(x, other, *args, **kwargs)
            if not self._paused:
                self.calls.append(Product(name, tuple(out.shape[:-1]), tuple(x.shape), tuple(x.stride()), x.dtype,
                                          tuple(other.shape)))
            return out
        return product

    def _pause(self, real):
        def run(*args, **kwargs):
            self._paused += 1
            try:
                return real(*args, **kwargs)
            finally:
                self._paused -= 1
        return run

    def pair_sized(self) -> list[Product]:
        """The products whose rows hold a token axis and more than one token's row: bands and whole grids."""
        return [c for c in self.calls if self.n in c.rows and math.prod(c.rows) > self.n]

    def whole_grid(self) -> list[Product]:
        """The products over a whole pair grid: two token axes in their rows."""
        return [c for c in self.calls if c.rows.count(self.n) >= 2]

    def signatures(self) -> set:
        """What a product's kernel choice depends on, for every pair-sized product."""
        return {(c.op, c.shape, c.stride, c.dtype, c.other) for c in self.pair_sized()}
