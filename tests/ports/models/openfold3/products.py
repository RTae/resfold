"""A spy on the matrix products that the OpenFold3 port's own code runs over the pair grid.

``ProductSpy`` records each ``F.linear``, ``torch.matmul`` and ``@`` that a file of ``src/models/openfold3/`` calls on an
input of three or more axes with ``N`` in its first or second axis, with its shape, strides and dtype and the shape of
its other operand. Such an input is a band of rows ``[R, N, C]``, a band of columns ``[N, R, C]`` or the whole grid. A
band of columns copied from host memory has other strides than a band of columns of a grid on the device, so the spy
records it too. A cuBLAS product can
round differently for another shape or other strides, so two runs whose products have the same records compute the
same values. The shared stacks (``src/stacks/``, ``src/runtime/``) are left out: their Triton kernels keep their bits
in any band (``src/runtime/pair_stream.py:14-25``), and the fold tests cover them.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import src.models.openfold3

PORT = str(Path(src.models.openfold3.__file__).resolve().parent)


class ProductSpy:
    """``calls`` holds ``(kind, shape, strides, dtype, other_shape)`` of every product of the port over a band of
    the pair grid or the whole grid, in call order."""

    def __init__(self, monkeypatch, n: int):
        self.n, self.calls = n, []
        linear, matmul, tensor_matmul = F.linear, torch.matmul, torch.Tensor.__matmul__

        def record(kind, a, b):
            caller = sys._getframe(2).f_code.co_filename
            if isinstance(a, torch.Tensor) and a.ndim >= 3 and self.n in a.shape[:2] and caller.startswith(PORT):
                self.calls.append((kind, tuple(a.shape), tuple(a.stride()), str(a.dtype), tuple(b.shape)))

        def spy_linear(x, weight, bias=None):
            record("linear", x, weight)
            return linear(x, weight, bias)

        def spy_matmul(a, b, **kwargs):
            record("matmul", a, b)
            return matmul(a, b, **kwargs)

        def spy_tensor_matmul(a, b):
            record("matmul", a, b)
            return tensor_matmul(a, b)

        monkeypatch.setattr(F, "linear", spy_linear)
        monkeypatch.setattr(torch, "matmul", spy_matmul)
        monkeypatch.setattr(torch.Tensor, "__matmul__", spy_tensor_matmul)

    def take(self) -> list:
        calls, self.calls = self.calls, []
        return calls

    def whole_grid(self, calls) -> list:
        """The products over the whole ``[N, N, C]`` grid."""
        return [call for call in calls if call[1][:2] == (self.n, self.n)]
