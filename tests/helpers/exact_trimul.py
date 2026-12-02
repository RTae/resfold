"""An exact stand-in of the Triton stages of triangle multiplication (``src/kernels/_trimul_triton.py``), for CPU tests
of the code that moves the stages' calls: the stages' band and tile entries, the band schedule and the tile schedule of
``src/runtime/pair_stream.py``, and the operation trial of the tile schedule.

``project``, ``contract`` and ``epilogue`` keep the shapes, the channel-major layouts and the ``out`` rules of the real
functions. They compute on whole numbers in float64, with no LayerNorm and no sigmoid, so every product and every sum is
exact in any order and any shape. Two schedules that call the stages on the same pairs then give equal values, and a
schedule that reads or writes a wrong pair changes them. The fixture :func:`exact_stages` patches the stand-in in for the
Triton launcher. :func:`exact_inputs` gives a grid, a mask with zeros and weights of whole numbers.
"""

import sys

import pytest
import torch

from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

DTYPE = torch.float64


def project(x, ln_scale, ln_offset, glu, mask, *, fast_variance, out=None):
    """``x`` [A, B, C] and ``mask`` [A, B] to the masked projection channel-major, ``[Nout, A * B]``, in ``out`` when given.
    ``glu`` is [C, 2, Nout], gate first: the stand-in takes the projection only."""
    a, b, c = x.shape
    n_out = glu.shape[2]
    if out is None:
        out = torch.empty((n_out, a * b), dtype=x.dtype, device=x.device)
    elif tuple(out.shape) != (n_out, a * b) or out.stride(1) != 1 or out.dtype != x.dtype:
        raise ValueError(f"out must be a {x.dtype} tensor of shape {(n_out, a * b)} with unit stride along its rows")
    out.copy_(((x.reshape(a * b, c) @ glu[:, 1]) * mask.reshape(a * b, 1)).t())
    return out


def contract(a, b, out=None):
    """``a[z] @ b[z]``: whole numbers in float64, exact in any order."""
    return torch.bmm(a, b)


def epilogue(cij, x, ln_scale, ln_offset, center_scale, center_offset, w_out, w_gate, out, residual, *,
             fast_variance):
    """``cij`` [C, A * B] channel-major and ``x``, ``out`` [A, B, C]: ``out = cij @ w_out``, plus ``x`` when ``residual``.
    ``out`` may be ``x``."""
    y = (cij.t() @ w_out).reshape(x.shape)
    out.copy_(x + y if residual else y)
    return out


@pytest.fixture
def exact_stages(monkeypatch):
    """The stand-in in place of ``_trimul_triton`` for every ``TriangleMultiplicationStages`` made in the test."""
    monkeypatch.setattr("src.kernels.triangle_multiplication.triton_launcher", lambda name, like: sys.modules[__name__])


def exact_inputs(n, c, seed=0):
    """A float64 ``[n, n, c]`` grid of -1, 0 and 1, an ``[n, n]`` mask with about one zero in four, not symmetric, and
    weights of -1, 0 and 1."""
    g = torch.Generator().manual_seed(seed)

    def whole(*shape):
        return torch.randint(-1, 2, shape, generator=g).to(DTYPE)

    act = whole(n, n, c)
    mask = (torch.rand(n, n, generator=g) > 0.25).to(DTYPE)
    ones, zeros = torch.ones(c, dtype=DTYPE), torch.zeros(c, dtype=DTYPE)
    w = TriangleMultiplicationWeights(ones, zeros, whole(c, 2 * c), whole(c, 2 * c), ones, zeros, whole(c, c),
                                      whole(c, c))
    return act, mask, w
