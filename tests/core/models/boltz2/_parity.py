"""Helpers of the Boltz-2 parity tests: the native dumps of ``tools/parity/boltz2`` and the limits of section 3.5
of the port's plan, which are those of the AF3 port (``tests/core/models/af3/test_features.py:62-96``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

CASES = ("protein", "complex", "cyclic", "template")
RTOL = 1e-4  # relative to the output's largest absolute value, and per vector, for one module
STACK_LIMIT = 1e-2  # per vector, for stacks, the trunk, the sampler and the model (tests/core/models/af3/test_model.py:67)


def load_npz(path: Path, prefix: str = "") -> dict[str, torch.Tensor]:
    """The arrays of ``path`` whose names start with ``prefix``, as tensors, with the prefix removed."""
    with np.load(path) as data:
        return {key[len(prefix):]: torch.from_numpy(data[key].copy()) for key in data.files if key.startswith(prefix)}


def case_path(reference_dir: Path, case: str) -> Path:
    import pytest

    path = reference_dir / f"{case}.npz"
    if not path.is_file():
        pytest.skip(f"no dump {path}")
    return path


def load_batch(reference_dir: Path, case: str) -> dict[str, torch.Tensor]:
    """The stored native batch of ``case``: ``<root>/batch/<case>.npz``, beside the group folder."""
    return load_npz(case_path(reference_dir.parent / "batch", case), "feat/")


def per_vector_error(got, want) -> float:
    """``max_v ||got_v - want_v||_inf / ||want_v||_inf`` over the last-axis vectors. A zero native vector counts
    as exact only when the port gives zero too."""
    diff = (got.double() - want.double()).abs()
    norm = want.double().abs()
    if diff.ndim:
        diff, norm = diff.amax(-1), norm.amax(-1)
    rel = torch.where(norm > 0, diff / norm.clamp_min(1e-300), torch.where(diff > 0, torch.inf, 0.0))
    return rel.max().item() if rel.numel() else 0.0


def check(name: str, got, want, rtol: float = RTOL, per_vector: float = RTOL) -> None:
    """Assert that ``got`` is within the limits of ``want`` and print one ``PARITY`` line with the numbers."""
    want = torch.as_tensor(want)
    got = torch.as_tensor(got).detach().cpu()
    assert tuple(got.shape) == tuple(want.shape), f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    if want.dtype == torch.bool or not want.is_floating_point():
        assert torch.equal(got.to(want.dtype), want), f"{name}: not identical"
        print(f"PARITY {name} exact")
        return
    diff = (got.double() - want.double()).abs().max().item() if want.numel() else 0.0
    scale = want.double().abs().max().item() if want.numel() else 0.0
    rel = per_vector_error(got, want)
    print(f"PARITY {name} max_abs_diff={diff:.3e} scale={scale:.4g} rel={diff / max(scale, 1e-30):.2e} "
          f"per_vector_rel={rel:.3e}")
    assert diff <= rtol * scale, f"{name}: max abs diff {diff:.3e} above {rtol} x scale {scale:.4g}"
    assert rel <= per_vector, f"{name}: per-vector relative error {rel:.3e} above {per_vector}"
