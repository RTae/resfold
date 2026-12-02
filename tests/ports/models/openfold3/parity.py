"""Read the native OpenFold3 v0.5.0 dumps and compare the port against them.

Limits as the plan's section 3.3 and the AF3 port's tests: ``OP_LIMIT`` per vector for one operation
(``tests/core/models/af3/test_features.py:62``), ``STACK_LIMIT`` for stacks, the sampler and the model
(``tests/core/models/af3/test_model.py:67``). The parity runs in float32 with TF32 off.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.openfold3.config import DEFAULT_RELEASE, RELEASES

# The release that the dumps follow: STREAMFOLD_OF3_RELEASE, "preview2" (default) or "v0.5.0".
RELEASE = RELEASES[os.environ.get("STREAMFOLD_OF3_RELEASE", DEFAULT_RELEASE.name)]
OP_LIMIT = 1e-4
STACK_LIMIT = 1e-2


def skip_or_fail(reason: str):
    """Skip a test whose weights or dump are absent. With ``STREAMFOLD_OF3_REQUIRE_PARITY=1`` fail it instead, so a
    job that must run the parity tests cannot pass with them skipped."""
    if os.environ.get("STREAMFOLD_OF3_REQUIRE_PARITY") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def weights_path() -> str:
    path = os.environ.get("STREAMFOLD_OF3_WEIGHTS")
    if not path:
        skip_or_fail("set STREAMFOLD_OF3_WEIGHTS to the release's checkpoint")
    return path


def reference_root() -> Path:
    root = os.environ.get("STREAMFOLD_OF3_REFERENCE_DIR")
    if not root:
        skip_or_fail("set STREAMFOLD_OF3_REFERENCE_DIR to the root of the native OpenFold3 dumps")
    return Path(root)


def load_dump(group: str, case: str, *, weights: bool = True) -> tuple[dict[str, torch.Tensor], dict]:
    """The arrays of ``<root>/<group>/<case>.npz`` as tensors, and its ``meta``.

    A dump made with the released weights must record the release's SHA-256. ``weights=False`` is for a dump that
    carries its own weights, such as the batches.
    """
    path = reference_root() / group / f"{case}.npz"
    if not path.is_file():
        skip_or_fail(f"no dump {path}")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        arrays = {key: torch.from_numpy(np.array(data[key])) for key in data.files if key != "meta"}
    if weights and meta.get("checkpoint_sha256") not in (None, RELEASE.sha256):
        raise ValueError(f"{path} was made with checkpoint {meta.get('checkpoint_sha256')}, not {RELEASE.name}'s")
    return arrays, meta


def per_vector_error(got, want, select=None):
    """``max_v ||got_v - want_v||_inf / ||want_v||_inf`` over the last-axis vectors ``select`` picks, as
    ``tests/core/models/af3/test_features.py:70-80``. A zero native vector counts as exact only when the port gives zero."""
    diff = (got.double() - want.double()).abs().amax(-1)
    norm = want.double().abs().amax(-1)
    if select is not None:
        diff, norm = diff[select], norm[select]
    rel = torch.where(norm > 0, diff / norm.clamp_min(1e-300), torch.where(diff > 0, torch.inf, 0.0))
    return rel.max().item() if rel.numel() else 0.0


def check(case, got, want, per_vector=OP_LIMIT, select=None):
    """Assert ``got`` matches the native ``want``: exactly for integers and booleans, else within ``per_vector``.
    Prints one ``PARITY`` line that the reports collect."""
    want = torch.as_tensor(want)
    got = got.detach().cpu()
    assert tuple(got.shape) == tuple(want.shape), f"{case}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    if want.dtype == torch.bool or not want.is_floating_point():
        assert torch.equal(got.to(want.dtype), want), f"{case}: not identical"
        print(f"PARITY {case} exact")
        return 0.0
    diff = (got.double() - want.double()).abs().max().item()
    scale = want.double().abs().max().item()
    rel = per_vector_error(got, want, select)
    print(f"PARITY {case} per_vector_rel={rel:.3e} max_abs_diff={diff:.3e} scale={scale:.4g} limit={per_vector:.0e}")
    assert rel <= per_vector, f"{case}: per-vector relative error {rel:.3e} above {per_vector}"
    return rel
