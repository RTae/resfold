import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def boltz2_params():
    """The released weights, from the plain file that ``tools/parity/boltz2/state_dict.py`` writes."""
    path = os.environ.get("STREAMFOLD_BOLTZ2_WEIGHTS")
    if not path:
        pytest.skip("set STREAMFOLD_BOLTZ2_WEIGHTS to boltz2_conf.state_dict.pt")
    from src.models.boltz2 import load_params

    return load_params(path)


@pytest.fixture(scope="module")
def reference_dir(request):
    """The native dumps of the requesting test module's group.

    ``STREAMFOLD_BOLTZ2_REFERENCE_DIR`` names the root that holds one folder per group, and each test
    module sets ``REFERENCE_GROUP``, for example ``"trunk"``.
    """
    root = os.environ.get("STREAMFOLD_BOLTZ2_REFERENCE_DIR")
    if not root:
        pytest.skip("set STREAMFOLD_BOLTZ2_REFERENCE_DIR to the root of the native Boltz-2 dumps")
    group = getattr(request.module, "REFERENCE_GROUP", "")
    path = Path(root) / group
    if not path.is_dir():
        pytest.skip(f"no reference dumps for group {group!r} under {root}")
    return path
