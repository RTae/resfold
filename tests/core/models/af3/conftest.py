import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def reference_dir(request):
    """The reference dumps of the requesting test module's group.

    ``STREAMFOLD_AF3_REFERENCE_DIR`` names the root that holds one folder per group, and each test module
    sets ``REFERENCE_GROUP``, for example ``"trunk"``.
    """
    root = os.environ.get("STREAMFOLD_AF3_REFERENCE_DIR")
    if not root:
        pytest.skip("set STREAMFOLD_AF3_REFERENCE_DIR to the root of the official reference dumps")
    group = getattr(request.module, "REFERENCE_GROUP", "")
    path = Path(root) / group
    if not path.is_dir():
        pytest.skip(f"no reference dumps for group {group!r} under {root}")
    return path
