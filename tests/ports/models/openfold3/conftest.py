"""Fixtures of the OpenFold3 port's tests: the released weights and the native dumps of one release.

``STREAMFOLD_OF3_WEIGHTS`` names the OpenBind checkpoint and ``STREAMFOLD_OF3_REFERENCE_DIR`` the root of the dumps
that ``tools/parity/openfold3/`` writes, one folder per group. Both stay on fuse. A test skips without them, and
fails without them when ``STREAMFOLD_OF3_REQUIRE_PARITY=1`` (``parity.skip_or_fail``).
"""

import pytest


@pytest.fixture(scope="session")
def of3_params():
    """The released weights of ``STREAMFOLD_OF3_RELEASE`` (default preview2), checked against its SHA-256."""
    from src.models.openfold3 import load_params
    from tests.ports.models.openfold3.parity import RELEASE, weights_path

    return load_params(weights_path(), release=RELEASE)
