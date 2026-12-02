"""A job that must run the OpenFold3 parity tests sets ``STREAMFOLD_OF3_REQUIRE_PARITY=1``. Without the weights or a
dump such a job then fails, instead of passing with skipped parity tests."""

import pytest

from tests.ports.models.openfold3 import parity


@pytest.mark.parametrize(("variable", "read"), [("STREAMFOLD_OF3_REFERENCE_DIR", parity.reference_root),
                                                 ("STREAMFOLD_OF3_WEIGHTS", parity.weights_path)])
def test_a_required_parity_run_fails_without_its_files(monkeypatch, variable, read):
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("STREAMFOLD_OF3_REQUIRE_PARITY", "1")
    with pytest.raises(pytest.fail.Exception, match=variable):
        read()
    monkeypatch.delenv("STREAMFOLD_OF3_REQUIRE_PARITY")
    with pytest.raises(pytest.skip.Exception, match=variable):
        read()


def test_a_required_parity_run_fails_without_a_dump(monkeypatch, tmp_path):
    monkeypatch.setenv("STREAMFOLD_OF3_REFERENCE_DIR", str(tmp_path))
    monkeypatch.setenv("STREAMFOLD_OF3_REQUIRE_PARITY", "1")
    with pytest.raises(pytest.fail.Exception, match="no dump"):
        parity.load_dump("heads", "complex")
