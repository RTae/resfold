"""Every ported model meets the entry contract, and the registry refuses the reserved models."""

from pathlib import Path

import pytest

from src.models import registry
from src.models.protocol import ModelEntry
from tests.conftest import REPO as ROOT


# Here, not in a conftest: pytest 9.1 binds a conftest's fixtures to the first Directory node of its folder,
# so a command line that leaves tests/core and comes back would not find them.
@pytest.fixture(params=sorted(registry.PORTED))
def model_entry(request):
    """Each test that takes ``model_entry`` runs once for every ported model."""
    return registry.entry(request.param)


def test_the_entry_meets_the_contract(model_entry):
    assert isinstance(model_entry, ModelEntry)
    assert registry.PORTED[model_entry.NAME] == model_entry.__name__.rsplit(".", 1)[0]
    assert isinstance(model_entry.CONFIG, type)
    assert callable(model_entry.load_params) and callable(model_entry.random_params)
    assert callable(model_entry.resfold_fold)


def test_each_model_package_has_its_folder():
    for name, dotted in registry.PORTED.items():
        assert (ROOT / Path(*dotted.split("."))).is_dir(), name
        assert (ROOT / Path(*dotted.split(".")) / "entry.py").is_file(), name
    for name in registry.RESERVED:
        assert not (ROOT / "src" / "models" / name).exists(), f"{name} has a package: move it to PORTED"


