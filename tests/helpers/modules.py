"""Load benchmark modules for the remaining accuracy tests."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load(relative, name=None):
    """The script at ``relative`` in the checkout, loaded as a module of its own."""
    path = REPO / relative
    spec = importlib.util.spec_from_file_location(name or f"bench_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
