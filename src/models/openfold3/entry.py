"""The registry entry of the OpenFold3 port (``src.models.registry``, ``src.models.protocol``).

It names functions of this package only. ``src.models.registry`` lists ``openfold3`` once the port merges.
"""

from src.models.openfold3.config import OpenFold3Config
from src.models.openfold3.model import resfold_fold
from src.models.openfold3.weights import load_params, random_params

NAME = "openfold3"
CONFIG = OpenFold3Config
__all__ = ["CONFIG", "NAME", "load_params", "random_params", "resfold_fold"]
