"""The registry entry of the Boltz-2 port (``src.models.registry``, ``src.models.protocol``).

It names functions of this package only. The registry lists ``boltz2`` as ported.
"""

from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.model import resfold_fold
from src.models.boltz2.weights import load_params, random_params

NAME = "boltz2"
CONFIG = Boltz2Config

__all__ = ["CONFIG", "NAME", "load_params", "random_params", "resfold_fold"]
