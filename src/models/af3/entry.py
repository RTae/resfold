"""The registry entry of the AF3 port (``src.models.registry``, ``src.models.protocol``).

It names functions of this package only. No driver reads it yet.
"""

from src.models.af3.config import OfficialAF3Config
from src.models.af3.model import resfold_fold
from src.models.af3.weights import load_official_params, random_official_params

NAME = "af3"
CONFIG = OfficialAF3Config
load_params = load_official_params
random_params = random_official_params

__all__ = ["CONFIG", "NAME", "load_params", "random_params", "resfold_fold"]
