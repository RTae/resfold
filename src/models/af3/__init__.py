"""Official AlphaFold 3 architecture (DeepMind, revision c0f97ed, Apache 2.0) in PyTorch.

StreamFold follows this architecture so that DeepMind's released weights load. The released
weights themselves are never part of this package. See ``README.md``.
"""

from src.models.af3.config import OfficialAF3Config, PrecisionPolicy
from src.models.af3.weights import OfficialParams, ParamScope, load_official_params, random_official_params

__all__ = [
    "OfficialAF3Config", "OfficialParams", "ParamScope", "PrecisionPolicy", "load_official_params",
    "random_official_params",
]
