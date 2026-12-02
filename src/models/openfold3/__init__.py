"""OpenFold3 v0.5.0 (c4771653, Apache 2.0) in StreamFold.

StreamFold follows this architecture so that the released OpenBind weights load. The weights themselves are never
part of this package.
"""

from src.models.openfold3.config import OpenFold3Config
from src.models.openfold3.weights import OpenFold3Params, ParamScope, load_params, random_params

__all__ = ["OpenFold3Config", "OpenFold3Params", "ParamScope", "load_params", "random_params"]
