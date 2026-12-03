"""The OpenFold3 port's offload items (``src/runtime/offload_list.py``). It imports no torch, so a front end without
torch loads it by path, with the repository on ``sys.path``.

``pair:diffusion+confidence`` and ``pair:trunk+diffusion+confidence`` keep the pair in pinned host memory after the
trunk or in every phase (``offload.residency_from_offload``). The port has no setting beside the
chain.
"""

from src.runtime.legacy.offload_list import Rules

RULES = Rules(items=("pair:diffusion+confidence", "pair:trunk+diffusion+confidence"))
