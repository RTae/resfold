"""The Boltz-2 port's offload items (``src/runtime/offload_list.py``). It imports no torch, so a front end without
torch loads it by path, with the repository on ``sys.path``.

``pair:diffusion`` keeps the pair in ordinary host memory while the sampler runs. ``pair:diffusion+confidence``
and ``pair:trunk+diffusion+confidence`` keep it in pinned host memory after the trunk or in every phase
(``model.residency_from_offload``). The port has no setting beside the chain.
"""

from src.runtime.legacy.offload_list import Rules

RULES = Rules(items=("pair:diffusion", "pair:diffusion+confidence", "pair:trunk+diffusion+confidence"))
