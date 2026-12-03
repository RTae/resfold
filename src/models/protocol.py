"""The contract of a model entry: the names that ``src.models.registry`` hands a driver for one model.

Each ported model adds ``src/models/<name>/entry.py`` with these names. The entry names functions that
the model package already has. It holds no code of its own. ``tests/core/test_contract.py`` checks
every ported entry against :class:`ModelEntry`.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

__all__ = ["ModelEntry"]


@runtime_checkable
class ModelEntry(Protocol):
    """A model entry module. ``NAME`` is the registry key, ``CONFIG`` the model's config class."""

    NAME: str
    CONFIG: type

    def load_params(self, path) -> Any:
        """The released parameters at ``path``, in the model's parameter store."""

    def random_params(self, seed: int = 0) -> Any:
        """Random parameters with the released names, shapes and dtypes, for tests without the weights."""

    def resfold_fold(self, params, batch, cfg: Any = ..., **kwargs) -> dict:
        """Run one ResFold inference forward under a ``ResFoldConfig``."""
