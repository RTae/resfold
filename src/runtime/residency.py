"""Where each large tensor of a run lives in each phase, and how its bands move: one plan that every model fills.

A model names its large tensors in a table of :class:`TensorPlan` rows: the access of each tensor in each phase, if
the tensor lived in host memory. A :class:`Residency` places each tensor in each phase on the device, in page-locked
host memory (``pinned``) or in ordinary host memory (``pageable``). It also names the builders that ride on an update
pass (``chain``), the outputs built in bands with no host move (``banded``), the tensors that a run rebuilds where a
later step reads them and keeps nowhere (``rebuilt``), and the :class:`CopyPlan` that every copy of a band reads. A
placement or a band changes no value: a copy keeps every byte (``host_grid.py:48``).

Each model keeps its table, the names of its stages and the residency of each offload list (``offload_list.py``),
for AF3 ``src.models.af3.residency``. This module holds the parts of the host memory plan that no model owns:

    TensorPlan           one tensor's access in one phase: rows, columns, rows+columns, slices, whole, tiles or
                         broadcast
    CopyPlan             the bands that each copy loads ahead, the prefetch depth, with an override per stage, and the
                         rows of one band of triangle multiplication
    Residency            the placement of each tensor in each phase, the chain, the bands, the rebuilt tensors and
                         the copy plan
    ModeError            the mode flags contradict each other, or ``--mode auto`` cannot decide

The module imports no torch.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from src.runtime.constants import DEFAULT_PREFETCH_DEPTH

__all__ = [
    "ACCESSES", "CHAINS", "CopyPlan", "ModeError", "PLACEMENTS", "Residency", "TensorPlan", "USES",
]

# Where a tensor lives: on the device, in host memory page-locked at its exact size (host_grid.HostGrid), or in
# ordinary host memory, which a whole move reaches with .to("cpu") (memory.offload_pair_to_host).
PLACEMENTS = ("device", "pinned", "pageable")
# How a phase reads a tensor that lives in host memory: bands of rows, of columns, or both (host_grid.BandRing,
# memory.pair_row_and_column_bands), groups of whole slices (host_grid.read_slices), the whole tensor, the slabs that
# the tiles of the tile schedule read (host_grid.HostSlabs, pair_stream.triangle_multiplication), or every band of the
# reader reads all of it (broadcast). A broadcast tensor stays on the device: each band would copy all of it. A tiles
# tensor needs chain none: a chained round trip builds the next whole tensor on the device.
ACCESSES = ("rows", "columns", "rows+columns", "slices", "whole", "tiles", "broadcast")
# What a phase does with the tensor: reads it, updates it in place, or writes it.
USES = ("read", "update", "write")
# The builders that ride on an update pass of a pair grid in host memory (src/stacks/host.py): all of them, which
# builds the next operation's whole-grid tensor from this pass's bands, or none, one round trip per operation.
CHAINS = ("all", "none")


class ModeError(ValueError):
    """``--mode auto`` cannot decide, or the mode flags contradict each other."""


@dataclass(frozen=True)
class TensorPlan:
    """One row of a model's table: the access of ``tensor`` in ``phase`` if it lived in host memory, and its ``use``:
    read, update or write."""

    tensor: str
    phase: str
    access: str
    use: str

    def __post_init__(self):
        if self.access not in ACCESSES:
            raise ValueError(f"access must be one of {', '.join(ACCESSES)}, got {self.access!r}")
        if self.use not in USES:
            raise ValueError(f"use must be one of {', '.join(USES)}, got {self.use!r}")


def _pairs(items) -> tuple:
    """``items``, a mapping or pairs, as sorted pairs."""
    return tuple(sorted(dict(items.items() if isinstance(items, Mapping) else items).items()))


@dataclass(frozen=True)
class CopyPlan:
    """The bands that each pass over a tensor in host memory loads ahead of the band that computes, the prefetch depth
    (``host_grid.BandRing``, ``pair_stream.PairStream``). One band by default, and 0 turns the prefetch off.

    ``stages`` maps a stage, a call site that makes its own band rings, to a depth of its own. :meth:`depth` gives a
    stage's depth, the default when the stage has none. Every depth keeps the bands and their order, so it changes no
    value (``host_grid.py:683-693``). A model names its stages and checks them (:meth:`check`).

    ``trimul_band_rows`` is the rows of one band of triangle multiplication (``FastPolicy.trimul_band_rows``), or None
    for one band: AF3's recompute mode runs bands of 256 rows (``src/models/af3/residency.py``, ``mode_residency``).
    """

    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH
    stages: tuple[tuple[str, int], ...] = ()
    trimul_band_rows: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "stages", _pairs(self.stages))
        for stage, depth in ((None, self.prefetch_depth), *self.stages):
            if not isinstance(depth, int) or depth < 0:
                where = "" if stage is None else f" of stage {stage}"
                raise ValueError(f"the prefetch depth{where} is a number of bands of 0 or more, got {depth!r}")
        rows = self.trimul_band_rows
        if rows is not None and (not isinstance(rows, int) or rows < 1):
            raise ValueError(f"the rows of a band of triangle multiplication are a number of 1 or more, or None for "
                             f"one band, got {rows!r}")

    def depth(self, stage: str) -> int:
        """The prefetch depth of ``stage``."""
        return dict(self.stages).get(stage, self.prefetch_depth)

    @property
    def default(self) -> bool:
        """True when every stage loads one band ahead, the schedule of a run without a depth."""
        return self.prefetch_depth == DEFAULT_PREFETCH_DEPTH and all(
            depth == DEFAULT_PREFETCH_DEPTH for _, depth in self.stages)

    def check(self, stages: Iterable[str]) -> None:
        """Raises ``ValueError`` for a stage that is not one of a model's ``stages``."""
        unknown = sorted({stage for stage, _ in self.stages} - set(stages))
        if unknown:
            raise ValueError(f"no stage {', '.join(unknown)}: the stages are {', '.join(stages)}")


@dataclass(frozen=True)
class Residency:
    """The placement of each tensor in each phase, the chained builders, the outputs in bands, and the copy plan.

    ``placements`` maps ``(tensor, phase)`` to one of :data:`PLACEMENTS`. A pair not in it lives on the device.
    ``chain`` is one of :data:`CHAINS`. ``banded`` names the outputs that a phase builds in bands with no host move,
    for AF3 the sampler's pair conditioning and logits and the template module's output product. ``copy`` is the
    :class:`CopyPlan`. ``rebuilt`` names each ``(tensor, phase)`` that the run rebuilds where a later step reads it and
    keeps nowhere: keep or rebuild is the plan's first question (decision 286 a), and the second, where a kept tensor
    lives, does not apply to it. The default residency keeps every tensor on the device, as a run without an offload
    flag does.
    """

    placements: tuple[tuple[tuple[str, str], str], ...] = ()
    chain: str = "none"
    banded: frozenset[str] = field(default_factory=frozenset)
    copy: CopyPlan = field(default_factory=CopyPlan)
    rebuilt: frozenset[tuple[str, str]] = field(default_factory=frozenset)

    def __post_init__(self):
        placements = _pairs(self.placements)
        for (tensor, phase), placement in placements:
            if placement not in PLACEMENTS:
                raise ValueError(f"the placement of {tensor} in {phase} must be one of {', '.join(PLACEMENTS)}, "
                                 f"got {placement!r}")
        # A device placement is the default, so the residency keeps only the others: two equal plans compare equal.
        object.__setattr__(self, "placements", tuple(item for item in placements if item[1] != "device"))
        object.__setattr__(self, "banded", frozenset(self.banded))
        object.__setattr__(self, "rebuilt", frozenset(tuple(item) for item in self.rebuilt))
        if any(len(item) != 2 for item in self.rebuilt):
            raise ValueError(f"each rebuilt tensor is a (tensor, phase) pair, got {sorted(self.rebuilt)!r}")
        if self.chain not in CHAINS:
            raise ValueError(f"chain must be one of {', '.join(CHAINS)}, got {self.chain!r}")

    def placement(self, tensor: str, phase: str) -> str:
        """Where ``tensor`` lives in ``phase``: one of :data:`PLACEMENTS`."""
        return dict(self.placements).get((tensor, phase), "device")

    def in_host(self, tensor: str, phase: str) -> bool:
        """True when ``tensor`` lives in host memory in ``phase``, page-locked or not."""
        return self.placement(tensor, phase) != "device"

    def pinned(self, tensor: str, phase: str) -> bool:
        """True when ``tensor`` lives in page-locked host memory in ``phase``."""
        return self.placement(tensor, phase) == "pinned"

    def check(self, plans: Sequence[TensorPlan], *, banded: Iterable[str] = (), stages: Iterable[str] = ()) -> None:
        """Check the residency against a model's table ``plans``, its outputs that may run in bands and its stages.

        Raises ``ValueError`` for a tensor in host memory in a phase that the table does not name, for a broadcast
        tensor in host memory, for a tiles tensor in host memory with a chain, for an output in bands that the model
        does not build in bands, for a chain without a tensor that a phase updates in host memory, for a rebuilt
        tensor that the table does not name or that also lives in host memory, and for an unknown stage of the copy
        plan.
        """
        access = {(plan.tensor, plan.phase): plan for plan in plans}
        for (tensor, phase), placement in self.placements:
            plan = access.get((tensor, phase))
            if plan is None:
                raise ValueError(f"the table names no {tensor} in {phase}, so it cannot live in {placement} memory")
            if plan.access == "broadcast":
                raise ValueError(f"every band reads all of {tensor} in {phase}, so it stays on the device")
            if plan.access == "tiles" and self.chain != "none":
                raise ValueError(f"the tiles read {tensor} in {phase} from host memory with chain none only, not "
                                 f"chain {self.chain}: a chained round trip builds the next whole tensor on the device")
        unknown = sorted(self.banded - set(banded))
        if unknown:
            raise ValueError(f"the model builds no {', '.join(unknown)} in bands")
        if self.chain != "none" and not any(access[key].use == "update" for key, _ in self.placements):
            raise ValueError(f"chain {self.chain} rides on the update passes of a tensor in host memory, and none "
                             "lives there")
        for tensor, phase in sorted(self.rebuilt):
            if (tensor, phase) not in access:
                raise ValueError(f"the table names no {tensor} in {phase}, so the run cannot rebuild it")
            if self.in_host(tensor, phase):
                raise ValueError(f"the run rebuilds {tensor} in {phase} and keeps it nowhere, so it cannot live in "
                                 f"{self.placement(tensor, phase)} host memory")
        self.copy.check(stages)
