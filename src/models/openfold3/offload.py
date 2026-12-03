"""The host memory plan of the OpenFold3 port: its offload list and the rows of a pair grid in host memory.

The offload moves the pair grid ``[N, N, C]`` to host memory and changes no value: a copy keeps every byte, and every
product over the pair grid runs in the row bands of every mode (``bands``). The fold reads these switches, named as
AF3's phases, from the residency of an offload list (``model._switches``):

- ``diffusion``: in store mode the diffusion cache never holds the whole conditioned pair. One pass over the trunk
  pair's bands gives the atom encoder its share of each band (``AtomWindows.pair_from_token_rows``), and a second
  pass projects each band into the 24 token biases (``atom_attention.token_pair_biases``). Recompute mode still keeps
  the whole conditioned pair on the device as the token transformer's pair input, ``[N, N, 128]`` float32, 512 bytes
  per token pair.
- ``confidence``: after the trunk, the trunk pair moves to a ``HostGrid``. The diffusion cache and the heads read it
  in bands, the distogram goes to host memory, and the pair output comes back as a CPU tensor.
- ``template``: each trunk pass's pair waits in a ``HostGrid`` while the template module runs. Each template slot
  builds its stack input from the grid's bands.
- ``trunk``: the pair lives in a ``HostGrid`` for the whole trunk and the confidence pairformer. Each pass embeds its
  bands over the recycled pair, ``z_init`` built again per band. The template slots, their sum, the MSA stack, the
  pairformer and each sample's confidence pairformer run on grids in host memory (``src/stacks/host.py``), and the
  PAE and PDE logits go to host memory band by band. The batch inputs over the token pairs stay in host memory too
  (:func:`place_batch`). It needs a float32 pair, the precision of the benchmark arms, and triangle multiplication in
  bands (``FastPolicy.trimul_band_rows``).
- ``chained``: the pairformer stacks of the trunk phase, the template stack among them, run chained round trips
  (``src/stacks/host.py``). The MSA stack keeps one round trip per operation.
"""

from __future__ import annotations

import torch

from src.models.openfold3.offload_rules import RULES as OFFLOAD_RULES
from src.runtime.legacy.offload_list import Offload, parse, run_id
from src.runtime.legacy.residency import CopyPlan, Residency, TensorPlan
from src.runtime.memory import pair_bands, pair_tokens, to_host_grid  # to_host_grid: the shared whole move

__all__ = ["PAIR_INPUTS", "PLANS", "PRESETS", "STAGES", "PairRows", "host_empty", "place_batch",
           "residency_from_offload", "to_host_grid"]

# The batch inputs over the token pairs: the template distogram [T, N, N, 39], the template unit vectors [T, N, N, 3]
# and the bonds [N, N]. The port reads them one band of rows at a time (trunk.input_rows).
PAIR_INPUTS = ("template_distogram", "template_unit_vector", "token_bonds")
# The port's large tensors and their access in each phase of a fold, if they lived in host memory
# (src/runtime/residency.py).
PLANS = (
    TensorPlan("pair", "trunk", "rows+columns", "update"),                  # trunk._trunk_in_host_memory, PairStream
    TensorPlan("pair", "template", "rows", "read"),                         # trunk.trunk, PairRows
    TensorPlan("pair", "diffusion", "rows", "read"),                        # diffusion.DiffusionCache
    TensorPlan("pair", "confidence", "rows", "read"),                       # heads.confidence_heads, PairRows
    TensorPlan("template_activations", "template", "rows+columns", "update"),   # one slot's activations
    TensorPlan("template_sum", "template", "rows", "update"),               # the slots' sum
    TensorPlan("confidence_pair", "confidence", "rows+columns", "update"),  # heads.confidence_heads, PairStream
    TensorPlan("pair_inputs", "trunk", "rows", "read"),                     # PAIR_INPUTS, trunk.input_rows
)
# The call sites that make their own pair streams, each a stage of the copy plan: the trunk's three streams
# (trunk._trunk_in_host_memory) and each sample's confidence pair (heads.confidence_heads).
STAGES = ("trunk", "confidence")
def _configuration(mode: str, text: str = "none") -> tuple[str, tuple[str, Offload]]:
    offload = parse(text, OFFLOAD_RULES, mode=mode)
    return run_id("OF3p2", mode, offload), (mode, offload)


# The presets of the offload list (src/runtime/offload_list.py), as (mode, offload list) keyed by run ID
PRESETS = dict((
    _configuration("store"),
    _configuration("recompute"),
    _configuration("store", "pair:diffusion+confidence"),
    _configuration("store", "pair:trunk+diffusion+confidence"),
    _configuration("recompute", "pair:trunk+diffusion+confidence"),
))


def _checked(offload: Offload) -> tuple[str, ...]:
    """The phases of an offload list's pair item. Raises ``ValueError`` for an item that the port does not run."""
    unknown = [item.text for item in offload.items if item.text not in OFFLOAD_RULES.items]
    if unknown:
        raise ValueError(f"the port runs no offload item {', '.join(unknown)}")
    return offload.phases("pair")


def residency_from_offload(offload: Offload) -> Residency:
    """The residency of an offload list (``src/runtime/offload_list.py``).

    - ``pair:diffusion+confidence``: the trunk pair in page-locked host memory from the trunk's end. The diffusion
      cache and the heads read it in bands, and the sampler's pair conditioning runs in bands.
    - ``pair:trunk+diffusion+confidence``: the same, and the pair, each template slot and the slots' sum in host grids
      for the whole trunk, the confidence pair for the confidence pairformer, and the batch inputs over the token pairs
      in ordinary host memory (:data:`PAIR_INPUTS`), with the chain of ``--chain``.

    Raises ``ValueError`` for an item that the port does not run, and for a residency that :data:`PLANS` refuses.
    """
    pair = _checked(offload)
    placements = {}
    if pair:
        placements.update({("pair", "diffusion"): "pinned", ("pair", "confidence"): "pinned"})
    if "trunk" in pair:
        placements.update({("pair", "template"): "pinned", ("pair", "trunk"): "pinned",
                           ("template_activations", "template"): "pinned", ("template_sum", "template"): "pinned",
                           ("confidence_pair", "confidence"): "pinned", ("pair_inputs", "trunk"): "pageable"})
    residency = Residency(placements, chain=offload.chain or "none", banded={"sampler"} if pair else (),
                          copy=CopyPlan(offload.prefetch))
    residency.check(PLANS, banded=("sampler",), stages=STAGES)
    return residency


def place_batch(batch: dict, device, offload: Offload) -> dict:
    """``batch`` on ``device``. With the pair in host memory in the trunk (``offload``, an offload list), the inputs of
    :data:`PAIR_INPUTS` stay in host memory, as the pair grid does. In float32 the template inputs hold 168 bytes per token pair for each template slot, so four
    slots hold more than the float32 pair grid's 512 bytes. The port copies one band of their rows to the device at a
    time (``trunk.input_rows``). They stay in pageable memory, so they take no share of the page-locked memory that
    the pair grids need."""
    host = "trunk" in _checked(offload)
    return {key: value.cpu() if host and key in PAIR_INPUTS else value.to(device) for key, value in batch.items()}


def host_empty(shape, dtype) -> torch.Tensor:
    """A new tensor in pageable host memory, for an output that the offload keeps there."""
    return torch.empty(shape, dtype=dtype, device="cpu")


class PairRows:
    """The rows of a pair grid ``[N, N, C]`` on ``device``, in bands of ``band_rows`` rows, for a function of a slice
    of rows (``bands.banded``): a view of a tensor on ``device``, or a copy of a band of a ``HostGrid`` or of a host
    tensor (``runtime.memory.pair_bands``). The calls must ask for the bands in order, as ``banded`` and
    ``ops.bands.rowwise_gather`` do. A copied band is a ring buffer that the band after next reuses, so a caller
    keeps only what it computes from a band. Use it as a context manager, so a pass that stops early ends its reads.
    """

    def __init__(self, pair, band_rows: int | None, device):
        self.pair, self.device = pair, torch.device(device)
        self.n = pair_tokens(pair)
        self.dtype = pair.dtype
        self.band_rows = band_rows or self.n
        on_device = isinstance(pair, torch.Tensor) and pair.device == self.device
        self._bands = None if on_device else pair_bands(pair, self.band_rows, self.device)

    def __call__(self, rows: slice) -> torch.Tensor:
        if self._bands is None:
            return self.pair[rows]
        start, stop, band = next(self._bands)
        if (start, stop) != (rows.start, rows.stop):
            raise ValueError(f"the pair rows are read in bands of {self.band_rows} in order: asked for "
                             f"{rows.start}:{rows.stop}, the next band is {start}:{stop}")
        return band

    def close(self) -> None:
        if self._bands is not None:
            self._bands.close()

    def __enter__(self) -> PairRows:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
