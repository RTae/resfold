"""AF3's offload items (``src/runtime/offload_list.py``). It imports no torch, so a front end without torch loads it by
path, with the repository on ``sys.path``: the package's ``__init__.py`` imports the weights.

- ``pair:diffusion``: the pair in ordinary host memory while the sampler runs (``sample_diffusion``'s
  ``offload_pair``). It is the only item that ``--mode auto`` takes, as the diffusion offload of its rungs
  (``modes.LADDER``).
- ``pair:diffusion+confidence`` and ``pair:trunk+diffusion+confidence``: the pair in pinned host memory after the trunk
  or in every phase. Each builds the sampler's pair conditioning and logits in bands (``sample_diffusion``'s
  ``offload_whole``), so neither takes ``--sampler-bands``. The trunk needs the diffusion and confidence phases too
  (``modes.py:115-117``).
- ``logits:diffusion``: store mode's pair logits in pinned host memory (``sample_diffusion``'s ``host_logits``). It
  needs one of the pinned pair items, whose banded cache build makes the logits (``diffusion.py:670-671,1215-1216``).
- ``msa:trunk``: each MSA block's MSA in pinned host memory during the block's pair updates (``stacks.host.msa_stack``'s
  ``msa_placement``). It needs ``pair:trunk+diffusion+confidence``, as only the MSA stack with the pair in host memory
  in the trunk moves the MSA.
- ``operand:trunk+confidence``: operand ``b`` of each triangle multiplication of the trunk's MSA stack and pairformer and
  of the confidence pairformer in page-locked host memory, in the tile schedule (``pair_stream.triangle_multiplication``'s
  ``slabs``). It needs ``pair:trunk+diffusion+confidence``, whose pair streams carry the slabs, and ``--chain none``, as
  a chained round trip builds the next whole operand on the device. The template module's triangle multiplications keep
  their bands.
- ``template-sum:trunk``: the template module's sum over its template slots in page-locked host memory
  (``templates.template_embedding_streamed``'s ``sum_grid``). It needs ``pair:trunk+diffusion+confidence``, whose
  streamed template module keeps the sum, and ``--template-output bands``, as the whole output product reads the whole
  sum on the GPU (``src/models/af3/templates.py:491-497``).
"""

from src.runtime.legacy.offload_list import Rules

PINNED = ("pair:diffusion+confidence", "pair:trunk+diffusion+confidence")
OPERAND = "operand:trunk+confidence"
TEMPLATE_SUM = "template-sum:trunk"

RULES = Rules(
    items=("pair:diffusion", *PINNED, "logits:diffusion", "msa:trunk", OPERAND, TEMPLATE_SUM),
    store_only=("logits:diffusion",),
    auto_items=("pair:diffusion",),
    implies_sampler_bands=PINNED,
    sampler_bands=True,
    template_output=True,
    prefetch=True,
    needs=(("logits:diffusion", PINNED, "store mode builds the logits in host memory in the banded cache build of a "
            "pair item in pinned host memory"),
           ("msa:trunk", ("pair:trunk+diffusion+confidence",), "only the MSA stack with the pair in host memory in "
            "the trunk moves the MSA to host memory during its pair updates"),
           (OPERAND, ("pair:trunk+diffusion+confidence",), "the slabs of operand b ride on the pair streams of the "
            "trunk and the confidence head, which only the pair in host memory in the trunk makes"),
           (TEMPLATE_SUM, ("pair:trunk+diffusion+confidence",), "only the streamed template module, with the pair in "
            "host memory in the trunk, keeps the template sum in host memory")),
    needs_settings=((OPERAND, "chain", "none", "the tile schedule keeps operand b in host memory, and a chained round "
                     "trip builds the next whole operand on the device"),
                    (TEMPLATE_SUM, "template_output", "bands", "the whole output product reads the whole template "
                     "sum on the GPU")),
)
