"""The golden table of step A's offload keywords: what the offload flags before the rename gave, frozen before the
rename.

For every legal combination of those flags the tables hold the ``Model`` keywords of the whole-run offload's phases
(``MODEL``), the sampling keywords of a mode decision (``SAMPLING``, which adds ``modes.run_settings``) and the residency
(``RESIDENCY``). The offload list (``src/runtime/offload_list.py``) spells the same runs, and each spelling must give
these values. The tables are literals, so they hold after the functions of those flags went.

A combination is the mode (store, recompute or auto), the diffusion offload, one of the 12 phase sets that the rules of
the whole-run offload allowed (no phase among them), the logits in host memory, the prefetch depth and the template
module's output product in bands. The legal ones followed the flags' checks: auto took no phase and no host logits, the
host logits needed store mode and the diffusion phase, a depth other than 1 needed the trunk phase, and the template
switch needed the template phase. Store mode with the trunk phase ran ``--trimul-band 256``. The diffusion cache is
float32. A decision of auto may take any rung, and with the diffusion offload only the rungs with the offload.
"""

import itertools
import types

import pytest

from src.models.af3.modes import LADDER

MODES = ("store", "recompute", "auto")
RUNGS = {rung.name: rung for rung in LADDER}

# The phase sets of the whole-run offload that its rules allowed, in their order
PHASE_SETS = (
    (),
    ('diffusion',),
    ('confidence',),
    ('template',),
    ('diffusion', 'confidence'),
    ('diffusion', 'template'),
    ('confidence', 'template'),
    ('diffusion', 'confidence', 'template'),
    ('confidence', 'template', 'trunk'),
    ('diffusion', 'confidence', 'template', 'trunk'),
    ('confidence', 'template', 'trunk', 'chained'),
    ('diffusion', 'confidence', 'template', 'trunk', 'chained'),
)

# phases -> (the Model keywords, the sampling keywords of the phases), as the whole-run offload's flags gave them
MODEL = {
    (): ({}, {}),
    ('diffusion',): ({'offload_whole_chained': False, 'offload_whole_template': False, 'offload_whole_trunk': False}, {'host_pair': False, 'offload_whole': True}),
    ('confidence',): ({'offload_whole_chained': False, 'offload_whole_template': False, 'offload_whole_trunk': False}, {'host_pair': True, 'token_bias_projection': 'triton'}),
    ('template',): ({'offload_whole_chained': False, 'offload_whole_template': True, 'offload_whole_trunk': False}, {'host_pair': False, 'token_bias_projection': 'triton'}),
    ('diffusion', 'confidence'): ({'offload_whole_chained': False, 'offload_whole_template': False, 'offload_whole_trunk': False}, {'host_pair': True, 'offload_whole': True}),
    ('diffusion', 'template'): ({'offload_whole_chained': False, 'offload_whole_template': True, 'offload_whole_trunk': False}, {'host_pair': False, 'offload_whole': True}),
    ('confidence', 'template'): ({'offload_whole_chained': False, 'offload_whole_template': True, 'offload_whole_trunk': False}, {'host_pair': True, 'token_bias_projection': 'triton'}),
    ('diffusion', 'confidence', 'template'): ({'offload_whole_chained': False, 'offload_whole_template': True, 'offload_whole_trunk': False}, {'host_pair': True, 'offload_whole': True}),
    ('confidence', 'template', 'trunk'): ({'offload_whole_chained': False, 'offload_whole_template': True, 'offload_whole_trunk': True}, {'host_pair': True, 'token_bias_projection': 'triton'}),
    ('diffusion', 'confidence', 'template', 'trunk'): ({'offload_whole_chained': False, 'offload_whole_template': True, 'offload_whole_trunk': True}, {'host_pair': True, 'offload_whole': True}),
    ('confidence', 'template', 'trunk', 'chained'): ({'offload_whole_chained': True, 'offload_whole_template': True, 'offload_whole_trunk': True}, {'host_pair': True, 'token_bias_projection': 'triton'}),
    ('diffusion', 'confidence', 'template', 'trunk', 'chained'): ({'offload_whole_chained': True, 'offload_whole_template': True, 'offload_whole_trunk': True}, {'host_pair': True, 'offload_whole': True}),
}

# (mode, --offload-diffusion, phases, --host-logits, rung) -> (FastPolicy.trimul_band_rows, the sampling keywords,
# the cache), as step A's modes.sampling_settings gave them
SAMPLING = {
    ('store', False, (), False, 'store'): (None, {'cache_pair_logits': True, 'offload_pair': False}, 'float32'),
    ('store', False, ('diffusion',), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': False, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion',), True, 'store'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': False, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('confidence',), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', False, ('template',), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': False, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', False, ('diffusion', 'confidence'), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion', 'confidence'), True, 'store'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion', 'template'), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': False, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion', 'template'), True, 'store'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': False, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('confidence', 'template'), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', False, ('diffusion', 'confidence', 'template'), False, 'store'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion', 'confidence', 'template'), True, 'store'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('confidence', 'template', 'trunk'), False, 'store'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', False, ('diffusion', 'confidence', 'template', 'trunk'), False, 'store'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion', 'confidence', 'template', 'trunk'), True, 'store'): (256, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('confidence', 'template', 'trunk', 'chained'), False, 'store'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', False, ('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, 'store'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', False, ('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, 'store'): (256, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('store', True, (), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'offload_pair': True}, 'float32'),
    ('store', True, ('diffusion',), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': False, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion',), True, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': False, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('confidence',), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', True, ('template',), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': False, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', True, ('diffusion', 'confidence'), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion', 'confidence'), True, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion', 'template'), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': False, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion', 'template'), True, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': False, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('confidence', 'template'), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', True, ('diffusion', 'confidence', 'template'), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion', 'confidence', 'template'), True, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('confidence', 'template', 'trunk'), False, 'store+offload-diffusion'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', True, ('diffusion', 'confidence', 'template', 'trunk'), False, 'store+offload-diffusion'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion', 'confidence', 'template', 'trunk'), True, 'store+offload-diffusion'): (256, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('confidence', 'template', 'trunk', 'chained'), False, 'store+offload-diffusion'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('store', True, ('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, 'store+offload-diffusion'): (256, {'cache_pair_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('store', True, ('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, 'store+offload-diffusion'): (256, {'cache_pair_logits': True, 'host_logits': True, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('recompute', False, (), False, 'recompute'): (256, {'cache_pair_logits': False, 'offload_pair': False}, 'float32'),
    ('recompute', False, ('diffusion',), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': False, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('recompute', False, ('confidence',), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', False, ('template',), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': False, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', False, ('diffusion', 'confidence'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('recompute', False, ('diffusion', 'template'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': False, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('recompute', False, ('confidence', 'template'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', False, ('diffusion', 'confidence', 'template'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('recompute', False, ('confidence', 'template', 'trunk'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', False, ('diffusion', 'confidence', 'template', 'trunk'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('recompute', False, ('confidence', 'template', 'trunk', 'chained'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', False, ('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, 'recompute'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': False, 'offload_whole': True}, 'float32'),
    ('recompute', True, (), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'offload_pair': True}, 'float32'),
    ('recompute', True, ('diffusion',), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': False, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('recompute', True, ('confidence',), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', True, ('template',), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': False, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', True, ('diffusion', 'confidence'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('recompute', True, ('diffusion', 'template'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': False, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('recompute', True, ('confidence', 'template'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', True, ('diffusion', 'confidence', 'template'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('recompute', True, ('confidence', 'template', 'trunk'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', True, ('diffusion', 'confidence', 'template', 'trunk'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('recompute', True, ('confidence', 'template', 'trunk', 'chained'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'token_bias_projection': 'triton'}, 'float32'),
    ('recompute', True, ('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'host_pair': True, 'offload_pair': True, 'offload_whole': True}, 'float32'),
    ('auto', False, (), False, 'store'): (None, {'cache_pair_logits': True, 'offload_pair': False}, 'float32'),
    ('auto', False, (), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'offload_pair': True}, 'float32'),
    ('auto', False, (), False, 'recompute'): (256, {'cache_pair_logits': False, 'offload_pair': False}, 'float32'),
    ('auto', False, (), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'offload_pair': True}, 'float32'),
    ('auto', True, (), False, 'store+offload-diffusion'): (None, {'cache_pair_logits': True, 'offload_pair': True}, 'float32'),
    ('auto', True, (), False, 'recompute+offload-diffusion'): (256, {'cache_pair_logits': False, 'offload_pair': True}, 'float32'),
}

# (phases, offload_pair, --host-logits, SF_PREFETCH_DEPTH, SF_TEMPLATE_OUTPUT_IN_BANDS) -> (the placements as
# (tensor, phase, placement), the chain, the outputs in bands, the prefetch depth), as step A's residency_of gave them
RESIDENCY = {
    ((), False, False, None, None): ((), 'none', (), 1),
    ((), False, False, 1, None): ((), 'none', (), 1),
    (('diffusion',), False, False, None, None): ((), 'none', ('sampler',), 1),
    (('diffusion',), False, False, 1, None): ((), 'none', ('sampler',), 1),
    (('diffusion',), False, True, None, None): ((('logits', 'diffusion', 'pinned'),), 'none', ('sampler',), 1),
    (('diffusion',), False, True, 1, None): ((('logits', 'diffusion', 'pinned'),), 'none', ('sampler',), 1),
    (('confidence',), False, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', (), 1),
    (('confidence',), False, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', (), 1),
    (('template',), False, False, None, None): ((('pair', 'template', 'pinned'),), 'none', ('template_output',), 1),
    (('template',), False, False, None, False): ((('pair', 'template', 'pinned'),), 'none', (), 1),
    (('template',), False, False, None, True): ((('pair', 'template', 'pinned'),), 'none', ('template_output',), 1),
    (('template',), False, False, 1, None): ((('pair', 'template', 'pinned'),), 'none', ('template_output',), 1),
    (('template',), False, False, 1, False): ((('pair', 'template', 'pinned'),), 'none', (), 1),
    (('template',), False, False, 1, True): ((('pair', 'template', 'pinned'),), 'none', ('template_output',), 1),
    (('diffusion', 'confidence'), False, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence'), False, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence'), False, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence'), False, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), False, False, None, None): ((('pair', 'template', 'pinned'),), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, False, None, False): ((('pair', 'template', 'pinned'),), 'none', ('sampler',), 1),
    (('diffusion', 'template'), False, False, None, True): ((('pair', 'template', 'pinned'),), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, False, 1, None): ((('pair', 'template', 'pinned'),), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, False, 1, False): ((('pair', 'template', 'pinned'),), 'none', ('sampler',), 1),
    (('diffusion', 'template'), False, False, 1, True): ((('pair', 'template', 'pinned'),), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, True, None, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), False, True, None, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), False, True, 1, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), False, True, 1, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('confidence', 'template'), False, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template'), False, False, None, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template'), False, False, None, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template'), False, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template'), False, False, 1, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template'), False, False, 1, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('diffusion', 'confidence', 'template'), False, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, False, None, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), False, False, None, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, False, 1, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), False, False, 1, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, True, None, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), False, True, None, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), False, True, 1, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), False, True, 1, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('confidence', 'template', 'trunk'), False, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), False, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template', 'trunk'), False, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), False, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 0),
    (('confidence', 'template', 'trunk'), False, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 0),
    (('confidence', 'template', 'trunk'), False, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 0),
    (('confidence', 'template', 'trunk'), False, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), False, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template', 'trunk'), False, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), False, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 2),
    (('confidence', 'template', 'trunk'), False, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 2),
    (('confidence', 'template', 'trunk'), False, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 2),
    (('confidence', 'template', 'trunk'), False, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 3),
    (('confidence', 'template', 'trunk'), False, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 3),
    (('confidence', 'template', 'trunk'), False, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), False, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), False, True, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('confidence', 'template', 'trunk', 'chained'), False, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), False, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 1),
    (('confidence', 'template', 'trunk', 'chained'), False, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 0),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 0),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 0),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 1),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 2),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 2),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 2),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 3),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 3),
    (('confidence', 'template', 'trunk', 'chained'), False, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), False, True, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    ((), True, False, None, None): ((('pair', 'diffusion', 'pageable'),), 'none', (), 1),
    ((), True, False, 1, None): ((('pair', 'diffusion', 'pageable'),), 'none', (), 1),
    (('diffusion',), True, False, None, None): ((('pair', 'diffusion', 'pageable'),), 'none', ('sampler',), 1),
    (('diffusion',), True, False, 1, None): ((('pair', 'diffusion', 'pageable'),), 'none', ('sampler',), 1),
    (('diffusion',), True, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable')), 'none', ('sampler',), 1),
    (('diffusion',), True, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable')), 'none', ('sampler',), 1),
    (('confidence',), True, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', (), 1),
    (('confidence',), True, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', (), 1),
    (('template',), True, False, None, None): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('template',), True, False, None, False): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', (), 1),
    (('template',), True, False, None, True): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('template',), True, False, 1, None): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('template',), True, False, 1, False): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', (), 1),
    (('template',), True, False, 1, True): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('diffusion', 'confidence'), True, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence'), True, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence'), True, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence'), True, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), True, False, None, None): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, False, None, False): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), True, False, None, True): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, False, 1, None): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, False, 1, False): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), True, False, 1, True): ((('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, True, None, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), True, True, None, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'template'), True, True, 1, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'template'), True, True, 1, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'diffusion', 'pageable'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('confidence', 'template'), True, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template'), True, False, None, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template'), True, False, None, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template'), True, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template'), True, False, 1, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template'), True, False, 1, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('diffusion', 'confidence', 'template'), True, False, None, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, False, None, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), True, False, None, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, False, 1, None): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, False, 1, False): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), True, False, 1, True): ((('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, True, None, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, True, None, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), True, True, None, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, True, 1, None): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template'), True, True, 1, False): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template'), True, True, 1, True): ((('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('confidence', 'template', 'trunk'), True, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), True, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template', 'trunk'), True, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), True, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 0),
    (('confidence', 'template', 'trunk'), True, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 0),
    (('confidence', 'template', 'trunk'), True, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 0),
    (('confidence', 'template', 'trunk'), True, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), True, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 1),
    (('confidence', 'template', 'trunk'), True, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 1),
    (('confidence', 'template', 'trunk'), True, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 2),
    (('confidence', 'template', 'trunk'), True, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 2),
    (('confidence', 'template', 'trunk'), True, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 2),
    (('confidence', 'template', 'trunk'), True, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 3),
    (('confidence', 'template', 'trunk'), True, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', (), 3),
    (('confidence', 'template', 'trunk'), True, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('template_output',), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), True, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk'), True, True, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'none', ('sampler', 'template_output'), 3),
    (('confidence', 'template', 'trunk', 'chained'), True, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), True, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 1),
    (('confidence', 'template', 'trunk', 'chained'), True, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 0),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 0),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 0),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 1),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 1),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 2),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 2),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 2),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 3),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', (), 3),
    (('confidence', 'template', 'trunk', 'chained'), True, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('template_output',), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, False, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, None, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, None, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, None, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 0, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 0, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 0, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 0),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 1, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 1, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 1, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 1),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 2, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 2, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 2, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 2),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 3, None): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 3, False): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler',), 3),
    (('diffusion', 'confidence', 'template', 'trunk', 'chained'), True, True, 3, True): ((('confidence_pair', 'confidence', 'pinned'), ('logits', 'diffusion', 'pinned'), ('pair', 'confidence', 'pinned'), ('pair', 'diffusion', 'pinned'), ('pair', 'template', 'pinned'), ('pair', 'trunk', 'pinned'), ('template_activations', 'template', 'pinned')), 'all', ('sampler', 'template_output'), 3),
}


def requests():
    """``(mode, --offload-diffusion, phases, --host-logits)`` of every legal request."""
    for mode, offload_diffusion, phases, host_logits in itertools.product(MODES, (False, True), PHASE_SETS,
                                                                          (False, True)):
        if mode == "auto" and (phases or host_logits):
            continue   # auto has no memory table for the whole-run offload or the host logits
        if host_logits and (mode != "store" or "diffusion" not in phases):
            continue   # the host logits are store mode's, from the banded build of the diffusion phase
        yield mode, offload_diffusion, phases, host_logits


def rungs(mode, offload_diffusion):
    """The rungs that a request's decision may take."""
    for rung in LADDER:
        if mode != "auto" and (rung.mode != mode or rung.offload != offload_diffusion):
            continue
        if mode == "auto" and offload_diffusion and not rung.offload:
            continue
        yield rung.name


def switches(phases):
    """``(SF_PREFETCH_DEPTH, SF_TEMPLATE_OUTPUT_IN_BANDS)`` that the drivers' readers accept with ``phases``."""
    depths = (None, 0, 1, 2, 3) if "trunk" in phases else (None, 1)
    templates = (None, False, True) if "template" in phases else (None,)
    return itertools.product(depths, templates)


def trimul_band(mode, phases):
    """The ``--trimul-band`` of a request: store mode with the trunk phase needs one."""
    return 256 if mode == "store" and "trunk" in phases else None


def decision(rung_name, band):
    """A stand-in for the decision of ``modes.resolve_mode`` on ``rung_name``: its mode, its offload and its settings,
    with a given band of triangle multiplication."""
    rung = RUNGS[rung_name]
    return types.SimpleNamespace(mode=rung.mode, offload=rung.offload,
                                 settings=dict(rung.settings,
                                               trimul_band_rows=band or rung.settings["trimul_band_rows"]))


def literal(residency):
    """A residency as the tables write it: sorted, so that it does not depend on the order of a set."""
    assert residency.copy.stages == ()
    return (tuple(sorted((tensor, phase, place) for (tensor, phase), place in residency.placements)), residency.chain,
            tuple(sorted(residency.banded)), residency.copy.prefetch_depth)


def sampling_keys():
    for mode, offload_diffusion, phases, host_logits in requests():
        for name in rungs(mode, offload_diffusion):
            yield mode, offload_diffusion, phases, host_logits, name


def residency_keys():
    for _, offload_diffusion, phases, host_logits in requests():
        for depth, template in switches(phases):
            yield phases, offload_diffusion, host_logits, depth, template


def test_the_tables_hold_every_legal_combination_and_no_other():
    assert set(MODEL) == set(PHASE_SETS) and len(PHASE_SETS) == 12
    assert list(SAMPLING) == list(sampling_keys())
    assert set(RESIDENCY) == set(residency_keys())


# ---- keep or rebuild: the residency of the mode gives the tables ---------------------------------------------------


def test_the_residency_of_each_rung_gives_its_band_and_its_logits():
    """Store mode keeps the pair logits and recompute mode rebuilds them (decision 286 a). ``modes.run_settings``
    reads both and the band from the residency of the mode, and the table's rows hold for every rung."""
    from src.models.af3.residency import mode_residency

    for key, (rows, sampling, _) in SAMPLING.items():
        mode, _, phases, _, name = key
        residency = mode_residency(decision(name, trimul_band(mode, phases)))
        assert residency.copy.trimul_band_rows == rows, key
        assert residency.rebuilt == (set() if sampling["cache_pair_logits"] else {("logits", "diffusion")}), key
        assert not residency.placements and not residency.banded, key


def test_the_logits_in_host_memory_are_refused_where_the_mode_rebuilds_them():
    from dataclasses import replace

    from src.models.af3.offload_rules import RULES
    from src.models.af3.residency import BANDED, PLANS, STAGES, mode_residency, residency_from_offload
    from src.runtime.legacy.offload_list import parse

    listed = residency_from_offload(parse("pair:diffusion+confidence,logits:diffusion", RULES, mode="store"))
    replace(listed, rebuilt=mode_residency(decision("store", None)).rebuilt).check(PLANS, banded=BANDED, stages=STAGES)
    with pytest.raises(ValueError, match="rebuilds logits in diffusion and keeps it nowhere"):
        replace(listed, rebuilt=mode_residency(decision("recompute", None)).rebuilt).check(
            PLANS, banded=BANDED, stages=STAGES)


# ---- the offload list gives the tables -----------------------------------------------------------------------------
# Each combination with a spelling in the offload list gives the table's residency, sampling keywords and Model
# keywords through ModeRequest.offload and residency.residency_from_offload. One difference is on purpose: the old
# --offload-diffusion beside a pair in pinned host memory has no item, as the pinned pair takes its place
# (src/models/af3/diffusion.py:1227-1230). Such a run takes the rung without the diffusion offload, so its sampling
# keywords are those of the table's row without --offload-diffusion.

EVERY = "pair:trunk+diffusion+confidence"
# The old phase sets that the offload list spells: the pair item and the settings. Decision 10 a drops the others.
SPELLED = {
    (): ([], []),
    ("diffusion",): ([], ["--sampler-bands", "on"]),
    ("diffusion", "confidence"): (["pair:diffusion+confidence"], []),
    ("diffusion", "confidence", "template", "trunk"): ([EVERY], ["--chain", "none"]),
    ("diffusion", "confidence", "template", "trunk", "chained"): ([EVERY], []),
}


def parser():
    import argparse

    from src.models.af3.modes import add_mode_arguments

    made = argparse.ArgumentParser()
    add_mode_arguments(made, default="auto")
    made.add_argument("--kernels", default="triton")
    return made


def new_flags(mode, offload_diffusion, phases, host_logits, depth=None, template=None):
    """The offload list's flags of a combination, or None when the list has no spelling of its phases."""
    if phases not in SPELLED:
        return None
    items, settings = SPELLED[phases]
    items = list(items) or (["pair:diffusion"] if offload_diffusion else [])
    items += ["logits:diffusion"] if host_logits else []
    argv = ["--mode", mode, "--offload", ",".join(items) or "none", *settings]
    argv += ["--trimul-band", "256"] if trimul_band(mode, phases) else []
    argv += ["--prefetch", str(depth)] if depth is not None and mode != "auto" else []   # auto runs depth 1
    argv += ["--template-output", "bands" if template else "whole"] if template is not None else []
    return argv


def request_of(argv):
    from src.models.af3.modes import mode_request

    return mode_request(parser().parse_args(argv))


def model_keywords(residency):
    """The Model's offload keywords of a residency, as ``Model`` reads them (``src/models/af3/model.py:286-288``)."""
    return {"offload_whole_template": residency.pinned("pair", "template"),
            "offload_whole_trunk": residency.pinned("pair", "trunk"), "offload_whole_chained": residency.chain == "all"}


def test_each_spelled_combination_gives_the_residency_and_the_model_keywords():
    from src.models.af3.modes import ModeError
    from src.models.af3.residency import residency_from_offload

    checked = refused = 0
    for key, want in RESIDENCY.items():
        phases, offload_pair, host_logits, depth, template = key
        argv = new_flags("store", offload_pair, phases, host_logits, depth, template)
        if argv is None:
            continue   # decision 10 a: no list spells the phase set
        if host_logits and phases == ("diffusion",):   # decision 8 a: the logits need a pinned pair item
            with pytest.raises(ModeError, match="needs pair:diffusion\\+confidence or"):
                request_of(argv)
            refused += 1
            continue
        residency = residency_from_offload(request_of(argv).offload)
        assert literal(residency) == want, key
        model = {name: MODEL[phases][0].get(name, False) for name in model_keywords(residency)}
        assert model_keywords(residency) == model, key
        checked += 1
    assert checked > 100 and refused == 4   # with and without the diffusion offload, at depths unset and 1


def test_each_spelled_combination_gives_the_sampling_keywords():
    from src.models.af3.modes import ModeError
    from src.models.af3.residency import (
        residency_from_offload,
        run_keywords,
        sampling_keywords,
        with_decision,
    )

    differ = 0
    for key in SAMPLING:
        mode, offload_diffusion, phases, host_logits, name = key
        argv = new_flags(mode, offload_diffusion, phases, host_logits)
        if argv is None:
            continue
        if host_logits and phases == ("diffusion",):
            with pytest.raises(ModeError):
                request_of(argv)
            continue
        request = request_of(argv)
        assert (request.requested, request.offload.has("logits:diffusion")) == (mode, host_logits)
        pinned = "confidence" in phases
        assert request.force_offload == (offload_diffusion and not pinned), key
        if request.force_offload != offload_diffusion:   # the pinned pair takes the diffusion offload's place
            differ += 1
            name = mode
        residency = with_decision(residency_from_offload(request.offload), decision(name, request.trimul_band))
        rows, sampling, cache = run_keywords(decision(name, request.trimul_band), request, residency)
        got = (rows, {**sampling_keywords(residency), **sampling}, cache)
        assert got == SAMPLING[(mode, request.force_offload, phases, host_logits, name)], key
    # after the trunk, every phase and every phase without the chain: in recompute mode, and in store mode with and
    # without the host logits
    assert differ == 9


def test_only_the_pair_in_ordinary_host_memory_forces_the_diffusion_offload():
    lists = {"none": False, "pair:diffusion": True, "pair:diffusion+confidence": False, EVERY: False,
             "pair:diffusion+confidence,logits:diffusion": False, f"{EVERY},logits:diffusion": False}
    for text, force in lists.items():
        for mode in ("store", "recompute"):
            if mode == "recompute" and "logits" in text:
                continue
            argv = ["--mode", mode, "--offload", text, "--trimul-band", "256"]
            assert request_of(argv).force_offload is force, argv
    assert request_of(["--mode", "auto", "--offload", "pair:diffusion"]).force_offload
    assert request_of(["--mode", "store", "--offload", "pair:diffusion", "--sampler-bands", "on"]).force_offload
    assert not request_of(["--mode", "store", "--offload", "none", "--sampler-bands", "on"]).force_offload


def test_store_mode_with_the_pair_in_the_trunk_still_needs_a_band():
    """One band of triangle multiplication would copy the whole grid to the GPU (``modes.mode_request``)."""
    from src.models.af3.modes import mode_request

    made = parser()
    for argv in (["--mode", "store", "--offload", EVERY], ["--mode", "store", "--offload", EVERY, "--chain", "none"]):
        with pytest.raises(SystemExit) as error:
            mode_request(made.parse_args(argv), made)
        assert error.value.code == 2
        assert mode_request(made.parse_args(argv + ["--trimul-band", "256"]), made).trimul_band == 256
    assert request_of(["--mode", "recompute", "--offload", EVERY]).trimul_band is None
    for argv in (["--mode", "store", "--offload", f"{EVERY},logits:diffusion", "--trimul-band", "256", "--kernels",
                  "reference"], ["--mode", "auto", "--offload", "pair:diffusion+confidence"]):
        with pytest.raises(SystemExit) as error:
            mode_request(made.parse_args(argv), made)
        assert error.value.code == 2, argv
