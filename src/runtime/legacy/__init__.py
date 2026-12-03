"""Legacy StreamFold full-BF16 offload and recompute-mode planners.

Isolated from ResFold's split-precision core (:mod:`src.runtime.resfold`,
:mod:`src.runtime.residual_pair_stream`, :mod:`src.runtime.packed_logits`) so full-BF16
control baselines stay runnable until removed.
"""
