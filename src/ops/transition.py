"""The transition, added into the activations in place: LayerNorm, swish GLU and output projection.

One fused kernel (``kernels.fused_transition``) computes the whole block and never stores the expanded
hidden tensor. ``modules.py`` citations name official AlphaFold 3 at c0f97ed.
"""

from __future__ import annotations

from src.kernels.fused_transition import fused_transition
from src.ops.constants import (
    INPLACE_TRANSITION_BLOCK_I,
    INPLACE_TRANSITION_BLOCK_M,
    MASKED_TRANSITION_BAND_ROWS,
)
from src.ops.weights import TransitionWeights

__all__ = ["transition"]


def transition(act, w: TransitionWeights, *, backend: str, fast_variance: bool, update_mask, band_rows: int | None):
    """``act += Transition(act)`` (AF3's ``TransitionBlock``, ``modules.py:50-93``), written into ``act``.

    ``act`` is ``[..., C]`` and must be contiguous. ``update_mask`` names a model's convention:

    * ``None``, AF3's: the whole update is added, by the kernel itself;
    * a mask of ``act``'s rows, ``act.shape[:-1]``, OpenFold3's: each row's update is multiplied by its mask
      before the add (OpenFold3 v0.5.0, ``openfold3/core/model/layers/transition.py:267-276``). The kernel
      computes the update of ``MASKED_TRANSITION_BAND_ROWS`` rows at a time without the residual, and the band
      then adds ``update * mask``, so only one band's update exists at a time.

    ``band_rows`` is ``None`` for one in-place call, as AF3 and OpenFold3 run it. An int runs one in-place call per
    band of ``band_rows`` rows of ``act``'s first axis, so the kernel's temporaries exist for one band at a time,
    as OpenDDE's 384-channel transitions need. It takes no ``update_mask``. A band of another row count can
    compile another kernel variant, so the bands promise no bit identity with one call.
    """
    if band_rows is not None:
        if update_mask is not None:
            raise NotImplementedError("the masked transition bands its rows by MASKED_TRANSITION_BAND_ROWS and "
                                      "takes no band_rows")
        if band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {band_rows}")
        if not act.is_contiguous():
            raise ValueError("the transition updates act in place and needs a contiguous act")
        for r0 in range(0, act.shape[0], band_rows):
            fused_transition(act[r0:r0 + band_rows], w.norm_scale, w.norm_offset, w.glu, w.output,
                             fast_variance=fast_variance, backend=backend, residual=True,
                             block_m=INPLACE_TRANSITION_BLOCK_M, block_i=INPLACE_TRANSITION_BLOCK_I, activation="swish")
        return act
    if update_mask is None:
        return fused_transition(act, w.norm_scale, w.norm_offset, w.glu, w.output, fast_variance=fast_variance,
                                backend=backend, residual=True, block_m=INPLACE_TRANSITION_BLOCK_M,
                                block_i=INPLACE_TRANSITION_BLOCK_I, activation="swish")
    if tuple(update_mask.shape) != tuple(act.shape[:-1]):
        raise ValueError(f"update_mask must be {tuple(act.shape[:-1])}, the rows of act, "
                         f"got {tuple(update_mask.shape)}")
    if not act.is_contiguous():
        raise ValueError("the transition updates act in place and needs a contiguous act")
    rows = act.view(-1, act.shape[-1])
    keep = update_mask.reshape(-1, 1)
    for r0 in range(0, rows.shape[0], MASKED_TRANSITION_BAND_ROWS):
        band = rows[r0:r0 + MASKED_TRANSITION_BAND_ROWS]
        update = fused_transition(band, w.norm_scale, w.norm_offset, w.glu, w.output, fast_variance=fast_variance,
                                  backend=backend, residual=False, block_m=INPLACE_TRANSITION_BLOCK_M,
                                  block_i=INPLACE_TRANSITION_BLOCK_I, activation="swish")
        band += update * keep[r0:r0 + MASKED_TRANSITION_BAND_ROWS].to(update.dtype)
        del update
    return act
