"""The MSA operations: the outer product mean and the MSA attention.

* ``outer_product_mean``: the outer product mean of the MSA, added into the pair grid in place, one
  band of rows at a time. Each band forms the outer products of its own rows only;
* ``msa_attention``: pair-weighted averaging of the MSA. One fused LayerNorm and projection writes the
  per-head pair logits (``attention.project_pair_logits``). The rest runs on the small MSA.

``modules.py`` citations name official AlphaFold 3 at c0f97ed.
"""

from __future__ import annotations

import torch

from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.primitives import layer_norm, linear
from src.ops.attention import project_pair_logits
from src.ops.constants import OUTER_PRODUCT_MEAN_COUNT_FLOOR, OUTER_PRODUCT_MEAN_EPS
from src.ops.weights import MSAAttentionWeights, OuterProductMeanWeights

__all__ = ["MSAAttentionBands", "OuterProductMeanBands", "msa_attention", "outer_product_mean"]


def outer_product_mean(msa_act, msa_mask, pair_act, w: OuterProductMeanWeights, *, band_rows: int,
                       fast_variance: bool, normalization: str):
    """``pair_act += OuterProductMean(msa_act)`` (``modules.py:343-419``), in bands of ``band_rows`` rows.

    ``msa_act`` is ``[S, N, Cm]``, ``msa_mask`` ``[S, N]`` and ``pair_act`` ``[N, N, Cz]``. Official AF3
    computes 128 output rows at a time (``modules.py:408-415``). Each band here forms the outer products
    of its own rows, ``[band, N, c * c]``, never the whole ``[N, N, c * c]``. ``normalization`` names a model's
    convention, with the count ``sum_s mask[s, i] mask[s, j]``:

    * ``"bias_then_divide"``, AF3's: the output projection and its bias, then the division by ``1e-3`` plus the
      count (``modules.py:405-419``);
    * ``"divide_then_bias"``, Boltz-2's: the outer products divided by the count, at least
      ``OUTER_PRODUCT_MEAN_COUNT_FLOOR``, then the output projection and its bias
      (``outer_product_mean.py:90-98`` at v2.2.1).
    """
    opm = OuterProductMeanBands(msa_act, msa_mask, w, dtype=pair_act.dtype, fast_variance=fast_variance,
                                normalization=normalization)
    n = pair_act.shape[0]
    for r0 in range(0, n, band_rows):
        rb = min(band_rows, n - r0)
        opm.add(pair_act[r0:r0 + rb], r0)
    return pair_act


class OuterProductMeanBands:
    """The outer product mean split for a caller that moves the bands itself (``runtime/pair_stream.py``).

    The constructor normalizes and projects the MSA once. :meth:`add` then adds the update of one band of the
    pair's rows into that band, as :func:`outer_product_mean` does for each of its bands.
    """

    def __init__(self, msa_act, msa_mask, w: OuterProductMeanWeights, *, dtype, fast_variance: bool,
                 normalization: str):
        _check_normalization(normalization)
        self.mask = msa_mask.to(dtype)
        x = layer_norm(msa_act, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        self.left = self.mask[..., None] * linear(x, w.left)
        right = self.mask[..., None] * linear(x, w.right)
        num_seq, _, num_left = self.left.shape
        w_out = w.output.to(dtype)
        self.w_out = w_out.reshape(num_left * w_out.shape[1], w_out.shape[2])
        self.b = w.output_bias.to(dtype)
        self.right_flat = right.reshape(num_seq, -1)
        self.normalization = normalization

    def add(self, rows, start: int) -> None:
        """``rows`` ``[R, N, Cz]`` holds the pair's rows from ``start`` on. Adds their update in place."""
        num_seq, n, num_left = self.left.shape
        rb = rows.shape[0]
        # [(i, c), (j, e)] for the band's rows i, then [(i, j), (c, e)] for the output projection.
        outer = self.left[:, start:start + rb].reshape(num_seq, rb * num_left).t() @ self.right_flat
        outer = outer.view(rb, num_left, n, -1).permute(0, 2, 1, 3).reshape(rb * n, -1)
        if self.normalization == "divide_then_bias":
            norm = self.mask[:, start:start + rb].t() @ self.mask
            outer = outer / norm.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR).reshape(rb * n, 1)
            del norm
            rows += (outer @ self.w_out + self.b).view(rb, n, -1)
            return
        out = (outer @ self.w_out + self.b).view(rb, n, -1)
        del outer
        norm = self.mask[:, start:start + rb].t() @ self.mask
        rows += out / (OUTER_PRODUCT_MEAN_EPS + norm[..., None])


def _check_normalization(normalization: str):
    if normalization not in ("bias_then_divide", "divide_then_bias"):
        raise NotImplementedError("the outer product mean normalization is AF3's (normalization='bias_then_divide') "
                                  f"or Boltz-2's (normalization='divide_then_bias'), got {normalization!r}")


def _check_mask_mode(mask_mode: str, pair_mask):
    if mask_mode not in ("max_additive", "pair_additive"):
        raise NotImplementedError("the MSA key mask is AF3's (mask_mode='max_additive') or OpenFold3's "
                                  f"(mask_mode='pair_additive'), got {mask_mode!r}")
    if (mask_mode == "pair_additive") != (pair_mask is not None):
        raise ValueError(f"mask_mode={mask_mode!r} reads pair_mask only with 'pair_additive', and then needs it")


def msa_attention(msa_act, msa_mask, pair_act, w: MSAAttentionWeights, *, backend: str, fast_variance: bool,
                  mask_mode: str, pair_logits=None, pair_mask=None):
    """The update of ``MSAAttention`` (``modules.py:96-137``): pair-weighted averaging of the MSA.

    ``msa_act`` is ``[S, N, Cm]``, ``msa_mask`` ``[S, N]`` and ``pair_act`` ``[N, N, Cz]``. Returns the
    update ``[S, N, Cm]``. The attention weights come from the pair only. The reference normalizes the
    whole pair grid in float32 first. Here one kernel writes the ``[H, N, N]`` logits directly. The rest
    is the reference computation. ``mask_mode`` names a model's key mask, both additive ``-1e9``:

    * ``"max_additive"``, AF3's: a key is masked only when every MSA row masks it, through ``max(mask, axis=0)``;
    * ``"pair_additive"``, OpenFold3's: key ``j`` of query ``i`` is masked by ``pair_mask[i, j]``, the token pair
      mask ``[N, N]`` (``msa.py:566-591`` and ``msa_module.py:198`` at v0.5.0). ``msa_mask`` then masks nothing.

    ``pair_logits`` takes the ``[H, N, N]`` logits already projected from the pair, for example band by band
    from host memory (``runtime/pair_stream.py``). ``pair_act`` is then not read.
    """
    _check_mask_mode(mask_mode, pair_mask)
    x = layer_norm(msa_act, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
    logits = pair_logits
    if logits is None:
        logits = project_pair_logits(pair_act, w.pair_logits, backend=backend, fast_variance=fast_variance)
    if mask_mode == "max_additive":
        logits = logits + ADDITIVE_MASK_VALUE * (msa_mask.to(logits.dtype).amax(dim=0) - 1.0)
    else:
        logits = logits + ADDITIVE_MASK_VALUE * (pair_mask.to(logits.dtype) - 1.0)
    weights = torch.softmax(logits, dim=-1)
    v = linear(x, w.v)
    v_avg = torch.einsum("hqk,bkhc->bqhc", weights, v)
    v_avg = v_avg.reshape(*v_avg.shape[:-2], -1)
    v_avg = v_avg * torch.sigmoid(linear(x, w.gate))
    return linear(v_avg, w.output)


class MSAAttentionBands:
    """Apply MSA pair-weighted averaging band by band without storing ``[H, N, N]`` logits."""

    def __init__(
        self,
        msa_act: torch.Tensor,
        msa_mask: torch.Tensor,
        pair_mask: torch.Tensor | None,
        w,
        *,
        fast_variance: bool,
        mask_mode: str,
    ) -> None:
        _check_mask_mode(mask_mode, pair_mask)
        self._x = layer_norm(msa_act, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        self._v = linear(self._x, w.v)
        self._msa_mask = msa_mask
        self._pair_mask = pair_mask
        self._w = w
        self._mask_mode = mask_mode
        self._key_bias: torch.Tensor | None = None
        self._v_avg: torch.Tensor | None = None

    def add(self, start: int, stop: int, pair_logits_band: torch.Tensor) -> None:
        """Accumulate one query row band of pair logits into ``v_avg``."""
        if stop <= start:
            return
        if self._mask_mode == "max_additive":
            if self._key_bias is None or self._key_bias.dtype != pair_logits_band.dtype:
                self._key_bias = ADDITIVE_MASK_VALUE * (
                    self._msa_mask.to(pair_logits_band.dtype).amax(dim=0) - 1.0
                )
            logits = pair_logits_band + self._key_bias
        else:
            logits = pair_logits_band + ADDITIVE_MASK_VALUE * (
                self._pair_mask[start:stop, :].to(pair_logits_band.dtype) - 1.0  # type: ignore[index]
            )
        weights = torch.softmax(logits, dim=-1)
        chunk = torch.einsum("hqk,bkhc->bqhc", weights, self._v)
        if self._v_avg is None:
            b = self._x.shape[0]
            q = self._x.shape[1]
            _, _, h, c = self._v.shape
            self._v_avg = torch.empty((b, q, h, c), device=chunk.device, dtype=chunk.dtype)
        self._v_avg[:, start:stop, :, :] = chunk

    def finish(self) -> torch.Tensor:
        """Apply MSA attention gate and output linear projection."""
        if self._v_avg is None:
            b = self._x.shape[0]
            q = self._x.shape[1]
            _, _, h, c = self._v.shape
            v_avg = self._v.new_zeros((b, q, h, c))
        else:
            v_avg = self._v_avg
        v_avg = v_avg.reshape(*v_avg.shape[:-2], -1)
        v_avg = v_avg * torch.sigmoid(linear(self._x, self._w.gate))
        return linear(v_avg, self._w.output)
