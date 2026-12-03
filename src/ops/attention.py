"""Per-head pair logits and attention with a pair bias, on the flash kernel.

* ``project_pair_logits``: one fused LayerNorm and projection writes the per-head logits ``[H, N, N]``
  of the pair grid directly, so no normalized copy of the grid exists;
* ``project_pair_bias``: a per-head bias from an already normalized pair grid, or from a band of its
  rows, on the fixed-tile projection of ``kernels.projection``. A band of a multiple of 64 rows gets the
  bits of the same rows of the whole grid's bias;
* ``pair_bias_attention``: the single track's self-attention, biased by the pair logits. Fused
  projections surround the flash kernel, and the update is added into the single track in place;
* ``flash_self_attention``: an attention core on ``[..., T, H, D]`` with pair logits and a key mask.
  The flash kernel never stores the ``[H, T, T]`` logits. It can also run one band of query rows at a
  time, each band with its own rows of the bias, so the whole bias never exists.

``diffusion_transformer.py`` citations name official AlphaFold 3 at c0f97ed.
"""

from __future__ import annotations

import torch

from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.flash_attention import flash_attention
from src.kernels.fused_linear import gated_projection, layer_norm_linear
from src.kernels.packed_bias_attention import PackedBlockBias, packed_bias_attention
from src.kernels.projection import fixed_tile_projection
from src.ops.weights import PairBiasAttentionWeights, PairLogitsWeights

__all__ = [
    "PairBiasAttentionBands",
    "flash_self_attention",
    "pair_bias_attention",
    "project_pair_bias",
    "project_pair_logits",
]


def _check_mask_mode(mask_mode: str):
    if mask_mode != "additive":
        raise NotImplementedError("only AF3's additive 1e9 key mask of self_attention is implemented "
                                  f"(mask_mode='additive'), got {mask_mode!r}")


def project_pair_logits(act, w: PairLogitsWeights, *, backend: str, fast_variance: bool, out=None):
    """``LayerNorm(act) @ projection`` as ``[H, N, N]``, from the pair grid ``act`` ``[N, N, C]``.

    ``act`` may also be a band of rows ``[R, N, C]``, and ``out`` a ``[H, R, N]`` view to write, for example
    those rows of the whole grid's logits. The kernel acts on each token pair on its own."""
    if out is None:
        out = torch.empty((w.projection.shape[1], act.shape[0], act.shape[1]), device=act.device, dtype=act.dtype)
    layer_norm_linear(act, w.norm_scale, w.norm_offset, w.projection, out=out.permute(1, 2, 0),
                      fast_variance=fast_variance, backend=backend)
    return out


def project_pair_bias(act, projection, *, backend: str, out=None):
    """``act @ projection`` on the fixed-tile projection, from pair rows that are already normalized.

    ``act`` is ``[R, N, C]`` float32 or BF16: the whole pair grid, or a band of its rows. ``projection`` is
    ``[C, P]``. Without ``out`` the result is the per-head bias ``[P, R, N]`` in the dtype of ``act``, which the
    flash kernel reads. The product converts a BF16 ``act`` to float32 and rounds each sum to BF16.
    ``out`` may be any strided view of shape ``[R, N, P]`` instead, for example ``[N, N, blocks * heads]``.
    Float32 products run in TF32 when the global float32 matmul precision allows it, the rule of the flash
    kernel (:func:`_tf32_allowed`). The Triton backend gives a band of a multiple of 64 rows the bits of the
    same rows of the whole grid's bias, and one block of 16 columns the bits of those columns of a wider
    projection (``kernels/projection.py``).
    """
    if act.ndim != 3:
        raise ValueError(f"act must be [R, N, C], got {tuple(act.shape)}")
    if out is None:
        bias = torch.empty((projection.shape[1], act.shape[0], act.shape[1]), device=act.device, dtype=act.dtype)
        fixed_tile_projection(act, projection, out=bias.permute(1, 2, 0), backend=backend,
                              allow_tf32=_tf32_allowed())
        return bias
    return fixed_tile_projection(act, projection, out=out, backend=backend, allow_tf32=_tf32_allowed())


def pair_bias_attention(single, seq_mask, pair_logits, w: PairBiasAttentionWeights, *, backend: str,
                        fast_variance: bool, mask_mode: str):
    """``single += self_attention(single)`` without conditioning (``diffusion_transformer.py:129-186``).

    ``single`` is ``[N, C]`` and ``pair_logits`` ``[H, N, N]``. ``mask_mode="additive"``, AF3's
    convention and the only one implemented, adds ``-1e9`` to the logits of masked keys.
    """
    _check_mask_mode(mask_mode)
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(single.dtype).contiguous()
    # Only q has a bias. Adding zero to the others leaves their rounding unchanged.
    b = w.q_bias.to(single.dtype)
    b = torch.cat([b, b.new_zeros(3 * hd)])
    proj = layer_norm_linear(single, w.norm_scale, w.norm_offset, w_qkvg, bias=b, fast_variance=fast_variance,
                             backend=backend)
    q, k, v, gate = proj.split(hd, dim=-1)
    by_head = lambda t: t.unflatten(-1, (heads, dim)).permute(1, 0, 2)[None]  # noqa: E731
    out = torch.empty((single.shape[0], hd), device=single.device, dtype=single.dtype)
    flash_attention(by_head(q), by_head(k), by_head(v), bias=pair_logits[None],
                    key_mask=seq_mask.to(torch.bool)[None], mask_mode="additive",
                    mask_value=ADDITIVE_MASK_VALUE, backend=backend, out=by_head(out))
    return gated_projection(out, gate, w.output, residual=single, out=single, backend=backend)


class PairBiasAttentionBands:
    """Apply pair-biased single attention band by band without storing ``[H, N, N]`` logits."""

    def __init__(
        self,
        single: torch.Tensor,
        seq_mask: torch.Tensor,
        w: PairBiasAttentionWeights,
        *,
        backend: str,
        fast_variance: bool,
        mask_mode: str,
    ) -> None:
        _check_mask_mode(mask_mode)
        heads = w.num_heads
        hd = w.q.shape[1]
        dim = hd // heads
        w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(single.dtype).contiguous()
        # Only q has a bias. Adding zero to the others leaves their rounding unchanged.
        b = w.q_bias.to(single.dtype)
        b = torch.cat([b, b.new_zeros(3 * hd)])
        proj = layer_norm_linear(
            single, w.norm_scale, w.norm_offset, w_qkvg, bias=b, fast_variance=fast_variance, backend=backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        by_head = lambda t: t.unflatten(-1, (heads, dim)).permute(1, 0, 2)[None]  # noqa: E731
        self._single = single
        self._q = by_head(q)
        self._k = by_head(k)
        self._v = by_head(v)
        self._gate = gate
        self._key_mask = seq_mask.to(torch.bool)[None]
        self._out = torch.empty((single.shape[0], hd), device=single.device, dtype=single.dtype)
        self._out_by_head = by_head(self._out)
        self._w_output = w.output
        self._backend = backend

    def add(self, start: int, stop: int, pair_logits_band: torch.Tensor) -> None:
        """Accumulate one query row band of pair logits into the output buffer."""
        if stop <= start:
            return
        flash_attention(
            self._q[:, :, start:stop, :],
            self._k,
            self._v,
            bias=pair_logits_band[None],
            key_mask=self._key_mask,
            mask_mode="additive",
            mask_value=ADDITIVE_MASK_VALUE,
            backend=self._backend,
            out=self._out_by_head[:, :, start:stop, :],
        )

    def finish(self) -> torch.Tensor:
        """Apply output gating and residual connection to ``single``."""
        return gated_projection(
            self._out, self._gate, self._w_output, residual=self._single, out=self._single, backend=self._backend
        )


def _tf32_allowed() -> bool:
    try:
        return torch.get_float32_matmul_precision() != "highest"
    except RuntimeError:  # the two PyTorch precision APIs set to a contradiction
        return False


def flash_self_attention(q, k, v, mask, pair_logits, backend: str, *, mask_mode: str, bias_rows=None,
                         query_band_rows: int | None = None):
    """The attention core of AF3's ``self_attention`` on ``[..., T, H, D]`` through the flash kernel.

    The additive ``1e9`` mask and the pair logits enter as in the reference computation of
    ``self_attention`` (``diffusion_transformer.py:129-186``). Softmax weights stay in float32, as the
    reference keeps them for float32 inputs. ``q``, ``k`` and ``v`` must share head width ``D``.
    Returns ``[..., T, H * D]``. ``mask_mode="additive"`` is the only mask implemented. Pair logits in BF16 enter
    as their float32 values: both backends convert them as they add them, so no float32 copy of the bias exists.

    ``bias_rows`` with ``query_band_rows`` replaces ``pair_logits``: the queries run in bands of
    ``query_band_rows`` rows against all keys, and ``bias_rows(rows)`` builds the ``[H, len(rows), T]``
    logits of one band, a ``slice`` of the query rows, just before its flash call. So only one band of the
    bias exists at a time.

    Bits on the Triton backend. Each program of the flash kernel owns one block of ``QUERY_BLOCK_ROWS``
    (64) queries and reads every key (``kernels/flash_attention.py``). Let ``query_band_rows`` be a
    multiple of that block and ``T`` a multiple of 16. Then each program of a band holds the same query
    rows, at the same places in its block, as a program of one call. No other kernel variant compiles
    (``kernels/flash_attention.py:15-17``). So a band's rows get the bits of the same rows of one call
    when the band's bias has the same values. Other band sizes can change the last bits. With IEEE
    float32 products, bands of 48 rows did on an H100 and an RTX 4090 (2026-09-29). The cause is not
    known. TF32 products kept the bits with bands of 48 rows on both GPUs (``tests/core/kernels/test_projection.py``).
    """
    _check_mask_mode(mask_mode)
    if (bias_rows is None) != (query_band_rows is None):
        raise ValueError("bias_rows and query_band_rows go together")
    if bias_rows is not None and pair_logits is not None:
        raise ValueError("give pair_logits or bias_rows, not both")
    if query_band_rows is not None and query_band_rows < 1:
        raise ValueError("query_band_rows must be positive")
    lead, tokens, heads = q.shape[:-3], q.shape[-3], q.shape[-2]
    dtype = v.dtype
    to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
    if isinstance(pair_logits, PackedBlockBias):
        qh, kh, vh = to_bhtd(q), to_bhtd(k), to_bhtd(v.to(q.dtype))
        batch = qh.shape[0]
        out = torch.empty((batch, tokens, heads, vh.shape[-1]), device=q.device, dtype=q.dtype)
        key_mask = (mask != 0).reshape(-1, tokens).expand(batch, tokens)
        # Keep rows=1 for packed diffusion bias (avoids register spilling on Blackwell and works for FP32 & BF16).
        packed_bias_attention(qh, kh, vh, pair_logits, key_mask=key_mask, mask_mode=mask_mode, scale=1.0,
                              mask_value=ADDITIVE_MASK_VALUE, allow_tf32=_tf32_allowed(), rows=1, backend=backend,
                              out=out.permute(0, 2, 1, 3))
        return out.reshape(*lead, tokens, heads * vh.shape[-1]).to(dtype)
    v = v.float()
    qh, kh, vh = to_bhtd(q), to_bhtd(k), to_bhtd(v)
    batch = qh.shape[0]
    out = torch.empty((batch, tokens, heads, vh.shape[-1]), device=q.device, dtype=torch.float32)
    key_mask = (mask != 0).reshape(-1, tokens).expand(batch, tokens)
    if bias_rows is None:
        bias = None if pair_logits is None else pair_logits[None].expand(batch, heads, tokens, tokens)
        flash_attention(qh, kh, vh, bias=bias, key_mask=key_mask, scale=1.0, mask_mode="additive",
                        mask_value=ADDITIVE_MASK_VALUE, backend=backend, out=out.permute(0, 2, 1, 3),
                        allow_tf32=_tf32_allowed())
        return out.reshape(*lead, tokens, heads * vh.shape[-1]).to(dtype)
    out_bhtd = out.permute(0, 2, 1, 3)
    allow_tf32 = _tf32_allowed()
    for r0 in range(0, tokens, query_band_rows):
        rows = slice(r0, min(r0 + query_band_rows, tokens))
        count = rows.stop - rows.start
        bias = bias_rows(rows)
        if tuple(bias.shape) != (heads, count, tokens):
            raise ValueError(f"bias_rows gave {tuple(bias.shape)} for {count} rows, not {(heads, count, tokens)}")
        flash_attention(qh[:, :, rows], kh, vh, bias=bias[None].expand(batch, heads, count, tokens),
                        key_mask=key_mask, scale=1.0, mask_mode="additive", mask_value=ADDITIVE_MASK_VALUE,
                        backend=backend, out=out_bhtd[:, :, rows], allow_tf32=allow_tf32)
        del bias
    return out.reshape(*lead, tokens, heads * vh.shape[-1]).to(dtype)
