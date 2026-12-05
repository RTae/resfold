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

__all__ = [
    "MSA_SEQ_CHUNK_ELEMENTS",
    "MSAAttentionBands",
    "OuterProductMeanBands",
    "msa_attention",
    "outer_product_mean",
    "resolve_seq_chunk",
]

# Cap (S_chunk * N) per MSA chunk at 2M positions (~1 GiB per 256-channel BF16 buffer).
# Small MSAs (S <= 1024, N <= 2048) stay single-chunk so existing parity/bit-identity paths are unchanged.
MSA_SEQ_CHUNK_ELEMENTS = 2 * 1024 * 1024
# Materialize OPM left/right projections once when they fit within 4 GiB (e.g. N <= 4k, S = 8192);
# above that, stream S-chunks inside add() to stay bounded through N = 32k.
_OPM_CACHE_MAX_BYTES = 4 * 1024**3


def resolve_seq_chunk(num_seq: int, n: int, seq_chunk: int | None = None) -> int:
    """Return the sequence-row chunk size for an ``[num_seq, n, ...]`` MSA tensor."""
    if seq_chunk is not None:
        if isinstance(seq_chunk, bool) or not isinstance(seq_chunk, int) or seq_chunk < 1:
            raise ValueError(f"seq_chunk must be a positive integer, got {seq_chunk!r}")
        return max(1, min(num_seq, seq_chunk))
    if num_seq <= 0:
        return 1
    return max(1, min(num_seq, MSA_SEQ_CHUNK_ELEMENTS // max(1, n)))


def outer_product_mean(msa_act, msa_mask, pair_act, w: OuterProductMeanWeights, *, band_rows: int,
                       fast_variance: bool, normalization: str, seq_chunk: int | None = None):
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
                                normalization=normalization, seq_chunk=seq_chunk)
    n = pair_act.shape[0]
    for r0 in range(0, n, band_rows):
        rb = min(band_rows, n - r0)
        opm.add(pair_act[r0:r0 + rb], r0)
    return pair_act


class OuterProductMeanBands:
    """The outer product mean split for a caller that moves the bands itself (``runtime/pair_stream.py``).

    When the projected ``left`` and ``right`` tensors fit within ``_OPM_CACHE_MAX_BYTES``, the constructor
    normalizes and projects the MSA once (chunked over ``S`` when large so full ``layer_norm(msa_act)`` is
    never materialized). For larger ``(S, N)`` or an explicit ``seq_chunk``, :meth:`add` streams chunks of
    sequence rows and accumulates each band's outer product and mask count in float32.
    """

    def __init__(self, msa_act, msa_mask, w: OuterProductMeanWeights, *, dtype, fast_variance: bool,
                 normalization: str, seq_chunk: int | None = None):
        _check_normalization(normalization)
        num_seq, n = msa_act.shape[:2]
        num_left = int(w.left.shape[1])
        num_right = int(w.right.shape[1])
        proj_dtype = torch.promote_types(dtype, msa_act.dtype)
        elem_bytes = torch.empty(0, dtype=proj_dtype).element_size()
        chunk = resolve_seq_chunk(num_seq, n, seq_chunk)
        self.mask = msa_mask.to(dtype)
        w_out = w.output.to(dtype)
        self.w_out = w_out.reshape(num_left * w_out.shape[1], w_out.shape[2])
        self.b = w.output_bias.to(dtype)
        self.normalization = normalization
        self._dtype = dtype
        self._num_seq = num_seq
        self._n = n
        self._num_left = num_left
        self._num_right = num_right

        materialized_bytes = num_seq * n * (num_left + num_right) * elem_bytes
        self._streaming = (seq_chunk is not None and chunk < num_seq) or materialized_bytes > _OPM_CACHE_MAX_BYTES
        if self._streaming:
            self._msa_act = msa_act
            self._w = w
            self._fast_variance = fast_variance
            self._chunk = chunk
            self.left = None
            self.right_flat = None
            return

        if chunk >= num_seq:
            x = layer_norm(msa_act, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
            self.left = self.mask[..., None] * linear(x, w.left)
            right = self.mask[..., None] * linear(x, w.right)
            del x
            self.right_flat = right.reshape(num_seq, -1)
        else:
            self.left = torch.empty((num_seq, n, num_left), dtype=proj_dtype, device=msa_act.device)
            right = torch.empty((num_seq, n, num_right), dtype=proj_dtype, device=msa_act.device)
            for s0 in range(0, num_seq, chunk):
                s1 = min(s0 + chunk, num_seq)
                x = layer_norm(msa_act[s0:s1], w.norm_scale, w.norm_offset, fast_variance=fast_variance)
                m_c = self.mask[s0:s1, :, None]
                self.left[s0:s1] = m_c * linear(x, w.left)
                right[s0:s1] = m_c * linear(x, w.right)
                del x
            self.right_flat = right.reshape(num_seq, -1)

    def add(self, rows, start: int) -> None:
        """``rows`` ``[R, N, Cz]`` holds the pair's rows from ``start`` on. Adds their update in place."""
        rb = rows.shape[0]
        if self._streaming:
            num_seq, n, num_left, num_right = self._num_seq, self._n, self._num_left, self._num_right
            outer_acc = torch.zeros((rb * num_left, n * num_right), dtype=torch.float32, device=rows.device)
            norm_acc = torch.zeros((rb, n), dtype=torch.float32, device=rows.device)
            for s0 in range(0, num_seq, self._chunk):
                s1 = min(s0 + self._chunk, num_seq)
                sc = s1 - s0
                m_c = self.mask[s0:s1]
                x_c = layer_norm(self._msa_act[s0:s1], self._w.norm_scale, self._w.norm_offset,
                                 fast_variance=self._fast_variance)
                left_c = m_c[:, start:start + rb, None] * linear(x_c[:, start:start + rb], self._w.left)
                right_c = m_c[..., None] * linear(x_c, self._w.right)
                del x_c
                outer_acc.add_(left_c.reshape(sc, rb * num_left).t() @ right_c.reshape(sc, -1))
                del left_c, right_c
                norm_acc.add_(m_c[:, start:start + rb].t() @ m_c)
            outer = outer_acc.to(self._dtype)
            del outer_acc
            outer = outer.view(rb, num_left, n, num_right).permute(0, 2, 1, 3).reshape(rb * n, -1)
            norm = norm_acc.to(self._dtype)
            del norm_acc
            if self.normalization == "divide_then_bias":
                outer = outer / norm.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR).reshape(rb * n, 1)
                del norm
                rows += (outer @ self.w_out + self.b).view(rb, n, -1)
                return
            out = (outer @ self.w_out + self.b).view(rb, n, -1)
            del outer
            rows += out / (OUTER_PRODUCT_MEAN_EPS + norm[..., None])
            return

        num_seq, n, num_left = self.left.shape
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
                  mask_mode: str, pair_logits=None, pair_mask=None, seq_chunk: int | None = None,
                  inplace: bool = False):
    """The update of ``MSAAttention`` (``modules.py:96-137``): pair-weighted averaging of the MSA.

    ``msa_act`` is ``[S, N, Cm]``, ``msa_mask`` ``[S, N]`` and ``pair_act`` ``[N, N, Cz]``. Returns the
    update ``[S, N, Cm]``, or updates and returns ``msa_act`` in place when ``inplace=True`` (computing
    ``msa_act += update`` without holding a second full ``[S, N, Cm]`` buffer). The attention weights come
    from the pair only and are shared across all MSA rows, so chunking along ``S`` computes exact per-row
    results with bounded temporary memory. ``mask_mode`` names a model's key mask, both additive ``-1e9``:

    * ``"max_additive"``, AF3's: a key is masked only when every MSA row masks it, through ``max(mask, axis=0)``;
    * ``"pair_additive"``, OpenFold3's: key ``j`` of query ``i`` is masked by ``pair_mask[i, j]``, the token pair
      mask ``[N, N]`` (``msa.py:566-591`` and ``msa_module.py:198`` at v0.5.0). ``msa_mask`` then masks nothing.

    ``pair_logits`` takes the ``[H, N, N]`` logits already projected from the pair, for example band by band
    from host memory (``runtime/pair_stream.py``). ``pair_act`` is then not read.
    """
    _check_mask_mode(mask_mode, pair_mask)
    s, n = msa_act.shape[:2]
    chunk = resolve_seq_chunk(s, n, seq_chunk)
    logits = pair_logits
    if logits is None:
        logits = project_pair_logits(pair_act, w.pair_logits, backend=backend, fast_variance=fast_variance)
    if mask_mode == "max_additive":
        logits = logits + ADDITIVE_MASK_VALUE * (msa_mask.to(logits.dtype).amax(dim=0) - 1.0)
    else:
        logits = logits + ADDITIVE_MASK_VALUE * (pair_mask.to(logits.dtype) - 1.0)
    weights = torch.softmax(logits, dim=-1)
    del logits
    if chunk >= s and not inplace:
        x = layer_norm(msa_act, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        v = linear(x, w.v)
        v_avg = torch.einsum("hqk,bkhc->bqhc", weights, v)
        v_avg = v_avg.reshape(*v_avg.shape[:-2], -1)
        v_avg = v_avg * torch.sigmoid(linear(x, w.gate))
        return linear(v_avg, w.output)
    out = msa_act if inplace else None
    for s0 in range(0, s, chunk):
        s1 = min(s0 + chunk, s)
        x = layer_norm(msa_act[s0:s1], w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        v = linear(x, w.v)
        v_avg = torch.einsum("hqk,bkhc->bqhc", weights, v)
        del v
        v_avg = v_avg.reshape(*v_avg.shape[:-2], -1)
        v_avg = v_avg * torch.sigmoid(linear(x, w.gate))
        del x
        upd = linear(v_avg, w.output)
        del v_avg
        if inplace:
            msa_act[s0:s1].add_(upd)
        else:
            if out is None:
                out = torch.empty((s, n, upd.shape[-1]), device=upd.device, dtype=upd.dtype)
            out[s0:s1] = upd
        del upd
    return msa_act if inplace else (out if out is not None else torch.zeros_like(msa_act))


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
        seq_chunk: int | None = None,
    ) -> None:
        _check_mask_mode(mask_mode, pair_mask)
        s, n = msa_act.shape[:2]
        chunk = resolve_seq_chunk(s, n, seq_chunk)
        self._msa_mask = msa_mask
        self._pair_mask = pair_mask
        self._w = w
        self._mask_mode = mask_mode
        self._fast_variance = fast_variance
        self._key_bias: torch.Tensor | None = None
        self._chunked = chunk < s
        if self._chunked:
            self._msa_act = msa_act
            self._chunk = chunk
            self._out: torch.Tensor | None = None
            self._x = None
            self._v = None
            self._v_avg = None
        else:
            self._msa_act = msa_act
            self._chunk = s
            self._out = None
            self._x = layer_norm(msa_act, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
            self._v = linear(self._x, w.v)
            self._v_avg: torch.Tensor | None = None

    def add(self, start: int, stop: int, pair_logits_band: torch.Tensor) -> None:
        """Accumulate one query row band of pair logits into the output (or ``v_avg`` when unchunked)."""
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
        del logits
        if self._chunked:
            s, n = self._msa_act.shape[:2]
            for s0 in range(0, s, self._chunk):
                s1 = min(s0 + self._chunk, s)
                x_c = layer_norm(
                    self._msa_act[s0:s1], self._w.norm_scale, self._w.norm_offset, fast_variance=self._fast_variance
                )
                v_c = linear(x_c, self._w.v)
                v_avg_c = torch.einsum("hqk,bkhc->bqhc", weights, v_c)
                del v_c
                v_avg_c = v_avg_c.reshape(*v_avg_c.shape[:-2], -1)
                v_avg_c = v_avg_c * torch.sigmoid(linear(x_c[:, start:stop], self._w.gate))
                del x_c
                upd = linear(v_avg_c, self._w.output)
                del v_avg_c
                if self._out is None:
                    self._out = torch.empty((s, n, upd.shape[-1]), device=upd.device, dtype=upd.dtype)
                self._out[s0:s1, start:stop] = upd
                del upd
            return
        chunk = torch.einsum("hqk,bkhc->bqhc", weights, self._v)
        if self._v_avg is None:
            b = self._x.shape[0]
            q = self._x.shape[1]
            _, _, h, c = self._v.shape
            self._v_avg = torch.empty((b, q, h, c), device=chunk.device, dtype=chunk.dtype)
        self._v_avg[:, start:stop, :, :] = chunk

    def finish(self) -> torch.Tensor:
        """Return the completed MSA attention update."""
        if self._chunked:
            if self._out is None:
                return torch.zeros_like(self._msa_act)
            out = self._out
            self._out = None
            return out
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
