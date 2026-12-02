"""Triangle multiplication and triangle attention on the pair grid, in bands, updated in place.

* triangle multiplication: the kernels of ``kernels.triangle_multiplication``. With ``band_rows`` one
  operand covers the grid, and the other, the contraction and the update stream in bands;
* triangle attention, in bands of rows or columns: a fused LayerNorm and projection writes q, k, v and
  the gate for one band, the flash kernel reads them in place, and a fused gate, output projection and
  residual adds the band's update into the pair grid. The pair bias ``[H, N, N]`` is shared by every
  row, so it is never repeated per row.

A band's update depends only on that band of the grid, and the shared pair bias is computed before the
first band, so the in-place order is exact. ``modules.py`` citations name official AlphaFold 3 at c0f97ed.
"""

from __future__ import annotations

import torch

from src.kernels import triattn_sm90 as sm90
from src.kernels import triattn_sm90_mp as sm90_mp
from src.kernels.constants import (
    TRIANGLE_ATTENTION_BATCH_GROUP,
    TRIANGLE_ATTENTION_TILE,
    TRIANGLE_ATTENTION_TILES,
)
from src.kernels.flash_attention import flash_attention
from src.kernels.fused_linear import gated_projection, layer_norm_linear
from src.kernels.triangle_multiplication import triangle_multiplication as tri_mul_kernel
from src.ops.weights import TriangleAttentionWeights, TriangleMultiplicationWeights

__all__ = ["TriangleAttentionBands", "attention_batch_group", "attention_sm90_mp", "attention_tile",
           "attention_tile_keywords", "triangle_attention", "triangle_multiplication"]

# The first switch of triangle attention's launch, read once for each operation call. A whole number G, the default, runs
# the flash kernel's grouped order, groups of G batch entries, with one row-major uint8 copy of the key mask for each
# call. None runs today's order, with the launch's uint8 copy of each band's key mask. One value selects both, so a run
# takes no mix. Neither changes a value: the order only decides which program computes which tile
# (src/kernels/_flash_triton.py:21-47), and the mask is boolean before the cast. Only this operation reads the switch:
# the diffusion attention and the single attention keep today's order (src/ops/attention.py:90,144,156).
attention_batch_group = TRIANGLE_ATTENTION_BATCH_GROUP
# The second switch, the flash tile of triangle attention: a name of TRIANGLE_ATTENTION_TILES, read with the first. The
# default, TRIANGLE_ATTENTION_TILE, passes the flash kernel no tile, so its call keeps today's keywords. Another tile
# passes its keywords: its pipeline stages and warps, and for gate 39's variants its query block and the rows of one
# program (src/kernels/_flash_triton.py, _flash_fwd_rows). No rule promises that it keeps the bits. Only this operation
# reads the switch: the diffusion attention and the single attention keep the default tile.
attention_tile = TRIANGLE_ATTENTION_TILE
# Opt-in Hopper SM90 mixed-precision CuTe DSL triangle-attention kernel preset name (or config dict). None keeps the
# default flash_attention path untouched. Applies to head_dim == 32 BF16 AF3 calls; smaller template heads stay on flash.
attention_sm90_mp: str | dict | None = None


def _resolve_sm90_mp(spec, *, dtype, dim: int, backend: str, mask_mode: str, bias_from_untransposed: bool):
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec not in sm90_mp.SM90_MP_PRESETS:
            raise ValueError(
                f"unknown attention_sm90_mp preset {spec!r}; choose from {', '.join(sm90_mp.SM90_MP_PRESETS)}"
            )
        cfg = dict(sm90_mp.SM90_MP_PRESETS[spec])
    elif isinstance(spec, dict):
        cfg = dict(spec)
    else:
        raise TypeError(f"attention_sm90_mp must be None, preset name, or dict, got {type(spec).__name__}")
    if dim != sm90_mp.DIMS:
        # AF3's template pair stack uses head_dim=16; keep it on flash_attention while Pairformer (dim=32) uses SM90 MP.
        return None
    if backend != "triton":
        raise NotImplementedError(f"attention_sm90_mp requires backend='triton', got {backend!r}")
    if dtype != torch.bfloat16:
        raise NotImplementedError(f"attention_sm90_mp requires bfloat16 inputs, got {dtype}")
    if mask_mode != "where" or not bias_from_untransposed:
        raise NotImplementedError(
            f"attention_sm90_mp requires AF3 conventions (mask_mode='where', bias_from_untransposed=True), "
            f"got mask_mode={mask_mode!r}, bias_from_untransposed={bias_from_untransposed!r}"
        )
    return cfg


def attention_tile_keywords(tile, dtype):
    """The flash kernel's keywords of the tile ``tile`` on ``dtype``: none for the default tile. Raises
    NotImplementedError for a name that TRIANGLE_ATTENTION_TILES does not hold, and for another tile on float32, whose
    float32 blocks in more stages may not fit RTX_4090_SHARED_MEMORY, and whose rows kernel runs 16-bit inputs only. So
    a float32 operation never reaches a launch with another tile."""
    if not isinstance(tile, str) or tile not in TRIANGLE_ATTENTION_TILES:
        raise NotImplementedError(f"triangle attention's flash tile is one of {', '.join(TRIANGLE_ATTENTION_TILES)}, "
                                  f"got {tile!r}")
    if tile == TRIANGLE_ATTENTION_TILE:
        return {}
    if dtype == torch.float32:
        raise NotImplementedError(f"the flash tile {tile} runs on 16-bit inputs only, and float32 keeps "
                                  f"{TRIANGLE_ATTENTION_TILE}")
    return dict(TRIANGLE_ATTENTION_TILES[tile])


def triangle_attention(act, pair_mask, w: TriangleAttentionWeights, *, transpose: bool, band_rows: int,
                       backend: str, fast_variance: bool, key_mask_swapped: bool, bias_from_untransposed: bool,
                       mask_mode: str):
    """``act += TriangleAttention(act)`` in bands of ``band_rows`` rows, or of columns when ``transpose``.

    ``key_mask_swapped``, ``bias_from_untransposed`` and ``mask_mode`` name a model's conventions:

    * ``key_mask_swapped=True``, AF3's: the key mask of row or column ``r`` is column ``r`` of ``pair_mask``
      for both nodes (``modules.py:222``). ``False``, OpenFold3's: the key mask of row ``r`` is row ``r`` of
      ``pair_mask``, and that of column ``r`` its column ``r`` (``triangular_attention.py:163`` and
      ``base_blocks.py:369-409`` at v0.5.0);
    * ``bias_from_untransposed=True``, AF3's and OpenFold3 v0.5.0's: both nodes take the bias of the untransposed
      grid. ``False``, Boltz-2's: the ending node projects its bias from the transposed grid, so column ``r``
      reads ``bias[h, k, q]`` where the starting node reads ``bias[h, q, k]``
      (``triangular_attention/attention.py:140-152`` at v2.2.1). Both nodes still build one bias from the
      untransposed grid, and the ending node reads its transpose;
    * ``mask_mode="where"``, AF3's: masked logits take the float32 minimum. ``"additive"``, OpenFold3's: masked
      logits drop by ``1e9`` (``ADDITIVE_MASK_VALUE``).

    The launch order and the key mask's layout are those of :data:`attention_batch_group`, and the flash tile is that of
    :data:`attention_tile`.
    """
    n = act.shape[0]
    attn = TriangleAttentionBands(pair_mask, w, dtype=act.dtype, backend=backend, fast_variance=fast_variance,
                                  key_mask_swapped=key_mask_swapped, bias_from_untransposed=bias_from_untransposed,
                                  mask_mode=mask_mode)
    # The bias comes from the untransposed act (modules.py:225-228), before any band is updated.
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    staged_bias = attn.prepare_bias(bias)
    del bias
    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        attn.update(act[:, r0:r0 + band] if transpose else act[r0:r0 + band], r0, staged_bias, transpose=transpose)
    attn.finish()
    return act


class TriangleAttentionBands:
    """Triangle attention split for a caller that moves the bands itself (``runtime/pair_stream.py``).

    :func:`triangle_attention` runs these calls on a pair grid on the GPU: :meth:`bias_rows` builds the shared
    pair bias ``[H, N, N]`` from the whole untransposed grid, then :meth:`update` adds the update of each band
    of rows, or of columns when transposed, into that band. The bias of a band of rows is the same kernel on
    fewer rows. The conventions are those of :func:`triangle_attention`, which checks them here.
    """

    def __init__(self, pair_mask, w: TriangleAttentionWeights, *, dtype, backend: str, fast_variance: bool,
                 key_mask_swapped: bool, bias_from_untransposed: bool, mask_mode: str):
        if not isinstance(key_mask_swapped, bool):
            raise NotImplementedError(f"the key mask is AF3's swapped one (key_mask_swapped=True) or OpenFold3's "
                                      f"(key_mask_swapped=False), got {key_mask_swapped!r}")
        if not isinstance(bias_from_untransposed, bool):
            raise NotImplementedError(f"the ending node's bias comes from the untransposed grid, AF3's "
                                      f"(bias_from_untransposed=True), or from the transposed one, Boltz-2's "
                                      f"(bias_from_untransposed=False), got {bias_from_untransposed!r}")
        if mask_mode not in ("where", "additive"):
            raise NotImplementedError(f"the triangle attention mask is AF3's (mask_mode='where') or OpenFold3's "
                                      f"(mask_mode='additive'), got {mask_mode!r}")
        self.w, self.backend, self.fast_variance, self.mask_mode = w, backend, fast_variance, mask_mode
        # q, k, v and gate projections as one [C, 4 H D] matrix.
        self.w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
        self.heads = w.num_heads
        self.hd = w.q.shape[1]
        self.dim = self.hd // self.heads
        self.w_out = w.output.to(dtype)
        self.dtype = dtype
        self.key_mask_swapped = key_mask_swapped
        self.bias_from_untransposed = bias_from_untransposed
        self._sm90_mp = _resolve_sm90_mp(
            attention_sm90_mp, dtype=dtype, dim=self.dim, backend=backend,
            mask_mode=mask_mode, bias_from_untransposed=bias_from_untransposed,
        )
        if key_mask_swapped:
            self.key_mask = pair_mask.transpose(0, 1).to(torch.bool)  # modules.py:222: swapped, never swapped back
        else:
            self.key_mask = pair_mask.to(torch.bool)  # rows; the columns read its transpose
        self._mp_key_mask_bool = self.key_mask if self._sm90_mp is not None else None
        self._mp_staged: dict | None = None
        self._mp_all_bits: torch.Tensor | None = None
        self._mp_statuses: list[torch.Tensor] = []
        # The switch, once for each object, so that the group and the mask's layout of one call cannot differ. A group
        # takes one row-major uint8 copy of the key mask for each operation call, so the keys of one row lie next to
        # each other and the Triton launch makes no uint8 copy of each band. The mask is bool first: a cast of 0.5 to
        # uint8 gives 0. The values do not change.
        self.batch_group, self._key_mask_columns = attention_batch_group, None
        if self.batch_group is not None and self._sm90_mp is None:
            self.key_mask = self.key_mask.contiguous().view(torch.uint8)
        # The tile, once for each object too, checked before any band runs.
        self.tile = attention_tile
        self._tile_keywords = attention_tile_keywords(self.tile, dtype)

    def new_bias(self, n: int, device) -> torch.Tensor:
        """An empty pair bias ``[H, N, N]``."""
        return torch.empty((self.heads, n, n), device=device, dtype=self.dtype)

    def prepare_bias(self, bias: torch.Tensor):
        """Stage ``bias`` once when opt-in SM90 mixed-precision attention is active; otherwise return ``bias``."""
        if self._sm90_mp is None:
            return bias
        cfg = self._sm90_mp
        self._mp_staged = sm90_mp.stage_call_mp(
            bias, self.dim ** -0.5, self._mp_key_mask_bool,
            bias_mode=cfg["bias_mode"], key_chunk=cfg["key_chunk"], backend="triton",
        )
        self._mp_all_bits = sm90.row_flags(self._mp_key_mask_bool)
        return self._mp_staged

    def finish(self) -> None:
        """Verify all SM90 mixed-precision band wait statuses once at the end of an operation call."""
        if self._mp_statuses:
            bad = sum(int(s.item()) for s in self._mp_statuses)
            self._mp_statuses.clear()
            self._mp_staged = None
            self._mp_all_bits = None
            if bad != 0:
                raise RuntimeError(f"SM90 mixed-precision triangle attention reported {bad} band wait failure(s)")

    def bias_rows(self, rows, bias, start: int) -> None:
        """Write the pair bias of the untransposed grid's rows ``rows`` ``[R, N, C]``, which start at row
        ``start``, into those rows of ``bias``: ``bias[:, start:start + R]``."""
        out = bias.permute(1, 2, 0)[start:start + rows.shape[0]]
        layer_norm_linear(rows, self.w.norm_scale, self.w.norm_offset, self.w.pair_bias, out=out,
                          fast_variance=self.fast_variance, backend=self.backend)

    def bias_columns(self, columns, bias, start: int) -> None:
        """Write the pair bias of the untransposed grid's columns ``columns`` ``[N, R, C]``, which start at column
        ``start``, into those columns of ``bias``: ``bias[:, :, start:start + R]``. The kernel acts on each token
        pair on its own, as for :meth:`bias_rows`."""
        out = bias.permute(1, 2, 0)[:, start:start + columns.shape[1]]
        layer_norm_linear(columns, self.w.norm_scale, self.w.norm_offset, self.w.pair_bias, out=out,
                          fast_variance=self.fast_variance, backend=self.backend)

    def update(self, rows, start: int, bias, *, transpose: bool) -> None:
        """Add the update of one band into it: ``rows`` is a band of rows ``[R, N, C]``, or of columns
        ``[N, R, C]`` when ``transpose``, that starts at row or column ``start``."""
        heads, dim, hd = self.heads, self.dim, self.hd
        band = rows.shape[1] if transpose else rows.shape[0]
        n = rows.shape[0] if transpose else rows.shape[1]

        def by_head(t):
            # [outer, inner, H * D] to the kernel's [band, H, N, D]: band is inner when transposed.
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        proj = layer_norm_linear(rows, self.w.norm_scale, self.w.norm_offset, self.w_qkvg,
                                 fast_variance=self.fast_variance, backend=self.backend)
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=rows.dtype)
        if self._sm90_mp is not None:
            call = self.prepare_bias(bias) if isinstance(bias, torch.Tensor) else bias
            cfg = self._sm90_mp
            qh, kh, vh, oh = by_head(q), by_head(k), by_head(v), by_head(out)
            bits = self._mp_all_bits[start:start + band]
            res = sm90_mp.band_attention_mp(
                qh, kh, vh, call["staged"], bits, call["key_in_bits"], call["key_val_bits"], oh,
                scale=dim ** -0.5, key_chunk=cfg["key_chunk"], bias_mode=cfg["bias_mode"],
                q_in_registers=cfg["q_in_registers"], b_stages=cfg["b_stages"], q_stages=cfg["q_stages"],
                p_split=cfg["p_split"], row_group=cfg["row_group"], use_sum_mma=cfg["use_sum_mma"],
                fused_vote=cfg["fused_vote"], dbl_p=cfg["dbl_p"],
                raw_max=cfg.get("raw_max", False), poly_div=cfg.get("poly_div", 0),
                fast_wait=cfg.get("fast_wait", False), spec_max=cfg.get("spec_max", False),
                spec_pp=cfg.get("spec_pp", False), spec_df=cfg.get("spec_df", False),
                inplace_acc=cfg.get("inplace_acc", False), pre_ex2=cfg.get("pre_ex2", -1),
                vote_before_wait=cfg.get("vote_before_wait", False), order=cfg["order"],
            )
            self._mp_statuses.append(res["status"])
            gated_projection(out, gate, self.w_out, residual=rows, out=rows, backend=self.backend)
            del proj, q, k, v, gate, out, qh, kh, vh, oh
            return

        key_mask = self.key_mask
        if transpose and not self.key_mask_swapped:
            key_mask = key_mask.transpose(0, 1)
            if self.batch_group is not None:   # the columns get their own row-major copy, once for each call
                if self._key_mask_columns is None:
                    self._key_mask_columns = key_mask.contiguous()
                key_mask = self._key_mask_columns
        if transpose and not self.bias_from_untransposed:
            bias = bias.transpose(-1, -2)  # a strided view: the flash kernel takes any bias strides
        flash_attention(by_head(q), by_head(k), by_head(v), bias=bias[None].expand(band, heads, n, n),
                        key_mask=key_mask[start:start + band], mask_mode=self.mask_mode, backend=self.backend,
                        out=by_head(out), batch_group=self.batch_group, **self._tile_keywords)
        gated_projection(out, gate, self.w_out, residual=rows, out=rows, backend=self.backend)
        del proj, q, k, v, gate, out


def triangle_multiplication(act, pair_mask, w: TriangleMultiplicationWeights, *, outgoing: bool,
                            band_rows: int | None, contraction: str, backend: str, fast_variance: bool):
    """``act += TriangleMultiplication(act)``, outgoing or incoming, written into ``act``.

    ``fast_variance`` selects the variance of both LayerNorms: AF3's fast variance, or OpenFold3's two-pass one.
    """
    return tri_mul_kernel(act, pair_mask, w, outgoing=outgoing, fast_variance=fast_variance, backend=backend,
                          residual=True, band_rows=band_rows, contraction=contraction)
