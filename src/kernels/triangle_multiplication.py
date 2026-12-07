"""Triangle multiplication of official AlphaFold 3 with fused Triton stages, for inference.

Official semantics (``modules.py:254-340`` at c0f97ed, Apache 2.0):

    x = LayerNorm(act)                                      # 'left_norm_input', fast variance
    p = sigmoid(x @ W_gate) * (x @ W_proj)                  # both [C, 2C]; Tokamax GLU
    p = mask[i, j] * p, as [2C, N, N]; a = even channels, b = odd channels
    outgoing: out[c, i, j] = sum_k a[c, i, k] b[c, j, k]    # 'cik,cjk->cij'
    incoming: out[c, i, j] = sum_k a[c, k, j] b[c, k, i]    # 'ckj,cki->cij'
    out = LayerNorm over channels (out)                     # 'center_norm', fast variance
    update = (out @ W_out) * sigmoid(x @ W_gating)          # 'output_projection', 'gating_linear'

With ``fast_variance=False`` both LayerNorms take the two-pass variance, as OpenFold3 computes them.

The Triton path runs three stages. Stage 1 fuses the LayerNorm, the GLU and the mask, splits the
interleaved channels by de-interleaving the weights once on the host, and writes an operand
channel-major. Stage 2 is the contraction, a batched matrix product. Stage 3 fuses the channel
LayerNorm, the output projection, the gate and the residual, recomputing the input LayerNorm instead
of storing it. Only ``b`` covers the whole grid: ``a``, the contraction and the update stream in bands.
C is a power of two up to 128, or a multiple of 128, such as OpenDDE's 384, whose stages 1 and 3 loop over
chunks of 128 channels (``_trimul_triton``).

The contraction runs on a Triton kernel with one fixed tile, or on cuBLAS on request. cuBLAS picks its
kernel from the shape, so a band can round differently from one band. The Triton kernel sums over k in
the same order for every band. Triton also compiles a separate variant of a kernel when an integer argument is a
multiple of 16, and the LayerNorm sums of stages 1 and 3 can then add in another order. The bands give
the bits of one band when N and the band size are multiples of 16, so that every band's row count is.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.kernels._cute_common import check_same_device, cute_launcher
from src.kernels._triton_common import trimul_chunked, triton_launcher
from src.kernels.constants import TRITON_DIVISIBILITY
from src.kernels.primitives import gated_linear_unit, layer_norm, linear

__all__ = ["TriangleMultiplicationStages", "TriangleMultiplicationWeights", "reference_triangle_multiplication",
           "triangle_multiplication"]


@dataclass(frozen=True, eq=False)
class TriangleMultiplicationWeights:
    """The eight tensors of one triangle multiplication, in AF3's stored layouts.

    ``w_projection`` and ``w_gate`` are ``[C, 2C]`` with interleaved outputs: channel ``2c`` feeds
    operand ``a`` and channel ``2c + 1`` feeds ``b``. The input LayerNorm (``ln_``) and the channel
    LayerNorm (``center_``) take ``eps = 1e-5``. Both are fast-variance in AF3 and two-pass in OpenFold3
    (``fast_variance`` of the functions below). A model's ``bind.py`` fills the fields from its checkpoint.
    """

    ln_scale: torch.Tensor  # [C]
    ln_offset: torch.Tensor  # [C]
    w_projection: torch.Tensor  # [C, 2C]
    w_gate: torch.Tensor  # [C, 2C]
    center_scale: torch.Tensor  # [C]
    center_offset: torch.Tensor  # [C]
    w_output: torch.Tensor  # [C, C]
    w_gating: torch.Tensor  # [C, C]


def reference_triangle_multiplication(act, mask, w: TriangleMultiplicationWeights, *, outgoing: bool,
                                      fast_variance: bool):
    """The official computation with ``primitives``. ``act`` is ``[N, N, C]``, ``mask`` ``[N, N]``.

    ``fast_variance`` selects the variance of both LayerNorms: AF3's fast variance, or the two-pass variance
    of OpenFold3 (``triangular_multiplicative_update.py:651-652`` at v0.5.0)."""
    _check_fast_variance(fast_variance)
    c = act.shape[-1]
    x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
    glu = torch.stack([w.w_gate, w.w_projection], dim=1)
    p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask[None].to(act.dtype)
    p = p.reshape(c, 2, *p.shape[1:])
    a, b = p[:, 0], p[:, 1]
    out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a, b)
    out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
    return linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))


def _check_fast_variance(fast_variance) -> None:
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")


def triangle_multiplication(act, mask, w: TriangleMultiplicationWeights, *, outgoing: bool, fast_variance: bool,
                            backend="torch", residual=False, band_rows=None, contraction="triton"):
    """The update of one triangle multiplication, ``[N, N, C]``.

    With ``residual`` the result is ``act + update``, written into ``act`` (contiguous) and returned.

    The Triton path keeps one operand, ``b``, for the whole grid. It then streams bands of
    ``band_rows``: rows for outgoing, columns for incoming. Per band it projects ``a``, contracts, and
    writes the update of that band. A band's update reads only that band of ``act`` besides ``b``, so
    the in-place update is exact. ``band_rows=None`` makes one band.

    ``contraction`` is ``"triton"`` (``_trimul_triton.contract``, the default) or ``"cublas"``
    (``torch.bmm``). With the Triton contraction, ``band_rows`` must be a multiple of 16, and with N a
    multiple of 16 the bands give the bits of one band. The torch backend ignores ``contraction``.
    ``fast_variance`` is that of :func:`reference_triangle_multiplication`.
    """
    _check_fast_variance(fast_variance)
    if act.ndim != 3 or act.shape[0] != act.shape[1] or mask.shape != act.shape[:2]:
        raise ValueError(f"act must be [N, N, C] with mask [N, N], got {tuple(act.shape)}, {tuple(mask.shape)}")
    if residual and not act.is_contiguous():
        raise ValueError("residual=True updates act in place and needs a contiguous act")
    if band_rows is not None and band_rows < 1:
        raise ValueError("band_rows must be positive")
    if contraction not in ("cublas", "triton"):
        raise ValueError("contraction must be 'cublas' or 'triton'")
    if (backend in ("triton", "cute") and contraction == "triton" and band_rows is not None
            and band_rows % TRITON_DIVISIBILITY):
        raise ValueError(f"with the Triton/CuTe contraction, band_rows must be a multiple of "
                         f"{TRITON_DIVISIBILITY}")
    if backend == "torch":
        update = reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=fast_variance)
        return act.add_(update) if residual else update
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    return _triton_update(act, mask, w, outgoing=outgoing, residual=residual, band_rows=band_rows,
                          contraction=contraction, fast_variance=fast_variance, backend=backend)


def _triton_update(act, mask, w, *, outgoing, residual, band_rows, contraction, fast_variance, backend="triton"):
    """The Triton/CuTe path of ``triangle_multiplication`` after its argument checks.

    It takes any positive ``band_rows``, so ``benchmarks/kernels/trimul_contraction.py bands`` can also run the
    bands that ``triangle_multiplication`` rejects with the Triton/CuTe contraction.
    """
    n, _, c = act.shape
    band = n if band_rows is None else min(band_rows, n)
    stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
    mask = mask.to(act.dtype)
    b = stages.new_operand(n, act.device)
    if b.is_contiguous():
        stages.operand(act, mask, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask)
        b.copy_(share.view(c, n, n))
        del share
    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0:r0 + rb], out[r0:r0 + rb], mask[r0:r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0:r0 + rb], out[:, r0:r0 + rb], mask[:, r0:r0 + rb]
        stages.update(rows, mask_rows, b, outgoing=outgoing, dest=dest, residual=residual)
    return out


def _align_last_dim_8(t: torch.Tensor) -> torch.Tensor:
    """Return a 16B-aligned ``[Z, M, K]`` 16-bit view padded along its last dim to a multiple of 8."""
    if (
        t.stride(2) == 1
        and (t.data_ptr() % 16) == 0
        and (t.stride(1) * 2) % 16 == 0
        and (t.stride(0) * 2) % 16 == 0
    ):
        return t
    z, m, k = t.shape
    k_pad = ((k + 7) // 8) * 8
    buf = torch.empty((z, m, k_pad), device=t.device, dtype=t.dtype)
    buf[:, :, :k].copy_(t)
    buf[:, :, k:].zero_()
    return buf[:, :, :k]


class TriangleMultiplicationStages:
    """The Triton stages of one triangle multiplication, for a caller that moves the bands itself.

    ``triangle_multiplication`` runs them on a pair grid on the GPU. ``runtime/pair_stream.py`` runs the same
    calls on bands copied in from host memory: :meth:`operand` builds the whole operand ``b`` from bands of
    rows, then :meth:`update` updates each band of rows (outgoing) or columns (incoming). A band on the GPU
    has the shape of the grid's band view, and only its strides differ, so each stage runs the kernel variant
    of the in-place path when every stride is a multiple of 16. ``like`` is a tensor of the activations'
    dtype and device. The weights are cast and de-interleaved once, here. ``fast_variance`` is that of
    :func:`reference_triangle_multiplication`.

    The tile schedule of ``runtime/pair_stream.py`` runs the same three stages on tiles: :meth:`operand_a` builds operand
    ``a`` for one half of its axis, and :meth:`tile` updates one tile from that ``a`` and one slab of ``b``.
    """

    def __init__(self, w: TriangleMultiplicationWeights, like: torch.Tensor, *, contraction: str = "triton",
                 fast_variance: bool, backend: str = "triton"):
        if contraction not in ("cublas", "triton"):
            raise ValueError("contraction must be 'cublas' or 'triton'")
        if backend not in ("triton", "cute"):
            raise ValueError("backend must be 'triton' or 'cute'")
        _check_fast_variance(fast_variance)
        check_same_device(
            like,
            ln_scale=w.ln_scale,
            ln_offset=w.ln_offset,
            w_projection=w.w_projection,
            w_gate=w.w_gate,
            center_scale=w.center_scale,
            center_offset=w.center_offset,
            w_output=w.w_output,
            w_gating=w.w_gating,
        )
        trimul_chunked(w.ln_scale.shape[0])  # refuses a C that the kernels do not run
        self.w, self.fast_variance, self.contraction, self.backend = w, fast_variance, contraction, backend
        self.tt = cute_launcher("_trimul_cute", like) if backend == "cute" else triton_launcher("_trimul_triton", like)
        dt = like.dtype
        self._dtype = dt
        # De-interleave once: channel 2c+0 feeds a, channel 2c+1 feeds b.
        self.glu_a = torch.stack([w.w_gate[:, 0::2], w.w_projection[:, 0::2]], dim=1).to(dt).contiguous()
        self.glu_b = torch.stack([w.w_gate[:, 1::2], w.w_projection[:, 1::2]], dim=1).to(dt).contiguous()
        self.w_out, self.w_gating = w.w_output.to(dt).contiguous(), w.w_gating.to(dt).contiguous()
        self.bmm = torch.bmm if contraction == "cublas" else self.tt.contract

    def new_operand(self, n: int, device) -> torch.Tensor:
        """Allocate operand buffer ``[C, N, N]``, padding trailing columns to 8 elements for 16-bit CuTe kernels."""
        c = self.w.ln_scale.shape[0]
        if (
            self.backend == "cute"
            and self.contraction == "triton"
            and self._dtype in (torch.bfloat16, torch.float16)
            and n % 8 != 0
        ):
            n_pad = ((n + 7) // 8) * 8
            buf = torch.empty((c, n, n_pad), device=device, dtype=self._dtype)
            buf[:, :, n:].zero_()
            return buf[:, :, :n]
        return torch.empty((c, n, n), device=device, dtype=self._dtype)

    def operand(self, rows, mask_rows, *, out=None):
        """Operand ``b`` of ``rows`` ``[A, B, C]`` of the grid with their mask ``[A, B]`` (in the activations'
        dtype), channel-major ``[C, A * B]``. ``out`` may be a view with unit stride along its second axis,
        for example the columns of these rows in the whole grid's operand."""
        check_same_device(rows, mask_rows=mask_rows, out=out)
        return self.tt.project(rows, self.w.ln_scale, self.w.ln_offset, self.glu_b, mask_rows,
                               fast_variance=self.fast_variance, out=out)

    def operand_a(self, rows, mask_rows, *, out=None):
        """Operand ``a`` of ``rows`` ``[A, B, C]`` with their mask ``[A, B]``, channel-major ``[C, A * B]``, in ``out``
        when given, as :meth:`operand` gives ``b``."""
        check_same_device(rows, mask_rows=mask_rows, out=out)
        return self.tt.project(rows, self.w.ln_scale, self.w.ln_offset, self.glu_a, mask_rows,
                               fast_variance=self.fast_variance, out=out)

    def update(self, rows, mask_rows, b, *, outgoing: bool, dest=None, residual: bool = True):
        """The update of one band: ``rows`` is a band of rows ``[R, N, C]`` (outgoing) or of columns
        ``[N, R, C]`` (incoming), ``mask_rows`` the same band of the mask, and ``b`` the whole operand
        ``[C, N, N]``. It writes the update into ``dest``, by default ``rows``, plus ``rows`` when
        ``residual``."""
        check_same_device(rows, mask_rows=mask_rows, b=b, dest=dest)
        c = rows.shape[-1]
        dest = rows if dest is None else dest
        align_cute = self.backend == "cute" and self.contraction == "triton" and rows.dtype in (torch.bfloat16, torch.float16)
        a = self.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        if align_cute:
            a = _align_last_dim_8(a)
        if outgoing:
            # out[c, i, j] = sum_k a[c, i, k] b[c, j, k] for the rows i of the band.
            cij = self.bmm(a, b.transpose(1, 2))
        else:
            # out[c, i, j] = sum_k a[c, k, j] b[c, k, i] for the columns j of the band.
            cij = self.bmm(b.transpose(1, 2), a)
        del a
        return self._epilogue(cij, rows, dest, residual)

    def tile(self, rows, a, slab, *, outgoing: bool, dest=None, residual: bool = True):
        """The update of one tile of the tile schedule, from the operand ``a`` of the tile's half and the operand ``b``
        of its slab, each built before the first update. ``H`` is the half's tokens, ``S`` the slab's.

        Outgoing, ``rows`` is the tile of rows ``i`` of the half and columns ``j`` of the slab, ``[H, S, C]``, ``a`` is
        ``[C, H, N]`` and ``slab`` is ``[C, S, N]``. Incoming, ``rows`` is the tile of rows ``i`` of the slab and columns
        ``j`` of the half, ``[S, H, C]``, ``a`` is ``[C, N, H]`` and ``slab`` is ``[C, N, S]``. It writes the update into
        ``dest``, by default ``rows``, plus ``rows`` when ``residual``.

        The contraction reads ``a`` and ``slab`` through the transposes of :meth:`update`, so each stride of a tile's
        operands sits where a band's does. With every extent and stride a multiple of 16, each kernel then runs the
        variant of a band's, and the Triton contraction sums over ``k`` in the order of a band. Each tile then gets the
        bits of its pairs in the band schedule. cuBLAS picks its kernel from the shape, so the tile refuses it.
        """
        if self.contraction != "triton":
            raise ValueError("a tile runs the Triton contraction only: cuBLAS picks its kernel from the shape, so a tile "
                             "could round otherwise than a band")
        check_same_device(rows, a=a, slab=slab, dest=dest)
        c = rows.shape[-1]
        h, s = (rows.shape[0], rows.shape[1]) if outgoing else (rows.shape[1], rows.shape[0])
        n = a.shape[2] if outgoing else a.shape[1]
        want_a, want_slab = ((c, h, n), (c, s, n)) if outgoing else ((c, n, h), (c, n, s))
        if tuple(a.shape) != want_a or tuple(slab.shape) != want_slab:
            raise ValueError(f"the tile {tuple(rows.shape)} needs a {want_a} and a slab {want_slab}, "
                             f"got {tuple(a.shape)} and {tuple(slab.shape)}")
        dest = rows if dest is None else dest
        if outgoing:
            cij = self.bmm(a, slab.transpose(1, 2))   # [C, H, S]: the rows i of the half, the columns j of the slab
        else:
            cij = self.bmm(slab.transpose(1, 2), a)   # [C, S, H]: the rows i of the slab, the columns j of the half
        return self._epilogue(cij, rows, dest, residual)

    def _epilogue(self, cij, rows, dest, residual):
        w = self.w
        self.tt.epilogue(cij.view(rows.shape[-1], -1), rows, w.ln_scale, w.ln_offset, w.center_scale, w.center_offset,
                         self.w_out, self.w_gating, dest, residual, fast_variance=self.fast_variance)
        return dest
