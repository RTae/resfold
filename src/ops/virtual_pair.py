"""Model-independent Pure-CS spatial pair operations over compact VirtualFold pair tables.

Operates directly on cyclic physical pair tables ``z_table [M, L, L, C]`` using typed weights from
``src.ops.weights`` and explicit model-convention keywords matching ``src.ops.triangle`` and
``src.ops.msa`` (zero ``torch.fft``, zero Butterfly/Group-DFT transforms, zero complex numbers):

* :func:`ring_window_trimul`: channel-chunked zero-copy ``(2M - 1)``-block ``B_ring`` + ``bmm``
  triangle multiplication (outgoing and incoming, BF16 or FP32 GEMMs).
* :func:`row0_triattn`: exact Row-0 (starting) and Col-0 (ending) triangle attention in ``L``
  outer slices instead of ``M * L``, reusing ``src.ops.triangle`` helpers and ``flash_attention``.
* :func:`spatial_msa_attention`: pure-spatial banded MSA pair-weighted averaging reading compact
  ``[H, M, L, L]`` logits with both ``max_additive`` (AF3) and ``pair_additive`` (Boltz-2 / OF3).
* :func:`exact_per_copy_opm`: pure-spatial outer product mean accumulating all ``M`` physical
  slots without materializing dense ``[N, N, C]``.
* :func:`lse_single_attention`: exact ``M^2``-reduced single-track pair-biased attention via
  ``logsumexp`` across the ``M`` physical copy slots.
"""

from __future__ import annotations

import os

import torch

from src.kernels import triattn_cute
from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.flash_attention import flash_attention
from src.kernels.fused_linear import gated_projection, layer_norm_linear
from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops import triangle as triangle_ops
from src.ops.constants import OUTER_PRODUCT_MEAN_COUNT_FLOOR, OUTER_PRODUCT_MEAN_EPS
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TriangleAttentionWeights,
)

__all__ = [
    "DEFAULT_RING_CHANNEL_CHUNK",
    "contract_ring_window_chunk",
    "exact_per_copy_opm",
    "lse_single_attention",
    "ring_window_start_index",
    "ring_window_trimul",
    "row0_triattn",
    "spatial_msa_attention",
]

DEFAULT_RING_CHANNEL_CHUNK: int = 32
_ADAPTIVE_RING_CHANNEL_CHUNK: int = 128
_ADAPTIVE_RING_MAX_BYTES: int = 8 * 1024**3
_LOW_MEMORY_RING_CHANNEL_CHUNK: int = 16
_LOW_MEMORY_BAND_MAX_BYTES: int = 64 * 1024**2
_OPM_CACHE_MAX_BYTES: int = 8 * 1024**3
_MSA_Q_BAND_MAX_BYTES: int = 256 * 1024**2


def _validate_backend(backend: str, device: torch.device) -> str:
    if backend not in ("torch", "triton", "cute"):
        raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")
    if backend == "cute" and device.type != "cuda":
        raise RuntimeError(f"backend 'cute' requires a CUDA device, got {device}; no fallback")
    if backend == "triton" and device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"backend 'triton' requires a CUDA device (or TRITON_INTERPRET=1), got {device}; no fallback"
        )
    return backend


def _weights_on_device(
    w: TriangleMultiplicationWeights,
    device: torch.device,
) -> TriangleMultiplicationWeights:
    if w.ln_scale.device == device:
        return w
    return TriangleMultiplicationWeights(
        ln_scale=w.ln_scale.to(device=device),
        ln_offset=w.ln_offset.to(device=device),
        w_projection=w.w_projection.to(device=device),
        w_gate=w.w_gate.to(device=device),
        center_scale=w.center_scale.to(device=device),
        center_offset=w.center_offset.to(device=device),
        w_output=w.w_output.to(device=device),
        w_gating=w.w_gating.to(device=device),
    )


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_unit_idx(unit_idx: torch.Tensor, m: int, unit_len: int) -> bool:
    if unit_idx.ndim != 2 or tuple(unit_idx.shape) != (m, unit_len):
        raise ValueError(f"unit_idx must have shape {(m, unit_len)}, got {tuple(unit_idx.shape)}")
    if unit_idx.is_floating_point() or unit_idx.dtype == torch.bool:
        raise TypeError(f"unit_idx must be an integer tensor, got {unit_idx.dtype}")
    u_flat = unit_idx.detach().cpu().reshape(-1).long()
    return bool(torch.equal(u_flat, torch.arange(m * unit_len, dtype=torch.long)))


def _build_ring_blocks(blocks: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Build the minimal ``(2M - 1)``-block cyclic ring buffer along ``dim`` (size ``M``)."""
    m = int(blocks.shape[dim])
    if m <= 1:
        return blocks.contiguous()
    return torch.cat([blocks, blocks.narrow(dim, 0, m - 1)], dim=dim)


def ring_window_start_index(m: int, r: int) -> int:
    """Cyclic start offset ``(m - r) % m`` in the ``(2m - 1)``-block ring buffer for output slot ``r``.

    At block index ``t in 0..m-1`` inside slice ``[start : start + m]``,
    ``(start + t) % m == (t - r) % m``, matching both outgoing ``sum_t A[t] B[(t - r) % m]^T``
    and incoming ``sum_t B[(t - r) % m]^T A[t]``.
    """
    _check_positive_int(m, "m")
    return (int(m) - int(r)) % int(m)


# ------------------------------------------------------------------ 1. Ring-Window TriMul


def _ring_window_pad_len(unit_len: int, device: torch.device, gemm_dtype: torch.dtype) -> int:
    if device.type == "cuda" and gemm_dtype in (torch.bfloat16, torch.float16) and unit_len % 8 != 0:
        return ((unit_len + 7) // 8) * 8 - unit_len
    return 0


def _resolve_ring_channel_chunk(m: int, unit_len: int, c: int, channel_chunk: int | None) -> int:
    if channel_chunk is not None:
        return max(1, min(c, _check_positive_int(channel_chunk, "channel_chunk")))
    ring_chunk = (
        _ADAPTIVE_RING_CHANNEL_CHUNK
        if (4 * m * unit_len * unit_len * c * 2 <= _ADAPTIVE_RING_MAX_BYTES)
        else DEFAULT_RING_CHANNEL_CHUNK
    )
    return max(1, min(c, ring_chunk))


@torch.no_grad()
def contract_ring_window_chunk(
    ac: torch.Tensor,  # [cc, M, L, L]
    bc: torch.Tensor,  # [cc, M, L, L]
    *,
    outgoing: bool,
    gemm_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Pure-CS zero-copy ``(2M - 1)``-block Ring-Window contraction on one channel chunk ``[cc, M, L, L]``.

    Builds one contiguous ``(2M - 1)``-block ring buffer ``b_ring [cc, (2M - 1) * L, L]`` and
    executes ``M`` batched ``torch.bmm`` calls over zero-copy slices for every ``M >= 1`` (zero
    index gathers, zero complex numbers, zero FFT/Butterfly transforms). On CUDA 16-bit GEMMs,
    pads ``L`` up to a multiple of 8 for 16B Tensor Core alignment and slices back to ``[L, L]``.
    """
    if not isinstance(outgoing, bool):
        raise TypeError(f"outgoing must be True or False, got {outgoing!r}")
    if ac.ndim != 4 or bc.ndim != 4:
        raise ValueError(f"ac and bc must be 4D [cc, M, L, L], got {tuple(ac.shape)} and {tuple(bc.shape)}")
    cc, m, unit_len, unit_len_2 = (int(x) for x in ac.shape)
    if unit_len != unit_len_2 or tuple(bc.shape) != (cc, m, unit_len, unit_len):
        raise ValueError(f"expected matching [cc, M, L, L] tensors, got {tuple(ac.shape)} and {tuple(bc.shape)}")
    dev = ac.device

    ac_g = ac if ac.dtype == gemm_dtype else ac.to(dtype=gemm_dtype)
    bc_g = bc if bc.dtype == gemm_dtype else bc.to(dtype=gemm_dtype)

    pad_l = _ring_window_pad_len(unit_len, dev, gemm_dtype)
    l_eff = unit_len + pad_l
    if pad_l > 0:
        ac_g = torch.nn.functional.pad(ac_g, (0, pad_l, 0, pad_l))
        bc_g = torch.nn.functional.pad(bc_g, (0, pad_l, 0, pad_l))

    n_tot = m * l_eff
    ring_blocks = 2 * m - 1

    if outgoing:
        # A_mat[c, i, t * l_eff + k] = A_orb[c, t, i, k] -> [cc, l_eff, M * l_eff]
        a_mat = ac_g.permute(0, 2, 1, 3).reshape(cc, l_eff, n_tot).contiguous()
        # B_block[c, s, k, j] = B_orb[c, s, j, k] -> [cc, (2M - 1) * l_eff, l_eff]
        b_t = bc_g.transpose(2, 3)
        b_ring = _build_ring_blocks(b_t, dim=1).reshape(cc, ring_blocks * l_eff, l_eff)
        del b_t
    else:
        # A_mat[c, t * l_eff + k, j] = A_orb[c, t, k, j] -> [cc, M * l_eff, l_eff]
        a_mat = ac_g.reshape(cc, n_tot, l_eff).contiguous()
        # B_block[c, s, k, i] = B_orb[c, s, k, i] -> [cc, (2M - 1) * l_eff, l_eff]
        b_ring = _build_ring_blocks(bc_g, dim=1).reshape(cc, ring_blocks * l_eff, l_eff)
    del ac_g, bc_g

    if not b_ring.is_contiguous():
        raise RuntimeError("Ring-Window buffer lost contiguity")

    out = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=out_dtype)
    direct_out = (gemm_dtype == out_dtype) and (pad_l == 0)

    for r in range(m):
        start = ring_window_start_index(m, r)
        # Zero-copy [cc, M * l_eff, l_eff] window with contiguous per-channel [M * l_eff, l_eff] slices.
        b_win = b_ring[:, start * l_eff : (start + m) * l_eff, :]
        if outgoing:
            if direct_out:
                torch.bmm(a_mat, b_win, out=out[:, r])
            else:
                prod = torch.bmm(a_mat, b_win)
                if pad_l > 0:
                    prod = prod[:, :unit_len, :unit_len]
                out[:, r] = prod if gemm_dtype == out_dtype else prod.to(dtype=out_dtype)
                del prod
        else:
            if direct_out:
                torch.bmm(b_win.transpose(1, 2), a_mat, out=out[:, r])
            else:
                prod = torch.bmm(b_win.transpose(1, 2), a_mat)
                if pad_l > 0:
                    prod = prod[:, :unit_len, :unit_len]
                out[:, r] = prod if gemm_dtype == out_dtype else prod.to(dtype=out_dtype)
                del prod

    del a_mat, b_ring
    return out


def _project_trimul_ab_chunk(
    stages: TriangleMultiplicationStages,
    w_dev: TriangleMultiplicationWeights,
    z_flat: torch.Tensor,
    mask_ones: torch.Tensor,
    c0: int,
    c1: int,
    *,
    backend: str,
    fast_variance: bool,
) -> torch.Tensor:
    """Project both ``a[c0:c1]`` and ``b[c0:c1]`` in one fused LayerNorm pass -> ``[2 * cc, M * L * L]``."""
    cc = c1 - c0
    n_out = 2 * cc
    glu_ab = torch.cat([stages.glu_a[:, :, c0:c1], stages.glu_b[:, :, c0:c1]], dim=2).contiguous()
    if backend == "cute":
        return stages.tt.project(
            z_flat, w_dev.ln_scale, w_dev.ln_offset, glu_ab, mask_ones, fast_variance=fast_variance,
        )
    # Triton _project_kernel requires n_out % block_n == 0 (block_n in {16, 32}).
    if n_out % 32 == 0:
        return stages.tt.project(
            z_flat, w_dev.ln_scale, w_dev.ln_offset, glu_ab, mask_ones,
            fast_variance=fast_variance, block_n=32,
        )
    if n_out % 16 == 0:
        return stages.tt.project(
            z_flat, w_dev.ln_scale, w_dev.ln_offset, glu_ab, mask_ones,
            fast_variance=fast_variance, block_n=16,
        )
    pad_n = ((n_out + 15) // 16) * 16
    glu_pad = torch.zeros((glu_ab.shape[0], 2, pad_n), device=glu_ab.device, dtype=glu_ab.dtype)
    glu_pad[:, :, :n_out].copy_(glu_ab)
    del glu_ab
    out_pad = stages.tt.project(
        z_flat, w_dev.ln_scale, w_dev.ln_offset, glu_pad, mask_ones,
        fast_variance=fast_variance, block_n=16,
    )
    del glu_pad
    return out_pad[:n_out]


@torch.no_grad()
def ring_window_trimul(
    w: TriangleMultiplicationWeights,
    z_table: torch.Tensor,  # [M, L, L, C], updated in place
    *,
    outgoing: bool,
    fast_variance: bool,
    backend: str = "torch",
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int | None = None,
    low_memory: bool = False,
) -> torch.Tensor:
    """In-VRAM Pure-CS ``(2M - 1)``-block Ring-Window triangle multiplication on ``z_table [M, L, L, C]``.

    Updates ``z_table`` in place with the exact cyclic triangle multiplication residual (outgoing or
    incoming). Uses fused Stage-1/Stage-3 kernels on ``triton``/``cute`` for 16-bit inputs and exact
    PyTorch primitives on ``torch`` or float32. When ``low_memory=False`` and ``channel_chunk is None``,
    selects adaptive ``min(C, 128)`` when the ring working set fits 8 GiB and
    ``min(C, DEFAULT_RING_CHANNEL_CHUNK)`` otherwise. When ``low_memory=True``, projects each channel
    chunk on the fly so peak VRAM stays bounded by ``z_table (1U) + out (1U) + chunk scratch``.
    """
    if not isinstance(outgoing, bool):
        raise TypeError(f"outgoing must be True or False, got {outgoing!r}")
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if not isinstance(low_memory, bool):
        raise TypeError(f"low_memory must be True or False, got {low_memory!r}")
    if z_table.ndim != 4 or z_table.shape[1] != z_table.shape[2]:
        raise ValueError(f"z_table must be [M, L, L, C], got {tuple(z_table.shape)}")
    if not z_table.is_contiguous():
        raise ValueError("ring_window_trimul updates z_table in place and requires a contiguous z_table")
    m, unit_len, _, c = (int(x) for x in z_table.shape)
    if low_memory:
        raw_chunk = _LOW_MEMORY_RING_CHANNEL_CHUNK if channel_chunk is None else _check_positive_int(
            channel_chunk, "channel_chunk",
        )
        chunk = max(1, min(c, raw_chunk))
    else:
        chunk = _resolve_ring_channel_chunk(m, unit_len, c, channel_chunk)
    dev = z_table.device
    dt = z_table.dtype
    _validate_backend(backend, dev)
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    if gemm_dt not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"bmm_dtype must be float32, bfloat16, or float16, got {gemm_dt}")

    if backend in ("triton", "cute") and dt in (torch.bfloat16, torch.float16):
        w_dev = _weights_on_device(w, dev)
        stages = TriangleMultiplicationStages(
            w_dev, z_table, contraction="cublas", fast_variance=fast_variance, backend=backend,
        )
        z_flat = z_table.view(m * unit_len, unit_len, c)
        mask_ones = torch.ones((m * unit_len, unit_len), device=dev, dtype=dt)
        if low_memory:
            out = torch.empty((c, m, unit_len, unit_len), device=dev, dtype=dt)
            for c0 in range(0, c, chunk):
                c1 = min(c0 + chunk, c)
                cc = c1 - c0
                ab = _project_trimul_ab_chunk(
                    stages, w_dev, z_flat, mask_ones, c0, c1,
                    backend=backend, fast_variance=fast_variance,
                )
                ac = ab[:cc].view(cc, m, unit_len, unit_len)
                bc = ab[cc : 2 * cc].view(cc, m, unit_len, unit_len)
                out_c = contract_ring_window_chunk(
                    ac, bc, outgoing=outgoing, gemm_dtype=gemm_dt, out_dtype=dt,
                )
                del ac, bc, ab
                out[c0:c1].copy_(out_c)
                del out_c
            del mask_ones
            stages._epilogue(out.view(c, m * unit_len, unit_len), z_flat, z_flat, residual=True)
            del out
            return z_table

        a = stages.operand_a(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        b = stages.operand(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        del mask_ones

        for c0 in range(0, c, chunk):
            c1 = min(c0 + chunk, c)
            out_c = contract_ring_window_chunk(
                a[c0:c1], b[c0:c1], outgoing=outgoing, gemm_dtype=gemm_dt, out_dtype=dt,
            )
            a[c0:c1].copy_(out_c)
            del out_c
        del b

        stages._epilogue(a.view(c, m * unit_len, unit_len), z_flat, z_flat, residual=True)
        del a
        return z_table

    # Pure PyTorch / CPU / FP32 3-stage Ring-Window path.
    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()
    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out_dt = w.w_output.to(device=dev, dtype=dt)
    w_gating_dt = w.w_gating.to(device=dev, dtype=dt)

    if low_memory:
        elem_bytes = int(torch.empty((), dtype=dt).element_size())
        row_bytes = max(1, m * unit_len * c * elem_bytes)
        band_rows = max(1, min(unit_len, _LOW_MEMORY_BAND_MAX_BYTES // row_bytes))
        out = torch.empty((c, m, unit_len, unit_len), device=dev, dtype=dt)
        for c0 in range(0, c, chunk):
            c1 = min(c0 + chunk, c)
            cc = c1 - c0
            w_ga_c = w_ga_all[:, c0:c1]
            w_pa_c = w_pa_all[:, c0:c1]
            w_gb_c = w_gb_all[:, c0:c1]
            w_pb_c = w_pb_all[:, c0:c1]
            ac = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=dt)
            bc = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=dt)
            for r0 in range(0, unit_len, band_rows):
                r1 = min(r0 + band_rows, unit_len)
                x_band = layer_norm(z_table[:, r0:r1, :, :].contiguous(), ln_s, ln_o, fast_variance=fast_variance)
                a_b = (
                    torch.sigmoid(linear(x_band, w_ga_c).float()) * linear(x_band, w_pa_c).float()
                ).to(dtype=dt)
                b_b = (
                    torch.sigmoid(linear(x_band, w_gb_c).float()) * linear(x_band, w_pb_c).float()
                ).to(dtype=dt)
                del x_band
                ac[:, :, r0:r1, :] = a_b.permute(3, 0, 1, 2)
                bc[:, :, r0:r1, :] = b_b.permute(3, 0, 1, 2)
                del a_b, b_b
            out_c = contract_ring_window_chunk(
                ac, bc, outgoing=outgoing, gemm_dtype=gemm_dt, out_dtype=dt,
            )
            del ac, bc
            out[c0:c1].copy_(out_c)
            del out_c

        for r0 in range(0, unit_len, band_rows):
            r1 = min(r0 + band_rows, unit_len)
            o_band = out[:, :, r0:r1, :].permute(1, 2, 3, 0).contiguous().float()
            normed = layer_norm(o_band, cs, co, fast_variance=fast_variance).to(dtype=dt)
            del o_band
            out_proj = linear(normed, w_out_dt)
            del normed
            x_band = layer_norm(z_table[:, r0:r1, :, :].contiguous(), ln_s, ln_o, fast_variance=fast_variance)
            out_gate = torch.sigmoid(linear(x_band, w_gating_dt))
            del x_band
            z_table[:, r0:r1, :, :].add_(out_proj * out_gate)
            del out_proj, out_gate
        del out
        return z_table

    x = layer_norm(z_table, ln_s, ln_o, fast_variance=fast_variance)

    raw_out = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        a = torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float()
        b = torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float()
        ac = a.permute(3, 0, 1, 2).contiguous()
        bc = b.permute(3, 0, 1, 2).contiguous()
        del a, b

        out_c = contract_ring_window_chunk(
            ac, bc, outgoing=outgoing, gemm_dtype=gemm_dt, out_dtype=torch.float32,
        )
        del ac, bc
        raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
        del out_c

    normed = layer_norm(raw_out, cs, co, fast_variance=fast_variance).to(dtype=dt)
    del raw_out
    out_proj = linear(normed, w_out_dt)
    del normed
    out_gate = torch.sigmoid(linear(x, w_gating_dt))
    del x
    z_table.add_(out_proj * out_gate)
    del out_proj, out_gate
    return z_table


# ------------------------------------------------------------------ 2. Exact Row-0 / Col-0 TriAttn


@torch.no_grad()
def row0_triattn(
    w: TriangleAttentionWeights,
    z_table: torch.Tensor,  # [M, L, L, C], updated in place
    *,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    pad_align: int | None = None,
    cute_fp16: str | dict | None = None,
) -> torch.Tensor:
    """Exact Row-0 (starting) or Col-0 (ending) triangle attention on ``z_table [M, L, L, C]``.

    Runs ``L`` outer slices instead of ``M * L`` (``M``-fold reduction) while reusing the launch
    grouping, tile keywords, bias alignment, SM90 CuTe FP16 dispatch, and mask padding helpers of
    ``src.ops.triangle``.
    """
    if not isinstance(transpose, bool):
        raise TypeError(f"transpose must be True or False, got {transpose!r}")
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if not isinstance(key_mask_swapped, bool):
        raise NotImplementedError(
            f"key_mask_swapped must be True (AF3) or False (Boltz-2/OpenFold3), got {key_mask_swapped!r}"
        )
    if not isinstance(bias_from_untransposed, bool):
        raise NotImplementedError(
            f"bias_from_untransposed must be True (AF3/OF3) or False (Boltz-2), got {bias_from_untransposed!r}"
        )
    if mask_mode not in ("where", "additive"):
        raise NotImplementedError(
            f"triangle attention mask_mode must be 'where' or 'additive', got {mask_mode!r}"
        )
    _check_positive_int(band_rows, "band_rows")
    if z_table.ndim != 4 or z_table.shape[1] != z_table.shape[2]:
        raise ValueError(f"z_table must be [M, L, L, C], got {tuple(z_table.shape)}")

    m, unit_len, _, c = (int(x) for x in z_table.shape)
    n_tot = m * unit_len
    dev = z_table.device
    dt = z_table.dtype
    _validate_backend(backend, dev)

    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    cute_cfg = triangle_ops._resolve_cute_fp16(
        cute_fp16,
        dtype=dt,
        dim=dim,
        backend=backend,
        mask_mode=mask_mode,
        bias_from_untransposed=bias_from_untransposed,
        key_mask_swapped=key_mask_swapped,
    )

    align = (16 if backend in ("triton", "cute") else 1) if pad_align is None else _check_positive_int(pad_align, "pad_align")
    n_pad = ((n_tot + align - 1) // align) * align

    # 1. Project shared bias on the M physical slots -> [H, M, L, L].
    b_orb_flat = torch.empty((m * unit_len, unit_len, heads), device=dev, dtype=dt)
    layer_norm_linear(
        z_table.reshape(m * unit_len, unit_len, c),
        w.norm_scale, w.norm_offset, w.pair_bias.to(device=dev, dtype=dt),
        out=b_orb_flat, fast_variance=fast_variance, backend=backend,
    )
    b_orb = b_orb_flat.reshape(m, unit_len, unit_len, heads).permute(3, 0, 1, 2)
    del b_orb_flat

    # 2. Expand circulant bias B_circ[h, u*L+i, v*L+j] = B_orb[h, (v - u) % M, i, j].
    m_arange = torch.arange(m, device=dev, dtype=torch.long)
    circ_idx = (m_arange[None, :] - m_arange[:, None]) % m
    b_raw = b_orb[:, circ_idx].permute(0, 1, 3, 2, 4).reshape(heads, n_tot, n_tot)
    del b_orb
    if transpose and not bias_from_untransposed:
        b_raw = b_raw.transpose(-1, -2)
    b_circ: torch.Tensor | None
    if n_pad != n_tot:
        b_circ = torch.zeros((heads, n_pad, n_pad), device=dev, dtype=dt)
        b_circ[:, :n_tot, :n_tot].copy_(b_raw)
    else:
        b_circ = b_raw.contiguous()
        if cute_cfg is None and backend == "cute" and dt in (torch.bfloat16, torch.float16):
            b_circ = triangle_ops._align_bias_last_dim(b_circ)
    del b_raw

    # 3. Gather only the L outer slices (Row-0 for starting, Col-0 for ending).
    if not transpose:
        src_rows = z_table.permute(1, 0, 2, 3).reshape(unit_len, n_tot, c)
        u_neg = None
    else:
        u_neg = (-m_arange) % m
        src_rows = z_table.index_select(0, u_neg).permute(2, 0, 1, 3).reshape(unit_len, n_tot, c)
    if n_pad != n_tot:
        rows = torch.zeros((unit_len, n_pad, c), device=dev, dtype=dt)
        rows[:, :n_tot, :].copy_(src_rows)
    else:
        rows = src_rows.contiguous()
    del src_rows

    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(device=dev, dtype=dt).contiguous()
    w_out = w.output.to(device=dev, dtype=dt)
    batch_group = triangle_ops.attention_batch_group
    tile_kw = triangle_ops.attention_tile_keywords(triangle_ops.attention_tile, dt)

    cute_staged: dict | None = None
    cute_all_bits: torch.Tensor | None = None
    cute_statuses: list[torch.Tensor] = []
    km_all: torch.Tensor | None = None
    if cute_cfg is not None:
        assert b_circ is not None
        km_bool = torch.zeros((unit_len, n_pad), device=dev, dtype=torch.bool)
        km_bool[:, :n_tot] = True
        cute_staged = triattn_cute.stage_call_fp16(b_circ, dim ** -0.5, km_bool, backend=backend)
        cute_all_bits = triattn_cute.row_flags(km_bool)
        b_circ = None
        del km_bool
    elif backend == "torch":
        km_all = torch.zeros((unit_len, n_pad), device=dev, dtype=torch.bool)
        km_all[:, :n_tot] = True
    else:
        km_all = torch.zeros((unit_len, n_pad), device=dev, dtype=torch.uint8)
        km_all[:, :n_tot] = 1
        km_all = triangle_ops._pad_mask_16(km_all)

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        return t.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)

    for r0 in range(0, unit_len, band_rows):
        r1 = min(r0 + band_rows, unit_len)
        band = r1 - r0
        r_slice = rows[r0:r1]
        proj = layer_norm_linear(
            r_slice, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=fast_variance, backend=backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        if cute_cfg is not None:
            assert cute_staged is not None and cute_all_bits is not None
            qh = _by_head(q).to(torch.float16).contiguous()
            kh = _by_head(k).to(torch.float16).contiguous()
            vh = _by_head(v).to(torch.float16).contiguous()
            out_f16 = torch.empty((band, heads, n_pad, dim), device=dev, dtype=torch.float16)
            bits = cute_all_bits[r0:r1]
            if bits.data_ptr() % 16 != 0:
                bits = bits.clone()
            res = triattn_cute.band_attention_fp16(
                qh, kh, vh, cute_staged["staged"], bits, out_f16, scale=dim ** -0.5, **cute_cfg,
            )
            cute_statuses.append(res["status"])
            out = out_f16.permute(0, 2, 1, 3).reshape(band, n_pad, hd).to(dt)
            gated_projection(out, gate, w_out, residual=r_slice, out=r_slice, backend=backend)
            del proj, q, k, v, gate, qh, kh, vh, out_f16, out
        else:
            assert b_circ is not None and km_all is not None
            out = torch.empty((band, n_pad, hd), device=dev, dtype=dt)
            flash_attention(
                _by_head(q), _by_head(k), _by_head(v),
                bias=b_circ[None].expand(band, heads, n_pad, n_pad),
                key_mask=km_all[r0:r1],
                mask_mode=mask_mode,
                mask_value=ADDITIVE_MASK_VALUE,
                backend=backend,
                out=_by_head(out),
                batch_group=batch_group,
                **tile_kw,
            )
            gated_projection(out, gate, w_out, residual=r_slice, out=r_slice, backend=backend)
            del proj, q, k, v, gate, out

    if cute_statuses:
        bad = sum(int(s.item()) for s in cute_statuses)
        cute_statuses.clear()
        if bad != 0:
            raise RuntimeError(f"SM90 CuTe triangle attention reported {bad} band wait failure(s)")

    del b_circ, km_all, cute_staged, cute_all_bits
    valid_rows = rows[:, :n_tot, :]
    if not transpose:
        if valid_rows.data_ptr() != z_table.data_ptr():
            z_table.copy_(valid_rows.reshape(unit_len, m, unit_len, c).permute(1, 0, 2, 3))
    else:
        assert u_neg is not None
        z_table.copy_(valid_rows.reshape(unit_len, m, unit_len, c).permute(1, 2, 0, 3).index_select(0, u_neg))
    del rows, valid_rows
    return z_table


# ------------------------------------------------------------------ 3. Pure-Spatial MSAAttention


@torch.no_grad()
def spatial_msa_attention(
    w: MSAAttentionWeights,
    msa_act: torch.Tensor,  # [S, N_pad, Cm]
    msa_mask: torch.Tensor,  # [S, N_pad]
    z_table: torch.Tensor,  # [M, L, L, Cz]
    unit_idx: torch.Tensor,  # [M, L]
    *,
    backend: str,
    fast_variance: bool,
    mask_mode: str,
    band_rows: int,
    pair_mask: torch.Tensor | None = None,
    bmm_dtype: torch.dtype | None = None,
    seq_chunk: int | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Pure-spatial banded ``MSAAttention`` reading ``logits_table [H, M, L, L]`` (zero DFT, zero ``[H, N, N]``).

    Supports both ``mask_mode="max_additive"`` (AF3) and ``mask_mode="pair_additive"`` (Boltz-2 /
    OpenFold3). When ``mask_mode="pair_additive"`` and ``pair_mask is None``, all valid ``unit_idx``
    pairs are treated as unmasked. Uses ``(2M - 1)``-block cyclic ring slices for zero-copy per-copy
    softmax/GEMM streaming.
    """
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if mask_mode not in ("max_additive", "pair_additive"):
        raise NotImplementedError(
            f"MSA mask_mode must be 'max_additive' or 'pair_additive', got {mask_mode!r}"
        )
    if mask_mode == "max_additive" and pair_mask is not None:
        raise ValueError("mask_mode='max_additive' reads msa_mask only and takes pair_mask=None")
    _check_positive_int(band_rows, "band_rows")
    if z_table.ndim != 4 or z_table.shape[1] != z_table.shape[2]:
        raise ValueError(f"z_table must be [M, L, L, Cz], got {tuple(z_table.shape)}")

    m, unit_len, _, cz = (int(x) for x in z_table.shape)
    contiguous_valid = _check_unit_idx(unit_idx, m, unit_len)
    s_tot, _n_pad, _cm = (int(x) for x in msa_act.shape)
    dev = msa_act.device
    act_dt = msa_act.dtype
    _validate_backend(backend, dev)
    gemm_dt = act_dt if bmm_dtype is None else bmm_dtype
    n_val = m * unit_len
    ring_blocks = 2 * m - 1
    u_flat = None if contiguous_valid else unit_idx.reshape(-1).to(device=dev, dtype=torch.long)

    # 1. Project compact logits [H, M, L, L] (M-fold smaller than [H, N, N]).
    z_in = z_table.reshape(m * unit_len, unit_len, cz)
    if z_in.dtype != act_dt:
        z_in = z_in.to(dtype=act_dt)
    logits_flat = attention_ops.project_pair_logits(
        z_in,
        w.pair_logits,
        backend=backend,
        fast_variance=fast_variance,
    )
    h_heads = int(logits_flat.shape[0])
    logits_table = logits_flat.view(h_heads, m, unit_len, unit_len)
    del logits_flat

    # 2. Build (2M - 1)-block spatial ring weights (copy-invariant) or logits (general mask).
    weights_ring: torch.Tensor | None = None
    logits_ring: torch.Tensor | None = None
    key_bias_full: torch.Tensor | None = None
    pm_valid: torch.Tensor | None = None

    if mask_mode == "max_additive":
        km_src = msa_mask[:, :n_val] if contiguous_valid else msa_mask.index_select(1, u_flat)  # type: ignore[arg-type]
        km_u = km_src.to(logits_table.dtype).amax(dim=0).view(m, unit_len)
        mask_copy_invariant = bool((km_u == km_u[0:1]).all().item())
        if mask_copy_invariant:
            key_bias_unit = ADDITIVE_MASK_VALUE * (km_u[0] - 1.0)
            logits_table = logits_table + key_bias_unit[None, None, None, :]
            w_orb = (
                torch.softmax(logits_table.permute(0, 2, 1, 3).reshape(h_heads, unit_len, n_val), dim=-1)
                .view(h_heads, unit_len, m, unit_len)
            )
            del logits_table
            weights_ring = (
                _build_ring_blocks(w_orb, dim=2)
                .reshape(h_heads, unit_len, ring_blocks * unit_len)
                .to(dtype=gemm_dt)
            )
            del w_orb
        else:
            key_bias_full = ADDITIVE_MASK_VALUE * (km_u.reshape(n_val) - 1.0)
            l_hild = logits_table.permute(0, 2, 1, 3)
            logits_ring = _build_ring_blocks(l_hild, dim=2).reshape(h_heads, unit_len, ring_blocks * unit_len)
            del logits_table, l_hild
    else:
        if pair_mask is None:
            w_orb = (
                torch.softmax(logits_table.permute(0, 2, 1, 3).reshape(h_heads, unit_len, n_val), dim=-1)
                .view(h_heads, unit_len, m, unit_len)
            )
            del logits_table
            weights_ring = (
                _build_ring_blocks(w_orb, dim=2)
                .reshape(h_heads, unit_len, ring_blocks * unit_len)
                .to(dtype=gemm_dt)
            )
            del w_orb
        else:
            pm_valid = (
                pair_mask[:n_val, :n_val]
                if contiguous_valid
                else pair_mask.index_select(0, u_flat).index_select(1, u_flat)  # type: ignore[arg-type]
            ).to(device=dev, dtype=logits_table.dtype)
            l_hild = logits_table.permute(0, 2, 1, 3)
            logits_ring = _build_ring_blocks(l_hild, dim=2).reshape(h_heads, unit_len, ring_blocks * unit_len)
            del logits_table, l_hild

    c_head = int(w.v.shape[-1])
    gemm_dt_bytes = torch.empty(0, dtype=gemm_dt).element_size()
    max_q_by_mem = max(1, _MSA_Q_BAND_MAX_BYTES // max(1, h_heads * n_val * gemm_dt_bytes))
    eff_q_band = (
        unit_len
        if h_heads * unit_len * n_val * gemm_dt_bytes <= _MSA_Q_BAND_MAX_BYTES
        else max(1, min(unit_len, max_q_by_mem))
    )
    chunk = msa_ops.resolve_seq_chunk(s_tot, n_val, seq_chunk)
    out_buf = msa_act if inplace else torch.zeros_like(msa_act)

    # 3. Stream sequence chunks and query bands with pure-spatial batched GEMMs.
    for s0 in range(0, s_tot, chunk):
        s1 = min(s0 + chunk, s_tot)
        sc = s1 - s0
        m_c = msa_act[s0:s1, :n_val] if contiguous_valid else msa_act[s0:s1].index_select(1, u_flat)  # type: ignore[arg-type]
        x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        v = linear(x, w.v)  # [sc, N_val, H, c_head]
        v_mat = v.permute(2, 1, 0, 3).reshape(h_heads, n_val, sc * c_head)
        if v_mat.dtype != gemm_dt:
            v_mat = v_mat.to(dtype=gemm_dt)
        if not v_mat.is_contiguous():
            v_mat = v_mat.contiguous()
        del v

        v_avg = torch.empty((sc, m, unit_len, h_heads, c_head), device=dev, dtype=act_dt)
        for u in range(m):
            start = ring_window_start_index(m, u)
            k0 = start * unit_len
            k1 = (start + m) * unit_len
            for i0 in range(0, unit_len, eff_q_band):
                i1 = min(i0 + eff_q_band, unit_len)
                qb = i1 - i0
                if weights_ring is not None:
                    wb = weights_ring[:, i0:i1, k0:k1]
                    if not wb.is_contiguous():
                        wb = wb.contiguous()
                else:
                    assert logits_ring is not None
                    lb = logits_ring[:, i0:i1, k0:k1]
                    if key_bias_full is not None:
                        lb = lb + key_bias_full[None, None, :]
                    elif pm_valid is not None:
                        q_off = u * unit_len
                        pm_b = pm_valid[q_off + i0 : q_off + i1, :]
                        lb = lb + ADDITIVE_MASK_VALUE * (pm_b[None, :, :] - 1.0)
                    wb = torch.softmax(lb, dim=-1)
                    if wb.dtype != gemm_dt:
                        wb = wb.to(dtype=gemm_dt)
                    if not wb.is_contiguous():
                        wb = wb.contiguous()
                    del lb
                out_h = torch.bmm(wb, v_mat)
                del wb
                v_avg[:, u, i0:i1] = (
                    out_h.view(h_heads, qb, sc, c_head).permute(2, 1, 0, 3).to(dtype=act_dt)
                )
                del out_h
        del v_mat

        v_avg_flat = v_avg.reshape(sc, n_val, h_heads * c_head) * torch.sigmoid(linear(x, w.gate))
        del v_avg, x
        upd = linear(v_avg_flat, w.output)
        del v_avg_flat

        if inplace:
            if contiguous_valid:
                msa_act[s0:s1, :n_val].add_(upd)
            else:
                msa_act[s0:s1].index_add_(1, u_flat, upd)  # type: ignore[arg-type]
        else:
            if contiguous_valid:
                out_buf[s0:s1, :n_val].copy_(upd)
            else:
                out_buf[s0:s1].index_copy_(1, u_flat, upd)  # type: ignore[arg-type]
        del upd

    del weights_ring, logits_ring, key_bias_full, pm_valid
    return out_buf


# ------------------------------------------------------------------ 4. Pure-Spatial Exact Per-Copy OPM


def _opm_project_and_normalize(
    outer_uv: torch.Tensor,
    norm_uv: torch.Tensor,
    w_out_f32: torch.Tensor,
    b_out_f32: torch.Tensor,
    *,
    rb: int,
    unit_len: int,
    num_left: int,
    num_right: int,
    cz: int,
    normalization: str,
) -> torch.Tensor:
    outer_flat = outer_uv.view(rb, num_left, unit_len, num_right).permute(0, 2, 1, 3).reshape(rb * unit_len, -1)
    proj_uv = (outer_flat @ w_out_f32).view(rb, unit_len, cz)
    del outer_flat
    if normalization == "divide_then_bias":
        return proj_uv / norm_uv.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR)[..., None] + b_out_f32
    return (proj_uv + b_out_f32) / (OUTER_PRODUCT_MEAN_EPS + norm_uv[..., None])


@torch.no_grad()
def exact_per_copy_opm(
    w: OuterProductMeanWeights,
    msa_act: torch.Tensor,  # [S, N_pad, Cm]
    msa_mask: torch.Tensor,  # [S, N_pad]
    z_table: torch.Tensor,  # [M, L, L, Cz], updated in place
    unit_idx: torch.Tensor,  # [M, L]
    *,
    band_rows: int,
    fast_variance: bool,
    normalization: str,
    bmm_dtype: torch.dtype | None = None,
    seq_chunk: int | None = None,
) -> torch.Tensor:
    """Pure-spatial ``OuterProductMean`` accumulating all ``M`` physical slots without dense ``[N, N, C]``.

    Computes the exact per-copy cyclic average ``(1 / M) * sum_u OPM(u, (u + h) % M)`` for every
    physical slot ``h in 0..M-1``, honoring AF3's ``"bias_then_divide"`` and Boltz-2's
    ``"divide_then_bias"`` normalization conventions. Projects ``msa_act`` once across ``S`` into
    device cache when within ``_OPM_CACHE_MAX_BYTES`` (or into contiguous per-copy CPU host buffers
    otherwise) so MSA LayerNorm + left/right projections never repeat inside the ``(u, h, i0)`` loops.
    """
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if normalization not in ("bias_then_divide", "divide_then_bias"):
        raise NotImplementedError(
            "outer product mean normalization must be 'bias_then_divide' (AF3) or "
            f"'divide_then_bias' (Boltz-2), got {normalization!r}"
        )
    _check_positive_int(band_rows, "band_rows")
    if z_table.ndim != 4 or z_table.shape[1] != z_table.shape[2]:
        raise ValueError(f"z_table must be [M, L, L, Cz], got {tuple(z_table.shape)}")

    m, unit_len, _, cz = (int(x) for x in z_table.shape)
    contiguous_valid = _check_unit_idx(unit_idx, m, unit_len)
    s_tot = int(msa_act.shape[0])
    n_val = m * unit_len
    dev = z_table.device
    dt = z_table.dtype
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    num_left = int(w.left.shape[1])
    num_right = int(w.right.shape[1])
    w_out_f32 = w.output.to(device=dev, dtype=torch.float32).reshape(num_left * num_right, cz)
    b_out_f32 = w.output_bias.to(device=dev, dtype=torch.float32)
    u_flat_msa = None if contiguous_valid else unit_idx.reshape(-1).to(device=msa_act.device, dtype=torch.long)
    u_flat_mask = None if contiguous_valid else unit_idx.reshape(-1).to(device=msa_mask.device, dtype=torch.long)

    elem_bytes = torch.empty(0, dtype=gemm_dt).element_size()
    mat_bytes = s_tot * n_val * (num_left + num_right) * elem_bytes
    eff_band_rows = max(1, min(unit_len, int(band_rows)))
    s_chunk = msa_ops.resolve_seq_chunk(s_tot, n_val, seq_chunk)
    inv_m = 1.0 / float(m)

    if seq_chunk is None and mat_bytes <= _OPM_CACHE_MAX_BYTES:
        left_all = torch.empty((s_tot, m, unit_len, num_left), device=dev, dtype=gemm_dt)
        right_all = torch.empty((s_tot, m, unit_len, num_right), device=dev, dtype=gemm_dt)
        mask_all = (
            msa_mask[:, :n_val].view(s_tot, m, unit_len).to(device=dev, dtype=torch.float32)
            if contiguous_valid
            else msa_mask.index_select(1, u_flat_mask).view(s_tot, m, unit_len).to(device=dev, dtype=torch.float32)  # type: ignore[arg-type]
        )
        for s0 in range(0, s_tot, s_chunk):
            s1 = min(s0 + s_chunk, s_tot)
            m_c = (
                msa_act[s0:s1, :n_val].view(s1 - s0, m, unit_len, -1)
                if contiguous_valid
                else msa_act[s0:s1].index_select(1, u_flat_msa).view(s1 - s0, m, unit_len, -1)  # type: ignore[arg-type]
            )
            x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
            mc = mask_all[s0:s1, :, :, None].to(device=x.device, dtype=x.dtype)
            left_all[s0:s1] = (mc * linear(x, w.left)).to(device=dev, dtype=gemm_dt)
            right_all[s0:s1] = (mc * linear(x, w.right)).to(device=dev, dtype=gemm_dt)
            del x, mc

        for h in range(m):
            for i0 in range(0, unit_len, eff_band_rows):
                i1 = min(i0 + eff_band_rows, unit_len)
                rb = i1 - i0
                acc_band = torch.zeros((rb, unit_len, cz), device=dev, dtype=torch.float32)
                for u in range(m):
                    v = (u + h) % m
                    lu = left_all[:, u, i0:i1, :].reshape(s_tot, rb * num_left)
                    rv = right_all[:, v, :, :].reshape(s_tot, unit_len * num_right)
                    outer_uv = (lu.t() @ rv).float()
                    norm_uv = mask_all[:, u, i0:i1].t() @ mask_all[:, v, :]
                    acc_band.add_(
                        _opm_project_and_normalize(
                            outer_uv, norm_uv, w_out_f32, b_out_f32,
                            rb=rb, unit_len=unit_len, num_left=num_left, num_right=num_right, cz=cz,
                            normalization=normalization,
                        )
                    )
                    del outer_uv, norm_uv
                z_table[h, i0:i1].add_((acc_band * inv_m).to(dtype=dt))
                del acc_band

        del left_all, right_all, mask_all
        return z_table

    # Host-staged fallback: precompute per-copy left/right/mask ONCE across s_chunk passes on CPU,
    # keeping GPU VRAM O(s_chunk * N * 64) during projection and O(S * L * 32) during contraction.
    left_host = torch.empty((m, s_tot, unit_len, num_left), device="cpu", dtype=gemm_dt)
    right_host = torch.empty((m, s_tot, unit_len, num_right), device="cpu", dtype=gemm_dt)
    mask_host = torch.empty((m, s_tot, unit_len), device="cpu", dtype=torch.float32)

    for s0 in range(0, s_tot, s_chunk):
        s1 = min(s0 + s_chunk, s_tot)
        sc = s1 - s0
        m_c = (
            msa_act[s0:s1, :n_val].view(sc, m, unit_len, -1)
            if contiguous_valid
            else msa_act[s0:s1].index_select(1, u_flat_msa).view(sc, m, unit_len, -1)  # type: ignore[arg-type]
        )
        mask_c = (
            msa_mask[s0:s1, :n_val].view(sc, m, unit_len).to(device=m_c.device, dtype=torch.float32)
            if contiguous_valid
            else msa_mask[s0:s1].index_select(1, u_flat_mask).view(sc, m, unit_len).to(  # type: ignore[arg-type]
                device=m_c.device, dtype=torch.float32,
            )
        )
        x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        mc = mask_c[..., None].to(x.dtype)
        left_c = (mc * linear(x, w.left)).to(dtype=gemm_dt)
        right_c = (mc * linear(x, w.right)).to(dtype=gemm_dt)
        del x, mc
        left_host[:, s0:s1].copy_(left_c.to(device="cpu").permute(1, 0, 2, 3))
        right_host[:, s0:s1].copy_(right_c.to(device="cpu").permute(1, 0, 2, 3))
        mask_host[:, s0:s1].copy_(mask_c.to(device="cpu").permute(1, 0, 2))
        del left_c, right_c, mask_c

    for h in range(m):
        for i0 in range(0, unit_len, eff_band_rows):
            i1 = min(i0 + eff_band_rows, unit_len)
            rb = i1 - i0
            acc_band = torch.zeros((rb, unit_len, cz), device=dev, dtype=torch.float32)
            for u in range(m):
                v = (u + h) % m
                lu_band = left_host[u, :, i0:i1, :].contiguous().to(device=dev).reshape(s_tot, rb * num_left)
                rv_v = right_host[v].to(device=dev).reshape(s_tot, unit_len * num_right)
                mu_band = mask_host[u, :, i0:i1].contiguous().to(device=dev)
                mv_v = mask_host[v].to(device=dev)
                outer_uv = (lu_band.t() @ rv_v).float()
                norm_uv = mu_band.t() @ mv_v
                acc_band.add_(
                    _opm_project_and_normalize(
                        outer_uv, norm_uv, w_out_f32, b_out_f32,
                        rb=rb, unit_len=unit_len, num_left=num_left, num_right=num_right, cz=cz,
                        normalization=normalization,
                    )
                )
                del lu_band, rv_v, mu_band, mv_v, outer_uv, norm_uv
            z_table[h, i0:i1].add_((acc_band * inv_m).to(dtype=dt))
            del acc_band

    del left_host, right_host, mask_host
    return z_table


# ------------------------------------------------------------------ 5. Exact LSE Single Attention


@torch.no_grad()
def lse_single_attention(
    w_logits: PairLogitsWeights,
    w_attn: PairBiasAttentionWeights,
    z_table: torch.Tensor,  # [M, L, L, Cz]
    s_unit: torch.Tensor,  # [L, Cs], updated in place
    *,
    backend: str,
    logits_fast_variance: bool,
    attention_fast_variance: bool,
    mask_mode: str,
    seq_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact single-track pair-biased attention on ``s_unit [L, Cs]`` via ``LSE_h(logits_table)``.

    Uses the exact identity ``sum_{v, j} exp(q_i . k_j + b_{(v-u)%M, i, j}) v_j =
    sum_j exp(q_i . k_j + logsumexp_h(b_{h, i, j})) v_j`` when single-track tokens repeat across copies.
    """
    if not isinstance(logits_fast_variance, bool) or not isinstance(attention_fast_variance, bool):
        raise TypeError("logits_fast_variance and attention_fast_variance must be bool")
    if z_table.ndim != 4 or z_table.shape[1] != z_table.shape[2]:
        raise ValueError(f"z_table must be [M, L, L, Cz], got {tuple(z_table.shape)}")
    m, unit_len, _, c = (int(x) for x in z_table.shape)
    if s_unit.ndim != 2 or int(s_unit.shape[0]) != unit_len:
        raise ValueError(f"s_unit must be [{unit_len}, Cs], got {tuple(s_unit.shape)}")
    _validate_backend(backend, s_unit.device)

    s_dt = s_unit.dtype
    z_flat = z_table.reshape(m * unit_len, unit_len, c)
    if z_flat.dtype != s_dt:
        z_flat = z_flat.to(dtype=s_dt)
    logits_orb = attention_ops.project_pair_logits(
        z_flat, w_logits, backend=backend, fast_variance=logits_fast_variance,
    )
    del z_flat
    heads = int(logits_orb.shape[0])
    logits_lse = torch.logsumexp(logits_orb.reshape(heads, m, unit_len, unit_len).float(), dim=1).to(s_dt).contiguous()
    del logits_orb

    if seq_mask is None:
        unit_mask = torch.ones((unit_len,), device=s_unit.device, dtype=s_dt)
    else:
        if seq_mask.ndim != 1 or int(seq_mask.shape[0]) != unit_len:
            raise ValueError(f"seq_mask must be [{unit_len}], got {tuple(seq_mask.shape)}")
        unit_mask = seq_mask.to(device=s_unit.device, dtype=s_dt)

    return attention_ops.pair_bias_attention(
        s_unit, unit_mask, logits_lse, w_attn,
        backend=backend, fast_variance=attention_fast_variance, mask_mode=mask_mode,
    )
