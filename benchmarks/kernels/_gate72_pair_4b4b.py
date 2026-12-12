"""Gate 72 Stage 0b helper: fused Triton & reference 4b+4b DiagExcised-2D pair storage & PCIe trial.

Standalone benchmark module outside ``src/``. Implements two symmetric ``16x16`` spatial-tile
``w = 0`` (exact ``i == j`` BF16 stored compactly in 1D ``[d0, 128]``) residual pair formats:
  1. ``de0_t16_nvfp4_4b4b``:
       - GPU base ``Z_hi``: ``64 B`` packed E2M1 + ``8 B`` UE4M3 (1x16) = ``72 B/pair`` + symmetric
         ``16x16`` tile FP32 ``g_scale_hi`` (``0.0156 B/pair``) + compact 1D BF16 diagonal ``[N, 128]``.
       - Host residual ``Z_lo``: ``64 B`` packed E2M1 + ``8 B`` UE4M3 (1x16) = ``72 B/pair`` + symmetric
         ``16x16`` tile FP32 ``g_scale_lo`` (``0.0156 B/pair``).
       - Total ~``144.03 B/pair`` (-47.1% host/PCIe vs ``int4_i8lo`` 136 B, -45.5% GPU vs ``mxfp8_i4lo`` 132 B).
  2. ``de0_t16_i4_i4lo``:
       - GPU base ``Z_hi``: ``64 B`` packed symmetric INT4 ([-7, 7] + 8) + symmetric ``16x16`` tile per-16ch
         FP16 scale (``8 * 2 / 256 = 0.0625 B/pair``) + compact 1D BF16 diagonal ``[N, 128]``.
       - Host residual ``Z_lo``: ``64 B`` packed symmetric INT4 + symmetric ``16x16`` tile per-16ch FP16 scale.
       - Total ~``128.13 B/pair`` (-52.9% host/PCIe vs ``int4_i8lo``, -51.5% GPU vs ``mxfp8_i4lo``).
"""

from __future__ import annotations

import gc
import statistics
from typing import Any

import torch

from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
    E2M1_MAX,
    E4M3_MAX,
    E4M3_MIN_POS,
    encode_e2m1_codes,
    pack_e2m1_nibbles,
    round_up,
    unpack_e2m1_nibbles,
)
from src.kernels.residual_pair import (
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_band,
    unpack_residual_pair_band,
)

C_PAIR = 128
G_NVFP4 = 16
K_NVFP4 = C_PAIR // G_NVFP4  # 8 groups of 16 channels
TILE_SPATIAL = 16
INT4_QMAX = 7.0
INT4_BIAS = 8
SCALE_FLOOR = 1e-7
MIN_PCIE_STRETCH_BYTES = 4 * (1024**3)  # >= 4 GiB per timed PCIe stretch (rule 40)


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language as tl  # noqa: F401

        return True
    except Exception:
        return False


def _diag_mask(r0: int, c0: int, d0: int, d1: int, device: torch.device) -> torch.Tensor:
    ri = torch.arange(r0, r0 + d0, device=device)[:, None]
    cj = torch.arange(c0, c0 + d1, device=device)[None, :]
    return ri == cj


def _extract_diag_1d(src: torch.Tensor, r0: int, c0: int) -> torch.Tensor:
    """Extract compact 1D ``[d0, 128]`` BF16 diagonal entries where ``(r + r0) == (c + c0)``."""
    d0, d1, c = src.shape
    diag = torch.zeros((d0, c), device=src.device, dtype=torch.bfloat16)
    rows = torch.arange(d0, device=src.device)
    cols = rows + (int(r0) - int(c0))
    valid = (cols >= 0) & (cols < d1)
    if valid.any():
        rv = rows[valid]
        cv = cols[valid]
        diag[rv] = src[rv, cv].to(torch.bfloat16)
    return diag


def _restore_diag_1d(out: torch.Tensor, diag_1d: torch.Tensor, r0: int, c0: int) -> torch.Tensor:
    """Overwrite exact ``i == j`` entries in ``out [d0, d1, 128]`` from compact 1D ``diag_1d [d0, 128]``."""
    d0, d1, _ = out.shape
    rows = torch.arange(d0, device=out.device)
    cols = rows + (int(r0) - int(c0))
    valid = (cols >= 0) & (cols < d1)
    if valid.any():
        rv = rows[valid]
        cv = cols[valid]
        out[rv, cv] = diag_1d[rv].to(out.dtype)
    return out


def compute_exact_bytes_per_pair(fmt: str, n: int) -> dict[str, Any]:
    """Compute exact allocated tensor byte counts for full ``[N, N, 128]`` pair storage."""
    pairs = n * n
    nt = (n + TILE_SPATIAL - 1) // TILE_SPATIAL
    if fmt == "de0_t16_nvfp4_4b4b":
        gpu_bytes = pairs * 64 + pairs * 8 + nt * nt * 4 + n * C_PAIR * 2
        host_bytes = pairs * 64 + pairs * 8 + nt * nt * 4
    elif fmt == "de0_t16_i4_i4lo":
        gpu_bytes = pairs * 64 + nt * nt * K_NVFP4 * 2 + n * C_PAIR * 2
        host_bytes = pairs * 64 + nt * nt * K_NVFP4 * 2
    elif fmt in RESIDUAL_PAIR_FORMATS:
        g_bp, h_bp = RESIDUAL_PAIR_FORMATS[fmt]
        gpu_bytes = pairs * g_bp
        host_bytes = pairs * h_bp
    else:
        raise ValueError(f"unsupported pair format {fmt!r}")

    return {
        "fmt": fmt,
        "n": int(n),
        "gpu_bytes": int(gpu_bytes),
        "host_bytes": int(host_bytes),
        "total_bytes": int(gpu_bytes + host_bytes),
        "gpu_bytes_per_pair": float(gpu_bytes) / float(pairs),
        "host_bytes_per_pair": float(host_bytes) / float(pairs),
        "total_bytes_per_pair": float(gpu_bytes + host_bytes) / float(pairs),
    }


def _tile_amax_16x16(xf_off: torch.Tensor) -> torch.Tensor:
    d0, d1, _ = xf_off.shape
    p0 = round_up(d0, TILE_SPATIAL)
    p1 = round_up(d1, TILE_SPATIAL)
    if p0 != d0 or p1 != d1:
        buf = torch.zeros((p0, p1, C_PAIR), device=xf_off.device, dtype=torch.float32)
        buf[:d0, :d1] = xf_off
    else:
        buf = xf_off
    tiles = buf.view(p0 // TILE_SPATIAL, TILE_SPATIAL, p1 // TILE_SPATIAL, TILE_SPATIAL, C_PAIR)
    return tiles.abs().amax(dim=(1, 3, 4))


def _tile_group_amax_16x16(xf_off: torch.Tensor) -> torch.Tensor:
    d0, d1, _ = xf_off.shape
    p0 = round_up(d0, TILE_SPATIAL)
    p1 = round_up(d1, TILE_SPATIAL)
    if p0 != d0 or p1 != d1:
        buf = torch.zeros((p0, p1, C_PAIR), device=xf_off.device, dtype=torch.float32)
        buf[:d0, :d1] = xf_off
    else:
        buf = xf_off
    tiles = buf.view(p0 // TILE_SPATIAL, TILE_SPATIAL, p1 // TILE_SPATIAL, TILE_SPATIAL, K_NVFP4, G_NVFP4)
    return tiles.abs().amax(dim=(1, 3, 5))


def _expand_tile_scalar(t: torch.Tensor, d0: int, d1: int) -> torch.Tensor:
    rep = t.repeat_interleave(TILE_SPATIAL, dim=0).repeat_interleave(TILE_SPATIAL, dim=1)
    return rep[:d0, :d1]


# ------------------------------------------------------------------ Exact PyTorch References


@torch.no_grad()
def pack_de0_t16_nvfp4_4b4b_torch(
    band: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    delta: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Pack ``[d0, d1, 128]`` BF16 band into ``de0_t16_nvfp4_4b4b`` with compact 1D ``[d0, 128]`` diagonal."""
    if r0 % TILE_SPATIAL != 0 or c0 % TILE_SPATIAL != 0:
        raise ValueError(f"r0={r0}, c0={c0} must be multiples of {TILE_SPATIAL}")
    d0, d1, c = band.shape
    if c != C_PAIR:
        raise ValueError(f"expected C={C_PAIR}, got {c}")
    src = (band.float() + delta.float()) if delta is not None else band.float()
    dmask = _diag_mask(r0, c0, d0, d1, band.device)
    diag_1d = _extract_diag_1d(src, r0, c0)
    xf_off = torch.where(dmask.unsqueeze(-1), torch.zeros_like(src), src)

    g_amax_hi = _tile_amax_16x16(xf_off)
    g_scale_hi = (g_amax_hi / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)
    gs_hi_exp = _expand_tile_scalar(g_scale_hi, d0, d1).unsqueeze(-1)

    grp = xf_off.view(d0, d1, K_NVFP4, G_NVFP4)
    amax_hi = grp.abs().amax(dim=-1)
    s_hi_fp8 = (amax_hi / (E2M1_MAX * gs_hi_exp)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    s_hi_f32 = s_hi_fp8.float().clamp_min(E4M3_MIN_POS)
    z_hi_zero = amax_hi <= 0.0
    s_hi_u8 = torch.where(z_hi_zero, torch.zeros_like(s_hi_f32), s_hi_f32).to(torch.float8_e4m3fn).view(torch.uint8)
    s_hi_eff = torch.where(z_hi_zero, torch.ones_like(s_hi_f32), s_hi_f32 * gs_hi_exp)
    q_hi_codes = encode_e2m1_codes(
        torch.where(z_hi_zero.unsqueeze(-1), torch.zeros_like(grp), grp / s_hi_eff.unsqueeze(-1)).view(d0, d1, C_PAIR)
    )
    q_hi_pack = pack_e2m1_nibbles(q_hi_codes)
    hi_rec = (
        unpack_e2m1_nibbles(q_hi_pack).view(d0, d1, K_NVFP4, G_NVFP4)
        * (s_hi_u8.view(torch.float8_e4m3fn).float() * gs_hi_exp).unsqueeze(-1)
    ).view(d0, d1, C_PAIR)

    res = torch.where(dmask.unsqueeze(-1), torch.zeros_like(xf_off), xf_off - hi_rec)
    g_amax_lo = _tile_amax_16x16(res)
    g_scale_lo = (g_amax_lo / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)
    gs_lo_exp = _expand_tile_scalar(g_scale_lo, d0, d1).unsqueeze(-1)

    res_grp = res.view(d0, d1, K_NVFP4, G_NVFP4)
    amax_lo = res_grp.abs().amax(dim=-1)
    s_lo_fp8 = (amax_lo / (E2M1_MAX * gs_lo_exp)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    s_lo_f32 = s_lo_fp8.float().clamp_min(E4M3_MIN_POS)
    z_lo_zero = amax_lo <= 0.0
    s_lo_u8 = torch.where(z_lo_zero, torch.zeros_like(s_lo_f32), s_lo_f32).to(torch.float8_e4m3fn).view(torch.uint8)
    s_lo_eff = torch.where(z_lo_zero, torch.ones_like(s_lo_f32), s_lo_f32 * gs_lo_exp)
    q_lo_codes = encode_e2m1_codes(
        torch.where(z_lo_zero.unsqueeze(-1), torch.zeros_like(res_grp), res_grp / s_lo_eff.unsqueeze(-1)).view(
            d0, d1, C_PAIR
        )
    )
    q_lo_pack = pack_e2m1_nibbles(q_lo_codes)

    return {
        "z_hi": torch.cat((q_hi_pack, s_hi_u8), dim=-1).contiguous(),
        "z_lo": torch.cat((q_lo_pack, s_lo_u8), dim=-1).contiguous(),
        "g_scale_hi": g_scale_hi.contiguous(),
        "g_scale_lo": g_scale_lo.contiguous(),
        "diag_1d": diag_1d.contiguous(),
    }


@torch.no_grad()
def unpack_de0_t16_nvfp4_4b4b_torch(
    packed: dict[str, torch.Tensor],
    *,
    r0: int = 0,
    c0: int = 0,
    include_lo: bool = True,
) -> torch.Tensor:
    z_hi = packed["z_hi"]
    d0, d1, _ = z_hi.shape
    gs_hi = _expand_tile_scalar(packed["g_scale_hi"], d0, d1).unsqueeze(-1)
    q_hi = unpack_e2m1_nibbles(z_hi[..., :64]).view(d0, d1, K_NVFP4, G_NVFP4)
    s_hi = z_hi[..., 64:72].contiguous().view(torch.float8_e4m3fn).float() * gs_hi
    out = (q_hi * s_hi.unsqueeze(-1)).view(d0, d1, C_PAIR)

    if include_lo and packed.get("z_lo") is not None:
        z_lo = packed["z_lo"]
        gs_lo = _expand_tile_scalar(packed["g_scale_lo"], d0, d1).unsqueeze(-1)
        q_lo = unpack_e2m1_nibbles(z_lo[..., :64]).view(d0, d1, K_NVFP4, G_NVFP4)
        s_lo = z_lo[..., 64:72].contiguous().view(torch.float8_e4m3fn).float() * gs_lo
        out = out + (q_lo * s_lo.unsqueeze(-1)).view(d0, d1, C_PAIR)

    out_bf16 = out.to(torch.bfloat16)
    return _restore_diag_1d(out_bf16, packed["diag_1d"], r0, c0)


@torch.no_grad()
def pack_de0_t16_i4_i4lo_torch(
    band: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    delta: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if r0 % TILE_SPATIAL != 0 or c0 % TILE_SPATIAL != 0:
        raise ValueError(f"r0={r0}, c0={c0} must be multiples of {TILE_SPATIAL}")
    d0, d1, c = band.shape
    if c != C_PAIR:
        raise ValueError(f"expected C={C_PAIR}, got {c}")
    src = (band.float() + delta.float()) if delta is not None else band.float()
    dmask = _diag_mask(r0, c0, d0, d1, band.device)
    diag_1d = _extract_diag_1d(src, r0, c0)
    xf_off = torch.where(dmask.unsqueeze(-1), torch.zeros_like(src), src)

    amax_hi = _tile_group_amax_16x16(xf_off)
    s_hi_fp16 = (amax_hi / INT4_QMAX).clamp(max=65504.0).to(torch.float16)
    s_hi_exp = _expand_tile_scalar(s_hi_fp16.float(), d0, d1)
    s_hi_safe = torch.where(s_hi_exp > SCALE_FLOOR, s_hi_exp, torch.ones_like(s_hi_exp))

    grp = xf_off.view(d0, d1, K_NVFP4, G_NVFP4)
    q_hi = torch.where(
        (s_hi_exp > SCALE_FLOOR).unsqueeze(-1),
        torch.clamp(torch.round(grp / s_hi_safe.unsqueeze(-1)), -INT4_QMAX, INT4_QMAX),
        torch.zeros_like(grp),
    )
    z_hi = pack_e2m1_nibbles((q_hi.to(torch.int32) + INT4_BIAS).to(torch.uint8).view(d0, d1, C_PAIR))
    hi_rec = (q_hi * s_hi_exp.unsqueeze(-1)).view(d0, d1, C_PAIR)

    res = torch.where(dmask.unsqueeze(-1), torch.zeros_like(xf_off), xf_off - hi_rec)
    amax_lo = _tile_group_amax_16x16(res)
    s_lo_fp16 = (amax_lo / INT4_QMAX).clamp(max=65504.0).to(torch.float16)
    s_lo_exp = _expand_tile_scalar(s_lo_fp16.float(), d0, d1)
    s_lo_safe = torch.where(s_lo_exp > SCALE_FLOOR, s_lo_exp, torch.ones_like(s_lo_exp))

    res_grp = res.view(d0, d1, K_NVFP4, G_NVFP4)
    q_lo = torch.where(
        (s_lo_exp > SCALE_FLOOR).unsqueeze(-1),
        torch.clamp(torch.round(res_grp / s_lo_safe.unsqueeze(-1)), -INT4_QMAX, INT4_QMAX),
        torch.zeros_like(res_grp),
    )
    z_lo = pack_e2m1_nibbles((q_lo.to(torch.int32) + INT4_BIAS).to(torch.uint8).view(d0, d1, C_PAIR))

    return {
        "z_hi": z_hi.contiguous(),
        "z_lo": z_lo.contiguous(),
        "s_hi": s_hi_fp16.contiguous(),
        "s_lo": s_lo_fp16.contiguous(),
        "diag_1d": diag_1d.contiguous(),
    }


@torch.no_grad()
def unpack_de0_t16_i4_i4lo_torch(
    packed: dict[str, torch.Tensor],
    *,
    r0: int = 0,
    c0: int = 0,
    include_lo: bool = True,
) -> torch.Tensor:
    z_hi = packed["z_hi"]
    d0, d1, _ = z_hi.shape
    s_hi = _expand_tile_scalar(packed["s_hi"].float(), d0, d1)
    p_hi = z_hi.to(torch.int32)
    q_hi = torch.stack(((p_hi & 0x0F) - INT4_BIAS, ((p_hi >> 4) & 0x0F) - INT4_BIAS), dim=-1)
    out = (q_hi.view(d0, d1, K_NVFP4, G_NVFP4).float() * s_hi.unsqueeze(-1)).view(d0, d1, C_PAIR)

    if include_lo and packed.get("z_lo") is not None:
        z_lo = packed["z_lo"]
        s_lo = _expand_tile_scalar(packed["s_lo"].float(), d0, d1)
        p_lo = z_lo.to(torch.int32)
        q_lo = torch.stack(((p_lo & 0x0F) - INT4_BIAS, ((p_lo >> 4) & 0x0F) - INT4_BIAS), dim=-1)
        out = out + (q_lo.view(d0, d1, K_NVFP4, G_NVFP4).float() * s_lo.unsqueeze(-1)).view(d0, d1, C_PAIR)

    out_bf16 = out.to(torch.bfloat16)
    return _restore_diag_1d(out_bf16, packed["diag_1d"], r0, c0)


# ------------------------------------------------------------------ Fused Triton Kernels (CUDA)

if _triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _encode_e2m1_triton(x):
        ax = tl.abs(x)
        code = tl.zeros_like(ax).to(tl.int32) + 6
        code = tl.where(ax > 5.0, 7, code)
        code = tl.where(ax < 3.5, 5, code)
        code = tl.where(ax <= 2.5, 4, code)
        code = tl.where(ax < 1.75, 3, code)
        code = tl.where(ax <= 1.25, 2, code)
        code = tl.where(ax < 0.75, 1, code)
        code = tl.where(ax <= 0.25, 0, code)
        sign = tl.where(x < 0.0, 8, tl.zeros_like(code))
        return (code | sign).to(tl.uint8)

    @triton.jit
    def _decode_e2m1_triton(code):
        mag = (code & 7).to(tl.int32)
        val = tl.zeros_like(mag).to(tl.float32) + 6.0
        val = tl.where(mag == 0, 0.0, val)
        val = tl.where(mag == 1, 0.5, val)
        val = tl.where(mag == 2, 1.0, val)
        val = tl.where(mag == 3, 1.5, val)
        val = tl.where(mag == 4, 2.0, val)
        val = tl.where(mag == 5, 3.0, val)
        val = tl.where(mag == 6, 4.0, val)
        is_neg = (code & 8) != 0
        return tl.where(is_neg, -val, val)

    @triton.jit(do_not_specialize=["d0", "d1", "r0", "c0", "nt_c"])
    def _pack_nvfp4_4b4b_tile16_kernel(
        src_ptr,
        delta_ptr,
        z_hi_u8_ptr,
        z_hi_fp8_ptr,
        z_lo_u8_ptr,
        z_lo_fp8_ptr,
        g_hi_ptr,
        g_lo_ptr,
        diag_1d_ptr,
        d0,
        d1,
        r0,
        c0,
        nt_c,
        HAS_DELTA: tl.constexpr,
    ):
        """Vectorized self-contained 16x16-tile fused Triton packer (64-bit offsets, tl.div_rn, 1D diag)."""
        tr = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)

        r_base = tr * 16
        c_base = tc * 16
        dc_offs = tl.arange(0, 16).to(tl.int64)
        c_vec = c_base + dc_offs  # [16]
        c_valid = c_vec < d1
        offs8 = tl.arange(0, 8).to(tl.int64)
        evens = offs8 * 2
        odds = evens + 1
        zeros16 = tl.zeros([16], dtype=tl.int64)
        c_2688 = tl.full((), 2688.0, dtype=tl.float32)
        c_6 = tl.full((), 6.0, dtype=tl.float32)

        # Pass 1: exact off-diagonal 16x16 tile amax -> g_scale_hi.
        g_amax_hi = tl.full((), 0.0, dtype=tl.float32)
        for dr in range(16):
            r = r_base + dr
            if r < d0:
                off_mask = c_valid & ((r + r0) != (c_vec + c0))
                pair_base = (r * d1 + c_vec)[:, None] * 128
                m2d = off_mask[:, None]
                for g in tl.static_range(8):
                    xe = tl.load(src_ptr + pair_base + (g * 16 + evens)[None, :], mask=m2d, other=0.0).to(tl.float32)
                    xo = tl.load(src_ptr + pair_base + (g * 16 + odds)[None, :], mask=m2d, other=0.0).to(tl.float32)
                    if HAS_DELTA:
                        xe = xe + tl.load(delta_ptr + pair_base + (g * 16 + evens)[None, :], mask=m2d, other=0.0).to(tl.float32)
                        xo = xo + tl.load(delta_ptr + pair_base + (g * 16 + odds)[None, :], mask=m2d, other=0.0).to(tl.float32)
                    me = tl.max(tl.max(tl.abs(xe), axis=1), axis=0)
                    mo = tl.max(tl.max(tl.abs(xo), axis=1), axis=0)
                    g_amax_hi = tl.maximum(g_amax_hi, tl.maximum(me, mo))
        g_hi = tl.maximum(tl.div_rn(g_amax_hi, c_2688), 1e-30)
        tl.store(g_hi_ptr + tr * nt_c + tc, g_hi)

        # Pass 2: pack z_hi, store compact 1D i == j BF16 only on diagonal hits, compute residual g_scale_lo.
        g_amax_lo = tl.full((), 0.0, dtype=tl.float32)
        for dr in range(16):
            r = r_base + dr
            if r < d0:
                is_diag = c_valid & ((r + r0) == (c_vec + c0))
                off_mask = c_valid & (~is_diag)
                pair_idx = r * d1 + c_vec
                pair_in = pair_idx[:, None] * 128
                pair_out = pair_idx[:, None] * 72
                diag_row_base = (r * 128 + zeros16)[:, None]
                c_mask2d = c_valid[:, None]
                diag_mask2d = is_diag[:, None]
                for g in tl.static_range(8):
                    ch_e = (g * 16 + evens)[None, :]
                    ch_o = (g * 16 + odds)[None, :]
                    xe = tl.load(src_ptr + pair_in + ch_e, mask=c_mask2d, other=0.0).to(tl.float32)
                    xo = tl.load(src_ptr + pair_in + ch_o, mask=c_mask2d, other=0.0).to(tl.float32)
                    if HAS_DELTA:
                        xe = xe + tl.load(delta_ptr + pair_in + ch_e, mask=c_mask2d, other=0.0).to(tl.float32)
                        xo = xo + tl.load(delta_ptr + pair_in + ch_o, mask=c_mask2d, other=0.0).to(tl.float32)

                    # Masked store writes only the single diagonal row entry into 1D diag_1d[r, 0..127].
                    tl.store(diag_1d_ptr + diag_row_base + ch_e, xe.to(tl.bfloat16), mask=diag_mask2d)
                    tl.store(diag_1d_ptr + diag_row_base + ch_o, xo.to(tl.bfloat16), mask=diag_mask2d)

                    xe_off = tl.where(off_mask[:, None], xe, tl.zeros_like(xe))
                    xo_off = tl.where(off_mask[:, None], xo, tl.zeros_like(xo))
                    amax_hi = tl.maximum(tl.max(tl.abs(xe_off), axis=1), tl.max(tl.abs(xo_off), axis=1))
                    s_hi_ideal = tl.minimum(tl.div_rn(amax_hi, c_6 * g_hi), 448.0)
                    s_hi_fp8 = s_hi_ideal.to(tl.float8e4nv)
                    s_hi_f32 = tl.maximum(s_hi_fp8.to(tl.float32), 2.0**-9)
                    s_hi_clean = tl.where(amax_hi > 0.0, s_hi_f32, tl.zeros_like(s_hi_f32)).to(tl.float8e4nv)
                    s_hi_eff = tl.where(amax_hi > 0.0, s_hi_clean.to(tl.float32) * g_hi, tl.zeros_like(s_hi_f32) + 1.0)

                    ce_hi = tl.where(
                        (amax_hi > 0.0)[:, None],
                        _encode_e2m1_triton(tl.div_rn(xe_off, s_hi_eff[:, None])),
                        tl.zeros([16, 8], dtype=tl.uint8),
                    )
                    co_hi = tl.where(
                        (amax_hi > 0.0)[:, None],
                        _encode_e2m1_triton(tl.div_rn(xo_off, s_hi_eff[:, None])),
                        tl.zeros([16, 8], dtype=tl.uint8),
                    )
                    tl.store(z_hi_u8_ptr + pair_out + (g * 8 + offs8)[None, :], (ce_hi | (co_hi << 4)).to(tl.uint8), mask=c_mask2d)
                    tl.store(z_hi_fp8_ptr + pair_idx * 72 + 64 + g, s_hi_clean, mask=c_valid)

                    s_hi_real = (s_hi_clean.to(tl.float32) * g_hi)[:, None]
                    re = xe_off - _decode_e2m1_triton(ce_hi) * s_hi_real
                    ro = xo_off - _decode_e2m1_triton(co_hi) * s_hi_real
                    rme = tl.max(tl.max(tl.abs(re), axis=1), axis=0)
                    rmo = tl.max(tl.max(tl.abs(ro), axis=1), axis=0)
                    g_amax_lo = tl.maximum(g_amax_lo, tl.maximum(rme, rmo))
        g_lo = tl.maximum(tl.div_rn(g_amax_lo, c_2688), 1e-30)
        tl.store(g_lo_ptr + tr * nt_c + tc, g_lo)

        # Pass 3: pack z_lo from L1-resident src + z_hi using exact g_scale_lo.
        for dr in range(16):
            r = r_base + dr
            if r < d0:
                off_mask = c_valid & ((r + r0) != (c_vec + c0))
                pair_idx = r * d1 + c_vec
                pair_in = pair_idx[:, None] * 128
                pair_out = pair_idx[:, None] * 72
                c_mask2d = c_valid[:, None]
                for g in tl.static_range(8):
                    ch_e = (g * 16 + evens)[None, :]
                    ch_o = (g * 16 + odds)[None, :]
                    xe = tl.load(src_ptr + pair_in + ch_e, mask=c_mask2d, other=0.0).to(tl.float32)
                    xo = tl.load(src_ptr + pair_in + ch_o, mask=c_mask2d, other=0.0).to(tl.float32)
                    if HAS_DELTA:
                        xe = xe + tl.load(delta_ptr + pair_in + ch_e, mask=c_mask2d, other=0.0).to(tl.float32)
                        xo = xo + tl.load(delta_ptr + pair_in + ch_o, mask=c_mask2d, other=0.0).to(tl.float32)
                    p_hi = tl.load(z_hi_u8_ptr + pair_out + (g * 8 + offs8)[None, :], mask=c_mask2d, other=0)
                    s_hi_fp8 = tl.load(z_hi_fp8_ptr + pair_idx * 72 + 64 + g, mask=c_valid, other=0.0)
                    s_hi_val = (s_hi_fp8.to(tl.float32) * g_hi)[:, None]
                    re = tl.where(off_mask[:, None], xe - _decode_e2m1_triton(p_hi & 0x0F) * s_hi_val, tl.zeros_like(xe))
                    ro = tl.where(off_mask[:, None], xo - _decode_e2m1_triton((p_hi >> 4) & 0x0F) * s_hi_val, tl.zeros_like(xo))

                    amax_lo = tl.maximum(tl.max(tl.abs(re), axis=1), tl.max(tl.abs(ro), axis=1))
                    s_lo_ideal = tl.minimum(tl.div_rn(amax_lo, c_6 * g_lo), 448.0)
                    s_lo_fp8 = s_lo_ideal.to(tl.float8e4nv)
                    s_lo_f32 = tl.maximum(s_lo_fp8.to(tl.float32), 2.0**-9)
                    s_lo_clean = tl.where(amax_lo > 0.0, s_lo_f32, tl.zeros_like(s_lo_f32)).to(tl.float8e4nv)
                    s_lo_eff = tl.where(amax_lo > 0.0, s_lo_clean.to(tl.float32) * g_lo, tl.zeros_like(s_lo_f32) + 1.0)
                    ce_lo = tl.where(
                        (amax_lo > 0.0)[:, None],
                        _encode_e2m1_triton(tl.div_rn(re, s_lo_eff[:, None])),
                        tl.zeros([16, 8], dtype=tl.uint8),
                    )
                    co_lo = tl.where(
                        (amax_lo > 0.0)[:, None],
                        _encode_e2m1_triton(tl.div_rn(ro, s_lo_eff[:, None])),
                        tl.zeros([16, 8], dtype=tl.uint8),
                    )
                    tl.store(z_lo_u8_ptr + pair_out + (g * 8 + offs8)[None, :], (ce_lo | (co_lo << 4)).to(tl.uint8), mask=c_mask2d)
                    tl.store(z_lo_fp8_ptr + pair_idx * 72 + 64 + g, s_lo_clean, mask=c_valid)

    @triton.jit(do_not_specialize=["d1", "m_pairs", "r0", "c0", "nt_c"])
    def _unpack_nvfp4_4b4b_vec_kernel(
        z_hi_u8_ptr,
        z_hi_fp8_ptr,
        z_lo_u8_ptr,
        z_lo_fp8_ptr,
        g_hi_ptr,
        g_lo_ptr,
        diag_1d_ptr,
        out_ptr,
        d1,
        m_pairs,
        r0,
        c0,
        nt_c,
        HAS_LO: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Vectorized ``BLOCK_P``-pair coalesced Triton unpacker (64-bit offsets, direct FP8 view)."""
        pid_b = tl.program_id(0).to(tl.int64)
        p_offs = pid_b * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < m_pairs
        r = p_offs // d1
        c = p_offs - r * d1
        is_diag = p_mask & ((r + r0) == (c + c0))

        tile_idx = (r // 16) * nt_c + (c // 16)
        g_hi = tl.load(g_hi_ptr + tile_idx, mask=p_mask, other=0.0).to(tl.float32)
        g_lo = tl.load(g_lo_ptr + tile_idx, mask=p_mask, other=0.0).to(tl.float32) if HAS_LO else tl.zeros_like(g_hi)

        offs8 = tl.arange(0, 8).to(tl.int64)
        evens = offs8 * 2
        odds = evens + 1
        in_base = p_offs[:, None] * 72
        out_base = p_offs[:, None] * 128
        m2d = p_mask[:, None]
        d2d = is_diag[:, None]

        for g in tl.static_range(8):
            ch_e = (g * 16 + evens)[None, :]
            ch_o = (g * 16 + odds)[None, :]
            p_hi = tl.load(z_hi_u8_ptr + in_base + (g * 8 + offs8)[None, :], mask=m2d, other=0)
            s_hi_fp8 = tl.load(z_hi_fp8_ptr + p_offs * 72 + 64 + g, mask=p_mask, other=0.0)
            s_hi = (s_hi_fp8.to(tl.float32) * g_hi)[:, None]
            ve = _decode_e2m1_triton(p_hi & 0x0F) * s_hi
            vo = _decode_e2m1_triton((p_hi >> 4) & 0x0F) * s_hi
            if HAS_LO:
                p_lo = tl.load(z_lo_u8_ptr + in_base + (g * 8 + offs8)[None, :], mask=m2d, other=0)
                s_lo_fp8 = tl.load(z_lo_fp8_ptr + p_offs * 72 + 64 + g, mask=p_mask, other=0.0)
                s_lo = (s_lo_fp8.to(tl.float32) * g_lo)[:, None]
                ve = ve + _decode_e2m1_triton(p_lo & 0x0F) * s_lo
                vo = vo + _decode_e2m1_triton((p_lo >> 4) & 0x0F) * s_lo

            diag_e = tl.load(diag_1d_ptr + r[:, None] * 128 + ch_e, mask=d2d, other=0.0).to(tl.float32)
            diag_o = tl.load(diag_1d_ptr + r[:, None] * 128 + ch_o, mask=d2d, other=0.0).to(tl.float32)
            ve = tl.where(d2d, diag_e, ve)
            vo = tl.where(d2d, diag_o, vo)
            tl.store(out_ptr + out_base + ch_e, ve.to(tl.bfloat16), mask=m2d)
            tl.store(out_ptr + out_base + ch_o, vo.to(tl.bfloat16), mask=m2d)

    @triton.jit(do_not_specialize=["d1", "m_pairs", "r0", "c0", "nt_c"])
    def _unpack_i4_i4lo_vec_kernel(
        z_hi_ptr,
        z_lo_ptr,
        s_hi_ptr,
        s_lo_ptr,
        diag_1d_ptr,
        out_ptr,
        d1,
        m_pairs,
        r0,
        c0,
        nt_c,
        HAS_LO: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        p_offs = pid_b * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < m_pairs
        r = p_offs // d1
        c = p_offs - r * d1
        is_diag = p_mask & ((r + r0) == (c + c0))
        tile_base = ((r // 16) * nt_c + (c // 16)) * 8

        offs8 = tl.arange(0, 8).to(tl.int64)
        evens = offs8 * 2
        odds = evens + 1
        in_base = p_offs[:, None] * 64
        out_base = p_offs[:, None] * 128
        m2d = p_mask[:, None]
        d2d = is_diag[:, None]

        for g in tl.static_range(8):
            ch_e = (g * 16 + evens)[None, :]
            ch_o = (g * 16 + odds)[None, :]
            p_hi = tl.load(z_hi_ptr + in_base + (g * 8 + offs8)[None, :], mask=m2d, other=0).to(tl.int32)
            s_hi = tl.load(s_hi_ptr + tile_base + g, mask=p_mask, other=0.0).to(tl.float32)[:, None]
            ve = ((p_hi & 0x0F) - 8).to(tl.float32) * s_hi
            vo = (((p_hi >> 4) & 0x0F) - 8).to(tl.float32) * s_hi
            if HAS_LO:
                p_lo = tl.load(z_lo_ptr + in_base + (g * 8 + offs8)[None, :], mask=m2d, other=0).to(tl.int32)
                s_lo = tl.load(s_lo_ptr + tile_base + g, mask=p_mask, other=0.0).to(tl.float32)[:, None]
                ve = ve + ((p_lo & 0x0F) - 8).to(tl.float32) * s_lo
                vo = vo + (((p_lo >> 4) & 0x0F) - 8).to(tl.float32) * s_lo
            diag_e = tl.load(diag_1d_ptr + r[:, None] * 128 + ch_e, mask=d2d, other=0.0).to(tl.float32)
            diag_o = tl.load(diag_1d_ptr + r[:, None] * 128 + ch_o, mask=d2d, other=0.0).to(tl.float32)
            ve = tl.where(d2d, diag_e, ve)
            vo = tl.where(d2d, diag_o, vo)
            tl.store(out_ptr + out_base + ch_e, ve.to(tl.bfloat16), mask=m2d)
            tl.store(out_ptr + out_base + ch_o, vo.to(tl.bfloat16), mask=m2d)


@torch.no_grad()
def pack_de0_t16_nvfp4_4b4b_triton(
    band: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    delta: torch.Tensor | None = None,
    out_bufs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Self-contained fused 16x16-tile Triton GPU packer for ``de0_t16_nvfp4_4b4b``."""
    if not (band.is_cuda and _triton_available()):
        raise RuntimeError("pack_de0_t16_nvfp4_4b4b_triton requires CUDA and Triton")
    d0, d1, _ = band.shape
    nt_r = (d0 + TILE_SPATIAL - 1) // TILE_SPATIAL
    nt_c = (d1 + TILE_SPATIAL - 1) // TILE_SPATIAL
    src_b = band.contiguous()
    del_b = delta.contiguous() if delta is not None else src_b

    if out_bufs is None:
        z_hi = torch.empty((d0, d1, 72), device=band.device, dtype=torch.uint8)
        z_lo = torch.empty((d0, d1, 72), device=band.device, dtype=torch.uint8)
        g_scale_hi = torch.empty((nt_r, nt_c), device=band.device, dtype=torch.float32)
        g_scale_lo = torch.empty((nt_r, nt_c), device=band.device, dtype=torch.float32)
        diag_1d = torch.zeros((d0, C_PAIR), device=band.device, dtype=torch.bfloat16)
    else:
        z_hi = out_bufs["z_hi"]
        z_lo = out_bufs["z_lo"]
        g_scale_hi = out_bufs["g_scale_hi"]
        g_scale_lo = out_bufs["g_scale_lo"]
        diag_1d = out_bufs["diag_1d"]

    _pack_nvfp4_4b4b_tile16_kernel[(nt_r, nt_c)](
        src_b,
        del_b,
        z_hi,
        z_hi.view(torch.float8_e4m3fn),
        z_lo,
        z_lo.view(torch.float8_e4m3fn),
        g_scale_hi,
        g_scale_lo,
        diag_1d,
        d0,
        d1,
        r0,
        c0,
        nt_c,
        HAS_DELTA=delta is not None,
        num_warps=4,
    )
    return {
        "z_hi": z_hi,
        "z_lo": z_lo,
        "g_scale_hi": g_scale_hi,
        "g_scale_lo": g_scale_lo,
        "diag_1d": diag_1d,
    }


@torch.no_grad()
def unpack_de0_t16_nvfp4_4b4b_triton(
    packed: dict[str, torch.Tensor],
    out: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    include_lo: bool = True,
) -> torch.Tensor:
    z_hi = packed["z_hi"]
    d0, d1, _ = z_hi.shape
    z_lo = packed["z_lo"] if include_lo else z_hi
    m_pairs = d0 * d1
    block_p = 32
    grid = ((m_pairs + block_p - 1) // block_p,)
    _unpack_nvfp4_4b4b_vec_kernel[grid](
        z_hi,
        z_hi.view(torch.float8_e4m3fn),
        z_lo,
        z_lo.view(torch.float8_e4m3fn),
        packed["g_scale_hi"],
        packed["g_scale_lo"],
        packed["diag_1d"],
        out,
        d1,
        m_pairs,
        r0,
        c0,
        int(packed["g_scale_hi"].shape[1]),
        HAS_LO=include_lo,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out


@torch.no_grad()
def unpack_de0_t16_i4_i4lo_triton(
    packed: dict[str, torch.Tensor],
    out: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    include_lo: bool = True,
) -> torch.Tensor:
    z_hi = packed["z_hi"]
    d0, d1, _ = z_hi.shape
    z_lo = packed["z_lo"] if include_lo else z_hi
    m_pairs = d0 * d1
    block_p = 32
    grid = ((m_pairs + block_p - 1) // block_p,)
    _unpack_i4_i4lo_vec_kernel[grid](
        z_hi,
        z_lo,
        packed["s_hi"],
        packed["s_lo"],
        packed["diag_1d"],
        out,
        d1,
        m_pairs,
        r0,
        c0,
        int(packed["s_hi"].shape[1]),
        HAS_LO=include_lo,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out


def pcie_stretch_passes(band_bytes: int, min_bytes: int = MIN_PCIE_STRETCH_BYTES) -> int:
    if band_bytes <= 0:
        raise ValueError(f"band_bytes must be > 0, got {band_bytes}")
    return max(1, (int(min_bytes) + int(band_bytes) - 1) // int(band_bytes))


def _time_cuda_fn(fn, *, warmup: int = 3, repeats: int = 11) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(float(s.elapsed_time(e)))
    med = float(statistics.median(times))
    drop_first = float(statistics.median(times[1:])) if len(times) > 1 else med
    mn, mx = float(min(times)), float(max(times))
    return {
        "median_ms": round(med, 4),
        "drop_first_median_ms": round(drop_first, 4),
        "min_ms": round(mn, 4),
        "max_ms": round(mx, 4),
        "spread_pct": round(100.0 * (mx - mn) / med, 2) if med > 0.0 else 0.0,
        "repeats": int(repeats),
        "warmup": int(warmup),
    }


def evaluate_pair_stage0_verdict(pair_report: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    cand = pair_report.get("primary_candidate", "de0_t16_nvfp4_4b4b")
    shapes = pair_report.get("shapes", {})
    if not shapes:
        return {"verdict": "NO-GO", "reasons": ["no_pair_shapes_measured"]}

    for skey, srec in shapes.items():
        c_rec = srec.get("formats", {}).get(cand)
        i48_rec = srec.get("formats", {}).get("int4_i8lo")
        mx_rec = srec.get("formats", {}).get("mxfp8_i4lo")
        if not (c_rec and i48_rec and mx_rec):
            reasons.append(f"{skey}: missing format record")
            continue
        host_cut_pct = 100.0 * (1.0 - c_rec["bytes"]["host_bytes"] / i48_rec["bytes"]["host_bytes"])
        gpu_cut_vs_mx_pct = 100.0 * (1.0 - c_rec["bytes"]["gpu_bytes"] / mx_rec["bytes"]["gpu_bytes"])
        if host_cut_pct < 45.0:
            reasons.append(f"{skey}: host cut {host_cut_pct:.2f}% < 45.0%")
        if gpu_cut_vs_mx_pct < 45.0:
            reasons.append(f"{skey}: gpu cut vs mxfp8 {gpu_cut_vs_mx_pct:.2f}% < 45.0%")
        if not c_rec.get("triton_torch_parity_ok", False):
            reasons.append(f"{skey}: triton_vs_torch parity failed")
        if not c_rec.get("row_col_symmetry_ok", False):
            reasons.append(f"{skey}: row_vs_col symmetry failed")

        c_pack = float(c_rec["pack_ms"]["median_ms"])
        c_unp = float(c_rec["unpack_ms"]["median_ms"])
        b_pack = float(i48_rec["pack_ms"]["median_ms"])
        b_unp = float(i48_rec["unpack_ms"]["median_ms"])
        if min(c_pack, c_unp, b_pack, b_unp) <= 0.0:
            reasons.append(f"{skey}: zero timing measured")
        else:
            ratio = (c_pack + c_unp) / (b_pack + b_unp)
            if ratio > 1.15:
                reasons.append(f"{skey}: pack+unpack ratio {ratio:.3f}x > 1.15x")

    return {"verdict": "GO" if not reasons else "NO-GO", "primary_candidate": cand, "reasons": reasons}


def run_pair_4b4b_trial(
    device: torch.device,
    *,
    lengths: tuple[int, ...] = (4096, 8256),
    band_rows: int = 256,
    warmup: int = 3,
    repeats: int = 11,
    real_bands: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("run_pair_4b4b_trial requires CUDA")

    shapes_out: dict[str, Any] = {}
    for n in lengths:
        rb = (min(int(band_rows), int(n)) // TILE_SPATIAL) * TILE_SPATIAL
        if real_bands is not None and n in real_bands:
            band = real_bands[n][:rb, :n].to(device=device, dtype=torch.bfloat16).contiguous()
            input_origin = "real_af3_block0"
        else:
            gen = torch.Generator(device="cpu").manual_seed(72 + n)
            band = torch.randn((rb, n, C_PAIR), generator=gen, dtype=torch.bfloat16).to(device)
            idx = torch.arange(rb, device=device)
            band[idx, idx] *= 15.0
            input_origin = "generated_input"

        # 1. Parity & symmetry check on [64, 64, 128] sub-grid.
        sub = band[:64, :64].contiguous()
        ref_nv = pack_de0_t16_nvfp4_4b4b_torch(sub, r0=0, c0=0)
        tri_nv = pack_de0_t16_nvfp4_4b4b_triton(sub, r0=0, c0=0)
        unp_ref_nv = unpack_de0_t16_nvfp4_4b4b_torch(ref_nv, r0=0, c0=0)
        unp_tri_nv = unpack_de0_t16_nvfp4_4b4b_triton(tri_nv, torch.empty_like(sub), r0=0, c0=0)
        nv_parity_rms = float((unp_ref_nv.float() - unp_tri_nv.float()).pow(2).mean().sqrt().item())
        nv_parity_max = float((unp_ref_nv.float() - unp_tri_nv.float()).abs().max().item())
        sub_rms = max(float(sub.float().pow(2).mean().sqrt().item()), 1e-12)
        nv_diag_err = float(
            (unp_tri_nv[torch.arange(64), torch.arange(64)].float() - sub[torch.arange(64), torch.arange(64)].float())
            .abs()
            .max()
            .item()
        )

        sub_row = pack_de0_t16_nvfp4_4b4b_torch(sub[0:32, 32:64], r0=0, c0=32)
        sub_col = pack_de0_t16_nvfp4_4b4b_torch(sub[0:32, 32:64].transpose(0, 1).contiguous(), r0=32, c0=0)
        sym_err_nv = float(
            (
                unpack_de0_t16_nvfp4_4b4b_torch(sub_row, r0=0, c0=32).float()
                - unpack_de0_t16_nvfp4_4b4b_torch(sub_col, r0=32, c0=0).transpose(0, 1).float()
            ).abs().max().item()
        )

        ref_i4 = pack_de0_t16_i4_i4lo_torch(sub, r0=0, c0=0)
        unp_ref_i4 = unpack_de0_t16_i4_i4lo_torch(ref_i4, r0=0, c0=0)
        unp_tri_i4 = unpack_de0_t16_i4_i4lo_triton(ref_i4, torch.empty_like(sub), r0=0, c0=0)
        i4_parity_max = float((unp_ref_i4.float() - unp_tri_i4.float()).abs().max().item())

        sub_i4_row = pack_de0_t16_i4_i4lo_torch(sub[0:32, 32:64], r0=0, c0=32)
        sub_i4_col = pack_de0_t16_i4_i4lo_torch(sub[0:32, 32:64].transpose(0, 1).contiguous(), r0=32, c0=0)
        sym_err_i4 = float(
            (
                unpack_de0_t16_i4_i4lo_torch(sub_i4_row, r0=0, c0=32).float()
                - unpack_de0_t16_i4_i4lo_torch(sub_i4_col, r0=32, c0=0).transpose(0, 1).float()
            ).abs().max().item()
        )

        fmt_results: dict[str, Any] = {}
        out_bf16 = torch.empty_like(band)

        for sfmt in ("int4_i8lo", "mxfp8_i4lo"):
            g_bp, h_bp = RESIDUAL_PAIR_FORMATS[sfmt]
            z_hi = torch.empty((rb, n, g_bp), device=device, dtype=torch.uint8)
            z_lo = torch.empty((rb, n, h_bp), device=device, dtype=torch.uint8)
            pack_t = _time_cuda_fn(
                lambda _b=band, _h=z_hi, _l=z_lo, _f=sfmt: pack_residual_pair_band(_b, _h, _l, fmt=_f, backend="triton"),
                warmup=warmup,
                repeats=repeats,
            )
            unpack_t = _time_cuda_fn(
                lambda _h=z_hi, _l=z_lo, _o=out_bf16, _f=sfmt: unpack_residual_pair_band(
                    _h, _l, out=_o, fmt=_f, backend="triton"
                ),
                warmup=warmup,
                repeats=repeats,
            )
            rel_rmse = float(
                (out_bf16.float() - band.float()).pow(2).mean().sqrt().item()
                / max(float(band.float().pow(2).mean().sqrt().item()), 1e-12)
            )
            pin_lo = torch.empty_like(z_lo, device="cpu", pin_memory=True)
            pin_lo.copy_(z_lo, non_blocking=False)
            n_passes = pcie_stretch_passes(z_lo.nbytes)
            h2d_t = _time_cuda_fn(
                lambda _l=z_lo, _p=pin_lo, _k=n_passes: [_l.copy_(_p, non_blocking=True) for _ in range(_k)],
                warmup=1,
                repeats=5,
            )
            d2h_t = _time_cuda_fn(
                lambda _l=z_lo, _p=pin_lo, _k=n_passes: [_p.copy_(_l, non_blocking=True) for _ in range(_k)],
                warmup=1,
                repeats=5,
            )
            bytes_moved = int(z_lo.nbytes * n_passes)
            fmt_results[sfmt] = {
                "bytes": compute_exact_bytes_per_pair(sfmt, n),
                "band_host_nbytes": int(z_lo.nbytes),
                "pack_ms": pack_t,
                "unpack_ms": unpack_t,
                "rel_rmse": round(rel_rmse, 6),
                "pcie_stretch_passes": int(n_passes),
                "pcie_stretch_gib": round(bytes_moved / (1024**3), 3),
                "h2d_stretch_ms": h2d_t,
                "d2h_stretch_ms": d2h_t,
                "h2d_per_band_ms": round(h2d_t["median_ms"] / n_passes, 4),
                "d2h_per_band_ms": round(d2h_t["median_ms"] / n_passes, 4),
                "h2d_gib_per_s": round((bytes_moved / (1024**3)) / (h2d_t["median_ms"] / 1000.0), 2),
                "d2h_gib_per_s": round((bytes_moved / (1024**3)) / (d2h_t["median_ms"] / 1000.0), 2),
            }
            del z_hi, z_lo, pin_lo

        nv_init = pack_de0_t16_nvfp4_4b4b_triton(band, r0=0, c0=0)
        z_lo_nv = nv_init["z_lo"]
        gs_lo_nv = nv_init["g_scale_lo"]
        pack_nv_t = _time_cuda_fn(
            lambda _b=band, _ni=nv_init: pack_de0_t16_nvfp4_4b4b_triton(_b, r0=0, c0=0, out_bufs=_ni),
            warmup=warmup,
            repeats=repeats,
        )
        unpack_nv_t = _time_cuda_fn(
            lambda _ni=nv_init, _o=out_bf16: unpack_de0_t16_nvfp4_4b4b_triton(_ni, _o, r0=0, c0=0, include_lo=True),
            warmup=warmup,
            repeats=repeats,
        )
        rel_rmse_nv = float(
            (out_bf16.float() - band.float()).pow(2).mean().sqrt().item()
            / max(float(band.float().pow(2).mean().sqrt().item()), 1e-12)
        )
        pin_lo_nv = torch.empty_like(z_lo_nv, device="cpu", pin_memory=True)
        pin_lo_nv.copy_(z_lo_nv, non_blocking=False)
        n_passes_nv = pcie_stretch_passes(z_lo_nv.nbytes)
        h2d_nv_t = _time_cuda_fn(
            lambda _l=z_lo_nv, _p=pin_lo_nv, _k=n_passes_nv: [_l.copy_(_p, non_blocking=True) for _ in range(_k)],
            warmup=1,
            repeats=5,
        )
        d2h_nv_t = _time_cuda_fn(
            lambda _l=z_lo_nv, _p=pin_lo_nv, _k=n_passes_nv: [_p.copy_(_l, non_blocking=True) for _ in range(_k)],
            warmup=1,
            repeats=5,
        )
        bytes_moved_nv = int(z_lo_nv.nbytes * n_passes_nv)
        fmt_results["de0_t16_nvfp4_4b4b"] = {
            "bytes": compute_exact_bytes_per_pair("de0_t16_nvfp4_4b4b", n),
            "band_host_nbytes": int(z_lo_nv.nbytes + gs_lo_nv.nbytes),
            "band_diag_1d_nbytes": int(nv_init["diag_1d"].nbytes),
            "pack_ms": pack_nv_t,
            "unpack_ms": unpack_nv_t,
            "rel_rmse": round(rel_rmse_nv, 6),
            "triton_torch_parity_rms": round(nv_parity_rms, 6),
            "triton_torch_parity_max_abs": round(nv_parity_max, 6),
            "triton_torch_parity_ok": bool((nv_parity_rms / sub_rms) < 1e-3 and nv_diag_err == 0.0),
            "row_col_symmetry_max_abs": sym_err_nv,
            "row_col_symmetry_ok": bool(sym_err_nv == 0.0),
            "pcie_stretch_passes": int(n_passes_nv),
            "pcie_stretch_gib": round(bytes_moved_nv / (1024**3), 3),
            "h2d_stretch_ms": h2d_nv_t,
            "d2h_stretch_ms": d2h_nv_t,
            "h2d_per_band_ms": round(h2d_nv_t["median_ms"] / n_passes_nv, 4),
            "d2h_per_band_ms": round(d2h_nv_t["median_ms"] / n_passes_nv, 4),
            "h2d_gib_per_s": round((bytes_moved_nv / (1024**3)) / (h2d_nv_t["median_ms"] / 1000.0), 2),
            "d2h_gib_per_s": round((bytes_moved_nv / (1024**3)) / (d2h_nv_t["median_ms"] / 1000.0), 2),
        }
        del nv_init, z_lo_nv, pin_lo_nv

        i4_init = pack_de0_t16_i4_i4lo_torch(band, r0=0, c0=0)
        z_lo_i4 = i4_init["z_lo"]
        pack_i4_t = _time_cuda_fn(lambda _b=band: pack_de0_t16_i4_i4lo_torch(_b, r0=0, c0=0), warmup=1, repeats=5)
        unpack_i4_t = _time_cuda_fn(
            lambda _ii=i4_init, _o=out_bf16: unpack_de0_t16_i4_i4lo_triton(_ii, _o, r0=0, c0=0, include_lo=True),
            warmup=warmup,
            repeats=repeats,
        )
        rel_rmse_i4 = float(
            (out_bf16.float() - band.float()).pow(2).mean().sqrt().item()
            / max(float(band.float().pow(2).mean().sqrt().item()), 1e-12)
        )
        pin_lo_i4 = torch.empty_like(z_lo_i4, device="cpu", pin_memory=True)
        pin_lo_i4.copy_(z_lo_i4, non_blocking=False)
        n_passes_i4 = pcie_stretch_passes(z_lo_i4.nbytes)
        h2d_i4_t = _time_cuda_fn(
            lambda _l=z_lo_i4, _p=pin_lo_i4, _k=n_passes_i4: [_l.copy_(_p, non_blocking=True) for _ in range(_k)],
            warmup=1,
            repeats=5,
        )
        d2h_i4_t = _time_cuda_fn(
            lambda _l=z_lo_i4, _p=pin_lo_i4, _k=n_passes_i4: [_p.copy_(_l, non_blocking=True) for _ in range(_k)],
            warmup=1,
            repeats=5,
        )
        bytes_moved_i4 = int(z_lo_i4.nbytes * n_passes_i4)
        fmt_results["de0_t16_i4_i4lo"] = {
            "bytes": compute_exact_bytes_per_pair("de0_t16_i4_i4lo", n),
            "band_host_nbytes": int(z_lo_i4.nbytes + i4_init["s_lo"].nbytes),
            "band_diag_1d_nbytes": int(i4_init["diag_1d"].nbytes),
            "pack_ms": pack_i4_t,
            "unpack_ms": unpack_i4_t,
            "rel_rmse": round(rel_rmse_i4, 6),
            "triton_torch_parity_max_abs": round(i4_parity_max, 6),
            "triton_torch_parity_ok": bool(i4_parity_max == 0.0),
            "row_col_symmetry_max_abs": sym_err_i4,
            "row_col_symmetry_ok": bool(sym_err_i4 == 0.0),
            "pcie_stretch_passes": int(n_passes_i4),
            "pcie_stretch_gib": round(bytes_moved_i4 / (1024**3), 3),
            "h2d_stretch_ms": h2d_i4_t,
            "d2h_stretch_ms": d2h_i4_t,
            "h2d_per_band_ms": round(h2d_i4_t["median_ms"] / n_passes_i4, 4),
            "d2h_per_band_ms": round(d2h_i4_t["median_ms"] / n_passes_i4, 4),
            "h2d_gib_per_s": round((bytes_moved_i4 / (1024**3)) / (h2d_i4_t["median_ms"] / 1000.0), 2),
            "d2h_gib_per_s": round((bytes_moved_i4 / (1024**3)) / (d2h_i4_t["median_ms"] / 1000.0), 2),
        }

        shapes_out[f"n{n}"] = {
            "n": int(n),
            "band_rows": int(rb),
            "input_origin": input_origin,
            "formats": fmt_results,
        }
        del band, out_bf16, i4_init, z_lo_i4, pin_lo_i4
        gc.collect()
        torch.cuda.empty_cache()

    report = {"primary_candidate": "de0_t16_nvfp4_4b4b", "shapes": shapes_out}
    report["verdict"] = evaluate_pair_stage0_verdict(report)
    return report
