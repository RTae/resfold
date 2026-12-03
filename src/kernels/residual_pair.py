"""Layer 1 two-stage residual quantization primitives for 128-channel pair bands.

Implements the GPU-base + host-residual formats tested across Gates 52/57/59-B:
  - ``"mxfp8_i4lo"``: GPU ``MXFP8 E4M3 1x32`` (132 B/pair) + host ``INT4 1x32`` (72 B/pair)
  - ``"int4_i8lo"``:  GPU ``INT4 1x32`` (72 B/pair) + host ``INT8 1x32`` (136 B/pair)

Each function provides an exact PyTorch reference path (``backend="torch"``) alongside the
native Triton GPU kernels (``backend="triton"``) with explicit errors when CUDA/Triton is
absent (no silent fallback).
"""

from __future__ import annotations

import torch

from src.kernels import constants
from src.kernels._cute_common import cute_launcher
from src.kernels._triton_common import triton_launcher

__all__ = [
    "RESIDUAL_PAIR_FORMATS",
    "pack_residual_pair_add_band",
    "pack_residual_pair_band",
    "unpack_residual_pair_band",
    "unpack_residual_pair_hi_band",
]

_C = constants.RESIDUAL_PAIR_CHANNELS
_G = constants.RESIDUAL_PAIR_GROUP
_K = constants.RESIDUAL_PAIR_NUM_GROUPS

# (gpu_bytes_per_pair, host_bytes_per_pair)
RESIDUAL_PAIR_FORMATS: dict[str, tuple[int, int]] = {
    "mxfp8_i4lo": (_C + _K, _C // 2 + 2 * _K),       # (132, 72)
    "int4_i8lo": (_C // 2 + 2 * _K, _C + 2 * _K),     # (72, 136)
}


def _check_format(fmt: str) -> tuple[int, int]:
    if fmt not in RESIDUAL_PAIR_FORMATS:
        raise ValueError(f"residual pair fmt must be one of {tuple(RESIDUAL_PAIR_FORMATS)}, got {fmt!r}")
    return RESIDUAL_PAIR_FORMATS[fmt]


def _check_backend(backend: str) -> None:
    if backend not in ("torch", "triton", "cute"):
        raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")


def _check_bf16_band(band: torch.Tensor, name: str = "band") -> tuple[int, int]:
    if band.ndim != 3 or band.shape[2] != _C or band.dtype != torch.bfloat16 or not band.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous bfloat16 [D0, D1, {_C}], "
            f"got {band.dtype} {tuple(band.shape)}, contiguous={band.is_contiguous()}"
        )
    d0, d1, _ = band.shape
    if d0 < 1 or d1 < 1:
        raise ValueError(f"{name} spatial dimensions must be positive, got {(d0, d1)}")
    return d0, d1


def _check_hi_band(band: torch.Tensor, z_hi_slice: torch.Tensor, fmt: str) -> tuple[int, int]:
    hi_bytes, _ = _check_format(fmt)
    d0, d1 = _check_bf16_band(band)
    if z_hi_slice.ndim != 3 or tuple(z_hi_slice.shape) != (d0, d1, hi_bytes) or z_hi_slice.dtype != torch.uint8:
        raise ValueError(
            f"z_hi_slice must be uint8 {(d0, d1, hi_bytes)}, got {z_hi_slice.dtype} {tuple(z_hi_slice.shape)}"
        )
    if z_hi_slice.stride(2) != 1:
        raise ValueError(f"z_hi_slice last-dim stride must be 1, got {z_hi_slice.stride()}")
    if band.device != z_hi_slice.device:
        raise ValueError(f"band ({band.device}) and z_hi_slice ({z_hi_slice.device}) must share a device")
    return d0, d1


def _check_split_bands(
    band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    fmt: str,
) -> tuple[int, int]:
    d0, d1 = _check_hi_band(band, z_hi_slice, fmt)
    _, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
    if (
        z_lo_band.ndim != 3
        or tuple(z_lo_band.shape) != (d0, d1, lo_bytes)
        or z_lo_band.dtype != torch.uint8
        or not z_lo_band.is_contiguous()
    ):
        raise ValueError(
            f"z_lo_band must be contiguous uint8 {(d0, d1, lo_bytes)}, "
            f"got {z_lo_band.dtype} {tuple(z_lo_band.shape)}, contiguous={z_lo_band.is_contiguous()}"
        )
    if z_lo_band.device != band.device:
        raise ValueError(f"band ({band.device}) and z_lo_band ({z_lo_band.device}) must share a device")
    return d0, d1


def _ieee_div(x: torch.Tensor, divisor: float) -> torch.Tensor:
    return torch.div(x, torch.full((1,), divisor, device=x.device, dtype=x.dtype))


def _pack_u4_nibbles_torch(rem: torch.Tensor, dst: torch.Tensor, scale_slot_offset: int) -> torch.Tensor:
    """Quantize ``[D0, D1, K, G]`` into INT4 + FP16 scale at ``dst[..., :C//2]`` and ``dst.view(fp16)[..., off:]``."""
    d0, d1, _, _ = rem.shape
    r_amax = rem.abs().amax(dim=-1)
    s_f16 = _ieee_div(r_amax, constants.RESIDUAL_PAIR_INT4_QMAX).clamp(
        min=constants.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=constants.RESIDUAL_PAIR_FP16_MAX
    ).to(torch.float16)
    s = s_f16.to(torch.float32)
    safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
    q = torch.where(
        s.unsqueeze(-1) > 0.0,
        torch.round(torch.div(rem, safe_s.unsqueeze(-1)).clamp(
            -constants.RESIDUAL_PAIR_INT4_QMAX, constants.RESIDUAL_PAIR_INT4_QMAX
        )),
        torch.zeros_like(rem),
    )
    q_u4 = (q + constants.RESIDUAL_PAIR_INT4_BIAS).to(torch.int32).view(d0, d1, _K, _G // 2, 2)
    packed = (q_u4[..., 0] | (q_u4[..., 1] << 4)).to(torch.uint8).reshape(d0, d1, _C // 2)
    dst[..., :_C // 2].copy_(packed)
    dst.view(torch.float16)[..., scale_slot_offset:scale_slot_offset + _K].copy_(s_f16)
    return q * s.unsqueeze(-1)


def _unpack_u4_nibbles_torch(src: torch.Tensor, scale_slot_offset: int) -> torch.Tensor:
    """Dequantize ``[D0, D1, C//2]`` INT4 nibbles + FP16 scales into ``[D0, D1, K, G]`` float32."""
    d0, d1, _ = src.shape
    packed = src[..., :_C // 2].to(torch.int32).view(d0, d1, _K, _G // 2)
    q_even = ((packed & 0x0F) - constants.RESIDUAL_PAIR_INT4_BIAS).to(torch.float32)
    q_odd = (((packed >> 4) & 0x0F) - constants.RESIDUAL_PAIR_INT4_BIAS).to(torch.float32)
    q = torch.stack((q_even, q_odd), dim=-1).view(d0, d1, _K, _G)
    s = src.view(torch.float16)[..., scale_slot_offset:scale_slot_offset + _K].to(torch.float32)
    return q * s.unsqueeze(-1)


def _pack_z_tensor_torch(xf: torch.Tensor, z_hi_slice: torch.Tensor, z_lo_band: torch.Tensor, fmt: str) -> None:
    d0, d1, _ = xf.shape
    groups = xf.view(d0, d1, _K, _G)
    if fmt == "mxfp8_i4lo":
        amax = groups.abs().amax(dim=-1)
        ratio = _ieee_div(amax.clamp_min(constants.RESIDUAL_PAIR_AMAX_FLOOR_MXFP8), constants.RESIDUAL_PAIR_E4M3_MAX)
        bits = ratio.view(torch.int32)
        exp_f = (bits >> 23) & 0xFF
        has_mant = ((bits & 0x7FFFFF) != 0).to(torch.int32)
        ue = (exp_f + has_mant).clamp(constants.RESIDUAL_PAIR_UE8M0_MIN, constants.RESIDUAL_PAIR_UE8M0_MAX)
        scale_hi = (ue << 23).view(torch.float32)

        q_fp8 = torch.div(groups, scale_hi.unsqueeze(-1)).clamp(
            -constants.RESIDUAL_PAIR_E4M3_MAX, constants.RESIDUAL_PAIR_E4M3_MAX
        ).to(torch.float8_e4m3fn)
        x_hi = q_fp8.to(torch.float32) * scale_hi.unsqueeze(-1)

        z_hi_slice[..., :_C].copy_(q_fp8.view(torch.uint8).reshape(d0, d1, _C))
        z_hi_slice[..., _C:_C + _K].copy_(ue.to(torch.uint8))
        _pack_u4_nibbles_torch(groups - x_hi, z_lo_band, _C // 4)
        return

    x_hi = _pack_u4_nibbles_torch(groups, z_hi_slice, _C // 4)
    rem = groups - x_hi
    r_amax = rem.abs().amax(dim=-1)
    s_lo_f16 = _ieee_div(r_amax, constants.RESIDUAL_PAIR_INT8_QMAX).clamp(
        min=constants.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=constants.RESIDUAL_PAIR_FP16_MAX
    ).to(torch.float16)
    s_lo = s_lo_f16.to(torch.float32)
    safe_sl = torch.where(s_lo > 0.0, s_lo, torch.ones_like(s_lo))
    q_lo = torch.where(
        s_lo.unsqueeze(-1) > 0.0,
        torch.round(torch.div(rem, safe_sl.unsqueeze(-1)).clamp(
            -constants.RESIDUAL_PAIR_INT8_QMAX, constants.RESIDUAL_PAIR_INT8_QMAX
        )),
        torch.zeros_like(rem),
    )
    q_lo_u8 = (q_lo.to(torch.int32) + constants.RESIDUAL_PAIR_INT8_BIAS).to(torch.uint8).reshape(d0, d1, _C)
    z_lo_band[..., :_C].copy_(q_lo_u8)
    z_lo_band.view(torch.float16)[..., _C // 2:_C // 2 + _K].copy_(s_lo_f16)


def _unpack_z_band_torch(
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor | None,
    out: torch.Tensor,
    fmt: str,
) -> torch.Tensor:
    d0, d1, _ = out.shape
    if fmt == "mxfp8_i4lo":
        q_fp8 = z_hi_slice[..., :_C].contiguous().view(torch.float8_e4m3fn).to(torch.float32).view(d0, d1, _K, _G)
        ue = z_hi_slice[..., _C:_C + _K].to(torch.int32)
        scale_hi = (ue << 23).view(torch.float32)
        rec = q_fp8 * scale_hi.unsqueeze(-1)
        if z_lo_band is not None:
            rec = rec + _unpack_u4_nibbles_torch(z_lo_band, _C // 4)
        out.copy_(rec.reshape(d0, d1, _C).to(torch.bfloat16))
        return out

    rec = _unpack_u4_nibbles_torch(z_hi_slice, _C // 4)
    if z_lo_band is not None:
        q_lo = (z_lo_band[..., :_C].to(torch.int32) - constants.RESIDUAL_PAIR_INT8_BIAS).to(torch.float32).view(
            d0, d1, _K, _G
        )
        s_lo = z_lo_band.view(torch.float16)[..., _C // 2:_C // 2 + _K].to(torch.float32)
        rec = rec + q_lo * s_lo.unsqueeze(-1)
    out.copy_(rec.reshape(d0, d1, _C).to(torch.bfloat16))
    return out


@torch.no_grad()
def pack_residual_pair_band(
    band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    *,
    fmt: str,
    backend: str = "triton",
) -> None:
    """Pack a contiguous BF16 band ``[D0, D1, 128]`` into GPU ``z_hi_slice`` and residual ``z_lo_band``."""
    _check_split_bands(band, z_hi_slice, z_lo_band, fmt)
    _check_backend(backend)
    if backend == "torch":
        _pack_z_tensor_torch(band.to(torch.float32), z_hi_slice, z_lo_band, fmt)
        return
    if backend == "cute":
        cute_launcher("_residual_pair_cute", band).pack_residual_pair_band_cute(band, z_hi_slice, z_lo_band, fmt=fmt)
    else:
        launcher = triton_launcher("_residual_pair_triton", band)
        launcher.pack_residual_pair_band_triton(band, z_hi_slice, z_lo_band, fmt=fmt)


@torch.no_grad()
def pack_residual_pair_add_band(
    base_band: torch.Tensor,
    delta_band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    *,
    fmt: str,
    backend: str = "triton",
) -> None:
    """Fused residual update + pack of ``base_band + delta_band`` into ``z_hi_slice`` and ``z_lo_band``."""
    d0, d1 = _check_split_bands(base_band, z_hi_slice, z_lo_band, fmt)
    dd0, dd1 = _check_bf16_band(delta_band, "delta_band")
    if (dd0, dd1) != (d0, d1):
        raise ValueError(f"delta_band spatial shape {(dd0, dd1)} != base_band {(d0, d1)}")
    if delta_band.device != base_band.device:
        raise ValueError(f"base_band ({base_band.device}) and delta_band ({delta_band.device}) must share a device")
    _check_backend(backend)
    if backend == "torch":
        _pack_z_tensor_torch(base_band.to(torch.float32) + delta_band.to(torch.float32), z_hi_slice, z_lo_band, fmt)
        return
    if backend == "cute":
        cute_launcher("_residual_pair_cute", base_band).pack_residual_pair_band_cute(
            base_band, z_hi_slice, z_lo_band, fmt=fmt, delta_band=delta_band
        )
    else:
        launcher = triton_launcher("_residual_pair_triton", base_band)
        launcher.pack_residual_pair_band_triton(base_band, z_hi_slice, z_lo_band, fmt=fmt, delta_band=delta_band)


@torch.no_grad()
def unpack_residual_pair_band(
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    *,
    out: torch.Tensor,
    fmt: str,
    backend: str = "triton",
) -> torch.Tensor:
    """Unpack ``z_hi_slice + z_lo_band`` into contiguous BF16 ``out [D0, D1, 128]``."""
    _check_split_bands(out, z_hi_slice, z_lo_band, fmt)
    _check_backend(backend)
    if backend == "torch":
        return _unpack_z_band_torch(z_hi_slice, z_lo_band, out, fmt)
    if backend == "cute":
        return cute_launcher("_residual_pair_cute", out).unpack_residual_pair_band_cute(
            z_hi_slice, z_lo_band, out=out, fmt=fmt
        )
    launcher = triton_launcher("_residual_pair_triton", out)
    return launcher.unpack_residual_pair_band_triton(z_hi_slice, z_lo_band, out=out, fmt=fmt)


@torch.no_grad()
def unpack_residual_pair_hi_band(
    z_hi_slice: torch.Tensor,
    *,
    out: torch.Tensor,
    fmt: str,
    backend: str = "triton",
) -> torch.Tensor:
    """Zero-PCIe GPU-base-only unpack of ``z_hi_slice`` into contiguous BF16 ``out [D0, D1, 128]``."""
    _check_hi_band(out, z_hi_slice, fmt)
    _check_backend(backend)
    if backend == "torch":
        return _unpack_z_band_torch(z_hi_slice, None, out, fmt)
    if backend == "cute":
        return cute_launcher("_residual_pair_cute", out).unpack_residual_pair_band_cute(
            z_hi_slice, None, out=out, fmt=fmt
        )
    launcher = triton_launcher("_residual_pair_triton", out)
    return launcher.unpack_residual_pair_band_triton(z_hi_slice, None, out=out, fmt=fmt)
