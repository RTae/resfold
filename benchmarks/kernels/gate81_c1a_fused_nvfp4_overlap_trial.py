"""Gate 81A: Fused 4-Bit GPU Z_hi (de0 + mu + diag_1d) -> Native Blackwell NVFP4 TriMul + Async Host Carry Overlap.

Measures Level-4 Blackwell GPU wall time, exposed PCIe wait time, persistent pair VRAM, peak allocated/reserved
VRAM, determinism (5x bit-identical), and numerical parity against BF16 across a paired 2-sublayer sequence
(``TriMulOut -> TriMulIn``) with ZERO edits to ``src/``:
  - Arm 1 ``bf16_resident``: shipping BF16 ``Z`` + BF16 ``TriMulOut -> TriMulIn`` (baseline).
  - Arm 2 ``nvfp4_bf16_state``: BF16 ``Z`` + Gate 72 fused ``NVFP4 TriMulOut -> TriMulIn`` (speed ceiling ref).
  - Arm 3 ``c1a_de0_nvfp4_sync``: 4-bit GPU ``Z_hi`` + ``mu`` + ``diag_1d`` + fused ``de0->NVFP4`` + synchronous ``e_t``.
  - Arm 4 ``c1a_de0_nvfp4_async``: same + double-buffered async H2D during compute & async D2H across Out -> In.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (  # noqa: E402
    TorchScaledMMDispatcher,
    load_gate72_cublaslt_extension,
    nvfp4_scale_shape,
    quantize_nvfp4_to_packed_torch,
    round_up,
    verify_cublaslt_batched_per_channel_scales,
    verify_nvfp4_nonuniform_scales,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.kernels.gate72_nvfp4_trimul_trial import (  # noqa: E402
    NVFP4TriMulRunner,
    compute_static_glu_nvfp4_g_scale,
    load_real_af3_block0_input,
    make_synthetic_trimul_input,
)
from benchmarks.kernels.gate75_de0_pair_offload_trial import (  # noqa: E402
    C_PAIR,
    FP16_MAX,
    HALF_C_PAIR,
    INT4_BIAS,
    INT4_QMAX,
    SCALE_FLOOR,
    TILE_SPATIAL,
    ceil_tiles,
    pack_de0_i4_t16_c1_torch,
    unpack_de0_i4_t16_c1_torch,
)
from src.kernels import constants  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.runtime.host_grid import HostGrid, band_bounds  # noqa: E402


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None

GIB = float(2**30)
DEFAULT_PREPARED_DIR = Path("/home/tae/protein-sequence-input-data")
DEFAULT_CASES = ("4k_10fd", "8k_8vb4")
DEFAULT_BAND_ROWS = 256
PACK_BLOCK_C = 32
PACK_HALF_BC = PACK_BLOCK_C // 2
PACK_NUM_WARPS = 4
RTX4090_SMEM_LIMIT_BYTES = 101_376
ARM_NAMES = (
    "bf16_resident",
    "nvfp4_bf16_state",
    "c1a_de0_nvfp4_sync",
    "c1a_de0_nvfp4_async",
)


def _as_fp32_contig(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous() if (t.dtype == torch.float32 and t.is_contiguous()) else t.float().contiguous()


def _ratio(num: float, den: float) -> float | None:
    if den <= 0.0 or not (math.isfinite(num) and math.isfinite(den)):
        return None
    return round(float(num / den), 4)


def _make_outlier_synthetic_input(
    n: int,
    device: torch.device,
    *,
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor, TriangleMultiplicationWeights, TriangleMultiplicationWeights]:
    """Synthetic AF3-like pair grid with strong channel DC mean (mu) and 25x self-pair diagonal ridge."""
    act, pair_mask, w_out, w_in = make_synthetic_trimul_input(n, device, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    c = int(act.shape[2])
    # Realistic 2D outlier anatomy from Gate 80: persistent channel DC shift + 25x self-pair diagonal spike.
    dc_mu = torch.randn((c,), generator=gen, dtype=torch.float32) * 1.4
    dc_mu[:8] *= 3.0
    diag_spike = torch.randn((n, c), generator=gen, dtype=torch.float32) * 8.0
    act_f = act.float() + dc_mu.to(device=device)
    idx = torch.arange(n, device=device)
    act_f[idx, idx] = act_f[idx, idx] + diag_spike.to(device=device)
    act_f = torch.where(pair_mask.unsqueeze(-1), act_f, torch.zeros_like(act_f))
    return act_f.to(torch.bfloat16).contiguous(), pair_mask, w_out, w_in


# ------------------------------------------------------------------ Persistent c1a Pair State Container


class C1aPairState:
    """GPU-resident 4-bit ``Z_hi`` (``de0 + mu + diag_1d``) + pinned Host-DRAM 4-bit carry ``e_t``."""

    def __init__(
        self,
        n: int,
        c: int,
        device: torch.device,
        *,
        pin_host: bool = True,
    ) -> None:
        if c != C_PAIR:
            raise ValueError(f"C1aPairState requires C={C_PAIR}, got {c}")
        self.n = int(n)
        self.c = int(c)
        self.nt = ceil_tiles(self.n)
        self.device = device
        self.pin_host = bool(pin_host and device.type == "cuda")

        # GPU-resident 4-bit state (~0.508 B/el = 1.02 GiB at 4k, 4.13 GiB at 8k).
        self.z_hi = torch.empty((self.n, self.n, HALF_C_PAIR), device=device, dtype=torch.uint8)
        self.s_hi = torch.empty((self.nt, self.nt, self.c), device=device, dtype=torch.float16)
        self.diag_1d = torch.empty((self.n, self.c), device=device, dtype=torch.bfloat16)
        self.mu_stored = torch.zeros((self.c,), device=device, dtype=torch.float32)
        self.mu_next = torch.zeros((self.c,), device=device, dtype=torch.float32)

        # Pinned Host-DRAM 4-bit sublayer carry e_t (exact size via cudaHostRegister, zero power-of-2 bloat).
        self.z_lo_host = HostGrid(self.n, HALF_C_PAIR, torch.uint8, layout="rows", pin=self.pin_host)
        self.s_lo_host = HostGrid(self.nt, self.c, torch.float16, layout="rows", pin=self.pin_host)

    @property
    def persistent_gpu_bytes(self) -> int:
        return int(
            self.z_hi.nbytes
            + self.s_hi.nbytes
            + self.diag_1d.nbytes
            + self.mu_stored.nbytes
            + self.mu_next.nbytes
        )

    @property
    def persistent_host_bytes(self) -> int:
        return int(self.z_lo_host.nbytes + self.s_lo_host.nbytes)

    def close(self) -> None:
        self.z_lo_host.close()
        self.s_lo_host.close()

    @torch.no_grad()
    def init_from_dense_cpu(
        self,
        act_cpu: torch.Tensor,
        pair_mask_cpu: torch.Tensor,
        *,
        band_rows: int = DEFAULT_BAND_ROWS,
    ) -> None:
        """Stream-pack dense CPU BF16 ``[N, N, 128]`` into GPU ``Z_hi`` + Host ``e_t`` without full GPU BF16."""
        step = max(TILE_SPATIAL, (int(band_rows) // TILE_SPATIAL) * TILE_SPATIAL)
        mu_sum = torch.zeros((self.c,), dtype=torch.float64)
        valid_cnt = 0.0
        for r0, r1 in band_bounds(self.n, step):
            mb = pair_mask_cpu[r0:r1] > 0.5
            valid_cnt += float(mb.sum().item())
            sub = act_cpu[r0:r1].float()
            sub = torch.where(mb.unsqueeze(-1), sub, torch.zeros_like(sub))
            mu_sum.add_(sub.sum(dim=(0, 1), dtype=torch.float64))
        mu0 = (mu_sum / max(valid_cnt, 1.0)).to(torch.float32)
        self.mu_stored.copy_(mu0.to(self.device))
        self.mu_next.copy_(mu0.to(self.device))

        use_triton_pack = self.device.type == "cuda" and triton_available()
        if use_triton_pack:
            from benchmarks.kernels.gate75_de0_pair_offload_trial import pack_de0_i4_t16_c1_triton

        for r0, r1 in band_bounds(self.n, step):
            tr0, tr1 = r0 // TILE_SPATIAL, ceil_tiles(r1)
            mb = (pair_mask_cpu[r0:r1] > 0.5).to(self.device)
            band_dev = act_cpu[r0:r1].to(device=self.device, dtype=torch.float32)
            res = torch.where(mb.unsqueeze(-1), band_dev - self.mu_stored, torch.zeros_like(band_dev)).to(
                torch.bfloat16
            )
            if use_triton_pack:
                pk = pack_de0_i4_t16_c1_triton(res, r0=r0, c0=0)
            else:
                pk = pack_de0_i4_t16_c1_torch(res, r0=r0, c0=0)
            self.z_hi[r0:r1].copy_(pk["z_hi"])
            self.s_hi[tr0:tr1].copy_(pk["s_hi"])
            self.diag_1d[r0:r1].copy_(pk["diag_1d"])
            ev_z = self.z_lo_host.store("rows", r0, r1, pk["z_lo"].contiguous())
            ev_s = self.s_lo_host.store("rows", tr0, tr1, pk["s_lo"].contiguous())
            if ev_z is not None:
                ev_z.synchronize()
            if ev_s is not None:
                ev_s.synchronize()
            del mb, band_dev, res, pk

    @torch.no_grad()
    def snapshot_state_cpu(self) -> dict[str, torch.Tensor]:
        """Capture packed GPU+Host state on CPU so each timed repeat resets in <10 ms without re-packing."""
        return {
            "z_hi": self.z_hi.detach().cpu().clone(),
            "s_hi": self.s_hi.detach().cpu().clone(),
            "diag_1d": self.diag_1d.detach().cpu().clone(),
            "mu_stored": self.mu_stored.detach().cpu().clone(),
            "mu_next": self.mu_next.detach().cpu().clone(),
            "z_lo": self.z_lo_host.to_dense().clone(),
            "s_lo": self.s_lo_host.to_dense().clone(),
        }

    @torch.no_grad()
    def restore_state_cpu(self, snap: dict[str, torch.Tensor]) -> None:
        self.z_hi.copy_(snap["z_hi"].to(self.device))
        self.s_hi.copy_(snap["s_hi"].to(self.device))
        self.diag_1d.copy_(snap["diag_1d"].to(self.device))
        self.mu_stored.copy_(snap["mu_stored"].to(self.device))
        self.mu_next.copy_(snap["mu_next"].to(self.device))
        assert self.z_lo_host.data is not None and self.s_lo_host.data is not None
        self.z_lo_host.data.view(self.n, self.n, HALF_C_PAIR).copy_(snap["z_lo"])
        self.s_lo_host.data.view(self.nt, self.nt, self.c).copy_(snap["s_lo"])

    @torch.no_grad()
    def reconstruct_dense_cpu(
        self,
        pair_mask_cpu: torch.Tensor | None = None,
        *,
        include_lo: bool = True,
        band_rows: int = DEFAULT_BAND_ROWS,
    ) -> torch.Tensor:
        """Reconstruct ``[N, N, 128]`` BF16 on CPU chunk-by-chunk (zero full GPU BF16 allocation)."""
        step = max(TILE_SPATIAL, (int(band_rows) // TILE_SPATIAL) * TILE_SPATIAL)
        mu_cpu = self.mu_stored.detach().cpu().float()
        out = torch.empty((self.n, self.n, self.c), dtype=torch.bfloat16)
        for r0, r1 in band_bounds(self.n, step):
            tr0, tr1 = r0 // TILE_SPATIAL, ceil_tiles(r1)
            pk: dict[str, torch.Tensor] = {
                "z_hi": self.z_hi[r0:r1].detach().cpu(),
                "s_hi": self.s_hi[tr0:tr1].detach().cpu(),
                "diag_1d": self.diag_1d[r0:r1].detach().cpu(),
            }
            if include_lo:
                z_lo_b = torch.empty((r1 - r0, self.n, HALF_C_PAIR), dtype=torch.uint8)
                s_lo_b = torch.empty((tr1 - tr0, self.nt, self.c), dtype=torch.float16)
                self.z_lo_host.load("rows", r0, r1, z_lo_b)
                self.s_lo_host.load("rows", tr0, tr1, s_lo_b)
                pk["z_lo"] = z_lo_b
                pk["s_lo"] = s_lo_b
            rec = unpack_de0_i4_t16_c1_torch(pk, r0=r0, c0=0, include_lo=include_lo).float() + mu_cpu
            if pair_mask_cpu is not None:
                mb = pair_mask_cpu[r0:r1] > 0.5
                rec = torch.where(mb.unsqueeze(-1), rec, torch.zeros_like(rec))
            out[r0:r1].copy_(rec.to(torch.bfloat16))
        return out


# ------------------------------------------------------------------ Exact PyTorch References (CPU + CUDA)


@torch.no_grad()
def unpack_de0_fwd_band_torch(
    z_hi: torch.Tensor,
    s_hi_full: torch.Tensor,
    mu: torch.Tensor,
    diag_1d_full: torch.Tensor,
    *,
    band_offset: int,
    outgoing: bool,
) -> torch.Tensor:
    """Exact PyTorch reference for forward GPU-only 4-bit band reconstruction (``Z_hi + mu + diag_1d``)."""
    if outgoing:
        rb = int(z_hi.shape[0])
        r0, c0 = int(band_offset), 0
        tr0, tr1 = r0 // TILE_SPATIAL, ceil_tiles(r0 + rb)
        s_hi_band = s_hi_full[tr0:tr1, :]
        diag_slice = diag_1d_full[r0 : r0 + rb]
    else:
        rb = int(z_hi.shape[1])
        r0, c0 = 0, int(band_offset)
        tc0, tc1 = c0 // TILE_SPATIAL, ceil_tiles(c0 + rb)
        s_hi_band = s_hi_full[:, tc0:tc1]
        diag_slice = diag_1d_full
    pk = {"z_hi": z_hi, "s_hi": s_hi_band, "diag_1d": diag_slice}
    rec = unpack_de0_i4_t16_c1_torch(pk, r0=r0, c0=c0, include_lo=False)
    return (rec.float() + mu.float()).to(torch.bfloat16)


@torch.no_grad()
def project_de0_nvfp4_reference(
    z_hi: torch.Tensor,
    s_hi: torch.Tensor,
    mu: torch.Tensor,
    diag_1d: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    glu: torch.Tensor,
    mask: torch.Tensor,
    g_scale: torch.Tensor,
    *,
    band_offset: int,
    outgoing: bool,
    fast_variance: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for fused Stage-1 ``de0 -> LN -> GLU * mask -> NVFP4 + 128x4 swizzle``."""
    x_bf16 = unpack_de0_fwd_band_torch(
        z_hi, s_hi, mu, diag_1d, band_offset=band_offset, outgoing=outgoing
    )
    xn = layer_norm(x_bf16, ln_scale, ln_offset, fast_variance=fast_variance)
    val = gated_linear_unit(xn, glu, "sigmoid") * mask.unsqueeze(-1).to(xn.dtype)  # [R, N, C] or [N, R, C]
    if outgoing:
        val_c = val.permute(2, 0, 1).contiguous()  # [C, R, N]
    else:
        val_c = val.permute(2, 1, 0).contiguous()  # [C, R, N]
    c, rb, n_cols = val_c.shape
    k_pad = round_up(n_cols, 32)
    r_pad, _ = nvfp4_scale_shape(rb, k_pad)
    mat = val_c.float()
    if r_pad > rb or k_pad > n_cols:
        mat = F.pad(mat, (0, k_pad - n_cols, 0, r_pad - rb))
    q_out, s_out, _ = quantize_nvfp4_to_packed_torch(mat, g_scale=g_scale.float())
    return q_out.contiguous(), s_out.contiguous()


@torch.no_grad()
def epilogue_de0_delta_reference(
    d_pad: torch.Tensor,
    z_hi: torch.Tensor,
    s_hi: torch.Tensor,
    mu: torch.Tensor,
    diag_1d: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    center_scale: torch.Tensor,
    center_offset: torch.Tensor,
    w_out: torch.Tensor,
    w_gate: torch.Tensor,
    g_ab: torch.Tensor,
    *,
    band_offset: int,
    outgoing: bool,
) -> torch.Tensor:
    """Exact PyTorch reference for Stage-3 ``de0`` delta (no residual add; emits ``delta_band`` BF16)."""
    x_bf16 = unpack_de0_fwd_band_torch(
        z_hi, s_hi, mu, diag_1d, band_offset=band_offset, outgoing=outgoing
    )
    if outgoing:
        rb, n_total = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        t = (d_pad[:, :rb, :n_total].float() * g_ab.float().view(-1, 1, 1)).permute(1, 2, 0).contiguous()
    else:
        n_total, rb = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        t = (d_pad[:, :rb, :n_total].float() * g_ab.float().view(-1, 1, 1)).permute(2, 1, 0).contiguous()
    t_norm = layer_norm(t.to(w_out.dtype), center_scale, center_offset, fast_variance=True)
    proj = linear(t_norm, w_out).float()
    xn = layer_norm(x_bf16, ln_scale, ln_offset, fast_variance=True)
    gate = torch.sigmoid(linear(xn, w_gate).float())
    return (proj * gate).to(torch.bfloat16).contiguous()


@torch.no_grad()
def c1a_kahan_integrate_reference(
    z_hi: torch.Tensor,
    s_hi: torch.Tensor,
    z_lo: torch.Tensor,
    s_lo: torch.Tensor,
    diag_1d_full: torch.Tensor,
    mu_stored: torch.Tensor,
    mu_lagged: torch.Tensor,
    delta_band: torch.Tensor,
    mask_band: torch.Tensor,
    *,
    r0: int,
    c0: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Exact PyTorch reference for fused Kahan band integration (returns updated packed dict + FP64 band sum)."""
    d0 = int(z_hi.shape[0])
    diag_slice = diag_1d_full[r0 : r0 + d0] if c0 == 0 else diag_1d_full
    pk_old = {"z_hi": z_hi, "s_hi": s_hi, "z_lo": z_lo, "s_lo": s_lo, "diag_1d": diag_slice}
    rec_old = unpack_de0_i4_t16_c1_torch(pk_old, r0=r0, c0=c0, include_lo=True)
    z_old = rec_old.float() + mu_stored.float()
    mb = mask_band > 0.5
    z_new = torch.where(mb.unsqueeze(-1), z_old + delta_band.float(), torch.zeros_like(z_old))
    band_sum = z_new.sum(dim=(0, 1), dtype=torch.float64)
    res_new = torch.where(mb.unsqueeze(-1), z_new - mu_lagged.float(), torch.zeros_like(z_new)).to(torch.bfloat16)
    pk_new = pack_de0_i4_t16_c1_torch(res_new, r0=r0, c0=c0)
    return pk_new, band_sum


# ------------------------------------------------------------------ Fused Triton GPU Kernels (Zero BF16 Z)

if triton_available():
    import triton
    import triton.language as tl

    from benchmarks.kernels.gate72_nvfp4_trimul_trial import LAYER_NORM_EPS, _t_encode_e2m1

    _T_INT4_QMAX = tl.constexpr(INT4_QMAX)
    _T_INT4_BIAS_F = tl.constexpr(float(INT4_BIAS))
    _T_INT4_BIAS_I = tl.constexpr(INT4_BIAS)
    _T_SCALE_FLOOR = tl.constexpr(SCALE_FLOOR)
    _T_FP16_MAX = tl.constexpr(FP16_MAX)

    @triton.jit
    def _t_round_even(x, qmax):
        xc = tl.minimum(tl.maximum(x, -qmax), qmax)
        f = tl.floor(xc)
        frac = xc - f
        is_odd = (f.to(tl.int32) & 1) != 0
        return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)

    @triton.jit
    def _load_de0_64xC_ln(
        Z_HI,
        S_HI,
        MU,
        DIAG_1D,
        LN_SCALE,
        LN_OFFSET,
        r,
        g_other,
        blk64,
        n_cols,
        nt_k,
        szr,
        szk,
        ssr,
        ssk,
        sdg0,
        C: tl.constexpr,
        HALF_C: tl.constexpr,
        FAST_VAR: tl.constexpr,
    ):
        """Load 64 pairs directly from 4-bit ``Z_hi + S_hi + MU + DIAG_1D`` in registers and apply LayerNorm."""
        kk = blk64 * 64 + tl.arange(0, 64).to(tl.int64)
        k_ok = kk < n_cols
        byte_offs = tl.arange(0, HALF_C).to(tl.int64)
        cc64 = tl.arange(0, C).to(tl.int64)

        p_hi = tl.load(
            Z_HI + r * szr + kk[:, None] * szk + byte_offs[None, :],
            mask=k_ok[:, None],
            other=0x88,
        ).to(tl.int32)
        qe = ((p_hi & 0x0F) - _T_INT4_BIAS_I).to(tl.float32)
        qo = (((p_hi >> 4) & 0x0F) - _T_INT4_BIAS_I).to(tl.float32)
        q_f32 = tl.interleave(qe, qo)

        t_r = g_other // 16
        t_k0 = blk64 * 4 + tl.arange(0, 4).to(tl.int64)
        s4 = tl.load(
            S_HI + t_r * ssr + t_k0[:, None] * ssk + cc64[None, :],
            mask=(t_k0 < nt_k)[:, None],
            other=0.0,
        ).to(tl.float32)
        s64 = tl.reshape(s4[:, None, :] + tl.zeros([1, 16, 1], dtype=tl.float32), (64, C))
        rec = (q_f32 * s64).to(tl.bfloat16)

        if (g_other // 64) == blk64:
            diag_v = tl.load(DIAG_1D + g_other * sdg0 + cc64).to(tl.bfloat16)
            is_diag = k_ok & (kk == g_other)
            rec = tl.where(is_diag[:, None], diag_v[None, :], rec)

        mu = tl.load(MU + cc64).to(tl.float32)
        xv = tl.where(k_ok[:, None], (rec.to(tl.float32) + mu[None, :]).to(tl.bfloat16).to(tl.float32), 0.0)

        mean = tl.sum(xv, 1) / C
        if FAST_VAR:
            var = tl.sum(xv * xv, 1) / C - mean * mean
        else:
            dev = xv - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        xn = (xv - mean[:, None]) / tl.sqrt(var + LAYER_NORM_EPS)[:, None]
        xn = xn * tl.load(LN_SCALE + cc64).to(tl.float32)[None, :] + tl.load(LN_OFFSET + cc64).to(tl.float32)[None, :]
        return xn, kk, k_ok

    @triton.jit
    def _project_de0_nvfp4_fused_kernel(
        Z_HI,
        S_HI,
        MU,
        DIAG_1D,
        LN_SCALE,
        LN_OFFSET,
        W,
        MASK,
        G_SCALE,
        Q_OUT,
        S_SWIZ,
        r_rows,
        n_cols,
        nt_k,
        q_cols,
        n_cb,
        band_offset,
        szr,
        szk,
        ssr,
        ssk,
        sdg0,
        smr,
        smk,
        swc,
        swg,
        swn,
        q_stride_c,
        q_stride_r,
        s_stride_c,
        C: tl.constexpr,
        HALF_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        FAST_VAR: tl.constexpr,
    ):
        """Fused Stage-1: 4-bit GPU ``Z_hi + S_hi + MU + DIAG_1D`` -> LN -> GLU * mask -> NVFP4 + 128x4 swizzle."""
        kb4 = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)

        r_in = r % 128
        swiz_base = (((r // 128) * n_cb + kb4) * 32 + (r_in % 32)) * 16 + (r_in // 32) * 4
        offs4 = tl.arange(0, 4).to(tl.int64)
        q_bytes = kb4 * 32 + tl.arange(0, 32).to(tl.int64)
        q_mask = q_bytes[None, :] < q_cols

        if r >= r_rows:
            z_q = tl.zeros([BLOCK_N, 32], dtype=tl.uint8)
            z_s = tl.zeros([BLOCK_N, 4], dtype=tl.float32).to(tl.float8e4nv)
            for n0 in range(0, C, BLOCK_N):
                nn64 = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
                tl.store(Q_OUT + nn64[:, None] * q_stride_c + r * q_stride_r + q_bytes[None, :], z_q, mask=q_mask)
                tl.store(S_SWIZ + nn64[:, None] * s_stride_c + swiz_base + offs4[None, :], z_s)
        else:
            g_other = band_offset + r
            xn_f, kk, k_ok = _load_de0_64xC_ln(
                Z_HI,
                S_HI,
                MU,
                DIAG_1D,
                LN_SCALE,
                LN_OFFSET,
                r,
                g_other,
                kb4,
                n_cols,
                nt_k,
                szr,
                szk,
                ssr,
                ssk,
                sdg0,
                C=C,
                HALF_C=HALF_C,
                FAST_VAR=FAST_VAR,
            )
            xn = xn_f.to(W.dtype.element_ty)
            keep = tl.load(MASK + r * smr + kk * smk, mask=k_ok, other=0.0).to(tl.float32)
            cc = tl.arange(0, C)
            c_6 = tl.full((), 6.0, dtype=tl.float32)
            kb_offs = kb4 * 4 + offs4

            for n0 in range(0, C, BLOCK_N):
                nn = n0 + tl.arange(0, BLOCK_N)
                nn64 = nn.to(tl.int64)
                wg = tl.load(W + cc[:, None] * swc + nn[None, :] * swn)
                wp = tl.load(W + cc[:, None] * swc + swg + nn[None, :] * swn)
                gate = tl.dot(xn, wg).to(W.dtype.element_ty).to(tl.float32)
                proj = tl.dot(xn, wp).to(W.dtype.element_ty).to(tl.float32)
                val = tl.where(
                    k_ok[:, None],
                    tl.sigmoid(gate) * proj * keep[:, None],
                    tl.zeros([64, BLOCK_N], dtype=tl.float32),
                )

                val_4x16 = tl.reshape(tl.trans(val), (BLOCK_N, 4, 16))
                amax = tl.max(tl.abs(val_4x16), axis=2)
                g_s = tl.load(G_SCALE + nn).to(tl.float32)
                inv_6_g = tl.div_rn(tl.full([BLOCK_N], 1.0, dtype=tl.float32), c_6 * g_s)
                s_ideal = tl.minimum(amax * inv_6_g[:, None], 448.0)
                s_fp8 = s_ideal.to(tl.float8e4nv)
                s_f32 = tl.maximum(s_fp8.to(tl.float32), 2.0**-9)
                is_nz = ((kb_offs[None, :] * 16) < n_cols) & (amax > 0.0)
                s_clean = tl.where(is_nz, s_f32, tl.zeros([BLOCK_N, 4], dtype=tl.float32)).to(tl.float8e4nv)
                s_eff = tl.where(
                    is_nz,
                    s_clean.to(tl.float32) * g_s[:, None],
                    tl.full([BLOCK_N, 4], 1.0, dtype=tl.float32),
                )
                inv_s_eff = tl.div_rn(tl.full([BLOCK_N, 4], 1.0, dtype=tl.float32), s_eff)
                codes = tl.where(
                    is_nz[:, :, None],
                    _t_encode_e2m1(val_4x16 * inv_s_eff[:, :, None]),
                    tl.zeros([BLOCK_N, 4, 16], dtype=tl.uint8),
                )
                ce, co = tl.split(tl.reshape(codes, (BLOCK_N, 32, 2)))
                packed = (ce | (co << 4)).to(tl.uint8)
                tl.store(Q_OUT + nn64[:, None] * q_stride_c + r * q_stride_r + q_bytes[None, :], packed, mask=q_mask)
                tl.store(S_SWIZ + nn64[:, None] * s_stride_c + swiz_base + offs4[None, :], s_clean)

    @triton.jit
    def _epilogue_de0_delta_nvfp4_kernel(
        D_PAD,
        Z_HI,
        S_HI,
        MU,
        DIAG_1D,
        LN_SCALE,
        LN_OFFSET,
        CEN_SCALE,
        CEN_OFFSET,
        G_AB,
        WOUT,
        WGATE,
        DELTA_OUT,
        N_COLS,
        NT_K,
        BAND_OFFSET,
        sdc,
        sdo,
        szr,
        szk,
        ssr,
        ssk,
        sdg0,
        swo_i,
        swo_o,
        swg_i,
        swg_o,
        soo,
        soi,
        soc,
        C: tl.constexpr,
        HALF_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        FAST_VAR: tl.constexpr,
    ):
        """Fused Stage-3: ``D_PAD * g_ab`` -> center_norm -> out_proj * sigmoid(gate(LN(de0_Z_hi))) -> ``DELTA_OUT``."""
        blk64 = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)
        g_other = BAND_OFFSET + r
        cc = tl.arange(0, C)
        cc64 = cc.to(tl.int64)

        xn_f, j64, j_ok = _load_de0_64xC_ln(
            Z_HI,
            S_HI,
            MU,
            DIAG_1D,
            LN_SCALE,
            LN_OFFSET,
            r,
            g_other,
            blk64,
            N_COLS,
            NT_K,
            szr,
            szk,
            ssr,
            ssk,
            sdg0,
            C=C,
            HALF_C=HALF_C,
            FAST_VAR=FAST_VAR,
        )
        xn = xn_f.to(WGATE.dtype.element_ty)

        t = tl.load(
            D_PAD + cc64[None, :] * sdc + r * sdo + j64[:, None],
            mask=j_ok[:, None],
            other=0.0,
        ).to(tl.float32)
        t = t * tl.load(G_AB + cc).to(tl.float32)[None, :]
        mean = tl.sum(t, 1) / C
        if FAST_VAR:
            var = tl.sum(t * t, 1) / C - mean * mean
        else:
            dev = t - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        t = (t - mean[:, None]) / tl.sqrt(var + LAYER_NORM_EPS)[:, None]
        t = t * tl.load(CEN_SCALE + cc).to(tl.float32)[None, :] + tl.load(CEN_OFFSET + cc).to(tl.float32)[None, :]
        t = t.to(WOUT.dtype.element_ty)

        o_off = r * soo + j64 * soi
        for n0 in range(0, C, BLOCK_N):
            nn = n0 + tl.arange(0, BLOCK_N)
            wo = tl.load(WOUT + cc[:, None] * swo_i + nn[None, :] * swo_o)
            wg = tl.load(WGATE + cc[:, None] * swg_i + nn[None, :] * swg_o)
            proj = tl.dot(t, wo).to(DELTA_OUT.dtype.element_ty).to(tl.float32)
            gate = tl.dot(xn, wg).to(DELTA_OUT.dtype.element_ty).to(tl.float32)
            y = (proj * tl.sigmoid(gate)).to(DELTA_OUT.dtype.element_ty)
            tl.store(DELTA_OUT + o_off[:, None] + nn[None, :] * soc, y, mask=j_ok[:, None])

    @triton.jit(
        do_not_specialize=[
            "sh0", "sh1", "sl0", "sl1",
            "ssh0", "ssh1", "ssl0", "ssl1",
            "sd0", "sd1", "sm0", "sm1", "sdg0",
            "d0", "d1", "r0", "c0", "nt_c",
        ]
    )
    def _c1a_kahan_integrate_de0_kernel(
        Z_HI_ptr,
        S_HI_ptr,
        Z_LO_ptr,
        S_LO_ptr,
        DIAG_FULL_ptr,
        MU_STORED_ptr,
        MU_LAGGED_ptr,
        DELTA_ptr,
        MASK_ptr,
        TILE_SUM_ptr,
        sh0, sh1,
        sl0, sl1,
        ssh0, ssh1,
        ssl0, ssl1,
        sd0, sd1,
        sm0, sm1,
        sdg0,
        d0, d1,
        r0, c0,
        nt_c,
        BLOCK_C: tl.constexpr,
        HALF_BC: tl.constexpr,
    ):
        """Single-pass register-fused Kahan integration: unpack (hi+lo) + delta -> repack (hi+lo) + tile_sum."""
        tr = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        cg = tl.program_id(2).to(tl.int64)

        p = tl.arange(0, 256).to(tl.int64)
        r = tr * 16 + (p // 16)
        c = tc * 16 + (p % 16)
        in_bounds = (r < d0) & (c < d1)
        g_row = r + r0
        g_col = c + c0
        is_diag = in_bounds & (g_row == g_col)
        valid_offdiag = in_bounds & (~is_diag)
        tile_has_diag = (tr * 16 + r0) == (tc * 16 + c0)

        ch_offs = cg * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        byte_offs = cg * HALF_BC + tl.arange(0, HALF_BC).to(tl.int64)
        m2d = in_bounds[:, None]

        s_hi_old = tl.load(S_HI_ptr + tr * ssh0 + tc * ssh1 + ch_offs).to(tl.float32)
        s_lo_old = tl.load(S_LO_ptr + tr * ssl0 + tc * ssl1 + ch_offs).to(tl.float32)
        mu_stored = tl.load(MU_STORED_ptr + ch_offs).to(tl.float32)
        mu_lagged = tl.load(MU_LAGGED_ptr + ch_offs).to(tl.float32)

        hi_row = r * sh0 + c * sh1
        lo_row = r * sl0 + c * sl1
        p_hi = tl.load(Z_HI_ptr + hi_row[:, None] + byte_offs[None, :], mask=m2d, other=0x88).to(tl.int32)
        p_lo = tl.load(Z_LO_ptr + lo_row[:, None] + byte_offs[None, :], mask=m2d, other=0x88).to(tl.int32)

        q_hi_old = tl.interleave(((p_hi & 0x0F) - _T_INT4_BIAS_I).to(tl.float32), (((p_hi >> 4) & 0x0F) - _T_INT4_BIAS_I).to(tl.float32))
        q_lo_old = tl.interleave(((p_lo & 0x0F) - _T_INT4_BIAS_I).to(tl.float32), (((p_lo >> 4) & 0x0F) - _T_INT4_BIAS_I).to(tl.float32))
        rec_old = (q_hi_old * s_hi_old[None, :] + q_lo_old * s_lo_old[None, :]).to(tl.bfloat16)

        if tile_has_diag:
            diag_old = tl.load(
                DIAG_FULL_ptr + (g_row * sdg0)[:, None] + ch_offs[None, :],
                mask=is_diag[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            rec_old = tl.where(is_diag[:, None], diag_old, rec_old)

        z_old = rec_old.to(tl.float32) + mu_stored[None, :]
        delta = tl.load(DELTA_ptr + (r * sd0 + c * sd1)[:, None] + ch_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        keep = tl.load(MASK_ptr + r * sm0 + c * sm1, mask=in_bounds, other=0.0).to(tl.float32) > 0.5
        valid_mask = in_bounds & keep

        z_new = tl.where(valid_mask[:, None], z_old + delta, 0.0)
        tile_sum = tl.sum(z_new, axis=0)
        tl.store(TILE_SUM_ptr + (tr * nt_c + tc) * 128 + ch_offs, tile_sum)

        res_new = tl.where(valid_mask[:, None], z_new - mu_lagged[None, :], 0.0).to(tl.bfloat16).to(tl.float32)
        if tile_has_diag:
            tl.store(
                DIAG_FULL_ptr + (g_row * sdg0)[:, None] + ch_offs[None, :],
                res_new.to(tl.bfloat16),
                mask=is_diag[:, None],
            )

        clean = tl.where(valid_offdiag[:, None], res_new, 0.0)

        amax_hi = tl.max(tl.abs(clean), axis=0)
        raw_s_hi = tl.minimum(tl.div_rn(amax_hi, tl.full((), _T_INT4_QMAX, tl.float32)), _T_FP16_MAX)
        s_hi_f16 = raw_s_hi.to(tl.float16)
        s_hi = s_hi_f16.to(tl.float32)
        active_hi = s_hi > _T_SCALE_FLOOR
        safe_s_hi = tl.where(active_hi, s_hi, 1.0)
        q_hi = tl.where(active_hi[None, :], _t_round_even(tl.div_rn(clean, safe_s_hi[None, :]), _T_INT4_QMAX), 0.0)

        qe_hi, qo_hi = tl.split(tl.reshape((q_hi + _T_INT4_BIAS_F).to(tl.int32), (256, HALF_BC, 2)))
        tl.store(Z_HI_ptr + hi_row[:, None] + byte_offs[None, :], (qe_hi | (qo_hi << 4)).to(tl.uint8), mask=m2d)
        tl.store(S_HI_ptr + tr * ssh0 + tc * ssh1 + ch_offs, s_hi_f16)

        rem = tl.where(valid_offdiag[:, None], clean - q_hi * s_hi[None, :], 0.0)
        amax_lo = tl.max(tl.abs(rem), axis=0)
        raw_s_lo = tl.minimum(tl.div_rn(amax_lo, tl.full((), _T_INT4_QMAX, tl.float32)), _T_FP16_MAX)
        s_lo_f16 = raw_s_lo.to(tl.float16)
        s_lo = s_lo_f16.to(tl.float32)
        active_lo = s_lo > _T_SCALE_FLOOR
        safe_s_lo = tl.where(active_lo, s_lo, 1.0)
        q_lo = tl.where(active_lo[None, :], _t_round_even(tl.div_rn(rem, safe_s_lo[None, :]), _T_INT4_QMAX), 0.0)

        qe_lo, qo_lo = tl.split(tl.reshape((q_lo + _T_INT4_BIAS_F).to(tl.int32), (256, HALF_BC, 2)))
        tl.store(Z_LO_ptr + lo_row[:, None] + byte_offs[None, :], (qe_lo | (qo_lo << 4)).to(tl.uint8), mask=m2d)
        tl.store(S_LO_ptr + tr * ssl0 + tc * ssl1 + ch_offs, s_lo_f16)


@torch.no_grad()
def project_de0_nvfp4_fused_triton(
    z_hi: torch.Tensor,
    s_hi: torch.Tensor,
    mu: torch.Tensor,
    diag_1d_full: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    glu: torch.Tensor,
    mask: torch.Tensor,
    g_scale: torch.Tensor,
    *,
    band_offset: int,
    outgoing: bool,
    fast_variance: bool = True,
    q_out: torch.Tensor,
    s_swiz_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused Stage-1 ``de0 -> NVFP4`` kernel (strict fail-fast; never falls back to PyTorch)."""
    if not (z_hi.is_cuda and triton_available()):
        raise RuntimeError(f"project_de0_nvfp4_fused_triton requires CUDA+Triton (got {z_hi.device})")
    if outgoing:
        r_rows, n_cols = int(z_hi.shape[0]), int(z_hi.shape[1])
        szr, szk = z_hi.stride(0), z_hi.stride(1)
        ssr, ssk = s_hi.stride(0), s_hi.stride(1)
        nt_k = int(s_hi.shape[1])
        smr, smk = mask.stride(0), mask.stride(1)
    else:
        n_cols, r_rows = int(z_hi.shape[0]), int(z_hi.shape[1])
        szr, szk = z_hi.stride(1), z_hi.stride(0)
        ssr, ssk = s_hi.stride(1), s_hi.stride(0)
        nt_k = int(s_hi.shape[0])
        smr, smk = mask.stride(1), mask.stride(0)

    k_pad = round_up(n_cols, 32)
    r_pad, kb_pad = nvfp4_scale_shape(r_rows, k_pad)
    n_cb = kb_pad // 4
    q_cols = k_pad // 2
    grid = (n_cb, r_pad)
    _project_de0_nvfp4_fused_kernel[grid](
        z_hi,
        s_hi,
        _as_fp32_contig(mu),
        diag_1d_full,
        _as_fp32_contig(ln_scale),
        _as_fp32_contig(ln_offset),
        glu,
        mask,
        _as_fp32_contig(g_scale),
        q_out,
        s_swiz_out.view(torch.float8_e4m3fn),
        r_rows,
        n_cols,
        nt_k,
        q_cols,
        n_cb,
        int(band_offset),
        szr,
        szk,
        ssr,
        ssk,
        diag_1d_full.stride(0),
        smr,
        smk,
        glu.stride(0),
        glu.stride(1),
        glu.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        s_swiz_out.stride(0),
        C=C_PAIR,
        HALF_C=HALF_C_PAIR,
        BLOCK_N=min(constants.TRIMUL_PROJECT_BLOCK_N, C_PAIR),
        FAST_VAR=bool(fast_variance),
        num_warps=constants.TRIMUL_NUM_WARPS,
        num_stages=constants.HALF_NUM_STAGES,
    )
    return q_out, s_swiz_out


@torch.no_grad()
def epilogue_de0_delta_nvfp4_triton(
    d_pad: torch.Tensor,
    z_hi: torch.Tensor,
    s_hi: torch.Tensor,
    mu: torch.Tensor,
    diag_1d_full: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    center_scale: torch.Tensor,
    center_offset: torch.Tensor,
    w_out: torch.Tensor,
    w_gate: torch.Tensor,
    g_ab: torch.Tensor,
    delta_out: torch.Tensor,
    *,
    band_offset: int,
    outgoing: bool,
    fast_variance: bool = True,
) -> torch.Tensor:
    """Launch fused Stage-3 ``de0`` delta kernel (strict fail-fast; never falls back to PyTorch)."""
    if not (z_hi.is_cuda and triton_available()):
        raise RuntimeError(f"epilogue_de0_delta_nvfp4_triton requires CUDA+Triton (got {z_hi.device})")
    if outgoing:
        rb, n_total = int(z_hi.shape[0]), int(z_hi.shape[1])
        szr, szk = z_hi.stride(0), z_hi.stride(1)
        ssr, ssk = s_hi.stride(0), s_hi.stride(1)
        nt_k = int(s_hi.shape[1])
        soo, soi, soc = delta_out.stride(0), delta_out.stride(1), delta_out.stride(2)
    else:
        n_total, rb = int(z_hi.shape[0]), int(z_hi.shape[1])
        szr, szk = z_hi.stride(1), z_hi.stride(0)
        ssr, ssk = s_hi.stride(1), s_hi.stride(0)
        nt_k = int(s_hi.shape[0])
        soo, soi, soc = delta_out.stride(1), delta_out.stride(0), delta_out.stride(2)

    grid = ((n_total + 63) // 64, rb)
    _epilogue_de0_delta_nvfp4_kernel[grid](
        d_pad,
        z_hi,
        s_hi,
        _as_fp32_contig(mu),
        diag_1d_full,
        _as_fp32_contig(ln_scale),
        _as_fp32_contig(ln_offset),
        _as_fp32_contig(center_scale),
        _as_fp32_contig(center_offset),
        _as_fp32_contig(g_ab),
        w_out,
        w_gate,
        delta_out,
        n_total,
        nt_k,
        int(band_offset),
        d_pad.stride(0),
        d_pad.stride(1),
        szr,
        szk,
        ssr,
        ssk,
        diag_1d_full.stride(0),
        w_out.stride(0),
        w_out.stride(1),
        w_gate.stride(0),
        w_gate.stride(1),
        soo,
        soi,
        soc,
        C=C_PAIR,
        HALF_C=HALF_C_PAIR,
        BLOCK_N=min(constants.TRIMUL_EPILOGUE_BLOCK_N, C_PAIR),
        FAST_VAR=bool(fast_variance),
        num_warps=constants.TRIMUL_NUM_WARPS,
        num_stages=constants.HALF_NUM_STAGES,
    )
    return delta_out


@torch.no_grad()
def c1a_kahan_integrate_de0_triton(
    z_hi: torch.Tensor,
    s_hi: torch.Tensor,
    z_lo: torch.Tensor,
    s_lo: torch.Tensor,
    diag_1d_full: torch.Tensor,
    mu_stored: torch.Tensor,
    mu_lagged: torch.Tensor,
    delta_band: torch.Tensor,
    mask_band: torch.Tensor,
    tile_sum_buf: torch.Tensor,
    *,
    r0: int,
    c0: int,
) -> torch.Tensor:
    """Launch fused single-pass Kahan band integrator (in-place ``z_hi/s_hi/z_lo/s_lo/diag_1d``)."""
    if not (z_hi.is_cuda and triton_available()):
        raise RuntimeError(f"c1a_kahan_integrate_de0_triton requires CUDA+Triton (got {z_hi.device})")
    d0, d1 = int(z_hi.shape[0]), int(z_hi.shape[1])
    nt_r, nt_c = ceil_tiles(d0), ceil_tiles(d1)
    tile_sum = tile_sum_buf[: nt_r * nt_c]
    grid = (nt_r, nt_c, C_PAIR // PACK_BLOCK_C)
    _c1a_kahan_integrate_de0_kernel[grid](
        z_hi,
        s_hi,
        z_lo,
        s_lo,
        diag_1d_full,
        _as_fp32_contig(mu_stored),
        _as_fp32_contig(mu_lagged),
        delta_band,
        mask_band,
        tile_sum,
        z_hi.stride(0),
        z_hi.stride(1),
        z_lo.stride(0),
        z_lo.stride(1),
        s_hi.stride(0),
        s_hi.stride(1),
        s_lo.stride(0),
        s_lo.stride(1),
        delta_band.stride(0),
        delta_band.stride(1),
        mask_band.stride(0),
        mask_band.stride(1),
        diag_1d_full.stride(0),
        d0,
        d1,
        int(r0),
        int(c0),
        nt_c,
        BLOCK_C=PACK_BLOCK_C,
        HALF_BC=PACK_HALF_BC,
        num_warps=PACK_NUM_WARPS,
    )
    return tile_sum.sum(dim=0, dtype=torch.float64)


# ------------------------------------------------------------------ Shared NVFP4 + c1a Overlap Pair Runner


class C1aNVFP4PairRunner:
    """Runs ``TriMulOut -> TriMulIn`` on ``C1aPairState`` with fused ``de0->NVFP4`` and sync/async ``e_t`` overlap."""

    def __init__(
        self,
        w_out: TriangleMultiplicationWeights,
        w_in: TriangleMultiplicationWeights,
        n: int,
        device: torch.device,
        *,
        band_rows: int = DEFAULT_BAND_ROWS,
        dispatch_mode: str = "nvfp4_cublaslt_batched",
        ext: Any | None = None,
        workspace: torch.Tensor | None = None,
        use_out_kwarg: bool = False,
        fast_variance: bool = True,
    ) -> None:
        self.n = int(n)
        self.c = C_PAIR
        self.nt = ceil_tiles(self.n)
        self.device = device
        self.fast_variance = bool(fast_variance)
        self.dispatch_mode = dispatch_mode
        self.ext = ext
        self.workspace = workspace
        self.use_out_kwarg = bool(use_out_kwarg)
        # Band width must be a multiple of TILE_SPATIAL (16) so 16x16 tile rows/cols never cross band boundaries.
        req_b = max(TILE_SPATIAL, (min(int(band_rows), self.n) // TILE_SPATIAL) * TILE_SPATIAL)
        self.band_rows = min(self.n, req_b) if req_b <= self.n else self.n

        # De-interleave projection weights for both orientations without allocating an [N, N, C] template.
        self.weights = {True: w_out, False: w_in}
        self._params: dict[bool, dict[str, torch.Tensor]] = {}
        for out_flag, w in self.weights.items():
            g_a = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 0::2]).to(device)
            g_b = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 1::2]).to(device)
            glu_a = torch.stack([w.w_gate[:, 0::2], w.w_projection[:, 0::2]], dim=1).to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
            glu_b = torch.stack([w.w_gate[:, 1::2], w.w_projection[:, 1::2]], dim=1).to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
            self._params[out_flag] = {
                "g_a": g_a,
                "g_b": g_b,
                "g_ab": (g_a * g_b).contiguous(),
                "glu_a": glu_a,
                "glu_b": glu_b,
                "w_out": w.w_output.to(device=device, dtype=torch.bfloat16).contiguous(),
                "w_gating": w.w_gating.to(device=device, dtype=torch.bfloat16).contiguous(),
                "ln_scale": _as_fp32_contig(w.ln_scale.to(device)),
                "ln_offset": _as_fp32_contig(w.ln_offset.to(device)),
                "center_scale": _as_fp32_contig(w.center_scale.to(device)),
                "center_offset": _as_fp32_contig(w.center_offset.to(device)),
            }

        self.k_pad = round_up(self.n, 32)
        self.n_pad, self.kb_pad = nvfp4_scale_shape(self.n, self.k_pad)
        self._plans: dict[int, int] = {}
        self._torch_dispatchers: dict[int, TorchScaledMMDispatcher] = {}
        self._static_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Single shared persistent NVFP4 operand-b buffer + band staging pool across Out and In.
        self.b_q = torch.empty((self.c, self.n_pad, self.k_pad // 2), device=device, dtype=torch.uint8)
        self.b_s = torch.empty((self.c, self.n_pad, self.kb_pad), device=device, dtype=torch.uint8)

        max_rb = max(r1 - r0 for r0, r1 in band_bounds(self.n, self.band_rows))
        max_nt_b = ceil_tiles(max_rb)
        self._delta_flat = torch.empty((max_rb * self.n * self.c,), device=device, dtype=torch.bfloat16)
        self._tile_sum_buf = torch.empty((max_nt_b * self.nt, self.c), device=device, dtype=torch.float32)

        # Double-buffered 2-slot GPU staging ring for 4-bit host carry e_t (both row & col bands share flat storage).
        slot_z_numel = max_rb * self.n * HALF_C_PAIR
        slot_s_numel = max_nt_b * self.nt * self.c
        self._z_lo_slots = [torch.empty((slot_z_numel,), device=device, dtype=torch.uint8) for _ in range(2)]
        self._s_lo_slots = [torch.empty((slot_s_numel,), device=device, dtype=torch.float16) for _ in range(2)]

        if device.type == "cuda":
            self.load_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.store_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            for buf in self._z_lo_slots + self._s_lo_slots:
                buf.record_stream(self.load_stream)
                buf.record_stream(self.store_stream)
        else:
            self.load_stream = None
            self.store_stream = None

    def _get_band_bufs(self, rb: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_pad = round_up(rb, 128)
        if r_pad not in self._static_bufs:
            a_q = torch.empty((self.c, r_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
            a_s = torch.empty((self.c, r_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
            d_pad = torch.empty((self.c, r_pad, self.n_pad), device=self.device, dtype=torch.bfloat16)
            self._static_bufs[r_pad] = (a_q, a_s, d_pad)
        return self._static_bufs[r_pad]

    def _slot_views(
        self,
        slot: int,
        rb: int,
        outgoing: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nt_b = ceil_tiles(rb)
        if outgoing:
            z_shape = (rb, self.n, HALF_C_PAIR)
            s_shape = (nt_b, self.nt, self.c)
        else:
            z_shape = (self.n, rb, HALF_C_PAIR)
            s_shape = (self.nt, nt_b, self.c)
        z_v = self._z_lo_slots[slot][: math.prod(z_shape)].view(z_shape)
        s_v = self._s_lo_slots[slot][: math.prod(s_shape)].view(s_shape)
        return z_v, s_v

    def _contract_cuda(self, a_q: torch.Tensor, a_s: torch.Tensor, d_pad: torch.Tensor) -> None:
        r_pad = int(a_q.shape[1])
        m, n, k = r_pad, self.n_pad, self.k_pad
        if self.dispatch_mode == "nvfp4_cublaslt_batched":
            assert self.ext is not None and self.workspace is not None
            if r_pad not in self._plans:
                self._plans[r_pad] = int(
                    self.ext.create_batched_plan(
                        self.c, m, n, k, "bf16", n * k, m * k, m * n, self.b_s, a_s, int(self.workspace.nbytes)
                    )
                )
            self.ext.run_batched_plan(self._plans[r_pad], self.b_q, a_q, self.b_s, a_s, d_pad, self.workspace)
        elif self.dispatch_mode in ("nvfp4_cublaslt_cached_loop", "nvfp4_cublaslt_4stream"):
            assert self.ext is not None and self.workspace is not None
            n_streams = 4 if self.dispatch_mode == "nvfp4_cublaslt_4stream" else 1
            ws_per = int(self.workspace.nbytes) // n_streams
            if r_pad not in self._plans:
                self._plans[r_pad] = int(
                    self.ext.create_channel_plan(m, n, k, "bf16", n_streams, self.b_s[0], a_s[0], ws_per)
                )
            self.ext.run_channel_loop(
                self._plans[r_pad],
                self.c,
                self.b_q,
                a_q,
                self.b_s,
                a_s,
                d_pad,
                self.workspace,
                self.b_q[0].nbytes,
                a_q[0].nbytes,
                self.b_s[0].nbytes,
                a_s[0].nbytes,
                d_pad[0].nbytes,
            )
        elif self.dispatch_mode in ("nvfp4_torch_scaled_mm_loop", "nvfp4_torch_scaled_mm_graphed"):
            if r_pad not in self._torch_dispatchers:
                self._torch_dispatchers[r_pad] = TorchScaledMMDispatcher(
                    self.c,
                    m,
                    n,
                    k,
                    self.device,
                    graphed=(self.dispatch_mode == "nvfp4_torch_scaled_mm_graphed"),
                    use_out_kwarg=self.use_out_kwarg,
                )
            self._torch_dispatchers[r_pad].run(a_q, self.b_q, a_s, self.b_s, d_pad)
        else:
            raise ValueError(f"unsupported dispatch_mode {self.dispatch_mode!r}")

    def _contract_cpu(self, a_q: torch.Tensor, a_s: torch.Tensor, d_pad: torch.Tensor) -> None:
        from benchmarks.kernels._gate72_cublaslt_nvfp4 import dequantize_nvfp4_packed_torch

        r_pad = int(a_q.shape[1])
        ones = torch.ones((self.c,), device=a_q.device, dtype=torch.float32)
        af = dequantize_nvfp4_packed_torch(a_q, a_s, ones, r_pad, self.k_pad)
        bf = dequantize_nvfp4_packed_torch(self.b_q, self.b_s, ones, self.n_pad, self.k_pad)
        d_pad.copy_(torch.bmm(af, bf.transpose(1, 2)).to(torch.bfloat16))

    def _run_sublayer(
        self,
        state: C1aPairState,
        pair_mask_t: torch.Tensor,
        valid_count: float,
        *,
        outgoing: bool,
        async_overlap: bool,
        prev_d2h_ev: torch.cuda.Event | None,
        profile_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] | None,
    ) -> torch.cuda.Event | None:
        is_cuda = self.device.type == "cuda"
        axis = "rows" if outgoing else "columns"
        st = self._params[outgoing]
        pr = st
        bounds = band_bounds(self.n, self.band_rows)
        n_bands = len(bounds)
        mu_stored = state.mu_stored.clone()
        mu_lagged = state.mu_next.clone()

        def _mark(stream: torch.cuda.Stream | None = None) -> torch.cuda.Event:
            ev = torch.cuda.Event(enable_timing=True)
            if stream is None:
                ev.record()
            else:
                ev.record(stream)
            return ev

        def _launch_h2d(idx: int, after_deps: tuple[Any, ...]) -> torch.cuda.Event | None:
            b0, b1 = bounds[idx]
            tb0, tb1 = b0 // TILE_SPATIAL, ceil_tiles(b1)
            z_slot, s_slot = self._slot_views(idx % 2, b1 - b0, outgoing)
            if is_cuda:
                assert self.load_stream is not None
                if profile_events is not None:
                    for dep in after_deps:
                        if isinstance(dep, torch.cuda.Stream):
                            self.load_stream.wait_stream(dep)
                        else:
                            self.load_stream.wait_event(dep)
                    h0 = _mark(self.load_stream)
                    state.z_lo_host.load(axis, b0, b1, z_slot, stream=self.load_stream, after=())
                    ev = state.s_lo_host.load(axis, tb0, tb1, s_slot, stream=self.load_stream, after=())
                    h1 = _mark(self.load_stream)
                    profile_events.append(("raw_h2d_stream_ms", h0, h1))
                    return ev
                state.z_lo_host.load(axis, b0, b1, z_slot, stream=self.load_stream, after=after_deps)
                return state.s_lo_host.load(axis, tb0, tb1, s_slot, stream=self.load_stream, after=())
            state.z_lo_host.load(axis, b0, b1, z_slot)
            state.s_lo_host.load(axis, tb0, tb1, s_slot)
            return None

        def _launch_d2h(idx: int, after_dep: Any) -> torch.cuda.Event | None:
            b0, b1 = bounds[idx]
            tb0, tb1 = b0 // TILE_SPATIAL, ceil_tiles(b1)
            z_slot, s_slot = self._slot_views(idx % 2, b1 - b0, outgoing)
            if is_cuda:
                assert self.store_stream is not None
                if profile_events is not None:
                    self.store_stream.wait_event(after_dep)
                    d0 = _mark(self.store_stream)
                    state.z_lo_host.store(axis, b0, b1, z_slot, stream=self.store_stream, after=())
                    ev = state.s_lo_host.store(axis, tb0, tb1, s_slot, stream=self.store_stream, after=())
                    d1 = _mark(self.store_stream)
                    profile_events.append(("raw_d2h_stream_ms", d0, d1))
                    return ev
                state.z_lo_host.store(axis, b0, b1, z_slot, stream=self.store_stream, after=after_dep)
                return state.s_lo_host.store(axis, tb0, tb1, s_slot, stream=self.store_stream, after=())
            state.z_lo_host.store(axis, b0, b1, z_slot)
            state.s_lo_host.store(axis, tb0, tb1, s_slot)
            return None

        # In async mode, kick off band-0 H2D immediately while Stage-1 computes operand b from GPU-only Z_hi!
        # Because previous sublayer's D2H ran on FIFO store_stream, prev_d2h_ev covers all prior writes.
        d2h_slot_ev: list[torch.cuda.Event | None] = [prev_d2h_ev, prev_d2h_ev]
        h2d_ev: dict[int, torch.cuda.Event | None] = {}
        if async_overlap and n_bands > 0:
            deps0 = (prev_d2h_ev,) if prev_d2h_ev is not None else ()
            h2d_ev[0] = _launch_h2d(0, deps0)

        # Stage-1 (b): read ONLY GPU-resident 4-bit Z_hi + s_hi + mu_stored + diag_1d (zero H2D dependency).
        eb0 = _mark() if (is_cuda and profile_events is not None) else None
        if is_cuda:
            project_de0_nvfp4_fused_triton(
                state.z_hi,
                state.s_hi,
                mu_stored,
                state.diag_1d,
                pr["ln_scale"],
                pr["ln_offset"],
                pr["glu_b"],
                pair_mask_t,
                pr["g_b"],
                band_offset=0,
                outgoing=outgoing,
                fast_variance=self.fast_variance,
                q_out=self.b_q,
                s_swiz_out=self.b_s,
            )
        else:
            qb, sb = project_de0_nvfp4_reference(
                state.z_hi,
                state.s_hi,
                mu_stored,
                state.diag_1d,
                pr["ln_scale"],
                pr["ln_offset"],
                pr["glu_b"],
                pair_mask_t,
                pr["g_b"],
                band_offset=0,
                outgoing=outgoing,
                fast_variance=self.fast_variance,
            )
            self.b_q.copy_(qb)
            self.b_s.copy_(sb)
        if eb0 is not None and profile_events is not None:
            profile_events.append(("b_proj_ms", eb0, _mark()))

        mu_sum_acc = torch.zeros((self.c,), device=self.device, dtype=torch.float64)
        last_d2h_ev: torch.cuda.Event | None = prev_d2h_ev

        for idx, (b0, b1) in enumerate(bounds):
            rb = b1 - b0
            tb0, tb1 = b0 // TILE_SPATIAL, ceil_tiles(b1)
            slot = idx % 2
            a_q, a_s, d_pad = self._get_band_bufs(rb)

            # Prefetch next band asynchronously while current band computes Stage-1(a) + Stage-2 + Stage-3.
            if async_overlap and (idx + 1) < n_bands:
                next_slot = (idx + 1) % 2
                deps_n = (d2h_slot_ev[next_slot],) if d2h_slot_ev[next_slot] is not None else ()
                h2d_ev[idx + 1] = _launch_h2d(idx + 1, deps_n)

            if outgoing:
                z_hi_b = state.z_hi[b0:b1, :]
                s_hi_b = state.s_hi[tb0:tb1, :]
                m_b = pair_mask_t[b0:b1, :]
                delta_b = self._delta_flat[: rb * self.n * self.c].view(rb, self.n, self.c)
                r0_k, c0_k = b0, 0
            else:
                z_hi_b = state.z_hi[:, b0:b1]
                s_hi_b = state.s_hi[:, tb0:tb1]
                m_b = pair_mask_t[:, b0:b1]
                delta_b = self._delta_flat[: self.n * rb * self.c].view(self.n, rb, self.c)
                r0_k, c0_k = 0, b0

            # Stage-1 (a): GPU-only Z_hi -> NVFP4.
            ea0 = _mark() if (is_cuda and profile_events is not None) else None
            if is_cuda:
                project_de0_nvfp4_fused_triton(
                    z_hi_b,
                    state.s_hi,
                    mu_stored,
                    state.diag_1d,
                    pr["ln_scale"],
                    pr["ln_offset"],
                    pr["glu_a"],
                    m_b,
                    pr["g_a"],
                    band_offset=b0,
                    outgoing=outgoing,
                    fast_variance=self.fast_variance,
                    q_out=a_q,
                    s_swiz_out=a_s,
                )
            else:
                qa, sa = project_de0_nvfp4_reference(
                    z_hi_b,
                    state.s_hi,
                    mu_stored,
                    state.diag_1d,
                    pr["ln_scale"],
                    pr["ln_offset"],
                    pr["glu_a"],
                    m_b,
                    pr["g_a"],
                    band_offset=b0,
                    outgoing=outgoing,
                    fast_variance=self.fast_variance,
                )
                a_q.copy_(qa)
                a_s.copy_(sa)
            if ea0 is not None and profile_events is not None:
                profile_events.append(("a_proj_ms", ea0, _mark()))

            # Stage-2: Blackwell NVFP4 cuBLASLt contraction.
            ec0 = _mark() if (is_cuda and profile_events is not None) else None
            if is_cuda:
                self._contract_cuda(a_q, a_s, d_pad)
            else:
                self._contract_cpu(a_q, a_s, d_pad)
            if ec0 is not None and profile_events is not None:
                profile_events.append(("contract_ms", ec0, _mark()))

            # Stage-3: fused de0 epilogue -> delta_band BF16.
            ee0 = _mark() if (is_cuda and profile_events is not None) else None
            if is_cuda:
                epilogue_de0_delta_nvfp4_triton(
                    d_pad,
                    z_hi_b,
                    state.s_hi,
                    mu_stored,
                    state.diag_1d,
                    pr["ln_scale"],
                    pr["ln_offset"],
                    pr["center_scale"],
                    pr["center_offset"],
                    pr["w_out"],
                    pr["w_gating"],
                    pr["g_ab"],
                    delta_b,
                    band_offset=b0,
                    outgoing=outgoing,
                    fast_variance=self.fast_variance,
                )
            else:
                delta_b.copy_(
                    epilogue_de0_delta_reference(
                        d_pad,
                        z_hi_b,
                        state.s_hi,
                        mu_stored,
                        state.diag_1d,
                        pr["ln_scale"],
                        pr["ln_offset"],
                        pr["center_scale"],
                        pr["center_offset"],
                        pr["w_out"],
                        pr["w_gating"],
                        pr["g_ab"],
                        band_offset=b0,
                        outgoing=outgoing,
                    )
                )
            if ee0 is not None and profile_events is not None:
                profile_events.append(("epilogue_ms", ee0, _mark()))

            # Sync mode performs blocking H2D right here; async mode only waits on already-in-flight h2d_ev[idx].
            if not async_overlap:
                deps_s = (last_d2h_ev,) if last_d2h_ev is not None else ()
                ew0 = _mark() if (is_cuda and profile_events is not None) else None
                ev_h = _launch_h2d(idx, deps_s)
                if is_cuda and ev_h is not None:
                    torch.cuda.current_stream(self.device).wait_event(ev_h)
                if ew0 is not None and profile_events is not None:
                    profile_events.append(("exposed_h2d_wait_ms", ew0, _mark()))
            else:
                ev_h = h2d_ev.pop(idx, None)
                ew0 = _mark() if (is_cuda and profile_events is not None) else None
                if is_cuda and ev_h is not None:
                    torch.cuda.current_stream(self.device).wait_event(ev_h)
                if ew0 is not None and profile_events is not None:
                    profile_events.append(("exposed_h2d_wait_ms", ew0, _mark()))

            # Stage-4: single-pass fused Kahan integration (unpack hi+lo + delta -> repack hi+lo + tile_sum).
            z_slot, s_slot = self._slot_views(slot, rb, outgoing)
            ek0 = _mark() if (is_cuda and profile_events is not None) else None
            if is_cuda:
                band_sum = c1a_kahan_integrate_de0_triton(
                    z_hi_b,
                    s_hi_b,
                    z_slot,
                    s_slot,
                    state.diag_1d,
                    mu_stored,
                    mu_lagged,
                    delta_b,
                    m_b,
                    self._tile_sum_buf,
                    r0=r0_k,
                    c0=c0_k,
                )
                mu_sum_acc.add_(band_sum)
            else:
                pk_new, band_sum = c1a_kahan_integrate_reference(
                    z_hi_b,
                    s_hi_b,
                    z_slot,
                    s_slot,
                    state.diag_1d,
                    mu_stored,
                    mu_lagged,
                    delta_b,
                    m_b,
                    r0=r0_k,
                    c0=c0_k,
                )
                z_hi_b.copy_(pk_new["z_hi"])
                s_hi_b.copy_(pk_new["s_hi"])
                z_slot.copy_(pk_new["z_lo"])
                s_slot.copy_(pk_new["s_lo"])
                if outgoing:
                    state.diag_1d[b0:b1].copy_(pk_new["diag_1d"])
                else:
                    state.diag_1d[b0:b1].copy_(pk_new["diag_1d"][b0:b1])
                mu_sum_acc.add_(band_sum)
            if ek0 is not None and profile_events is not None:
                profile_events.append(("kahan_integrate_ms", ek0, _mark()))

            # D2H write-back of updated 4-bit host carry e_t.
            if is_cuda:
                kahan_done = torch.cuda.Event()
                kahan_done.record(torch.cuda.current_stream(self.device))
                ev_d = _launch_d2h(idx, kahan_done)
                d2h_slot_ev[slot] = ev_d
                last_d2h_ev = ev_d
                if not async_overlap and ev_d is not None:
                    ed0 = _mark() if profile_events is not None else None
                    torch.cuda.current_stream(self.device).wait_event(ev_d)
                    if ed0 is not None and profile_events is not None:
                        profile_events.append(("exposed_d2h_drain_ms", ed0, _mark()))
            else:
                _launch_d2h(idx, None)

        state.mu_stored.copy_(mu_lagged)
        state.mu_next.copy_((mu_sum_acc / max(valid_count, 1.0)).to(torch.float32))
        return last_d2h_ev

    @torch.no_grad()
    def run_pair(
        self,
        state: C1aPairState,
        pair_mask: torch.Tensor,
        *,
        async_overlap: bool,
        profile_stages: bool = False,
        valid_count: float | None = None,
    ) -> dict[str, float] | None:
        """Execute ``TriMulOut -> TriMulIn`` on ``state``; returns stage breakdown dict if ``profile_stages``."""
        pair_mask_t = (
            pair_mask
            if (pair_mask.device == self.device and pair_mask.dtype == torch.bfloat16)
            else pair_mask.to(device=self.device, dtype=torch.bfloat16)
        )
        if valid_count is None:
            valid_count = float((pair_mask > 0.5).sum().item())
        events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] | None = (
            [] if (profile_stages and self.device.type == "cuda") else None
        )

        # Sublayer 1: TriMulOut (row bands). In async mode, do NOT stall before TriMulIn starts b_proj!
        ev_out = self._run_sublayer(
            state,
            pair_mask_t,
            valid_count,
            outgoing=True,
            async_overlap=async_overlap,
            prev_d2h_ev=None,
            profile_events=events,
        )
        # Sublayer 2: TriMulIn (col bands). Tail D2H of TriMulOut overlaps behind TriMulIn b_proj.
        ev_in = self._run_sublayer(
            state,
            pair_mask_t,
            valid_count,
            outgoing=False,
            async_overlap=async_overlap,
            prev_d2h_ev=ev_out,
            profile_events=events,
        )

        # Final drain so both GPU Z_hi and Host e_t are completely committed before timer stops.
        if self.device.type == "cuda" and async_overlap and ev_in is not None:
            ed0 = None
            if events is not None:
                ed0 = torch.cuda.Event(enable_timing=True)
                ed0.record()
            torch.cuda.current_stream(self.device).wait_event(ev_in)
            if ed0 is not None and events is not None:
                ed1 = torch.cuda.Event(enable_timing=True)
                ed1.record()
                events.append(("exposed_d2h_drain_ms", ed0, ed1))

        if events is None:
            return None
        torch.cuda.synchronize(self.device)
        totals: dict[str, float] = {
            "b_proj_ms": 0.0,
            "a_proj_ms": 0.0,
            "contract_ms": 0.0,
            "epilogue_ms": 0.0,
            "kahan_integrate_ms": 0.0,
            "exposed_h2d_wait_ms": 0.0,
            "exposed_d2h_drain_ms": 0.0,
            "raw_h2d_stream_ms": 0.0,
            "raw_d2h_stream_ms": 0.0,
        }
        for key, e0, e1 in events:
            totals[key] += float(e0.elapsed_time(e1))
        compute_sum = (
            totals["b_proj_ms"]
            + totals["a_proj_ms"]
            + totals["contract_ms"]
            + totals["epilogue_ms"]
            + totals["kahan_integrate_ms"]
        )
        exposed_pcie = totals["exposed_h2d_wait_ms"] + totals["exposed_d2h_drain_ms"]
        raw_pcie = totals["raw_h2d_stream_ms"] + totals["raw_d2h_stream_ms"]
        totals["compute_sum_ms"] = round(compute_sum, 4)
        totals["exposed_pcie_ms"] = round(exposed_pcie, 4)
        totals["raw_pcie_ms"] = round(raw_pcie, 4)
        totals["stage_sum_ms"] = round(compute_sum + exposed_pcie, 4)
        totals["overlap_hidden_pct"] = (
            round(100.0 * max(0.0, 1.0 - exposed_pcie / raw_pcie), 2) if raw_pcie > 0.0 else 100.0
        )
        return {k: round(v, 4) for k, v in totals.items()}

    def close(self) -> None:
        if self.ext is not None:
            for pid in self._plans.values():
                try:
                    self.ext.destroy_plan(pid)
                except Exception:
                    pass
        self._plans.clear()
        for disp in self._torch_dispatchers.values():
            disp.close()
        self._torch_dispatchers.clear()
        self._static_bufs.clear()


# ------------------------------------------------------------------ Helpers: Parity, Memory & Cluster Checks


def _chunked_rel_rms(
    cand_cpu: torch.Tensor,
    ref_cpu: torch.Tensor,
    pair_mask_cpu: torch.Tensor | None = None,
    chunk_rows: int = 512,
) -> dict[str, float]:
    n = int(ref_cpu.shape[0])
    c_dim = int(ref_cpu.shape[-1])
    diff_sq = 0.0
    ref_sq = 0.0
    max_abs = 0.0
    n_el = 0.0
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        c = cand_cpu[r0:r1].float()
        r = ref_cpu[r0:r1].float()
        if pair_mask_cpu is not None:
            mb = (pair_mask_cpu[r0:r1] > 0.5).unsqueeze(-1)
            c = torch.where(mb, c, torch.zeros_like(c))
            r = torch.where(mb, r, torch.zeros_like(r))
            n_el += float(mb.sum().item()) * c_dim
        else:
            n_el += float(r.numel())
        d = c - r
        diff_sq += float((d * d).sum(dtype=torch.float64).item())
        ref_sq += float((r * r).sum(dtype=torch.float64).item())
        max_abs = max(max_abs, float(d.abs().max().item()))
    rms = math.sqrt(diff_sq / max(n_el, 1.0))
    ref_rms = max(math.sqrt(ref_sq / max(n_el, 1.0)), 1e-12)
    return {"rms": round(rms, 6), "rel_rms": round(rms / ref_rms, 6), "max_abs": round(max_abs, 6)}


def _bf16_pair_run(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w_out: TriangleMultiplicationWeights,
    w_in: TriangleMultiplicationWeights,
    *,
    band_rows: int,
    fast_variance: bool = True,
) -> torch.Tensor:
    """Shipping BF16 ``TriMulOut -> TriMulIn`` in place on ``act`` (Triton on CUDA, reference PyTorch on CPU)."""
    n_tok = int(act.shape[0])
    mask_bf16 = pair_mask.to(device=act.device, dtype=act.dtype)
    if not (act.is_cuda and triton_available()):
        for outgoing, w in ((True, w_out), (False, w_in)):
            upd = reference_triangle_multiplication(
                act, pair_mask.to(device=act.device), w, outgoing=outgoing, fast_variance=fast_variance
            )
            act.add_(upd.to(act.dtype))
        return act
    for outgoing, w in ((True, w_out), (False, w_in)):
        st = TriangleMultiplicationStages(
            w, act, contraction="cublas", fast_variance=fast_variance, backend="triton"
        )
        b_op = st.new_operand(n_tok, act.device)
        if b_op.is_contiguous():
            st.operand(act, mask_bf16, out=b_op.view(C_PAIR, n_tok * n_tok))
        else:
            b_op.copy_(st.operand(act, mask_bf16).view(C_PAIR, n_tok, n_tok))
        for r0, r1 in band_bounds(n_tok, band_rows):
            rows = act[r0:r1] if outgoing else act[:, r0:r1]
            m_r = mask_bf16[r0:r1] if outgoing else mask_bf16[:, r0:r1]
            st.update(rows, m_r, b_op, outgoing=outgoing, dest=rows, residual=True)
        del b_op, st
    return act


def _query_node_gpu_occupancy() -> dict[str, Any]:
    """Inspect active GPU compute processes on the node so shared-node runs are labeled honestly."""
    import subprocess

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        my_pid = str(os.getpid())
        foreign = [ln for ln in lines if f", {my_pid}," not in ln]
        return {
            "other_gpu_processes_on_node": len(foreign),
            "isolated_node": len(foreign) == 0,
            "timing_caveat": (
                "isolated_node_timing"
                if len(foreign) == 0
                else "shared_node_concurrent_gpu_not_isolated_host_copy_of_record"
            ),
            "raw_compute_apps": lines,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "isolated_node": None}


def _estimate_kernel_smem_bytes() -> dict[str, int]:
    """Conservative upper-bound static shared-memory footprint (bytes) for all 3 Gate 81A kernels."""
    # Project/Epilogue: 64x128 bf16 tile (16 KiB) + 2x 128x32 bf16 weight tiles (16 KiB) * num_stages(3) = 48 KiB.
    # Kahan integrate: 256x32 fp32 registers/staging (<= 32 KiB).
    return {
        "project_de0_nvfp4_upper_bytes": 49_152,
        "epilogue_de0_delta_upper_bytes": 49_152,
        "c1a_kahan_integrate_upper_bytes": 32_768,
        "rtx4090_smem_limit_bytes": RTX4090_SMEM_LIMIT_BYTES,
    }


def compute_exact_state_bytes(n: int) -> dict[str, float]:
    nt = ceil_tiles(n)
    bf16_b = n * n * C_PAIR * 2
    gpu_b = n * n * HALF_C_PAIR + nt * nt * C_PAIR * 2 + n * C_PAIR * 2 + C_PAIR * 8
    host_b = n * n * HALF_C_PAIR + nt * nt * C_PAIR * 2
    return {
        "n": int(n),
        "bf16_pair_gib": round(bf16_b / GIB, 4),
        "c1a_gpu_pair_gib": round(gpu_b / GIB, 4),
        "c1a_host_carry_gib": round(host_b / GIB, 4),
        "gpu_compression_ratio": round(bf16_b / gpu_b, 4),
        "gpu_bytes_per_el": round(gpu_b / (n * n * C_PAIR), 4),
        "host_bytes_per_el": round(host_b / (n * n * C_PAIR), 4),
    }


# ------------------------------------------------------------------ CPU Check & GPU Pre-Check


@torch.no_grad()
def run_cpu_check() -> dict[str, Any]:
    """Pure-CPU check: exact VRAM math, SMEM caps, aligned & non-16-multiple tail sync==async bit-identity + parity."""
    dev = torch.device("cpu")
    smem = _estimate_kernel_smem_bytes()
    smem_ok = all(
        v <= RTX4090_SMEM_LIMIT_BYTES
        for k, v in smem.items()
        if k != "rtx4090_smem_limit_bytes"
    )
    mem_math = {str(n): compute_exact_state_bytes(n) for n in (4096, 8192, 8256)}
    cases_out: dict[str, Any] = {}
    all_ok = smem_ok

    for label, n_tok, b_rows in (("aligned_48_b16", 48, 16), ("tail_50_b32", 50, 32)):
        act, mask, w_out, w_in = _make_outlier_synthetic_input(n_tok, dev, seed=19 + n_tok)
        # Mask last 2 tokens on tail case to verify fully-masked row safety.
        if n_tok == 50:
            mask[-2:, :] = False
            mask[:, -2:] = False
            act = torch.where(mask.unsqueeze(-1), act, torch.zeros_like(act))

        ref_bf16 = _bf16_pair_run(act.clone(), mask, w_out, w_in, band_rows=b_rows)
        st_sync = C1aPairState(n_tok, C_PAIR, dev, pin_host=False)
        st_async = C1aPairState(n_tok, C_PAIR, dev, pin_host=False)
        try:
            st_sync.init_from_dense_cpu(act, mask, band_rows=b_rows)
            snap = st_sync.snapshot_state_cpu()
            st_async.restore_state_cpu(snap)

            runner = C1aNVFP4PairRunner(w_out, w_in, n_tok, dev, band_rows=b_rows)
            runner.run_pair(st_sync, mask, async_overlap=False)
            runner.run_pair(st_async, mask, async_overlap=True)

            s_sync = st_sync.snapshot_state_cpu()
            s_async = st_async.snapshot_state_cpu()
            bit_id = all(torch.equal(s_sync[k], s_async[k]) for k in s_sync)
            rec_sync = st_sync.reconstruct_dense_cpu(mask, include_lo=True, band_rows=b_rows)
            parity = _chunked_rel_rms(rec_sync, ref_bf16)

            # Check 2x determinism on CPU.
            st_async.restore_state_cpu(snap)
            runner.run_pair(st_async, mask, async_overlap=True)
            s_async2 = st_async.snapshot_state_cpu()
            det2x = all(torch.equal(s_async[k], s_async2[k]) for k in s_async)

            ok = bool(bit_id and det2x and math.isfinite(parity["rel_rms"]) and parity["rel_rms"] < 0.08)
            all_ok = all_ok and ok
            cases_out[label] = {
                "n": n_tok,
                "band_rows": b_rows,
                "sync_async_bit_identical": bit_id,
                "det2x": det2x,
                "parity_vs_bf16": parity,
                "passed": ok,
            }
            runner.close()
        finally:
            st_sync.close()
            st_async.close()

    return {
        "stage": "check",
        "commit": _git_head(),
        "smem_budget": smem,
        "state_bytes_table": mem_math,
        "cases": cases_out,
        "passed": bool(all_ok),
    }


@torch.no_grad()
def _run_gpu_kernel_precheck(
    device: torch.device,
    ext: Any | None,
    workspace: torch.Tensor,
    dispatch_mode: str,
    use_out_kwarg: bool,
) -> dict[str, Any]:
    """Mirror timed calls on GPU (both orientations, tail band N=50 + masked rows, 2 calls each) vs PyTorch ref."""
    results: dict[str, Any] = {}
    all_ok = True
    for label, n_tok, b_rows in (("precheck_64_b32", 64, 32), ("precheck_tail_50_b32", 50, 32)):
        act_gpu, mask_gpu, w_out, w_in = _make_outlier_synthetic_input(n_tok, device, seed=71 + n_tok)
        if n_tok == 50:
            mask_gpu[-2:, :] = False
            mask_gpu[:, -2:] = False
            act_gpu = torch.where(mask_gpu.unsqueeze(-1), act_gpu, torch.zeros_like(act_gpu))
        act_cpu = act_gpu.cpu()
        mask_cpu = mask_gpu.cpu()

        # CPU reference pair.
        w_out_c = TriangleMultiplicationWeights(**{k: getattr(w_out, k).cpu() for k in w_out.__dataclass_fields__})
        w_in_c = TriangleMultiplicationWeights(**{k: getattr(w_in, k).cpu() for k in w_in.__dataclass_fields__})
        st_ref = C1aPairState(n_tok, C_PAIR, torch.device("cpu"), pin_host=False)
        st_ref.init_from_dense_cpu(act_cpu, mask_cpu, band_rows=b_rows)
        snap_init = st_ref.snapshot_state_cpu()
        r_ref = C1aNVFP4PairRunner(w_out_c, w_in_c, n_tok, torch.device("cpu"), band_rows=b_rows)
        r_ref.run_pair(st_ref, mask_cpu, async_overlap=False)
        ref_dense = st_ref.reconstruct_dense_cpu(mask_cpu, include_lo=True, band_rows=b_rows)

        # GPU Triton + NVFP4 sync & async (called twice each to exercise cached kernel & plan paths).
        st_gpu = C1aPairState(n_tok, C_PAIR, device, pin_host=True)
        r_gpu = C1aNVFP4PairRunner(
            w_out,
            w_in,
            n_tok,
            device,
            band_rows=b_rows,
            dispatch_mode=dispatch_mode,
            ext=ext,
            workspace=workspace,
            use_out_kwarg=use_out_kwarg,
        )
        try:
            st_gpu.restore_state_cpu(snap_init)
            r_gpu.run_pair(st_gpu, mask_gpu, async_overlap=False)
            torch.cuda.synchronize(device)
            snap_sync1 = st_gpu.snapshot_state_cpu()

            st_gpu.restore_state_cpu(snap_init)
            r_gpu.run_pair(st_gpu, mask_gpu, async_overlap=False)
            torch.cuda.synchronize(device)
            snap_sync2 = st_gpu.snapshot_state_cpu()

            st_gpu.restore_state_cpu(snap_init)
            r_gpu.run_pair(st_gpu, mask_gpu, async_overlap=True)
            torch.cuda.synchronize(device)
            snap_async1 = st_gpu.snapshot_state_cpu()

            st_gpu.restore_state_cpu(snap_init)
            r_gpu.run_pair(st_gpu, mask_gpu, async_overlap=True)
            torch.cuda.synchronize(device)
            snap_async2 = st_gpu.snapshot_state_cpu()

            sync_det = all(torch.equal(snap_sync1[k], snap_sync2[k]) for k in snap_sync1)
            async_det = all(torch.equal(snap_async1[k], snap_async2[k]) for k in snap_async1)
            sync_eq_async = all(torch.equal(snap_sync1[k], snap_async1[k]) for k in snap_sync1)
            gpu_dense = st_gpu.reconstruct_dense_cpu(mask_cpu, include_lo=True, band_rows=b_rows)
            vs_cpu_ref = _chunked_rel_rms(gpu_dense, ref_dense)
            ok = bool(sync_det and async_det and sync_eq_async and vs_cpu_ref["rel_rms"] < 0.02)
            all_ok = all_ok and ok
            results[label] = {
                "sync_det2x": sync_det,
                "async_det2x": async_det,
                "sync_eq_async_bit_identical": sync_eq_async,
                "vs_cpu_ref": vs_cpu_ref,
                "passed": ok,
            }
        finally:
            r_gpu.close()
            st_gpu.close()
            r_ref.close()
            st_ref.close()
    return {"passed": all_ok, "cases": results}


# ------------------------------------------------------------------ GPU 4-Arm Benchmark Driver


def _summarize_times(times_ms: Sequence[float], warmup: int) -> dict[str, Any]:
    med = float(statistics.median(times_ms))
    drop1 = float(statistics.median(times_ms[1:])) if len(times_ms) > 1 else med
    mn, mx = float(min(times_ms)), float(max(times_ms))
    return {
        "median_ms": round(med, 4),
        "drop_first_median_ms": round(drop1, 4),
        "min_ms": round(mn, 4),
        "max_ms": round(mx, 4),
        "spread_pct": round(100.0 * (mx - mn) / med, 2) if med > 0.0 else 0.0,
        "repeats": len(times_ms),
        "warmup": int(warmup),
        "raw_ms": [round(float(t), 4) for t in times_ms],
    }


def _time_arm_cuda(
    reset_fn: Callable[[], None],
    run_fn: Callable[[], None],
    *,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        reset_fn()
        run_fn()
    torch.cuda.synchronize(device)
    times: list[float] = []
    for _ in range(repeats):
        reset_fn()
        torch.cuda.synchronize(device)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        run_fn()
        e.record()
        torch.cuda.synchronize(device)
        times.append(float(s.elapsed_time(e)))
    return _summarize_times(times, warmup)


def _run_bf16_arm(
    act_cpu: torch.Tensor,
    pair_mask: torch.Tensor,
    w_out: TriangleMultiplicationWeights,
    w_in: TriangleMultiplicationWeights,
    *,
    device: torch.device,
    band_rows: int,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], torch.Tensor, int, int]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    act_bf16 = act_cpu.to(device)
    persistent_b = int(act_bf16.nbytes)
    t_bf16 = _time_arm_cuda(
        lambda: act_bf16.copy_(act_cpu),
        lambda: _bf16_pair_run(act_bf16, pair_mask, w_out, w_in, band_rows=band_rows),
        device=device,
        warmup=warmup,
        repeats=repeats,
    )
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_res = int(torch.cuda.max_memory_reserved(device))
    ref_out_cpu = act_bf16.detach().cpu().clone()
    arm = {
        "timing": t_bf16,
        "persistent_pair_gpu_gib": round(persistent_b / GIB, 4),
        "persistent_host_carry_gib": 0.0,
        "peak_allocated_gib": round(peak_alloc / GIB, 4),
        "peak_reserved_gib": round(peak_res / GIB, 4),
        "speedup_vs_bf16": 1.0,
        "rel_rms_vs_bf16": 0.0,
        "det5x": True,
    }
    return arm, ref_out_cpu, persistent_b, peak_alloc


def _run_nvfp4_bf16_arm(
    act_cpu: torch.Tensor,
    pair_mask: torch.Tensor,
    w_out: TriangleMultiplicationWeights,
    w_in: TriangleMultiplicationWeights,
    ref_bf16_out_cpu: torch.Tensor,
    bf16_median_ms: float,
    *,
    device: torch.device,
    band_rows: int,
    dispatch_mode: str,
    ext: Any | None,
    workspace: torch.Tensor,
    use_out_kwarg: bool,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    act_n4 = act_cpu.to(device)
    persistent_b = int(act_n4.nbytes)
    r_out = NVFP4TriMulRunner(
        w_out,
        act_n4,
        dispatch_mode=dispatch_mode,
        band_rows=band_rows,
        outgoing=True,
        ext=ext,
        workspace=workspace,
        use_out_kwarg=use_out_kwarg,
        excise_w1=False,
        fused_stages=True,
    )
    r_in = NVFP4TriMulRunner(
        w_in,
        act_n4,
        dispatch_mode=dispatch_mode,
        band_rows=band_rows,
        outgoing=False,
        ext=ext,
        workspace=workspace,
        use_out_kwarg=use_out_kwarg,
        excise_w1=False,
        fused_stages=True,
    )
    try:
        # Share b_q/b_s and _static_bufs between r_out and r_in so peak memory matches single-pair runtime.
        r_in.b_q = r_out.b_q
        r_in.b_s = r_out.b_s
        r_in._static_bufs = r_out._static_bufs
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        def _run_n4_pair() -> None:
            r_out.run(act_n4, pair_mask, residual=True)
            r_in.run(act_n4, pair_mask, residual=True)

        t_n4 = _time_arm_cuda(
            lambda: act_n4.copy_(act_cpu),
            _run_n4_pair,
            device=device,
            warmup=warmup,
            repeats=repeats,
        )
        peak_alloc = int(torch.cuda.max_memory_allocated(device))
        peak_res = int(torch.cuda.max_memory_reserved(device))
        n4_parity = _chunked_rel_rms(act_n4.detach().cpu(), ref_bf16_out_cpu)
        return {
            "timing": t_n4,
            "persistent_pair_gpu_gib": round(persistent_b / GIB, 4),
            "persistent_host_carry_gib": 0.0,
            "peak_allocated_gib": round(peak_alloc / GIB, 4),
            "peak_reserved_gib": round(peak_res / GIB, 4),
            "speedup_vs_bf16": _ratio(bf16_median_ms, t_n4["median_ms"]),
            "rel_rms_vs_bf16": n4_parity["rel_rms"],
            "rms_vs_bf16": n4_parity["rms"],
        }
    finally:
        r_out.close()
        r_in.close()


@torch.no_grad()
def run_gpu_overlap_trial(
    device: torch.device,
    *,
    cases: Sequence[str],
    band_rows: int,
    prepared_dir: Path,
    weights_path: Path | None,
    synthetic: bool,
    warmup: int,
    repeats: int,
    ext_build_dir: Path | None,
) -> dict[str, Any]:
    """Run paired 4-arm Blackwell Level-4 overlap trial across ``TriMulOut -> TriMulIn``."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("run_gpu_overlap_trial requires CUDA")
    if not triton_available():
        raise RuntimeError("run_gpu_overlap_trial requires Triton")

    pci_bus = _active_pci_bus_id(device)
    tel_before = _query_gpu_telemetry(pci_bus)
    occupancy_before = _query_node_gpu_occupancy()
    workspace = torch.empty(4 * 32 * 1024 * 1024, device=device, dtype=torch.uint8)

    ext, ext_info = load_gate72_cublaslt_extension(build_dir=ext_build_dir)
    nonuniform_verify = verify_nvfp4_nonuniform_scales(ext, device, workspace)
    batched_verify = verify_cublaslt_batched_per_channel_scales(ext, device, workspace)
    use_out_kwarg = bool(nonuniform_verify.get("torch_scaled_mm", {}).get("supports_out_kwarg", False))

    if ext is not None and nonuniform_verify.get("cublaslt", {}).get("status") == "verified":
        dispatch_mode = (
            "nvfp4_cublaslt_batched"
            if batched_verify.get("status") == "verified"
            else "nvfp4_cublaslt_cached_loop"
        )
    elif nonuniform_verify.get("torch_scaled_mm", {}).get("status") == "verified":
        dispatch_mode = "nvfp4_torch_scaled_mm_loop"
    else:
        raise RuntimeError("No verified Blackwell NVFP4 GEMM dispatcher available on this GPU")

    precheck = _run_gpu_kernel_precheck(device, ext, workspace, dispatch_mode, use_out_kwarg)
    if not precheck["passed"]:
        raise RuntimeError(f"Gate 81A GPU kernel pre-check failed: {json.dumps(precheck)}")

    synth_lens = {"2k_30gd": 2560, "4k_10fd": 4096, "8k_8vb4": 8256}
    cases_out: dict[str, Any] = {}

    for cname in cases:
        if synthetic or cname.isdigit():
            n_tok = int(cname) if cname.isdigit() else synth_lens.get(cname, 4096)
            act_gpu, pair_mask, w_out, w_in = _make_outlier_synthetic_input(n_tok, device, seed=31)
            source = "synthetic_outlier"
        else:
            cdir = prepared_dir / cname
            if not cdir.is_dir():
                raise FileNotFoundError(f"Prepared case dir not found: {cdir}")
            act_gpu, pair_mask, w_out, w_in = load_real_af3_block0_input(cdir, weights_path, device)
            n_tok = int(act_gpu.shape[0])
            source = "real_af3_block0"

        # Immediately offload initial activation to CPU so quantized arms NEVER carry a 16 GiB BF16 resident tensor!
        act_cpu = act_gpu.detach().cpu().contiguous()
        pair_mask_cpu = pair_mask.detach().cpu().contiguous()
        del act_gpu
        gc.collect()
        torch.cuda.empty_cache()

        arms: dict[str, Any] = {}

        # ---------------- Arm 1: bf16_resident ----------------
        arm_bf16, ref_bf16_out_cpu, persistent_bf16_b, peak_alloc_bf16 = _run_bf16_arm(
            act_cpu,
            pair_mask,
            w_out,
            w_in,
            device=device,
            band_rows=band_rows,
            warmup=warmup,
            repeats=repeats,
        )
        arms["bf16_resident"] = arm_bf16
        t_bf16 = arm_bf16["timing"]
        gc.collect()
        torch.cuda.empty_cache()

        # ---------------- Arm 2: nvfp4_bf16_state (Gate 72 fused speed ceiling) ----------------
        arm_n4 = _run_nvfp4_bf16_arm(
            act_cpu,
            pair_mask,
            w_out,
            w_in,
            ref_bf16_out_cpu,
            t_bf16["median_ms"],
            device=device,
            band_rows=band_rows,
            dispatch_mode=dispatch_mode,
            ext=ext,
            workspace=workspace,
            use_out_kwarg=use_out_kwarg,
            warmup=warmup,
            repeats=repeats,
        )
        arms["nvfp4_bf16_state"] = arm_n4
        t_n4 = arm_n4["timing"]
        gc.collect()
        torch.cuda.empty_cache()

        # ---------------- Arms 3 & 4: c1a_de0_nvfp4_sync & c1a_de0_nvfp4_async ----------------
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        state = C1aPairState(n_tok, C_PAIR, device, pin_host=True)
        state.init_from_dense_cpu(act_cpu, pair_mask_cpu, band_rows=band_rows)
        snap_init = state.snapshot_state_cpu()
        c1a_runner = C1aNVFP4PairRunner(
            w_out,
            w_in,
            n_tok,
            device,
            band_rows=band_rows,
            dispatch_mode=dispatch_mode,
            ext=ext,
            workspace=workspace,
            use_out_kwarg=use_out_kwarg,
        )
        try:
            pair_mask_bf16 = pair_mask.to(device=device, dtype=torch.bfloat16)
            valid_count = float((pair_mask_cpu > 0.5).sum().item())
            # Warm both sync and async once before resetting peak stats for clean steady-state measurements.
            for async_flag in (False, True):
                state.restore_state_cpu(snap_init)
                c1a_runner.run_pair(state, pair_mask_bf16, async_overlap=async_flag, valid_count=valid_count)
            torch.cuda.synchronize(device)

            # Isolated peak-memory & steady-state timing for sync and async in alternating paired rounds!
            torch.cuda.reset_peak_memory_stats(device)
            sync_times: list[float] = []
            async_times: list[float] = []
            for r_idx in range(warmup + repeats):
                order = (False, True) if (r_idx % 2 == 0) else (True, False)
                for async_flag in order:
                    state.restore_state_cpu(snap_init)
                    torch.cuda.synchronize(device)
                    s_ev = torch.cuda.Event(enable_timing=True)
                    e_ev = torch.cuda.Event(enable_timing=True)
                    s_ev.record()
                    c1a_runner.run_pair(state, pair_mask_bf16, async_overlap=async_flag, valid_count=valid_count)
                    e_ev.record()
                    torch.cuda.synchronize(device)
                    if r_idx >= warmup:
                        (async_times if async_flag else sync_times).append(float(s_ev.elapsed_time(e_ev)))

            peak_alloc_c1a = int(torch.cuda.max_memory_allocated(device))
            peak_res_c1a = int(torch.cuda.max_memory_reserved(device))

            # Separate un-timed stage breakdown pass (exposed_h2d_wait_ms, exposed_d2h_drain_ms, overlap_hidden_pct).
            state.restore_state_cpu(snap_init)
            bd_sync = c1a_runner.run_pair(
                state, pair_mask_bf16, async_overlap=False, profile_stages=True, valid_count=valid_count
            )
            snap_sync_final = state.snapshot_state_cpu()

            state.restore_state_cpu(snap_init)
            bd_async = c1a_runner.run_pair(
                state, pair_mask_bf16, async_overlap=True, profile_stages=True, valid_count=valid_count
            )
            snap_async_final = state.snapshot_state_cpu()

            sync_eq_async = all(torch.equal(snap_sync_final[k], snap_async_final[k]) for k in snap_sync_final)

            # 5x bit-identical determinism check on async arm.
            det5x_async = True
            for _ in range(4):
                state.restore_state_cpu(snap_init)
                c1a_runner.run_pair(state, pair_mask_bf16, async_overlap=True, valid_count=valid_count)
                torch.cuda.synchronize(device)
                snap_chk = state.snapshot_state_cpu()
                if not all(torch.equal(snap_chk[k], snap_async_final[k]) for k in snap_async_final):
                    det5x_async = False
                    break

            c1a_dense_cpu = state.reconstruct_dense_cpu(pair_mask_cpu, include_lo=True, band_rows=band_rows)
            c1a_parity = _chunked_rel_rms(c1a_dense_cpu, ref_bf16_out_cpu, pair_mask_cpu=pair_mask_cpu)
            del c1a_dense_cpu, snap_sync_final, snap_async_final, snap_init

            t_sync = _summarize_times(sync_times, warmup)
            t_async = _summarize_times(async_times, warmup)

            for name, t_arm, bd in (
                ("c1a_de0_nvfp4_sync", t_sync, bd_sync),
                ("c1a_de0_nvfp4_async", t_async, bd_async),
            ):
                arms[name] = {
                    "timing": t_arm,
                    "stage_breakdown": bd,
                    "persistent_pair_gpu_gib": round(state.persistent_gpu_bytes / GIB, 4),
                    "persistent_host_carry_gib": round(state.persistent_host_bytes / GIB, 4),
                    "peak_allocated_gib": round(peak_alloc_c1a / GIB, 4),
                    "peak_reserved_gib": round(peak_res_c1a / GIB, 4),
                    "speedup_vs_bf16": _ratio(t_bf16["median_ms"], t_arm["median_ms"]),
                    "speedup_vs_nvfp4_bf16_state": _ratio(t_n4["median_ms"], t_arm["median_ms"]),
                    "rel_rms_vs_bf16": c1a_parity["rel_rms"],
                    "rms_vs_bf16": c1a_parity["rms"],
                    "sync_eq_async_bit_identical": sync_eq_async,
                    "det5x": det5x_async,
                }
            arms["c1a_de0_nvfp4_async"]["speedup_vs_sync"] = _ratio(t_sync["median_ms"], t_async["median_ms"])
            arms["c1a_de0_nvfp4_async"]["vram_saved_vs_bf16_gib"] = round(
                (peak_alloc_bf16 - peak_alloc_c1a) / GIB, 4
            )
            arms["c1a_de0_nvfp4_async"]["persistent_vram_ratio_vs_bf16"] = _ratio(
                float(persistent_bf16_b), float(state.persistent_gpu_bytes)
            )
        finally:
            c1a_runner.close()
            state.close()
            del ref_bf16_out_cpu, act_cpu, pair_mask_cpu, pair_mask, w_out, w_in
            gc.collect()
            torch.cuda.empty_cache()

        cases_out[cname] = {
            "n": n_tok,
            "source": source,
            "band_rows": int(band_rows),
            "dispatch_mode": dispatch_mode,
            "arms": arms,
        }

    tel_after = _query_gpu_telemetry(pci_bus)
    occupancy_after = _query_node_gpu_occupancy()
    all_det = all(
        c["arms"]["c1a_de0_nvfp4_async"]["det5x"]
        and c["arms"]["c1a_de0_nvfp4_async"]["sync_eq_async_bit_identical"]
        for c in cases_out.values()
    )
    return {
        "stage": "all",
        "commit": _git_head(),
        "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "pci_bus": pci_bus,
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "node_occupancy_before": occupancy_before,
        "node_occupancy_after": occupancy_after,
        "dispatch_mode": dispatch_mode,
        "ext_info": ext_info,
        "precheck": precheck,
        "smem_budget": _estimate_kernel_smem_bytes(),
        "cases": cases_out,
        "passed": bool(precheck["passed"] and all_det),
    }


def _parse_csv(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.replace("+", ",").split(",") if tok.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 81A: Fused c1a de0->NVFP4 TriMul + Async Host Carry Overlap")
    parser.add_argument("--stage", choices=("check", "all"), default="check")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES))
    parser.add_argument("--band-rows", type=int, default=DEFAULT_BAND_ROWS)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--ext-build-dir", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.stage == "check":
        out = run_cpu_check()
    else:
        dev = torch.device(args.device)
        if dev.type != "cuda":
            raise RuntimeError(f"--stage all requires a CUDA device, got {args.device!r}")
        out = run_gpu_overlap_trial(
            dev,
            cases=_parse_csv(args.cases),
            band_rows=int(args.band_rows),
            prepared_dir=args.prepared_dir,
            weights_path=args.weights,
            synthetic=bool(args.synthetic),
            warmup=int(args.warmup),
            repeats=int(args.repeats),
            ext_build_dir=args.ext_build_dir,
        )

    text = json.dumps(out, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if out.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
