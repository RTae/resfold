"""Gate 46: PairState Space-Time Proof-of-Concept Probe.

Validates the unified Space (SymTile 6.0 b/entry upper-triangle S_8b + A_4b) + Time (ContractFold NVFP4
contractive recycling) hardware-software co-design on real Blackwell RTX PRO 6000 (SM120) / Hopper H100
without editing src/:

  - Part 46-A: SM120 sub-16-bit GEMM rates (BF16, INT8 torch._int_mm, FP8, MXFP8, NVFP4 compute-only &
               with dynamic quant+pack overhead) + CUDA-event op-by-op AF3 Pairformer breakdown (N=1024/2048/4096).
  - Part 46-B: Real packed upper-triangle SymTileTensor GPU byte compression proof, SymTile vs plain scalar
               INT8/INT6/INT5/INT4 on heavy-tailed Pre-LN Z and 24-block Diffusion L, SVD rank of A alone,
               in-place row-band SymTile Z update safety, and Boltz-2 64-block cross-model contraction.
  - Part 46-C: Combined Space + Time Level-3 full AF3 folds (7NU0 N=918 and L1 N=1872, DeepMind settings:
               11 passes, 5 samples x 200 steps, USalign + pinned CCP4 monlib), testing SymTile on Z, TriAttn B,
               AND Diffusion L together with NVFP4 coarse passes (pol2 and pol3) plus pass-by-pass delta_p trace.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from boltz2_model import load_batch as load_boltz2_batch  # noqa: E402
from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    TARGET_SPECS,
    Gate45Arm,
    _fold_and_score_arm,
    quant_symmetry_split_2d,
    quantized_triangle_attention,
    quantized_triangle_multiplication,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.models.boltz2 import embedders as b2_embedders  # noqa: E402
from src.models.boltz2 import trunk as b2_trunk  # noqa: E402
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.models.boltz2.weights import load_params as load_boltz2_params  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 2**30
MIB = 2**20


# ------------------------------------------------------------------ Real Packed Upper-Triangle SymTileTensor


@dataclass
class SymTileTensor:
    """Real upper-triangle tiled SymTile storage: S (int8) + A (packed 2-per-byte int4) + fp16 1x32 block scales.

    Stores only the ``nt * (nt + 1) // 2`` upper-triangle ``T x T`` tiles (``ti <= tj``) of an ``[N, N, C]``
    (``channels_last=True``) or ``[H, N, N]`` (``channels_last=False``) 2D relational tensor.
    """

    n: int
    c: int
    tile_size: int
    group_size: int
    channels_last: bool
    s_q: torch.Tensor  # int8  [num_upper_tiles, T, T, C] (or [H, num_upper_tiles, T, T])
    s_scale: torch.Tensor  # float16 block scales along quantization axis
    a_packed: torch.Tensor  # uint8 packed int4 (2 values per byte)
    a_scale: torch.Tensor  # float16 block scales along quantization axis
    dtype: torch.dtype

    def nbytes(self) -> int:
        return (
            self.s_q.numel() * self.s_q.element_size()
            + self.s_scale.numel() * self.s_scale.element_size()
            + self.a_packed.numel() * self.a_packed.element_size()
            + self.a_scale.numel() * self.a_scale.element_size()
        )

    def payload_bytes(self) -> int:
        return self.s_q.numel() * self.s_q.element_size() + self.a_packed.numel() * self.a_packed.element_size()

    def scale_bytes(self) -> int:
        return self.s_scale.numel() * self.s_scale.element_size() + self.a_scale.numel() * self.a_scale.element_size()

    def bf16_baseline_bytes(self) -> int:
        return self.n * self.n * self.c * 2

    def compression_ratio_vs_bf16(self) -> float:
        return self.bf16_baseline_bytes() / max(1, self.nbytes())

    def effective_bits_per_entry(self) -> float:
        return (8.0 * self.nbytes()) / max(1, self.n * self.n * self.c)


def _quant_pack_int8_1x32(x: torch.Tensor, group: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    last = x.shape[-1]
    pad = (-last) % group
    xf = F.pad(x.float(), (0, pad)) if pad else x.float()
    g = xf.reshape(*xf.shape[:-1], xf.shape[-1] // group, group)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, (amax / 127.0).clamp_min(1e-12), torch.ones_like(amax))
    q = torch.round(g / scale).clamp(-127.0, 127.0).to(torch.int8).reshape(*xf.shape)
    if pad:
        q = q[..., :last].contiguous()
    return q, scale.squeeze(-1).to(torch.float16).contiguous()


def _dequant_int8_1x32(q: torch.Tensor, scale: torch.Tensor, group: int = 32) -> torch.Tensor:
    last = q.shape[-1]
    pad = (-last) % group
    qf = F.pad(q.float(), (0, pad)) if pad else q.float()
    out = (qf.reshape(*qf.shape[:-1], qf.shape[-1] // group, group) * scale.float().unsqueeze(-1)).reshape(*qf.shape)
    return out[..., :last] if pad else out


def _quant_pack_int4_1x32(x: torch.Tensor, group: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    last = x.shape[-1]
    pad = (-last) % group
    xf = F.pad(x.float(), (0, pad)) if pad else x.float()
    g = xf.reshape(*xf.shape[:-1], xf.shape[-1] // group, group)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, (amax / 7.0).clamp_min(1e-12), torch.ones_like(amax))
    # Map signed [-7, +7] to unsigned [0, 14] via +7 offset and pack 2 nibbles per uint8 byte.
    q_u = (torch.round(g / scale).clamp(-7.0, 7.0).to(torch.int16) + 7).to(torch.uint8).reshape(*xf.shape)
    packed = (q_u[..., 0::2] | (q_u[..., 1::2] << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous()


def _dequant_int4_1x32(packed: torch.Tensor, scale: torch.Tensor, orig_last: int, group: int = 32) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 7
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 7
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).float()
    out = (
        unpacked.reshape(*unpacked.shape[:-1], unpacked.shape[-1] // group, group) * scale.float().unsqueeze(-1)
    ).reshape(*unpacked.shape)
    return out[..., :orig_last]


def pack_symtile(
    x: torch.Tensor,
    valid_2d: torch.Tensor | None = None,
    *,
    tile_size: int = 64,
    group_size: int = 32,
    channels_last: bool = True,
) -> SymTileTensor:
    """Pack a 2D relational tensor ``[N, N, C]`` or ``[H, N, N]`` into real upper-triangle ``T x T`` SymTiles."""
    if tile_size % group_size != 0 and not channels_last:
        raise ValueError(f"tile_size={tile_size} must be a multiple of group_size={group_size} for channels_last=False")
    dtype = x.dtype
    xf = x.float()
    if channels_last:
        n, n2, c = xf.shape
        if n != n2:
            raise ValueError(f"expected square [N, N, C], got {tuple(xf.shape)}")
        if valid_2d is not None:
            xf = xf * valid_2d[:, :, None].to(torch.float32)
        s = 0.5 * (xf + xf.transpose(0, 1))
        a = 0.5 * (xf - xf.transpose(0, 1))
        pad_n = (-n) % tile_size
        if pad_n:
            s = F.pad(s, (0, 0, 0, pad_n, 0, pad_n))
            a = F.pad(a, (0, 0, 0, pad_n, 0, pad_n))
        nt = (n + pad_n) // tile_size
        s_tiles = s.reshape(nt, tile_size, nt, tile_size, c).permute(0, 2, 1, 3, 4)
        a_tiles = a.reshape(nt, tile_size, nt, tile_size, c).permute(0, 2, 1, 3, 4)
        ti, tj = torch.triu_indices(nt, nt, offset=0, device=x.device)
        s_u = s_tiles[ti, tj].contiguous()  # [U, T, T, C]
        a_u = a_tiles[ti, tj].contiguous()
        s_q, s_sc = _quant_pack_int8_1x32(s_u, group_size)
        a_p, a_sc = _quant_pack_int4_1x32(a_u, group_size)
        return SymTileTensor(
            n=n, c=c, tile_size=tile_size, group_size=group_size, channels_last=True,
            s_q=s_q, s_scale=s_sc, a_packed=a_p, a_scale=a_sc, dtype=dtype,
        )

    c, n, n2 = xf.shape
    if n != n2:
        raise ValueError(f"expected square [H, N, N], got {tuple(xf.shape)}")
    if valid_2d is not None:
        xf = xf * valid_2d[None, :, :].to(torch.float32)
    s = 0.5 * (xf + xf.transpose(-1, -2))
    a = 0.5 * (xf - xf.transpose(-1, -2))
    pad_n = (-n) % tile_size
    if pad_n:
        s = F.pad(s, (0, pad_n, 0, pad_n))
        a = F.pad(a, (0, pad_n, 0, pad_n))
    nt = (n + pad_n) // tile_size
    s_tiles = s.reshape(c, nt, tile_size, nt, tile_size).permute(0, 1, 3, 2, 4)
    a_tiles = a.reshape(c, nt, tile_size, nt, tile_size).permute(0, 1, 3, 2, 4)
    ti, tj = torch.triu_indices(nt, nt, offset=0, device=x.device)
    s_u = s_tiles[:, ti, tj].contiguous()  # [H, U, T, T]
    a_u = a_tiles[:, ti, tj].contiguous()
    s_q, s_sc = _quant_pack_int8_1x32(s_u, group_size)
    a_p, a_sc = _quant_pack_int4_1x32(a_u, group_size)
    return SymTileTensor(
        n=n, c=c, tile_size=tile_size, group_size=group_size, channels_last=False,
        s_q=s_q, s_scale=s_sc, a_packed=a_p, a_scale=a_sc, dtype=dtype,
    )


def unpack_symtile(st: SymTileTensor) -> torch.Tensor:
    """Reconstruct dense ``[N, N, C]`` or ``[H, N, N]`` from packed upper-triangle ``SymTileTensor``."""
    t = st.tile_size
    nt = (st.n + t - 1) // t
    dev = st.s_q.device
    ti, tj = torch.triu_indices(nt, nt, offset=0, device=dev)
    diag_t = torch.arange(nt, device=dev)
    off = ti < tj
    ti_off, tj_off = ti[off], tj[off]

    if st.channels_last:
        s_u = _dequant_int8_1x32(st.s_q, st.s_scale, st.group_size)
        a_u = _dequant_int4_1x32(st.a_packed, st.a_scale, st.c, st.group_size)
        # Enforce exact symmetry/antisymmetry inside diagonal tiles (ti == tj).
        triu_in = torch.triu(torch.ones((t, t), device=dev, dtype=torch.bool))
        strict_in = torch.triu(torch.ones((t, t), device=dev, dtype=torch.bool), diagonal=1)
        eye_in = torch.eye(t, device=dev, dtype=torch.bool)
        is_diag = ti == tj
        s_d = s_u[is_diag]
        a_d = a_u[is_diag]
        s_d = torch.where(triu_in[None, :, :, None], s_d, s_d.transpose(1, 2))
        a_d = torch.where(strict_in[None, :, :, None], a_d, -a_d.transpose(1, 2))
        a_d = torch.where(eye_in[None, :, :, None], torch.zeros_like(a_d), a_d)

        grid = torch.empty((nt, nt, t, t, st.c), device=dev, dtype=torch.float32)
        grid[diag_t, diag_t] = s_d + a_d
        if off.any():
            s_o, a_o = s_u[off], a_u[off]
            grid[ti_off, tj_off] = s_o + a_o
            grid[tj_off, ti_off] = s_o.transpose(1, 2) - a_o.transpose(1, 2)
        dense = grid.permute(0, 2, 1, 3, 4).reshape(nt * t, nt * t, st.c)[: st.n, : st.n].contiguous()
        return dense.to(st.dtype)

    s_u = _dequant_int8_1x32(st.s_q, st.s_scale, st.group_size)
    a_u = _dequant_int4_1x32(st.a_packed, st.a_scale, t, st.group_size)
    triu_in = torch.triu(torch.ones((t, t), device=dev, dtype=torch.bool))
    strict_in = torch.triu(torch.ones((t, t), device=dev, dtype=torch.bool), diagonal=1)
    eye_in = torch.eye(t, device=dev, dtype=torch.bool)
    is_diag = ti == tj
    s_d = s_u[:, is_diag]
    a_d = a_u[:, is_diag]
    s_d = torch.where(triu_in[None, None, :, :], s_d, s_d.transpose(-1, -2))
    a_d = torch.where(strict_in[None, None, :, :], a_d, -a_d.transpose(-1, -2))
    a_d = torch.where(eye_in[None, None, :, :], torch.zeros_like(a_d), a_d)

    grid = torch.empty((st.c, nt, nt, t, t), device=dev, dtype=torch.float32)
    grid[:, diag_t, diag_t] = s_d + a_d
    if off.any():
        s_o, a_o = s_u[:, off], a_u[:, off]
        grid[:, ti_off, tj_off] = s_o + a_o
        grid[:, tj_off, ti_off] = s_o.transpose(-1, -2) - a_o.transpose(-1, -2)
    dense = grid.permute(0, 1, 3, 2, 4).reshape(st.c, nt * t, nt * t)[:, : st.n, : st.n].contiguous()
    return dense.to(st.dtype)


# ------------------------------------------------------------------ Scalar INT4/5/6/8 & SymTile Comparisons


def quant_scalar_int_bits(x: torch.Tensor, bits: int, group: int = 32) -> torch.Tensor:
    """Symmetric ``1x32`` scalar integer quantization at arbitrary bit width (4, 5, 6, 8) along last dim."""
    qmax = float((1 << (bits - 1)) - 1)
    orig = x.shape
    last = orig[-1]
    pad = (-last) % group
    xf = F.pad(x.float(), (0, pad)) if pad else x.float()
    g = xf.reshape(-1, xf.shape[-1] // group, group)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, (amax / qmax).clamp_min(1e-12), torch.ones_like(amax))
    q = (torch.round(g / scale).clamp(-qmax, qmax) * scale).reshape(*xf.shape)
    if pad:
        q = q[..., :last]
    return q.reshape(orig).to(x.dtype)


def quant_symsplit_bits(
    x: torch.Tensor,
    valid_2d: torch.Tensor | None,
    *,
    sym_bits: int,
    anti_bits: int,
    channels_last: bool,
) -> torch.Tensor:
    """General upper-triangle Symmetry-Split at (sym_bits, anti_bits) with 1x32 fp16-like scale."""
    dtype = x.dtype
    xf = x.float()
    if channels_last:
        n = xf.shape[0]
        if valid_2d is not None:
            xf = xf * valid_2d[:, :, None].to(torch.float32)
        s = 0.5 * (xf + xf.transpose(0, 1))
        a = 0.5 * (xf - xf.transpose(0, 1))
        sq_all = quant_scalar_int_bits(s, sym_bits)
        aq_all = quant_scalar_int_bits(a, anti_bits) if anti_bits > 0 else torch.zeros_like(a)
        triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool))
        strict = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
        eye = torch.eye(n, device=x.device, dtype=torch.bool)
        sq = torch.where(triu[:, :, None], sq_all, sq_all.transpose(0, 1))
        aq = torch.where(strict[:, :, None], aq_all, -aq_all.transpose(0, 1))
        aq = torch.where(eye[:, :, None], torch.zeros_like(aq), aq)
        out = sq + aq
        if valid_2d is not None:
            out = torch.where(valid_2d[:, :, None], out, x.float())
        return out.to(dtype)

    n = xf.shape[-1]
    if valid_2d is not None:
        xf = xf * valid_2d[None, :, :].to(torch.float32)
    s = 0.5 * (xf + xf.transpose(-1, -2))
    a = 0.5 * (xf - xf.transpose(-1, -2))
    sq_all = quant_scalar_int_bits(s, sym_bits)
    aq_all = quant_scalar_int_bits(a, anti_bits) if anti_bits > 0 else torch.zeros_like(a)
    triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool))
    strict = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
    eye = torch.eye(n, device=x.device, dtype=torch.bool)
    sq = torch.where(triu[None], sq_all, sq_all.transpose(-1, -2))
    aq = torch.where(strict[None], aq_all, -aq_all.transpose(-1, -2))
    aq = torch.where(eye[None], torch.zeros_like(aq), aq)
    out = sq + aq
    if valid_2d is not None:
        out = torch.where(valid_2d[None], out, x.float())
    return out.to(dtype)


def antisym_svd_rank_energy(x: torch.Tensor, valid_idx: torch.Tensor, *, channels_last: bool, ranks=(4, 8, 16, 32)) -> dict:
    """Measure how much antisymmetric residual energy ``A = 0.5*(M - M^T)`` sits in top-r singular values."""
    xf = x.float()
    if channels_last:
        sub = xf[valid_idx][:, valid_idx]  # [V, V, C]
        a = 0.5 * (sub - sub.transpose(0, 1))
        # Sample up to 16 highest-energy channels for fast exact SVD
        ch_e = a.pow(2).sum(dim=(0, 1))
        k_ch = min(16, a.shape[-1])
        top_ch = torch.topk(ch_e, k_ch).indices
        mats = a[:, :, top_ch].permute(2, 0, 1)  # [K, V, V]
    else:
        sub = xf[:, valid_idx][:, :, valid_idx]  # [H, V, V]
        a = 0.5 * (sub - sub.transpose(-1, -2))
        ch_e = a.pow(2).sum(dim=(1, 2))
        k_ch = min(16, a.shape[0])
        top_ch = torch.topk(ch_e, k_ch).indices
        mats = a[top_ch]  # [K, V, V]

    v = mats.shape[-1]
    svals = torch.linalg.svdvals(mats)  # [K, V]
    s2 = svals.pow(2)
    tot = s2.sum(dim=-1).clamp_min(1e-12)
    out = {"channels_sampled": int(k_ch), "valid_n": int(v), "rank_energy_mean": {}, "rank_energy_min": {}}
    for r in ranks:
        rr = min(r, v)
        frac = s2[:, :rr].sum(dim=-1) / tot
        out["rank_energy_mean"][f"r{r}"] = round(float(frac.mean().item()), 4)
        out["rank_energy_min"][f"r{r}"] = round(float(frac.min().item()), 4)
    return out


def simulate_inplace_banded_symtile_update(
    z_before: torch.Tensor,
    delta_z: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    band_rows: int = 128,
) -> dict:
    """Compare block-boundary SymTile vs in-place row-band SymTile update (row i updates before row j)."""
    n = z_before.shape[0]
    z_ref = (z_before.float() + delta_z.float()) * valid_2d[:, :, None].float()
    # Baseline: quantize once after whole op finishes (block boundary)
    z_boundary = quant_symsplit_bits(z_ref, valid_2d, sym_bits=8, anti_bits=4, channels_last=True).float()

    # In-place banded SymTile: start from SymTile(z_before), update band r=[r0:r1), immediately re-quantize
    # affected upper-triangle tiles (band x full) into (S_8b, A_4b) as rows arrive before matching columns.
    z_cur = quant_symsplit_bits(z_before, valid_2d, sym_bits=8, anti_bits=4, channels_last=True).float()
    delta_f = delta_z.float()
    for r0 in range(0, n, band_rows):
        r1 = min(n, r0 + band_rows)
        z_cur[r0:r1] = z_cur[r0:r1] + delta_f[r0:r1]
        # Re-encode only the touched rows/cols [r0:r1, :] and [:, r0:r1] into SymTile (S_8b + A_4b)
        row_sl = z_cur[r0:r1]  # [B, N, C]
        col_sl = z_cur[:, r0:r1].transpose(0, 1)  # [B, N, C]
        s_sl = 0.5 * (row_sl + col_sl)
        a_sl = 0.5 * (row_sl - col_sl)
        sq = quant_scalar_int_bits(s_sl, 8).float()
        aq = quant_scalar_int_bits(a_sl, 4).float()
        # Zero diagonal inside [r0:r1, r0:r1]
        b = r1 - r0
        eye_b = torch.eye(b, device=z_before.device, dtype=torch.bool)
        aq_diag = aq[:, r0:r1]
        aq_diag = torch.where(eye_b[:, :, None], torch.zeros_like(aq_diag), aq_diag)
        aq = aq.clone()
        aq[:, r0:r1] = aq_diag
        z_cur[r0:r1] = sq + aq
        z_cur[:, r0:r1] = (sq - aq).transpose(0, 1)

    z_cur = z_cur * valid_2d[:, :, None].float()
    denom = z_ref.norm().clamp_min(1e-12)
    err_boundary = float((z_boundary - z_ref).norm().item() / denom.item())
    err_inplace = float((z_cur - z_ref).norm().item() / denom.item())
    return {
        "band_rows": band_rows,
        "boundary_symtile_rel_err": round(err_boundary, 6),
        "inplace_banded_symtile_rel_err": round(err_inplace, 6),
        "inplace_over_boundary_ratio": round(err_inplace / max(err_boundary, 1e-12), 3),
        "delta_over_z_norm": round(float((delta_f * valid_2d[:, :, None].float()).norm().item() / z_before.float().norm().clamp_min(1e-12).item()), 4),
    }


# ------------------------------------------------------------------ Part 46-A: SM120 Rates & Op Breakdown


def _run_int8_mm(m: int, n: int, k: int, device: torch.device, bus: str | None) -> dict:
    from benchmarks.kernels.blackwell_mx_probe import _time_fn

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    work = 2.0 * m * n * k
    try:
        a = torch.randint(-32, 32, (m, k), dtype=torch.int8, device=device)
        b = torch.randint(-32, 32, (n, k), dtype=torch.int8, device=device).t()
        fn = lambda: torch._int_mm(a, b)  # noqa: E731
        got = fn()[:32, :32].float().cpu()
        want = torch.matmul(a[:32].float().cpu(), b[:, :32].float().cpu())
        err = float(((got - want).abs().max() / want.abs().max().clamp_min(1.0)).item())
        if err > 1e-4:
            raise RuntimeError(f"torch._int_mm mismatch err={err}")
        ms, clk = _time_fn(fn, bus=bus)
        tflops = work / (ms * 1e-3) / 1e12
        ops_sm_clk = (work / (ms * 1e-3) / (sms * clk * 1e6)) if clk else None
        return {
            "status": "ok",
            "path": "torch._int_mm (int8->int32)",
            "median_ms": round(ms, 4),
            "tflops": round(tflops, 2),
            "sm_clock_mhz": clk,
            "ops_per_sm_per_clk": round(ops_sm_clk, 1) if ops_sm_clk else None,
            "check_rel_err": round(err, 6),
        }
    except Exception as exc:
        return {
            "status": "not_runnable",
            "reason": f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}",
        }


def _run_nvfp4_with_quant_overhead(m: int, n: int, k: int, device: torch.device, bus: str | None) -> dict:
    """Measure naive PyTorch dynamic BF16->NVFP4 quantize+pack + F.scaled_mm vs pure compute NVFP4."""
    from benchmarks.kernels.blackwell_mx_probe import _time_fn

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    work = 2.0 * m * n * k
    try:
        a_bf = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        b_packed = torch.full((n, k // 2), 0x11, dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2).t()
        sb = torch.full((k // 16, n), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        recipe = F.ScalingType.BlockWise1x16
        swz = F.SwizzleType.SWIZZLE_32_4_4

        def _dyn_quant_a_and_mm():
            # Dynamic 1x16 scale + pack for A (simulates live activation quantization; B pre-packed for weight/slab)
            g = a_bf.view(m, k // 16, 16)
            amax = g.abs().amax(dim=-1)
            sa = (amax / 6.0).clamp_min(1e-6).to(torch.float8_e4m3fn)
            # Fast integer-bin approximation of E2M1 nibble pack in eager PyTorch (upper bound on fused quant cost!)
            scaled = (g / sa.to(torch.bfloat16).unsqueeze(-1)).clamp(-6.0, 6.0)
            nib = (scaled.abs().clamp(max=6.0) * (7.0 / 6.0)).to(torch.uint8) | ((scaled < 0).to(torch.uint8) << 3)
            nib = nib.view(m, k // 2, 2)
            a_p = (nib[..., 0] | (nib[..., 1] << 4)).view(torch.float4_e2m1fn_x2)
            return F.scaled_mm(
                a_p, b_packed, [sa], [recipe], [sb], [recipe],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            )

        ms, clk = _time_fn(_dyn_quant_a_and_mm, bus=bus)
        tflops = work / (ms * 1e-3) / 1e12
        ops_sm_clk = (work / (ms * 1e-3) / (sms * clk * 1e6)) if clk else None
        return {
            "status": "ok",
            "path": "eager_dyn_quant_A + F.scaled_mm (NVFP4 1x16)",
            "median_ms": round(ms, 4),
            "tflops": round(tflops, 2),
            "sm_clock_mhz": clk,
            "ops_per_sm_per_clk": round(ops_sm_clk, 1) if ops_sm_clk else None,
        }
    except Exception as exc:
        return {
            "status": "not_runnable",
            "reason": f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}",
        }


def run_part46a_rates_and_breakdown(model: Model, fast_pol: FastPolicy, device: torch.device) -> dict:
    """Measure SM120/SM90 sub-16-bit GEMM rates + AF3 Pairformer block op-by-op CUDA-event wall breakdown."""
    if device.type != "cuda":
        return {"skipped": "cpu_mode"}

    from benchmarks.kernels.blackwell_mx_probe import _run_shape_format

    bus = os.environ.get("SF_CARD_BUS") or None
    shapes = [
        ("trimul_band256_n4096", 256, 4096, 4096),
        ("trimul_band256_n6528", 256, 6528, 6528),
        ("trimul_full_n4096", 4096, 4096, 4096),
        ("pair_trans_up_k128", 16384, 512, 128),
        ("pair_trans_dn_k512", 16384, 128, 512),
        ("pair_proj_k384", 16384, 1536, 384),
        ("triattn_qk_n4096_d32", 4096, 4096, 32),
        ("triattn_pv_n4096_d32", 4096, 32, 4096),
    ]
    rate_rows = []
    for sname, m, n, k in shapes:
        row: dict = {"shape": sname, "m": m, "n": n, "k": k, "formats": {}}
        bf16_ms = None
        for fmt, label in (
            ("bf16", "bf16"),
            ("fp8", "fp8"),
            ("mxfp8_scaled_mm", "mxfp8"),
            ("nvfp4_scaled_mm", "nvfp4"),
        ):
            r = _run_shape_format(sname, m, n, k, fmt, device, bus)
            row["formats"][label] = r
            if r.get("status") == "ok":
                if label == "bf16":
                    bf16_ms = r["median_ms"]
                elif bf16_ms:
                    r["vs_bf16"] = round(bf16_ms / max(r["median_ms"], 1e-9), 3)
        r_i8 = _run_int8_mm(m, n, k, device, bus)
        if r_i8.get("status") == "ok" and bf16_ms:
            r_i8["vs_bf16"] = round(bf16_ms / max(r_i8["median_ms"], 1e-9), 3)
        row["formats"]["int8_mm"] = r_i8
        if k >= 128 and m >= 256:
            r_nvq = _run_nvfp4_with_quant_overhead(m, n, k, device, bus)
            if r_nvq.get("status") == "ok" and bf16_ms:
                r_nvq["vs_bf16"] = round(bf16_ms / max(r_nvq["median_ms"], 1e-9), 3)
            row["formats"]["nvfp4_dyn_quant"] = r_nvq
        rate_rows.append(row)
        print(
            f"[46-A rate {sname}] bf16={row['formats']['bf16'].get('tflops')}TF | "
            f"int8={r_i8.get('vs_bf16', r_i8.get('status'))} | "
            f"fp8={row['formats']['fp8'].get('vs_bf16', 'na')}x | "
            f"nvfp4={row['formats']['nvfp4'].get('vs_bf16', 'na')}x | "
            f"nvfp4_dynq={row['formats'].get('nvfp4_dyn_quant', {}).get('vs_bf16', 'na')}x",
            flush=True,
        )

    # Op-by-op CUDA-event wall-clock breakdown of 1 real AF3 Pairformer block (layer 0 weights)
    w_blk = pairformer_block(ParamScope(model.params, TRUNK_PAIRFORMER_SCOPE, 0), single=True)
    op_breakdown = {}

    def _run_timed_ops(pair_t: torch.Tensor, single_t: torch.Tensor, pm_t: torch.Tensor, sm_t: torch.Tensor) -> dict[str, float]:
        timings: dict[str, float] = {}
        pw = w_blk.pair
        ops = [
            ("trimul_out", lambda: gpu.triangle_multiplication(pw.triangle_multiplication_outgoing, pair_t, pm_t, outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS)),
            ("trimul_in", lambda: gpu.triangle_multiplication(pw.triangle_multiplication_incoming, pair_t, pm_t, outgoing=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS)),
            ("triattn_start", lambda: gpu.triangle_attention(pw.triangle_attention_starting, pair_t, pm_t, transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS)),
            ("triattn_end", lambda: gpu.triangle_attention(pw.triangle_attention_ending, pair_t, pm_t, transpose=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS)),
            ("pair_transition", lambda: gpu.transition(pw.pair_transition, pair_t, fast_pol, AF3_TRUNK_CONVENTIONS)),
        ]
        for name, fn in ops:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize(device)
            timings[name] = e0.elapsed_time(e1)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        pl = gpu._single_pair_logits(w_blk, pair_t, fast_pol, AF3_TRUNK_CONVENTIONS)
        s_out = gpu.single_attention(w_blk.single_attention, single_t, sm_t, pl, fast_pol, AF3_TRUNK_CONVENTIONS)
        del pl
        gpu.transition(w_blk.single_transition, s_out, fast_pol, AF3_TRUNK_CONVENTIONS, update_mask=sm_t)
        e1.record()
        torch.cuda.synchronize(device)
        timings["single_track"] = e0.elapsed_time(e1)
        return timings

    for n_len in (1024, 2048, 4096):
        pair = torch.randn((n_len, n_len, 128), device=device, dtype=torch.bfloat16) * 0.2
        single = torch.randn((n_len, 384), device=device, dtype=torch.bfloat16) * 0.2
        pm = torch.ones((n_len, n_len), device=device, dtype=torch.float32)
        sm = torch.ones((n_len,), device=device, dtype=torch.float32)

        # 1 untimed warm-up + 3 timed repeats
        _run_timed_ops(pair, single, pm, sm)
        reps = [_run_timed_ops(pair, single, pm, sm) for _ in range(3)]
        med = {k: round(statistics.median(r[k] for r in reps), 3) for k in reps[0]}
        tot = sum(med.values())
        shares = {k: round(100.0 * v / max(tot, 1e-9), 2) for k, v in med.items()}
        trimul_pct = round(shares["trimul_out"] + shares["trimul_in"], 2)
        triattn_pct = round(shares["triattn_start"] + shares["triattn_end"], 2)
        op_breakdown[f"N{n_len}"] = {
            "median_ms": med,
            "total_ms": round(tot, 3),
            "share_pct": shares,
            "summary": {
                "trimul_pct": trimul_pct,
                "triattn_pct": triattn_pct,
                "transition_plus_single_pct": round(shares["pair_transition"] + shares["single_track"], 2),
            },
        }
        print(
            f"[46-A breakdown N={n_len}] total={tot:.1f}ms | TriMul={trimul_pct:.1f}% "
            f"TriAttn={triattn_pct:.1f}% PairTrans={shares['pair_transition']:.1f}% Single={shares['single_track']:.1f}%",
            flush=True,
        )
        del pair, single, pm, sm
        torch.cuda.empty_cache()

    return {"gemm_rates": rate_rows, "pairformer_op_breakdown": op_breakdown}


# ------------------------------------------------------------------ Part 46-B: SymTile Packed, vs INT6, Boltz-2 Contraction


@torch.no_grad()
def run_part46b_symtile_and_boltz2(
    model: Model,
    fast_pol: FastPolicy,
    data: Path,
    boltz2_weights: Path,
    device: torch.device,
) -> dict:
    """Verify real packed SymTile GPU bytes, SymTile vs INT6 on Z & L, A SVD rank, in-place band, and Boltz-2 H5."""
    # 1. Real packed SymTileTensor GPU footprint across N=1024, 2048, 4096
    packed_bytes = {}
    for n_len in (1024, 2048, 4096):
        z_t = torch.randn((n_len, n_len, 128), device=device, dtype=torch.bfloat16)
        st_z = pack_symtile(z_t, tile_size=64, group_size=32, channels_last=True)
        packed_bytes[f"pair_Z_N{n_len}"] = {
            "bf16_mib": round(st_z.bf16_baseline_bytes() / MIB, 2),
            "symtile_total_mib": round(st_z.nbytes() / MIB, 2),
            "symtile_payload_mib": round(st_z.payload_bytes() / MIB, 2),
            "symtile_scale_mib": round(st_z.scale_bytes() / MIB, 2),
            "effective_bits_per_entry": round(st_z.effective_bits_per_entry(), 3),
            "compression_vs_bf16": round(st_z.compression_ratio_vs_bf16(), 3),
        }
        del z_t, st_z
        b_t = torch.randn((4, n_len, n_len), device=device, dtype=torch.bfloat16)
        st_b = pack_symtile(b_t, tile_size=64, group_size=32, channels_last=False)
        packed_bytes[f"triattn_B_N{n_len}"] = {
            "bf16_mib": round(st_b.bf16_baseline_bytes() / MIB, 2),
            "symtile_total_mib": round(st_b.nbytes() / MIB, 2),
            "effective_bits_per_entry": round(st_b.effective_bits_per_entry(), 3),
            "compression_vs_bf16": round(st_b.compression_ratio_vs_bf16(), 3),
        }
        del b_t, st_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Equal-bit SymTile vs Plain Scalar INT8/INT6/INT5/INT4 on real AF3 7NU0 Pre-LN Z, Bias B, and Diffusion L
    spec_7nu0 = TARGET_SPECS["7NU0"]
    batch_path = data / spec_7nu0["bundle"] / spec_7nu0["batch_tpl"].format(seed=1)
    raw_payload = load_af3_batch(batch_path)
    padded_arrays, _, _, _ = padded_batch(raw_payload["batch"])
    batch = batch_from_arrays(padded_arrays, device=device)
    seq_mask = batch["seq_mask"].to(torch.bool)
    valid_2d = seq_mask[:, None] & seq_mask[None, :]
    valid_idx = torch.nonzero(seq_mask, as_tuple=False).squeeze(-1)

    g = torch.Generator(device=device).manual_seed(1)
    emb = model.run_trunk(batch, num_recycles=10, generator=g)
    pair_z = emb["pair"].to(torch.bfloat16)
    z_valid_f = pair_z.float() * valid_2d[:, :, None].float()
    z_norm = z_valid_f.norm().clamp_min(1e-12)

    # Compare reconstruction & downstream Layer-36 TriMul/TriAttn output error from quantizing Pre-LN Z
    w36 = pairformer_block(ParamScope(model.params, TRUNK_PAIRFORMER_SCOPE, 36), single=True)
    pm_f = valid_2d.float()
    ref_after_tm = pair_z.clone()
    gpu.triangle_multiplication(
        w36.pair.triangle_multiplication_outgoing, ref_after_tm, pm_f,
        outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
    )
    delta_tm = ref_after_tm.float() - pair_z.float()
    ref_after_ta = pair_z.clone()
    gpu.triangle_attention(
        w36.pair.triangle_attention_starting, ref_after_ta, pm_f,
        transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
    )
    delta_ta = ref_after_ta.float() - pair_z.float()

    z_arms = {
        "scalar_int8_8.0b": (8.0, lambda x: quant_scalar_int_bits(x, 8)),
        "scalar_int6_6.0b": (6.0, lambda x: quant_scalar_int_bits(x, 6)),
        "scalar_int5_5.0b": (5.0, lambda x: quant_scalar_int_bits(x, 5)),
        "scalar_int4_4.0b": (4.0, lambda x: quant_scalar_int_bits(x, 4)),
        "symtile_s8_a4_6.0b": (6.0, lambda x: quant_symsplit_bits(x, valid_2d, sym_bits=8, anti_bits=4, channels_last=True)),
        "symtile_s6_a4_5.0b": (5.0, lambda x: quant_symsplit_bits(x, valid_2d, sym_bits=6, anti_bits=4, channels_last=True)),
        "symtile_s8_a0_4.0b": (4.0, lambda x: quant_symsplit_bits(x, valid_2d, sym_bits=8, anti_bits=0, channels_last=True)),
        "symtile_packed_6.0b": (6.0, lambda x: unpack_symtile(pack_symtile(x, valid_2d, tile_size=64, group_size=32, channels_last=True))),
    }
    z_cmp = {}
    for aname, (bits, fn) in z_arms.items():
        zq = fn(pair_z)
        z_rec_err = float(((zq.float() - z_valid_f) * valid_2d[:, :, None].float()).norm().item() / z_norm.item())
        z_tm = zq.clone()
        gpu.triangle_multiplication(
            w36.pair.triangle_multiplication_outgoing, z_tm, pm_f,
            outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
        )
        tm_err = float(((z_tm.float() - ref_after_tm.float()) * valid_2d[:, :, None].float()).norm().item() / (delta_tm * valid_2d[:, :, None].float()).norm().clamp_min(1e-12).item())
        z_ta = zq.clone()
        gpu.triangle_attention(
            w36.pair.triangle_attention_starting, z_ta, pm_f,
            transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
        )
        ta_err = float(((z_ta.float() - ref_after_ta.float()) * valid_2d[:, :, None].float()).norm().item() / (delta_ta * valid_2d[:, :, None].float()).norm().clamp_min(1e-12).item())
        z_cmp[aname] = {
            "bits_per_entry": bits,
            "z_recon_rel_err": round(z_rec_err, 6),
            "downstream_trimul_delta_rel_err": round(tm_err, 6),
            "downstream_triattn_delta_rel_err": round(ta_err, 6),
        }
        print(f"[46-B Z {aname:20s}] recon={z_rec_err:.5f} trimul_d={tm_err:.5f} triattn_d={ta_err:.5f}", flush=True)

    # In-place row-band SymTile update check on real Layer-36 deltas
    inplace_tm = simulate_inplace_banded_symtile_update(pair_z, delta_tm, valid_2d, band_rows=128)
    inplace_ta = simulate_inplace_banded_symtile_update(pair_z, delta_ta, valid_2d, band_rows=128)
    # Check output symmetry of Layer-36 TriMul and TriAttn deltas (checks algebraic FLOP-halving question!)
    def _delta_sym_share(d: torch.Tensor) -> float:
        dv = d[valid_idx][:, valid_idx].float()
        s = 0.5 * (dv + dv.transpose(0, 1))
        return round(float(s.pow(2).sum().item() / dv.pow(2).sum().clamp_min(1e-12).item()), 5)

    delta_sym = {
        "trimul_out_delta_sym_share": _delta_sym_share(delta_tm),
        "triattn_start_delta_sym_share": _delta_sym_share(delta_ta),
    }

    # Diffusion L equal-bit SymTile vs Plain Scalar INT8/INT6/INT5/INT4 + SVD rank of A
    static = af3_diffusion.diffusion_static(
        model.diffusion_scope, batch, emb, use_conditioning=True, gathers=None,
        cache_pair_logits=True, keep_pair_cond=False, band_rows=128,
        token_bias_projection="triton" if device.type == "cuda" else "torch",
        attention_backend=fast_pol.backend, cache_dtype=torch.bfloat16,
    )
    sb0 = static.token_pair_logits[0].reshape(64, pair_z.shape[0], pair_z.shape[0]).float()  # 4 blocks x 16 heads
    # Evaluate attention error on fixed random unit-variance Q, K, V with exact -1e9 padding mask
    n_tot = pair_z.shape[0]
    attn_mask = (1e9 * (seq_mask.float() - 1.0))[None, None, :]  # [1, 1, N]
    gq = torch.Generator(device=device).manual_seed(77)
    q_d = torch.randn((64, n_tot, 48), generator=gq, device=device) * (48.0**-0.25)
    k_d = torch.randn((64, n_tot, 48), generator=gq, device=device) * (48.0**-0.25)
    v_d = torch.randn((64, n_tot, 48), generator=gq, device=device)
    qk_d = torch.bmm(q_d, k_d.transpose(1, 2)) + attn_mask
    ref_d_out = torch.bmm(torch.softmax(qk_d + sb0, dim=-1), v_d)[:, valid_idx]
    ref_d_norm = ref_d_out.norm().clamp_min(1e-12)

    l_arms = {
        "scalar_int8_8.0b": (8.0, lambda x: quant_scalar_int_bits(x, 8)),
        "scalar_int6_6.0b": (6.0, lambda x: quant_scalar_int_bits(x, 6)),
        "scalar_int5_5.0b": (5.0, lambda x: quant_scalar_int_bits(x, 5)),
        "scalar_int4_4.0b": (4.0, lambda x: quant_scalar_int_bits(x, 4)),
        "symtile_s8_a4_6.0b": (6.0, lambda x: quant_symsplit_bits(x, valid_2d, sym_bits=8, anti_bits=4, channels_last=False)),
        "symtile_s6_a4_5.0b": (5.0, lambda x: quant_symsplit_bits(x, valid_2d, sym_bits=6, anti_bits=4, channels_last=False)),
        "symtile_s8_a0_4.0b": (4.0, lambda x: quant_symsplit_bits(x, valid_2d, sym_bits=8, anti_bits=0, channels_last=False)),
        "symtile_packed_6.0b": (6.0, lambda x: unpack_symtile(pack_symtile(x, valid_2d, tile_size=64, group_size=32, channels_last=False))),
    }
    l_cmp = {}
    for aname, (bits, fn) in l_arms.items():
        lq = fn(sb0)
        got_d = torch.bmm(torch.softmax(qk_d + lq.float(), dim=-1), v_d)[:, valid_idx]
        rel_e = float((got_d - ref_d_out).norm().item() / ref_d_norm.item())
        l_cmp[aname] = {"bits_per_entry": bits, "diffusion_attn_rel_err": round(rel_e, 6)}
        print(f"[46-B Diff L {aname:20s}] attn_rel_err={rel_e:.5f}", flush=True)

    svd_ranks = {
        "pair_Z_anti": antisym_svd_rank_energy(pair_z, valid_idx, channels_last=True),
        "diff_L_sb0_anti": antisym_svd_rank_energy(sb0, valid_idx, channels_last=False),
    }
    del static, sb0, q_d, k_d, v_d, qk_d, emb, batch, raw_payload
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Boltz-2 64-block Cross-Model Contraction Check (smoke_n1024 and complex, 4-pass and 10-pass)
    boltz2_contraction = {}
    if boltz2_weights.exists():
        b2_params = load_boltz2_params(boltz2_weights).to(device=device)
        b2_cfg = Boltz2Config()
        b2_pol = FastPolicy(backend="triton" if device.type == "cuda" else "torch", dtype=torch.bfloat16)
        b2_dir = data / "streamfold-reference-boltz2/batch"
        blocks = b2_trunk._blocks(b2_params, b2_trunk.PAIRFORMER, b2_cfg.pairformer_blocks, single=True)
        for tname in ("complex", "smoke_n1024"):
            bpath = b2_dir / f"{tname}.npz"
            if not bpath.exists():
                continue
            feats = load_boltz2_batch(bpath, device)
            s_inputs = b2_embedders.input_embedding(b2_params, feats, b2_cfg)
            init = b2_embedders.PairInit(b2_params, s_inputs, feats)
            s_init = init.s_init
            z_init = init.whole(b2_pol.band_rows)
            mask = feats["token_pad_mask"].float()  # [1, N]
            pair_mask_b = mask[:, :, None] * mask[:, None, :]  # [1, N, N]
            pair_mask = pair_mask_b[0]
            seq_mask_b2 = mask[0]
            valid_b2 = pair_mask > 0.5
            has_tpl = b2_embedders.has_template(feats)

            def _run_b2_trunk(num_passes: int, quant_passes: set[int]) -> tuple[torch.Tensor, list[float]]:
                gb = torch.Generator().manual_seed(1)
                msa_list = [b2_trunk.msa_subsample(feats["msa"].shape[1], gb, keep=1024) for _ in range(num_passes)]
                s_state = torch.zeros_like(s_init)
                z_state = torch.zeros_like(z_init)
                deltas: list[float] = []
                for pidx, msa_idx in enumerate(msa_list):
                    z_prev = z_state[0].float().clone()
                    s_state, z_state = b2_embedders.recycle(
                        b2_params, s_init, z_init, s_state, z_state, band_rows=b2_pol.band_rows
                    )
                    if has_tpl:
                        z_state = z_state + b2_trunk.template_module(
                            b2_params, z_state, feats, pair_mask_b, num_blocks=b2_cfg.template_blocks, policy=b2_pol
                        )
                    z_state = z_state + b2_trunk.msa_module(
                        b2_params, z_state, s_inputs, feats, msa_idx, num_blocks=b2_cfg.msa_blocks, policy=b2_pol
                    ).to(z_state)
                    z_w = z_state[0].to(b2_pol.dtype).contiguous()
                    s_w = s_state[0].to(b2_pol.single_track_dtype).contiguous()
                    if pidx in quant_passes:
                        for w_blk in blocks:
                            z_w = quant_symsplit_bits(z_w, valid_b2, sym_bits=8, anti_bits=4, channels_last=True)
                            pw = w_blk.pair
                            quantized_triangle_multiplication(
                                z_w, pair_mask, pw.triangle_multiplication_outgoing,
                                outgoing=True, policy=b2_pol, conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                                fmt="nvfp4_1x16",
                            )
                            quantized_triangle_multiplication(
                                z_w, pair_mask, pw.triangle_multiplication_incoming,
                                outgoing=False, policy=b2_pol, conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                                fmt="nvfp4_1x16",
                            )
                            quantized_triangle_attention(
                                z_w, pair_mask, pw.triangle_attention_starting,
                                transpose=False, policy=b2_pol, conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                                qkv_fmt="nvfp4_1x16", bias_mode="symsplit",
                                sym_fmt="int8_1x32", anti_fmt="int4_1x32", valid_2d=valid_b2,
                            )
                            quantized_triangle_attention(
                                z_w, pair_mask, pw.triangle_attention_ending,
                                transpose=True, policy=b2_pol, conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                                qkv_fmt="nvfp4_1x16", bias_mode="symsplit",
                                sym_fmt="int8_1x32", anti_fmt="int4_1x32", valid_2d=valid_b2,
                            )
                            gpu.transition(pw.pair_transition, z_w, b2_pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS)
                            pl = gpu._single_pair_logits(w_blk, z_w, b2_pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS)
                            s_w = gpu.single_attention(
                                w_blk.single_attention, s_w, seq_mask_b2, pl, b2_pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS
                            )
                            del pl
                            s_w = gpu.transition(
                                w_blk.single_transition, s_w, b2_pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS, update_mask=seq_mask_b2
                            )
                    else:
                        for w_blk in blocks:
                            z_w, s_w = gpu.pairformer_iteration(
                                w_blk, z_w, pair_mask, s_w, seq_mask_b2,
                                policy=b2_pol, conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS, inplace=True,
                            )
                    z_state = z_w.float()[None]
                    s_state = s_w.float()[None]
                    if pidx == 0:
                        deltas.append(None)
                    else:
                        d_p = float(
                            ((z_state[0] - z_prev) * valid_b2[:, :, None].float()).norm().item()
                            / (z_state[0] * valid_b2[:, :, None].float()).norm().clamp_min(1e-12).item()
                        )
                        deltas.append(round(d_p, 5))
                return z_state[0].float(), deltas

            t_res = {}
            for npass, pol_schedules in (
                (4, {"nvfp4_full": set(range(4)), "p0_nvfp4_pol1": {1, 2}, "p0_nvfp4_pol2": {1}}),
                (10, {"nvfp4_full": set(range(10)), "p0_nvfp4_pol2": set(range(1, 8)), "p0_nvfp4_pol3": set(range(1, 7))}),
            ):
                z_ctrl, d_ctrl = _run_b2_trunk(npass, set())
                c_valid = z_ctrl * valid_b2[:, :, None].float()
                c_norm = c_valid.norm().clamp_min(1e-12)
                sched_out = {"control_bf16": {"delta_p": d_ctrl}}
                for sname, qset in pol_schedules.items():
                    zq, dq = _run_b2_trunk(npass, qset)
                    qv = zq * valid_b2[:, :, None].float()
                    rel_e = float((qv - c_valid).norm().item() / c_norm.item())
                    cos = float(F.cosine_similarity(qv.reshape(-1), c_valid.reshape(-1), dim=0).item())
                    sched_out[sname] = {"rel_err": round(rel_e, 5), "cos_sim": round(cos, 5), "delta_p": dq}
                    print(f"[46-B Boltz-2 {tname} {npass}p {sname}] rel_err={rel_e:.4f} cos={cos:.5f}", flush=True)
                t_res[f"passes_{npass}"] = sched_out
            boltz2_contraction[tname] = t_res
            del feats, s_inputs, init, s_init, z_init
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del blocks, b2_params
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "packed_symtile_memory": packed_bytes,
        "pre_ln_Z_equal_bit_comparison": z_cmp,
        "diffusion_L_equal_bit_comparison": l_cmp,
        "antisym_svd_rank": svd_ranks,
        "inplace_banded_symtile_update": {"trimul_out": inplace_tm, "triattn_start": inplace_ta},
        "layer36_delta_symmetry": delta_sym,
        "boltz2_cross_model_contraction": boltz2_contraction,
    }


# ------------------------------------------------------------------ Part 46-C: Combined Space + Time Level-3 Folds


@dataclass(frozen=True)
class Gate46CombinedArm:
    name: str
    kind: str  # "control" | "combined_space_time"
    nvfp4_passes: tuple[int, ...] = ()
    symtile_z_and_bias_all_passes: bool = False
    symtile_diffusion_logits: bool = False


GATE46_ARMS: dict[str, Gate46CombinedArm] = {
    "control_bf16": Gate46CombinedArm(name="control_bf16", kind="control"),
    "combined_nvfp4_symtile_pol2": Gate46CombinedArm(
        name="combined_nvfp4_symtile_pol2",
        kind="combined_space_time",
        nvfp4_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        symtile_z_and_bias_all_passes=True,
        symtile_diffusion_logits=True,
    ),
    "combined_nvfp4_symtile_pol3": Gate46CombinedArm(
        name="combined_nvfp4_symtile_pol3",
        kind="combined_space_time",
        nvfp4_passes=(1, 2, 3, 4, 5, 6, 7),
        symtile_z_and_bias_all_passes=True,
        symtile_diffusion_logits=True,
    ),
}


@contextlib.contextmanager
def _patch_diffusion_symtile(enabled: bool, valid_2d: torch.Tensor):
    if not enabled:
        yield
        return
    orig_fn = af3_diffusion.diffusion_static

    def _wrapped(*args, **kwargs):
        static = orig_fn(*args, **kwargs)
        if static.token_pair_logits is not None:
            new_logits = []
            for sb in static.token_pair_logits:
                b_cnt, h_cnt, n1, n2 = sb.shape
                q = quant_symmetry_split_2d(
                    sb.reshape(b_cnt * h_cnt, n1, n2),
                    valid_2d,
                    sym_fmt="int8_1x32",
                    anti_fmt="int4_1x32",
                    channels_last=False,
                )
                new_logits.append(q.reshape(b_cnt, h_cnt, n1, n2))
            static = dataclasses.replace(static, token_pair_logits=new_logits)
        return static

    af3_diffusion.diffusion_static = _wrapped
    try:
        yield
    finally:
        af3_diffusion.diffusion_static = orig_fn


def _build_combined_trunk_ops(
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate46CombinedArm,
    valid_2d: torch.Tensor,
    delta_log: list[dict],
):
    pass_counter = {"idx": 0}
    prev_z_holder: dict[str, torch.Tensor | None] = {"z": None}

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1
        if arm.kind == "control":
            pair_out, single_out = base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
            mode_label = "bf16_control"
        else:
            is_nvfp4 = pidx in arm.nvfp4_passes
            mode_label = "nvfp4_plus_symtile" if is_nvfp4 else ("bf16_polish_plus_symtile" if pidx > 0 else "bf16_anchor_plus_symtile")
            blocks = [
                pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
                for layer_idx in _layers(p_params, scope, num_layers)
            ]
            pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
            single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
            for w_blk in blocks:
                pw = w_blk.pair
                if arm.symtile_z_and_bias_all_passes:
                    pair_w = quant_symmetry_split_2d(
                        pair_w, valid_2d, sym_fmt="int8_1x32", anti_fmt="int4_1x32", channels_last=True
                    )
                if is_nvfp4:
                    quantized_triangle_multiplication(
                        pair_w, pair_mask, pw.triangle_multiplication_outgoing,
                        outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS, fmt="nvfp4_1x16",
                    )
                    quantized_triangle_multiplication(
                        pair_w, pair_mask, pw.triangle_multiplication_incoming,
                        outgoing=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS, fmt="nvfp4_1x16",
                    )
                    quantized_triangle_attention(
                        pair_w, pair_mask, pw.triangle_attention_starting,
                        transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                        qkv_fmt="nvfp4_1x16", bias_mode="symsplit",
                        sym_fmt="int8_1x32", anti_fmt="int4_1x32", valid_2d=valid_2d,
                    )
                    quantized_triangle_attention(
                        pair_w, pair_mask, pw.triangle_attention_ending,
                        transpose=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                        qkv_fmt="nvfp4_1x16", bias_mode="symsplit",
                        sym_fmt="int8_1x32", anti_fmt="int4_1x32", valid_2d=valid_2d,
                    )
                    gpu.transition(pw.pair_transition, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                else:
                    gpu.triangle_multiplication(
                        pw.triangle_multiplication_outgoing, pair_w, pair_mask,
                        outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                    )
                    gpu.triangle_multiplication(
                        pw.triangle_multiplication_incoming, pair_w, pair_mask,
                        outgoing=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                    )
                    if arm.symtile_z_and_bias_all_passes:
                        quantized_triangle_attention(
                            pair_w, pair_mask, pw.triangle_attention_starting,
                            transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                            qkv_fmt=None, bias_mode="symsplit",
                            sym_fmt="int8_1x32", anti_fmt="int4_1x32", valid_2d=valid_2d,
                        )
                        quantized_triangle_attention(
                            pair_w, pair_mask, pw.triangle_attention_ending,
                            transpose=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                            qkv_fmt=None, bias_mode="symsplit",
                            sym_fmt="int8_1x32", anti_fmt="int4_1x32", valid_2d=valid_2d,
                        )
                    else:
                        gpu.triangle_attention(
                            pw.triangle_attention_starting, pair_w, pair_mask,
                            transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                        )
                        gpu.triangle_attention(
                            pw.triangle_attention_ending, pair_w, pair_mask,
                            transpose=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                        )
                    gpu.transition(pw.pair_transition, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                pair_logits = gpu._single_pair_logits(w_blk, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                single_w = gpu.single_attention(
                    w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
                )
                del pair_logits
                single_w = gpu.transition(
                    w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS, update_mask=s_mask
                )
            pair_out, single_out = pair_w, single_w

        # Record online contraction metric delta_p = ||Z_p - Z_{p-1}|| / ||Z_p|| (only for trunk passes, not confidence)
        if scope == TRUNK_PAIRFORMER_SCOPE:
            z_cur = pair_out.float() * valid_2d[:, :, None].float()
            prev = prev_z_holder["z"]
            if prev is None:
                delta_val = None
            else:
                delta_val = round(float((z_cur - prev).norm().item() / z_cur.norm().clamp_min(1e-12).item()), 5)
            prev_z_holder["z"] = z_cur.detach().clone()
            delta_log.append({"pass": pidx, "mode": mode_label, "delta_p": delta_val})
        return pair_out, single_out

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def run_part46c_combined_level3(
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    args,
    payload: dict,
    device: torch.device,
) -> dict:
    out_targets: dict = {}
    payload["part46c_combined_level3"] = out_targets
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]

    for tid in target_list:
        spec = TARGET_SPECS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_valid = int(seq_mask.sum().item())

        t_rec: dict = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_valid,
            "bucket": int(seq_mask.shape[0]),
            "arms": {},
            "deltas_vs_control": {},
        }
        out_targets[tid] = t_rec

        for aname in arm_list:
            arm = GATE46_ARMS[aname]
            delta_log: list[dict] = []
            dummy_g45 = Gate45Arm(
                name=arm.name,
                kind="control",  # we supply custom trunk_ops directly below
                fmt="nvfp4_1x16" if arm.nvfp4_passes else None,
                quant_passes=arm.nvfp4_passes if arm.nvfp4_passes else None,
            )
            custom_ops = _build_combined_trunk_ops(base_ops, fast_pol, arm, valid_2d, delta_log)
            print(f"\n[Gate 46-C] folding {tid} (N={n_valid}) arm={aname} ...", flush=True)
            with _patch_diffusion_symtile(arm.symtile_diffusion_logits, valid_2d):
                rec = _fold_and_score_arm(
                    model=model,
                    base_ops=custom_ops,
                    fast_pol=fast_pol,
                    batch=batch,
                    valid_2d=valid_2d,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=dummy_g45,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_recycles=args.recycles,
                    num_samples=args.samples,
                    num_steps=args.steps,
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=args.monlib if args.monlib.is_dir() else None,
                    monlib_sha=args.monlib_sha256,
                )
            rec["kind"] = arm.kind
            rec["nvfp4_passes"] = list(arm.nvfp4_passes)
            rec["symtile_z_and_bias_all_passes"] = arm.symtile_z_and_bias_all_passes
            rec["symtile_diffusion_logits"] = arm.symtile_diffusion_logits
            rec["contraction_delta_trace"] = delta_log
            t_rec["arms"][aname] = rec
            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]
                t_rec["deltas_vs_control"][aname] = {
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                }
            g_str = ""
            if rec["geometry"] and "mean_clashes" in rec["geometry"]:
                gs = rec["geometry"]
                g_str = f" clashes={gs['mean_clashes']} bonds={gs['max_bond_outliers']} angles={gs['max_angle_outliers']}"
            d_str = ""
            if aname in t_rec["deltas_vs_control"]:
                dv = t_rec["deltas_vs_control"][aname]
                d_str = f" | dMeanTM={dv['d_mean_tm']:+.4f} dTopTM={dv['d_top_tm']:+.4f}"
            print(
                f"  -> [46-C {tid} {aname}] {rec['wall_s']}s alloc={rec['peak_allocated_gib']}GiB "
                f"topTM={rec['top_tm_score']:.4f} meanTM={rec['mean_tm_score']:.4f} "
                f"meanLDDT={rec['mean_lddt']:.4f}{g_str}{d_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del batch, raw_payload, padded_arrays, valid_2d
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_targets


# ------------------------------------------------------------------ CPU Dry-Run Self-Check


def run_dry_check() -> dict:
    """CPU self-check verifying packed SymTileTensor bytes, equal-bit comparison, SVD rank, and in-place update."""
    g = torch.Generator().manual_seed(17)
    n, v_n, c = 128, 110, 64
    raw = torch.randn((n, n, c), generator=g)
    z = (0.98 * 0.5 * (raw + raw.transpose(0, 1)) + 0.08 * 0.5 * (raw - raw.transpose(0, 1))).to(torch.bfloat16)
    valid_1d = torch.arange(n) < v_n
    valid_2d = valid_1d[:, None] & valid_1d[None, :]
    valid_idx = torch.arange(v_n)

    st_z = pack_symtile(z, valid_2d, tile_size=32, group_size=32, channels_last=True)
    z_rec = unpack_symtile(st_z)
    z_ref_sym = quant_symsplit_bits(z, valid_2d, sym_bits=8, anti_bits=4, channels_last=True)
    diff_packed_vs_sim = float(((z_rec.float() - z_ref_sym.float()) * valid_2d[:, :, None].float()).abs().max().item())

    delta = torch.randn((n, n, c), generator=g) * 0.05
    inplace = simulate_inplace_banded_symtile_update(z, delta, valid_2d, band_rows=32)
    svd = antisym_svd_rank_energy(z, valid_idx, channels_last=True)
    return {
        "packed_compression_vs_bf16": round(st_z.compression_ratio_vs_bf16(), 3),
        "packed_eff_bits": round(st_z.effective_bits_per_entry(), 3),
        "max_diff_packed_vs_sim": round(diff_packed_vs_sim, 5),
        "inplace_update": inplace,
        "antisym_svd": svd,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("all", "ab", "bc", "c", "dry-run"), default="all")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate46_poc"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument(
        "--boltz2-weights",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt"),
    )
    ap.add_argument("--repo", type=Path, default=Path("/home/tae/boltz-cp"))
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--targets", default="7NU0,L1")
    ap.add_argument("--arms", default="control_bf16,combined_nvfp4_symtile_pol2,combined_nvfp4_symtile_pol3")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--recycles", type=int, default=10)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument(
        "--monlib",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"),
    )
    ap.add_argument(
        "--monlib-sha256",
        default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c",
    )
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        dry = run_dry_check()
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gate": "gate46_pairstate_poc", "mode": "dry-run", "commit": commit, "unclean": dirty, "dry": dry}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 46 dry-run] ok compression={dry['packed_compression_vs_bf16']}x bits={dry['packed_eff_bits']}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 46] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)

    cfg = OfficialAF3Config()
    fast_pol = FastPolicy(backend="triton" if device.type == "cuda" else "torch", dtype=torch.bfloat16)
    model = Model(params, config=cfg, policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    payload: dict = {
        "gate": "gate46_pairstate_poc",
        "mode": args.mode,
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }

    if args.mode in ("all", "ab"):
        print("\n=== Gate 46-A: SM120 Sub-16-Bit Rates & Pairformer Op Breakdown ===", flush=True)
        payload["part46a_rates_and_breakdown"] = run_part46a_rates_and_breakdown(model, fast_pol, device)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.mode in ("all", "ab", "bc"):
        print("\n=== Gate 46-B: SymTile Packed Bytes, vs INT6/5/4, In-Place, & Boltz-2 Contraction ===", flush=True)
        payload["part46b_symtile_and_boltz2"] = run_part46b_symtile_and_boltz2(
            model, fast_pol, args.data, args.boltz2_weights, device
        )
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.mode in ("all", "bc", "c"):
        print("\n=== Gate 46-C: Combined Space+Time Level-3 Full AF3 Folds ===", flush=True)
        run_part46c_combined_level3(model, base_ops, fast_pol, args, payload, device)

    print(f"\n=== Gate 46 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
