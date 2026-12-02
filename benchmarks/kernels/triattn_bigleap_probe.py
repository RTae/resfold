"""Round 058 Track A clean Level-2 screening of sub-16-bit & fast-exp2 paths across all 6 real AF3 cells.

Sections:
  A2: u8_max 1-byte bias (FP32 PV), u8 P x s8 V (per-chunk float & zero-div power-of-2), & u8_max + u8P x s8V.
  A3: Fast exp2 approximations (IADD3 deg-2, NaN-free linear, 2-piece PWL) vs MUFU/9-op control (pre-vmax z<=15).
"""

from __future__ import annotations

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.kernels.triattn_fp16pv_probe import (
    _QUAD_MASKS,
    _accuracy_metrics,
    _exp2_quad_fp16_exact,
    _quant_bias_1byte,
)
from src.kernels.constants import SM90_QUERY_TILE
from src.kernels.fused_linear import layer_norm_linear

KEY_CHUNK = 64


def _exp2_quad_iadd3_exact(z_f16: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch model of 8-op exp2_quad_iadd3_fp16x2 (hmax -15, 1039 shift, deg-2, IADD3 0xC3FFC400)."""
    zc = torch.maximum(z_f16, torch.tensor(-15.0, dtype=torch.float16, device=z_f16.device)).to(torch.float16)
    c_1039 = torch.tensor(1039.0, dtype=torch.float16, device=z_f16.device)
    c_m1039 = torch.tensor(-1039.0, dtype=torch.float16, device=z_f16.device)
    c2 = torch.tensor(0.239990234375, dtype=torch.float16, device=z_f16.device)
    c1 = torch.tensor(0.703125, dtype=torch.float16, device=z_f16.device)
    c_one = torch.tensor(1.0, dtype=torch.float16, device=z_f16.device)

    t = (zc + c_1039).to(torch.float16)
    fl = (t + c_m1039).to(torch.float16)
    f = (zc - fl).to(torch.float16)
    p = (c2 * f + c1).to(torch.float16)
    p = (p * f + c_one).to(torch.float16)
    s_u16 = (t.view(torch.uint16).to(torch.int32) << 10) & 0x7C00
    out_u16 = (p.view(torch.uint16).to(torch.int32) + s_u16 - 0x3C00) & 0xFFFF
    return out_u16.to(torch.uint16).view(torch.float16)


def _exp2_lin_fp16_exact(z_f16: torch.Tensor) -> torch.Tensor:
    """6-op degree-1 minimax 2^z in FP16 with mul.f16x2 exponent stitch (NaN-free, valid z <= 15)."""
    zc = torch.maximum(z_f16, torch.tensor(-15.0, dtype=torch.float16, device=z_f16.device)).to(torch.float16)
    c_1039 = torch.tensor(1039.0, dtype=torch.float16, device=z_f16.device)
    c_m1039 = torch.tensor(-1039.0, dtype=torch.float16, device=z_f16.device)
    a1 = torch.tensor(0.693359375, dtype=torch.float16, device=z_f16.device)
    a0 = torch.tensor(1.0302734375, dtype=torch.float16, device=z_f16.device)

    t = (zc + c_1039).to(torch.float16)
    fl = (t + c_m1039).to(torch.float16)
    f = (zc - fl).to(torch.float16)
    p = (a1 * f + a0).to(torch.float16)
    s_u16 = ((t.view(torch.uint16).to(torch.int32) << 10) & 0x7C00).to(torch.uint16).view(torch.float16)
    return (p.float() * s_u16.float()).to(torch.float16)


def _exp2_pwl2_fp16_exact(z_f16: torch.Tensor) -> torch.Tensor:
    """2-segment piecewise-linear 2^z on [-0.5, 0.5] with mul.f16x2 exponent stitch (<=0.85% max rel)."""
    zc = torch.maximum(z_f16, torch.tensor(-15.0, dtype=torch.float16, device=z_f16.device)).to(torch.float16)
    c_1039 = torch.tensor(1039.0, dtype=torch.float16, device=z_f16.device)
    c_m1039 = torch.tensor(-1039.0, dtype=torch.float16, device=z_f16.device)
    a_lo = torch.tensor(0.5859375, dtype=torch.float16, device=z_f16.device)
    a_hi = torch.tensor(0.828125, dtype=torch.float16, device=z_f16.device)
    c_one = torch.tensor(1.0, dtype=torch.float16, device=z_f16.device)

    t = (zc + c_1039).to(torch.float16)
    fl = (t + c_m1039).to(torch.float16)
    f = (zc - fl).to(torch.float16)
    slope = torch.where(f < 0.0, a_lo, a_hi)
    p = (slope * f + c_one).to(torch.float16)
    s_u16 = ((t.view(torch.uint16).to(torch.int32) << 10) & 0x7C00).to(torch.uint16).view(torch.float16)
    return (p.float() * s_u16.float()).to(torch.float16)


def _eval_p_from_z(
    z_f16: torch.Tensor,
    quad_pairs: int,
    exp_mode: str,
) -> torch.Tensor:
    """Evaluate 64-key chunk softmax weights from pre-checked ``z_f16`` under hybrid MUFU + fast-exp2 schedule."""
    if exp_mode == "quad_9op":
        p_fast = _exp2_quad_fp16_exact(z_f16.clamp(max=16.0))
    elif exp_mode == "iadd3":
        p_fast = _exp2_quad_iadd3_exact(z_f16.clamp(max=15.0))
    elif exp_mode == "lin":
        p_fast = _exp2_lin_fp16_exact(z_f16.clamp(max=15.0))
    elif exp_mode == "pwl2":
        p_fast = _exp2_pwl2_fp16_exact(z_f16.clamp(max=15.0))
    else:
        raise ValueError(f"unknown exp_mode={exp_mode}")
    if quad_pairs == 8:
        return p_fast
    p_mufu = torch.exp2(z_f16.float()).to(torch.float16)
    mask8 = _QUAD_MASKS[quad_pairs]
    n_q = z_f16.shape[-2]
    row_odd = ((torch.arange(n_q, device=z_f16.device) // 8) % 2) == 1
    blk_even = torch.tensor([mask8[2 * b] for b in range(4)], device=z_f16.device, dtype=torch.bool)
    blk_odd = torch.tensor([mask8[2 * b + 1] for b in range(4)], device=z_f16.device, dtype=torch.bool)
    qmask = torch.where(row_odd[:, None], blk_odd[None, :], blk_even[None, :])
    sel = qmask.view(*([1] * (z_f16.ndim - 2)), n_q, 1, 4, 1)
    return torch.where(
        sel, p_fast.view(*z_f16.shape[:-1], 2, 4, 8), p_mufu.view(*z_f16.shape[:-1], 2, 4, 8)
    ).reshape_as(z_f16)


@torch.no_grad()
def _bias_svd_variants(
    b_div_f: torch.Tensor,
    seq_valid: torch.Tensor,
    ranks: tuple[int, ...] = (16, 32, 64, 128),
    band_ranks: tuple[int, ...] = (16, 32),
) -> tuple[dict[str, torch.Tensor], dict]:
    """Compute exact full/band128 pair-bias SVD reconstructions and singular energy spectrum per head."""
    heads, n, _ = b_div_f.shape
    valid_2d = seq_valid[:, None] & seq_valid[None, :]
    b_clean = torch.where(valid_2d[None], b_div_f, torch.zeros_like(b_div_f))
    idx = torch.arange(n, device=b_div_f.device)
    band_mask = (idx[:, None] - idx[None, :]).abs() < 64
    b_band = torch.where(band_mask[None], b_clean, torch.zeros_like(b_clean))
    b_res = b_clean - b_band

    max_r = max(ranks)
    max_br = max(band_ranks)
    recons: dict[str, torch.Tensor] = {f"bias_svd_r{r}": torch.empty((heads, n, n), dtype=torch.float16, device=b_div_f.device) for r in ranks}
    for r in band_ranks:
        recons[f"bias_band128_svd_r{r}"] = torch.empty((heads, n, n), dtype=torch.float16, device=b_div_f.device)

    energy_full = {f"r{r}": [] for r in ranks}
    energy_res = {f"r{r}": [] for r in band_ranks}
    err_rms_full = {f"r{r}": [] for r in ranks}
    err_rms_res = {f"r{r}": [] for r in band_ranks}

    for h in range(heads):
        bh = b_clean[h]
        tot_e = float((bh * bh).sum().item())
        if n <= 4096:
            uh, sh, vhh = torch.linalg.svd(bh, full_matrices=False)
        else:
            uh, sh, vh = torch.svd_lowrank(bh, q=min(max_r + 32, n), niter=4)
            vhh = vh.t()
        s2 = sh * sh
        for r in ranks:
            r_eff = min(r, sh.numel())
            energy_full[f"r{r}"].append(float(s2[:r_eff].sum().item()) / max(tot_e, 1e-12))
            rec = (uh[:, :r_eff] * sh[:r_eff]) @ vhh[:r_eff, :]
            err_rms_full[f"r{r}"].append(float(((bh - rec)[valid_2d] ** 2).mean().sqrt().item()))
            recons[f"bias_svd_r{r}"][h] = rec.clamp(-65504.0, 65504.0).to(torch.float16)

        rh = b_res[h]
        res_e = float((rh * rh).sum().item())
        if n <= 4096:
            ur, sr, vhr = torch.linalg.svd(rh, full_matrices=False)
        else:
            ur, sr, vr = torch.svd_lowrank(rh, q=min(max_br + 32, n), niter=4)
            vhr = vr.t()
        sr2 = sr * sr
        for r in band_ranks:
            r_eff = min(r, sr.numel())
            energy_res[f"r{r}"].append(float(sr2[:r_eff].sum().item()) / max(res_e, 1e-12))
            rec_res = (ur[:, :r_eff] * sr[:r_eff]) @ vhr[:r_eff, :]
            rec_full = b_band[h] + rec_res
            err_rms_res[f"r{r}"].append(float(((bh - rec_full)[valid_2d] ** 2).mean().sqrt().item()))
            recons[f"bias_band128_svd_r{r}"][h] = rec_full.clamp(-65504.0, 65504.0).to(torch.float16)
        del bh, rh, uh, sh, vhh, ur, sr, vhr
        torch.cuda.empty_cache()

    spec_summary = {
        "n": n,
        "exact_svd": bool(n <= 4096),
        "band128_energy_frac": round(float((b_band * b_band).sum().item()) / max(float((b_clean * b_clean).sum().item()), 1e-12), 4),
        "full_svd_energy": {k: [round(x, 4) for x in v] for k, v in energy_full.items()},
        "full_svd_rms_scaled": {k: round(sum(v) / len(v), 4) for k, v in err_rms_full.items()},
        "band128_res_energy": {k: [round(x, 4) for x in v] for k, v in energy_res.items()},
        "band128_svd_rms_scaled": {k: round(sum(v) / len(v), 4) for k, v in err_rms_res.items()},
    }
    return recons, spec_summary


@torch.no_grad()
def _eval_specs_on_cell(
    qh16: torch.Tensor,
    kh16: torch.Tensor,
    vh16: torch.Tensor,
    bias_tables: dict[str, torch.Tensor],
    key_mask_b: torch.Tensor,
    *,
    scale: float,
    specs: list[dict],
    chunk_r: int,
) -> dict[str, torch.Tensor]:
    """Run hardware-faithful 64-key online-softmax attention over all Track-A variant specs."""
    dev = qh16.device
    band, heads, n, dim = qh16.shape
    scale_log2_f32 = torch.tensor(scale * 1.4426950408889634, dtype=torch.float32, device=dev)
    scale_log2_f16 = scale_log2_f32.to(torch.float16)

    n_qt = -(-n // SM90_QUERY_TILE)
    n_kt64 = -(-n // KEY_CHUNK)
    qp, kp = n_qt * SM90_QUERY_TILE, n_kt64 * KEY_CHUNK
    q_tiles = F.pad(qh16, (0, 0, 0, qp - n)).view(band, heads, n_qt, SM90_QUERY_TILE, dim)
    k_tiles = F.pad(kh16, (0, 0, 0, kp - n)).view(band, heads, n_kt64, KEY_CHUNK, dim)
    v_tiles = F.pad(vh16, (0, 0, 0, kp - n)).view(band, heads, n_kt64, KEY_CHUNK, dim)
    km_tiles = F.pad(key_mask_b, (0, kp - n), value=False).view(band, n_kt64, KEY_CHUNK)

    # Precompute symmetric s8 V variants cleanly (per-channel [band, H, D] and per-64-key block [band, H, n_kt64])
    km_k = F.pad(key_mask_b, (0, kp - n), value=False)[:, None, :, None]
    v_masked = torch.where(km_k, F.pad(vh16, (0, 0, 0, kp - n)), torch.zeros_like(F.pad(vh16, (0, 0, 0, kp - n))))
    v_ch_max = v_masked.abs().amax(dim=2, keepdim=True).float()
    v_ch_scale = (v_ch_max / 127.0).clamp(min=1e-12)
    v_s8_ch_tiles = (v_masked.float() / v_ch_scale).round().clamp(-127, 127).view(band, heads, n_kt64, KEY_CHUNK, dim)

    v_blk_max = (torch.where(km_tiles[:, None, :, :, None], v_tiles, torch.zeros_like(v_tiles))).abs().amax(dim=(-2, -1), keepdim=True).float()
    v_blk_scale = (v_blk_max / 127.0).clamp(min=1e-12)
    v_s8_blk_tiles = (v_tiles.float() / v_blk_scale).round().clamp(-127, 127)

    bias_keys = sorted({sp["bias_key"] for sp in specs})
    b_pads = {
        bk: F.pad(bias_tables[bk], (0, kp - n, 0, qp - n), value=float("-inf")).view(heads, n_qt, SM90_QUERY_TILE, n_kt64, KEY_CHUNK)
        for bk in bias_keys
    }

    outputs = {sp["name"]: torch.empty((band, heads, n, dim), dtype=torch.float16, device=dev) for sp in specs}

    for r0 in range(0, band, chunk_r):
        r1 = min(band, r0 + chunk_r)
        br = r1 - r0
        shape_o = (br, heads, n_qt, SM90_QUERY_TILE, dim)
        shape_l = (br, heads, n_qt, SM90_QUERY_TILE)

        acc_o = {sp["name"]: torch.zeros(shape_o, dtype=torch.float32, device=dev) for sp in specs}
        acc_l = {sp["name"]: torch.zeros(shape_l, dtype=torch.float32, device=dev) for sp in specs}
        neg_f16 = {sp["name"]: torch.empty(shape_l, dtype=torch.float16, device=dev) for sp in specs}

        qt = q_tiles[r0:r1].float()
        qt0, qt1 = qt[..., :16], qt[..., 16:]

        for kt in range(n_kt64):
            kc = k_tiles[r0:r1, :, kt].float()
            dot0 = torch.matmul(qt0, kc[:, :, None, :, :16].transpose(-1, -2))
            dot1 = torch.matmul(qt1, kc[:, :, None, :, 16:].transpose(-1, -2))
            kmc = km_tiles[r0:r1, kt][:, None, None, None, :]

            raw_map: dict[str, torch.Tensor] = {}
            for bk in bias_keys:
                bc = b_pads[bk][:, :, :, kt, :][None]
                s0 = (dot0 + bc.float()).to(torch.float16)
                s1 = (s0.float() + dot1).to(torch.float16)
                raw_map[bk] = torch.where(kmc, s1, torch.full_like(s1, float("-inf")))

            vf16 = v_tiles[r0:r1, :, kt][:, :, None, :, :].float()
            vs8_ch = v_s8_ch_tiles[r0:r1, :, kt][:, :, None, :, :]
            vsc_ch = v_ch_scale[r0:r1, :, :, :][:, :, None, :, :]  # [br, H, 1, 1, D]
            vs8_blk = v_s8_blk_tiles[r0:r1, :, kt][:, :, None, :, :]
            vsc_blk = v_blk_scale[r0:r1, :, kt][:, :, None, :, :]  # [br, H, 1, 1, 1]

            for sp in specs:
                nm = sp["name"]
                raw = raw_map[sp["bias_key"]]
                shift = sp["shift"]
                z_thresh = sp["z_thresh"]
                if kt == 0:
                    mx_l2 = raw.amax(dim=-1).float() * scale_log2_f32
                    fin = mx_l2 > float("-inf")
                    neg_raw = torch.where(fin, shift - mx_l2, 1031.0)
                    neg_f16[nm] = neg_raw.clamp(-65504.0, 65504.0).to(torch.float16)
                    z = (raw.float() * scale_log2_f16.float() + neg_f16[nm][..., None].float()).to(torch.float16)
                else:
                    z = (raw.float() * scale_log2_f16.float() + neg_f16[nm][..., None].float()).to(torch.float16)
                    ovf = kmc & ((z.float() > z_thresh) | (~torch.isfinite(z)))
                    if bool(ovf.any().item()):
                        mx_l2 = raw.amax(dim=-1).float() * scale_log2_f32
                        fin = mx_l2 > float("-inf")
                        old_neg = neg_f16[nm].float()
                        cand = torch.where(fin, shift - mx_l2, old_neg).clamp(-65504.0, 65504.0).to(torch.float16)
                        grow = fin & (cand.float() < old_neg)
                        if bool(grow.any().item()):
                            alpha = torch.where(grow, torch.exp2(cand.float() - old_neg), 1.0)
                            neg_f16[nm] = torch.where(grow, cand, neg_f16[nm])
                            acc_o[nm] = acc_o[nm] * alpha[..., None]
                            acc_l[nm] = acc_l[nm] * alpha
                            z = (raw.float() * scale_log2_f16.float() + neg_f16[nm][..., None].float()).to(torch.float16)

                p = torch.where(kmc, _eval_p_from_z(z, sp["qp"], sp["exp"]), torch.zeros_like(z))

                pv_mode = sp["pv"]
                if pv_mode == "fp32":
                    acc_l[nm] = acc_l[nm] + p.float().sum(dim=-1)
                    acc_o[nm] = acc_o[nm] + torch.matmul(p.float(), vf16)
                elif pv_mode == "u8p_chunk64_s8v_ch":
                    p_max = p.float().amax(dim=-1, keepdim=True)
                    p_sc = (p_max / 255.0).clamp(min=1e-30)
                    p_u8 = (p.float() / p_sc).round().clamp(0.0, 255.0)
                    acc_l[nm] = acc_l[nm] + (p_u8.sum(dim=-1) * p_sc[..., 0])
                    acc_o[nm] = acc_o[nm] + (torch.matmul(p_u8, vs8_ch) * p_sc * vsc_ch)
                elif pv_mode == "u8p_pow2_chunk64_s8v_ch":
                    z_max = torch.where(kmc, z.float(), -1e9).amax(dim=-1, keepdim=True)
                    e_shift = torch.clamp(7.0 - torch.floor(z_max), min=-7.0, max=14.0)
                    p_scaled = (p.float() * torch.exp2(e_shift)).clamp(0.0, 255.0)
                    p_u8 = torch.round(p_scaled)
                    inv_shift = torch.exp2(-e_shift)
                    acc_l[nm] = acc_l[nm] + (p_u8.sum(dim=-1) * inv_shift[..., 0])
                    acc_o[nm] = acc_o[nm] + (torch.matmul(p_u8, vs8_ch) * inv_shift * vsc_ch)
                elif pv_mode == "u8p_chunk64_s8v_blk64":
                    p_max = p.float().amax(dim=-1, keepdim=True)
                    p_sc = (p_max / 255.0).clamp(min=1e-30)
                    p_u8 = (p.float() / p_sc).round().clamp(0.0, 255.0)
                    acc_l[nm] = acc_l[nm] + (p_u8.sum(dim=-1) * p_sc[..., 0])
                    acc_o[nm] = acc_o[nm] + (torch.matmul(p_u8, vs8_blk) * p_sc * vsc_blk)
                else:
                    raise ValueError(f"unknown pv_mode={pv_mode}")

        for sp in specs:
            nm = sp["name"]
            inv = torch.where(acc_l[nm] > 0.0, 1.0 / acc_l[nm], torch.zeros_like(acc_l[nm]))
            out = (acc_o[nm] * inv[..., None]).reshape(br, heads, qp, dim)[:, :, :n, :].to(torch.float16)
            outputs[nm][r0:r1] = out

    return outputs


def _build_specs() -> list[dict]:
    z_thresh_128 = 15.0
    return [
        # Control & u8_max 1-byte bias (FP32 PV)
        {"name": "ctrl_fp16_hyb3_9op", "sec": "A3", "bias_key": "fp16", "qp": 3, "exp": "quad_9op", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "u8max64_fp32pv_hyb3", "sec": "A2", "bias_key": "u8_max_k64", "qp": 3, "exp": "quad_9op", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        # Fast exp2 approximations (FP32 PV)
        {"name": "exp2_iadd3_hyb3", "sec": "A3", "bias_key": "fp16", "qp": 3, "exp": "iadd3", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_iadd3_hyb4", "sec": "A3", "bias_key": "fp16", "qp": 4, "exp": "iadd3", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_iadd3_hyb8", "sec": "A3", "bias_key": "fp16", "qp": 8, "exp": "iadd3", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_lin_hyb3", "sec": "A3", "bias_key": "fp16", "qp": 3, "exp": "lin", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_lin_hyb4", "sec": "A3", "bias_key": "fp16", "qp": 4, "exp": "lin", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_lin_hyb8", "sec": "A3", "bias_key": "fp16", "qp": 8, "exp": "lin", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_pwl2_hyb4", "sec": "A3", "bias_key": "fp16", "qp": 4, "exp": "pwl2", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        {"name": "exp2_pwl2_hyb8", "sec": "A3", "bias_key": "fp16", "qp": 8, "exp": "pwl2", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "fp32"},
        # u8 P x s8 V (IGMMA.64x32x32.S32.U8.S8)
        {"name": "u8p_chunk64_s8v_ch", "sec": "A2", "bias_key": "fp16", "qp": 3, "exp": "iadd3", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "u8p_chunk64_s8v_ch"},
        {"name": "u8p_pow2_chunk64_s8v_ch", "sec": "A2", "bias_key": "fp16", "qp": 3, "exp": "iadd3", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "u8p_pow2_chunk64_s8v_ch"},
        {"name": "u8max64_u8p_pow2_s8v_ch", "sec": "A2", "bias_key": "u8_max_k64", "qp": 3, "exp": "iadd3", "shift": 7.0, "z_thresh": z_thresh_128, "pv": "u8p_pow2_chunk64_s8v_ch"},
    ]


@torch.no_grad()
def run_probe(
    out_dir: Path,
    targets: list[str],
    nodes: list[str],
    *,
    cache_dir: Path | None = None,
    sample_rows: int = 32,
) -> dict:
    from benchmarks.kernels.triattn_int8_bench import (
        _REAL_SUMS_MAP,
        _gpu_info,
        _load_or_capture_real,
        _real_accuracy_gpu,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["STREAMFOLD_AF3_WEIGHTS"])
    specs = _build_specs()
    report: dict = {"gpu": _gpu_info(), "sample_rows": sample_rows, "cells": []}

    for target in targets:
        for node in nodes:
            t0 = time.perf_counter()
            sums_path, pin_sha = _REAL_SUMS_MAP.get(target, (None, None))
            cap_rec, act_orig, pair_mask, w = _load_or_capture_real(
                target, node, weights=weights, natural=True, sums_path=sums_path, pin_sha=pin_sha,
                cache_dir=cache_dir,
            )
            transpose = (node == "ending")
            n = act_orig.shape[0]
            heads = w.num_heads
            hd = w.q.shape[1]
            dim = hd // heads
            scale = dim ** -0.5
            dtype = act_orig.dtype
            w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
            key_mask = pair_mask.transpose(0, 1).to(torch.bool)
            seq_valid = key_mask.any(dim=0)
            row_valid = key_mask.any(dim=1)
            valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
            step = max(1, len(valid_row_idx) // sample_rows)
            chosen = valid_row_idx[::step][:sample_rows]
            band = len(chosen)

            bias = torch.empty((heads, n, n), device=act_orig.device, dtype=dtype)
            layer_norm_linear(
                act_orig, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                fast_variance=True, backend="triton",
            )
            rows = act_orig[:, chosen] if transpose else act_orig[chosen]
            proj_bf16 = layer_norm_linear(
                rows, w.norm_scale, w.norm_offset, w_qkvg,
                fast_variance=True, backend="triton",
            )
            q_b, k_b, v_b, _ = proj_bf16.split(hd, dim=-1)

            def by_head(t: torch.Tensor) -> torch.Tensor:
                t = t.unflatten(-1, (heads, dim))
                return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

            qh16, kh16, vh16 = by_head(q_b).to(torch.float16), by_head(k_b).to(torch.float16), by_head(v_b).to(torch.float16)
            km_b = key_mask[chosen]
            valid_q = seq_valid[None].expand(band, n)

            acc_cache_dir = cache_dir if cache_dir is not None else out_dir / ".scratch"
            acc_cache_path = acc_cache_dir / f"{target}_{node}_nat1_acc{sample_rows}.pt"
            acc = _real_accuracy_gpu(
                act_orig, pair_mask, w, transpose=transpose, variants=[], sample_rows=sample_rows,
                acc_cache_path=acc_cache_path, batch_sha=cap_rec.get("batch_sha256"),
            )
            ab = torch.load(acc_cache_path, map_location="cpu", weights_only=False)
            ref_out = ab["ref_out"].to(device=act_orig.device, dtype=torch.float32)
            kept_stat = acc["kept_bf16"]
            null_qk, null_bias, null_v = ab["null_qk"], ab["null_bias"], ab["null_v"]

            b_div_f = (bias.float() / scale)
            b_div_f16 = torch.where(torch.isfinite(b_div_f), b_div_f.clamp(-65504.0, 65504.0), b_div_f).to(torch.float16)
            need_svd = any(sp["name"].startswith("bias_svd_") or sp["name"].startswith("bias_band") for sp in specs)
            if need_svd:
                bias_tables, spec_summary = _bias_svd_variants(b_div_f, seq_valid)
            else:
                bias_tables, spec_summary = {}, None
            bias_tables["fp16"] = b_div_f16
            b_div_masked = torch.where(seq_valid[None, None, :], b_div_f16, torch.full_like(b_div_f16, float("-inf")))
            bias_tables["u8_max_k64"] = _quant_bias_1byte(b_div_masked, "u8_max_k64")

            chunk_r = max(1, min(4, int(4 * 2**30 // max(1, 5 * heads * n * n * 4))))
            outs = _eval_specs_on_cell(qh16, kh16, vh16, bias_tables, km_b, scale=scale, specs=specs, chunk_r=chunk_r)
            acc_map: dict[str, dict] = {}
            for sp in specs:
                nm = sp["name"]
                m = _accuracy_metrics(outs[nm], ref_out, valid_q, kept_stat, null_qk, null_bias, null_v)
                m["section"] = sp["sec"]
                acc_map[nm] = m

            elapsed_s = round(time.perf_counter() - t0, 2)
            cell_rec: dict = {
                "target": target,
                "node": node,
                "n": n,
                "elapsed_s": elapsed_s,
                "accuracy": acc_map,
            }
            if spec_summary is not None:
                cell_rec["bias_spectrum"] = spec_summary
            report["cells"].append(cell_rec)
            print(f"\n=== {target}/{node} (n={n}, {elapsed_s:.2f}s) ===")
            if spec_summary is not None:
                print(
                    f"  band128_E={spec_summary['band128_energy_frac']:.4f} "
                    f"full_svd_E: r16={spec_summary['full_svd_energy']['r16']} r64={spec_summary['full_svd_energy']['r64']} r128={spec_summary['full_svd_energy']['r128']}"
                )
            for nm, m in acc_map.items():
                print(
                    f"  [{m['section']}] {nm:28s}: B={m['ruleB_median_ratio']:5.3f}/{m['ruleB_p999_ratio']:6.3f}x({str(m['pass_ruleB']):5s}) "
                    f"7qk={m['rule7_median_ratio']:5.3f}/{m['rule7_worst_ratio']:5.3f}x "
                    f"7v={m['rule7_v_median_ratio']:5.3f}/{m['rule7_v_worst_ratio']:5.3f}x({str(m['pass_rule7']):5s}) "
                    f"vsKp={m['vs_kept_med']:5.3f}/{m['vs_kept_p999']:5.3f}x"
                )
            del outs, bias, bias_tables, b_div_f, b_div_f16, proj_bf16, qh16, kh16, vh16, ref_out, ab, act_orig, pair_mask, w
            torch.cuda.empty_cache()

    summary_6 = {"variants": {}}
    for sp in specs:
        nm = sp["name"]
        rows = [c["accuracy"][nm] for c in report["cells"]]
        summary_6["variants"][nm] = {
            "section": sp["sec"],
            "pass_ruleB_count": sum(1 for r in rows if r["pass_ruleB"]),
            "pass_rule7_count": sum(1 for r in rows if r["pass_rule7"]),
            "pass_both_count": sum(1 for r in rows if r["pass_ruleB"] and r["pass_rule7"]),
            "max_ruleB_p999": max(r["ruleB_p999_ratio"] for r in rows),
            "max_ruleB_median": max(r["ruleB_median_ratio"] for r in rows),
            "max_rule7_qk_worst": max(r["rule7_worst_ratio"] for r in rows),
            "max_rule7_v_worst": max(r["rule7_v_worst_ratio"] for r in rows),
            "total_cells": len(rows),
        }
    report["summary_6cell"] = summary_6
    (out_dir / "bigleap_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== 6-CELL BIGLEAP PROBE SUMMARY ===")
    for nm, s in summary_6["variants"].items():
        print(
            f"  [{s['section']}] {nm:28s}: B={s['pass_ruleB_count']}/6(med={s['max_ruleB_median']:5.3f}x p999={s['max_ruleB_p999']:6.3f}x) "
            f"7={s['pass_rule7_count']}/6(qk={s['max_rule7_qk_worst']:5.3f},v={s['max_rule7_v_worst']:5.3f}) "
            f"both={s['pass_both_count']}/6"
        )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targets", default="L1,9RVY,9GK2")
    p.add_argument("--nodes", default="starting,ending")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--sample-rows", type=int, default=32)
    args = p.parse_args()
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    run_probe(args.out, targets, nodes, cache_dir=args.cache_dir, sample_rows=args.sample_rows)


if __name__ == "__main__":
    main()
