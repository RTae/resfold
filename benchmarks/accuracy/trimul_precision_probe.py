"""Gate 42c Level-2 falsification probe: TriMul a @ b (K = N) precision, scaling, and Blackwell speed.

Evaluates real AF3 layer-36 pair grids (L1, 9RVY, 9GK2) with released AF3 layer-36 TriangleMultiplication
weights (outgoing and incoming) across BF16, FP8 (per-matrix & 1x32), MXFP8 1x32, NVFP4 1x16, MXFP4 1x32,
and INT8 (per-row & 1x32), plus exact K-axis transforms (a<->b column balancing, 64x64 Hadamard along K,
and narrow diagonal-band |i-k| <= 32 BF16 retention). Also times StreamFold's banded TriMul GEMM shapes
(M=256, N=K=2048/4096/6528) on Blackwell SM120.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.accuracy.attention_input_error import (
    E4M3_MAX,
    RULE_7_BAR,
    bf16_ulp,
    hadamard,
    summary,
)
from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.accuracy.pair_outlier_precision_probe import (
    _ratio_dict,
    _repo_clean_state,
    _round_e4m3,
    quant_fp8_1x32,
    quant_int8_sym,
    quant_mxfp4,
    quant_mxfp8,
    quant_nvfp4,
)
from src.kernels.constants import LAYER_NORM_EPS
from src.kernels.primitives import gated_linear_unit, layer_norm, linear
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.models.af3 import bind
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE
from src.models.af3.weights import ParamScope, load_official_params

# ------------------------------------------------------------------ Quantizers & K-axis transforms


def quant_fp8_per_matrix(x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Per-channel-matrix scalar FP8 E4M3 quantization on ``[C, R, K]``."""
    xf = x.float()
    if valid is not None:
        v = valid.expand_as(xf)
        amax = torch.where(v, xf.abs(), torch.zeros_like(xf)).amax(dim=(-2, -1), keepdim=True)
    else:
        amax = xf.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax)).clamp_min(1e-30)
    q = _round_e4m3(xf / scale) * scale
    if valid is not None:
        q = torch.where(valid.expand_as(q), q, torch.zeros_like(q))
    return q.to(x.dtype)


def quant_int8_per_row(x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Per-row symmetric INT8 quantization along the last axis ``K`` on ``[C, R, K]``."""
    xf = x.float()
    if valid is not None:
        v = valid.expand_as(xf)
        amax = torch.where(v, xf.abs(), torch.zeros_like(xf)).amax(dim=-1, keepdim=True)
    else:
        amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0) * scale
    if valid is not None:
        q = torch.where(valid.expand_as(q), q, torch.zeros_like(q))
    return q.to(x.dtype)


def apply_block_hadamard_last(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Exact orthogonal ``block x block`` Hadamard transform along the last axis (zero-pads tail if needed)."""
    k = x.shape[-1]
    pad = (-k) % block
    xp = F.pad(x.float(), (0, pad)) if pad else x.float()
    h = hadamard(block).to(device=x.device, dtype=torch.float32)
    out = torch.matmul(xp.reshape(*xp.shape[:-1], -1, block), h).reshape_as(xp)
    return out


def compute_ab_smooth_scales(left: torch.Tensor, right: torch.Tensor, seq_valid: torch.Tensor) -> torch.Tensor:
    """Per-(channel, k) diagonal balancing scale ``s[C, 1, K]`` so ``(L / s) @ (R * s)^T == L @ R^T``."""
    l_max = left.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    r_max = right.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    s = torch.sqrt(l_max / r_max).clamp(min=1e-3, max=1e3)
    return torch.where(seq_valid[None, None, :], s, torch.ones_like(s))


def apply_diag_band_keep(orig: torch.Tensor, quant: torch.Tensor, row_idx: torch.Tensor,
                         half_width: int = 32) -> tuple[torch.Tensor, float]:
    """Keep entries within sequence diagonal ``|row_idx[r] - k| <= half_width`` in BF16."""
    n = orig.shape[-1]
    k_idx = torch.arange(n, device=orig.device)[None, :]
    diag_mask = (row_idx[:, None] - k_idx).abs() <= half_width  # [R, N]
    out = torch.where(diag_mask[None, :, :], orig.to(torch.bfloat16).float(), quant.float())
    return out.to(orig.dtype), float(diag_mask.float().mean().item())


def _quant_dispatch(x: torch.Tensor, fmt: str, valid_k: torch.Tensor | None = None) -> torch.Tensor:
    if fmt == "bf16":
        return x.to(torch.bfloat16).float()
    if fmt == "fp8_per_matrix":
        return quant_fp8_per_matrix(x, valid_k)
    if fmt == "fp8_1x32":
        return quant_fp8_1x32(x, 32, valid_k)
    if fmt == "mxfp8_1x32":
        return quant_mxfp8(x, 32, valid_k)
    if fmt == "nvfp4_1x16":
        return quant_nvfp4(x, 16, valid_k)
    if fmt == "mxfp4_1x32":
        return quant_mxfp4(x, 32, valid_k)
    if fmt == "int8_per_row":
        return quant_int8_per_row(x, valid_k)
    if fmt == "int8_1x32":
        return quant_int8_sym(x, 32, valid_k)
    raise ValueError(f"unknown TriMul format {fmt!r}")


# ------------------------------------------------------------------ Operand anatomy


def trimul_operand_anatomy(a_band: torch.Tensor, b_full: torch.Tensor, chosen: torch.Tensor,
                           seq_valid: torch.Tensor) -> dict:
    """Measure gated sparsity, kurtosis, 1x32 block range, diagonal energy share, and k-vs-row spread."""
    n = b_full.shape[-1]
    v_k = seq_valid
    k_idx = torch.arange(n, device=a_band.device)
    # Sample valid rows of a_band: [C, band, valid_n]
    av = a_band.float()[:, :, v_k]
    flat = av.reshape(-1)
    abs_f = flat.abs()
    mean = flat.mean()
    std = flat.std().clamp_min(1e-12)
    kurt = float(((flat - mean) / std).pow(4).mean().item())
    # Diagonal energy share on a_band (|i - k| <= 32)
    diag_m = ((chosen[:, None] - k_idx[None, :]).abs() <= 32) & v_k[None, :]
    tot_e = av.pow(2).sum().clamp_min(1e-12)
    diag_e = a_band.float()[:, diag_m].pow(2).sum()
    diag_frac_entries = float(diag_m.sum().item()) / max(1, int(chosen.numel() * v_k.sum().item()))

    # 1x32 block range spread along k
    nv = av.shape[-1]
    n_blk = nv // 32
    if n_blk > 0:
        blks = av[:, :, :n_blk * 32].reshape(-1, 32)
        b_range = blks.amax(dim=-1) - blks.amin(dim=-1)
        b_p50 = float(torch.quantile(b_range, 0.50).item())
        b_p99 = float(torch.quantile(b_range, 0.99).item())
        blk_ratio = round(b_p99 / max(b_p50, 1e-12), 3)
    else:
        blk_ratio = 1.0

    # Per-k vs per-row amax spread on a_band (averaged over channels)
    k_amax = av.abs().amax(dim=1)  # [C, valid_n]
    r_amax = av.abs().amax(dim=2)  # [C, band]
    k_ratio = float((k_amax.amax(dim=-1) / k_amax.median(dim=-1).values.clamp_min(1e-12)).median().item())
    r_ratio = float((r_amax.amax(dim=-1) / r_amax.median(dim=-1).values.clamp_min(1e-12)).median().item())

    # Subsample b_full for RMS comparison
    bv = b_full[:, chosen, :].float()[:, :, v_k]
    return {
        "a_rms": round(float(av.pow(2).mean().sqrt().item()), 5),
        "b_rms": round(float(bv.pow(2).mean().sqrt().item()), 5),
        "a_abs_p50": round(float(torch.quantile(abs_f, 0.50).item()), 5),
        "a_abs_p99": round(float(torch.quantile(abs_f, 0.99).item()), 5),
        "a_abs_max": round(float(abs_f.max().item()), 5),
        "a_max_over_p99": round(float(abs_f.max().item()) / max(float(torch.quantile(abs_f, 0.99).item()), 1e-12), 3),
        "a_kurtosis": round(kurt, 3),
        "a_frac_lt_1e-2": round(float((abs_f < 1e-2).float().mean().item()), 4),
        "a_frac_lt_1e-1": round(float((abs_f < 1e-1).float().mean().item()), 4),
        "a_block32_p99_over_p50": blk_ratio,
        "a_diag32_entry_frac": round(diag_frac_entries, 4),
        "a_diag32_energy_share": round(float((diag_e / tot_e).item()), 4),
        "a_diag32_enrichment": round(float((diag_e / tot_e).item()) / max(diag_frac_entries, 1e-12), 3),
        "a_k_amax_max_over_med": round(k_ratio, 3),
        "a_row_amax_max_over_med": round(r_ratio, 3),
    }


# ------------------------------------------------------------------ Core TriMul evaluation


@torch.no_grad()
def _contract_chunked(
    left_f32: torch.Tensor,   # [C, band, N] float32
    right_src: torch.Tensor,  # [C, N, N] bfloat16 or float32
    seq_valid: torch.Tensor,  # [N] bool
    chosen: torch.Tensor,     # [band] long
    *,
    fmt: str,
    transform: str = "raw",
    c_chunk: int = 16,
    diag_half_width: int = 32,
) -> torch.Tensor:
    """Compute ``out[band, N, C]`` = ``(L @ R^T).permute(1, 2, 0)`` in channel chunks."""
    c, band, n = left_f32.shape
    device = left_f32.device
    all_rows = torch.arange(n, device=device)
    out = torch.empty((band, n, c), device=device, dtype=torch.float32)

    for c0 in range(0, c, c_chunk):
        c1 = min(c, c0 + c_chunk)
        l_ch = left_f32[c0:c1]
        r_ch = right_src[c0:c1].float()

        if transform == "raw":
            if fmt == "fp32":
                ql, qr = l_ch, r_ch
            else:
                v_k = seq_valid[None, None, :]
                ql = _quant_dispatch(l_ch, fmt, v_k)
                qr = _quant_dispatch(r_ch, fmt, v_k)
        elif transform == "ab_smooth":
            s = compute_ab_smooth_scales(l_ch, r_ch, seq_valid)
            v_k = seq_valid[None, None, :]
            ql = _quant_dispatch(l_ch / s, fmt, v_k)
            qr = _quant_dispatch(r_ch * s, fmt, v_k)
        elif transform == "had64":
            lh = apply_block_hadamard_last(l_ch, 64)
            rh = apply_block_hadamard_last(r_ch, 64)
            ql = _quant_dispatch(lh, fmt, None)
            qr = _quant_dispatch(rh, fmt, None)
        elif transform == "ab_smooth_had64":
            s = compute_ab_smooth_scales(l_ch, r_ch, seq_valid)
            lh = apply_block_hadamard_last(l_ch / s, 64)
            rh = apply_block_hadamard_last(r_ch * s, 64)
            ql = _quant_dispatch(lh, fmt, None)
            qr = _quant_dispatch(rh, fmt, None)
        elif transform == "diag32":
            v_k = seq_valid[None, None, :]
            ql_q = _quant_dispatch(l_ch, fmt, v_k)
            qr_q = _quant_dispatch(r_ch, fmt, v_k)
            ql, _ = apply_diag_band_keep(l_ch, ql_q, chosen, diag_half_width)
            qr, _ = apply_diag_band_keep(r_ch, qr_q, all_rows, diag_half_width)
        else:
            raise ValueError(f"unknown TriMul transform {transform!r}")

        y_ch = torch.bmm(ql.float(), qr.float().transpose(1, 2))  # [cc, band, N]
        out[:, :, c0:c1] = y_ch.permute(1, 2, 0)
        del r_ch, ql, qr, y_ch
    return out


@torch.no_grad()
def _epilogue(y_raw: torch.Tensor, gate_sig: torch.Tensor, w: TriangleMultiplicationWeights,
              *, bf16_path: bool = False) -> torch.Tensor:
    """``LayerNorm(y_raw) @ W_out * sigmoid(gate_out)``."""
    if bf16_path:
        yn = layer_norm(y_raw.to(torch.bfloat16), w.center_scale.to(torch.bfloat16),
                        w.center_offset.to(torch.bfloat16), eps=LAYER_NORM_EPS, fast_variance=True)
        return (linear(yn, w.w_output.to(torch.bfloat16)) * gate_sig.to(torch.bfloat16)).float()
    yn = layer_norm(y_raw.float(), w.center_scale.float(), w.center_offset.float(), eps=LAYER_NORM_EPS,
                    fast_variance=True)
    return linear(yn, w.w_output.float()) * gate_sig.float()


@torch.no_grad()
def evaluate_trimul_tensors(
    *,
    name: str,
    left_f32: torch.Tensor,   # [C, band, N]
    right_src: torch.Tensor,  # [C, N, N] (bf16 or f32)
    gate_sig: torch.Tensor,   # [band, N, C] float32
    w: TriangleMultiplicationWeights,
    seq_valid: torch.Tensor,
    chosen: torch.Tensor,
    c_chunk: int = 16,
) -> dict:
    """Score all TriMul contraction precision formats and K-axis transforms on raw a@b and full block."""
    band, n = len(chosen), seq_valid.shape[0]
    pair_valid_band = seq_valid[None, :].expand(band, n)

    ref_raw = _contract_chunked(left_f32, right_src, seq_valid, chosen, fmt="fp32", c_chunk=c_chunk)
    ref_blk = _epilogue(ref_raw, gate_sig, w, bf16_path=False)

    def score_pair(got_raw: torch.Tensor, *, bf16_epi: bool = False) -> tuple[dict, dict]:
        got_blk = _epilogue(got_raw, gate_sig, w, bf16_path=bf16_epi)
        er = per_vector_errors(got_raw.float().reshape(-1, got_raw.shape[-1]),
                               ref_raw.reshape(-1, ref_raw.shape[-1]), pair_valid_band.reshape(-1))
        eb = per_vector_errors(got_blk.float().reshape(-1, got_blk.shape[-1]),
                               ref_blk.reshape(-1, ref_blk.shape[-1]), pair_valid_band.reshape(-1))
        return summary(er.cpu()), summary(eb.cpu())

    # 3-seed genuine FP32 half-BF16-ULP null on left and right operands
    null_raw_list, null_blk_list = [], []
    for seed in (0, 1, 2):
        g = torch.Generator(device=left_f32.device).manual_seed(1000 + seed)
        # Chunked null contraction to stay low VRAM
        c = left_f32.shape[0]
        y_null = torch.empty((band, n, c), device=left_f32.device, dtype=torch.float32)
        for c0 in range(0, c, c_chunk):
            c1 = min(c, c0 + c_chunk)
            lc = left_f32[c0:c1]
            rc = right_src[c0:c1].float()
            dl = (torch.rand(lc.shape, generator=g, device=lc.device, dtype=torch.float32) - 0.5) * bf16_ulp(lc)
            dr = (torch.rand(rc.shape, generator=g, device=rc.device, dtype=torch.float32) - 0.5) * bf16_ulp(rc)
            lc_n = torch.where(seq_valid[None, None, :], lc + dl, torch.zeros_like(lc))
            rc_n = torch.where(seq_valid[None, None, :], rc + dr, torch.zeros_like(rc))
            y_null[:, :, c0:c1] = torch.bmm(lc_n, rc_n.transpose(1, 2)).permute(1, 2, 0)
            del rc, dl, dr, lc_n, rc_n
        sr, sb = score_pair(y_null)
        null_raw_list.append(sr)
        null_blk_list.append(sb)
        del y_null

    null_raw_m = {k: statistics.mean(x[k] for x in null_raw_list) for k in ("median", "p99", "p999", "worst")}
    null_blk_m = {k: statistics.mean(x[k] for x in null_blk_list) for k in ("median", "p99", "p999", "worst")}

    # Baselines: BF16 contraction (with FP32 epilogue and with BF16 epilogue)
    bf16_raw_t = _contract_chunked(left_f32, right_src, seq_valid, chosen, fmt="bf16", c_chunk=c_chunk)
    bf16_r_stat, bf16_b_stat = score_pair(bf16_raw_t, bf16_epi=False)
    _, bf16_full_b_stat = score_pair(bf16_raw_t, bf16_epi=True)
    del bf16_raw_t

    anatomy = trimul_operand_anatomy(left_f32, right_src, chosen, seq_valid)

    arm_specs = [
        ("bf16_contract", "bf16", "raw", 2.0),
        ("fp8_per_matrix", "fp8_per_matrix", "raw", 1.0),
        ("fp8_1x32", "fp8_1x32", "raw", 1.125),
        ("mxfp8_1x32", "mxfp8_1x32", "raw", 1.03125),
        ("nvfp4_1x16", "nvfp4_1x16", "raw", 0.5625),
        ("mxfp4_1x32", "mxfp4_1x32", "raw", 0.53125),
        ("int8_per_row", "int8_per_row", "raw", 1.0),
        ("int8_1x32", "int8_1x32", "raw", 1.125),
        # K-axis transforms
        ("fp8_per_matrix__ab_smooth", "fp8_per_matrix", "ab_smooth", 1.0),
        ("mxfp8_1x32__ab_smooth", "mxfp8_1x32", "ab_smooth", 1.03125),
        ("mxfp8_1x32__had64", "mxfp8_1x32", "had64", 1.03125),
        ("mxfp8_1x32__ab_smooth_had64", "mxfp8_1x32", "ab_smooth_had64", 1.03125),
        ("mxfp8_1x32__diag32", "mxfp8_1x32", "diag32", 1.06),
        ("nvfp4_1x16__ab_smooth", "nvfp4_1x16", "ab_smooth", 0.5625),
        ("nvfp4_1x16__had64", "nvfp4_1x16", "had64", 0.5625),
        ("nvfp4_1x16__ab_smooth_had64", "nvfp4_1x16", "ab_smooth_had64", 0.5625),
        ("nvfp4_1x16__diag32", "nvfp4_1x16", "diag32", 0.60),
    ]

    arms: dict[str, dict] = {}
    for aname, fmt, tfm, bpv in arm_specs:
        got_raw = _contract_chunked(left_f32, right_src, seq_valid, chosen, fmt=fmt, transform=tfm, c_chunk=c_chunk)
        sr, sb = score_pair(got_raw, bf16_epi=False)
        del got_raw
        rr = _ratio_dict(sr, null_raw_m)
        rb = _ratio_dict(sb, null_blk_m)
        rb_vs_bf16 = _ratio_dict(sb, bf16_full_b_stat)
        arms[aname] = {
            "bytes_per_val": bpv,
            "raw_vs_null": rr,
            "block_vs_null": rb,
            "block_vs_bf16_full": {
                "median_ratio": rb_vs_bf16["median_ratio"],
                "worst_ratio": rb_vs_bf16["worst_ratio"],
            },
            "pass_rule7_raw": (rr["median_ratio"] <= RULE_7_BAR) and (rr["worst_ratio"] <= RULE_7_BAR),
            "pass_rule7_block": (rb["median_ratio"] <= RULE_7_BAR) and (rb["worst_ratio"] <= RULE_7_BAR),
        }

    return {
        "cell": name,
        "shape": {"channels": int(left_f32.shape[0]), "sample_rows": band, "bucket_n": n,
                  "valid_tokens": int(seq_valid.sum().item())},
        "null_raw_mean": {k: round(null_raw_m[k], 6) for k in ("median", "p99", "p999", "worst")},
        "null_block_mean": {k: round(null_blk_m[k], 6) for k in ("median", "p99", "p999", "worst")},
        "bf16_contract_raw": {k: round(bf16_r_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "bf16_full_block": {k: round(bf16_full_b_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "anatomy": anatomy,
        "arms": arms,
    }


@torch.no_grad()
def evaluate_cached_trimul_cell(
    cache_dir: Path,
    target: str,
    orientation: str,
    w: TriangleMultiplicationWeights,
    device: torch.device,
    sample_rows: int = 64,
    c_chunk: int = 16,
) -> dict:
    """Load real AF3 layer-36 pair activation capture and run Gate 42c TriMul precision check."""
    cap_path = cache_dir / f"{target}_starting_nat1.pt"
    if not cap_path.exists():
        raise FileNotFoundError(f"missing capture cache {cap_path}")
    blob = torch.load(cap_path, map_location="cpu", weights_only=False)
    rec = blob["record"]
    act_cpu = blob["act_orig"]  # [N, N, C] bf16 on CPU
    pair_mask = blob["pair_mask"].to(device=device, dtype=torch.bool)
    del blob

    n, _, c = act_cpu.shape
    outgoing = orientation == "outgoing"
    seq_valid = pair_mask.any(dim=1)
    valid_rows = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    step = max(1, len(valid_rows) // sample_rows)
    chosen = valid_rows[::step][:sample_rows]
    band = len(chosen)
    chosen_cpu = chosen.cpu()

    glu_w = torch.stack([w.w_gate.float(), w.w_projection.float()], dim=1)  # [C, 2, 2C]
    ln_s, ln_o = w.ln_scale.float(), w.ln_offset.float()
    w_gat = w.w_gating.float()

    # Build right_src [C, N, N] (bf16 on GPU to cap VRAM <= 11 GiB at N=6528) and left_f32 [C, band, N]
    right_src = torch.empty((c, n, n), device=device, dtype=torch.bfloat16)
    left_f32 = torch.empty((c, band, n), device=device, dtype=torch.float32)
    gate_sig = torch.empty((band, n, c), device=device, dtype=torch.float32)

    # Gate_out depends only on x[chosen]
    x_chosen = layer_norm(act_cpu[chosen_cpu].to(device=device, dtype=torch.float32), ln_s, ln_o,
                          eps=LAYER_NORM_EPS, fast_variance=True)
    gate_sig.copy_(torch.sigmoid(linear(x_chosen, w_gat)))
    if outgoing:
        p_ch = gated_linear_unit(x_chosen, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[chosen][None].float()
        left_f32.copy_(p_ch[0::2])  # a[:, chosen, :] -> [C, band, N]
        del p_ch
    del x_chosen

    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device=device, dtype=torch.float32)
        xc = layer_norm(chunk, ln_s, ln_o, eps=LAYER_NORM_EPS, fast_variance=True)
        pc = gated_linear_unit(xc, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[r0:r1][None].float()
        if outgoing:
            # right[c, j, k] = b[c, j, k]
            right_src[:, r0:r1, :].copy_(pc[1::2].to(torch.bfloat16))
        else:
            # incoming: out[c, i, j] = sum_k b[c, k, i] * a[c, k, j]
            # left[c, r, k] = b[c, k, chosen[r]]  (r0:r1 is k!)
            # right[c, j, k] = a[c, k, j]
            left_f32[:, :, r0:r1].copy_(pc[1::2][:, :, chosen].transpose(1, 2))
            right_src[:, :, r0:r1].copy_(pc[0::2].transpose(1, 2).to(torch.bfloat16))
        del chunk, xc, pc
    del act_cpu

    res = evaluate_trimul_tensors(
        name=f"{target}/{orientation}",
        left_f32=left_f32,
        right_src=right_src,
        gate_sig=gate_sig,
        w=w,
        seq_valid=seq_valid,
        chosen=chosen,
        c_chunk=c_chunk,
    )
    res["capture_record"] = {
        "batch_sha256": rec.get("batch_sha256", ""),
        "tokens": rec.get("tokens"),
        "bucket": rec.get("run_bucket"),
    }
    return res


# ------------------------------------------------------------------ Part 4: Blackwell SM120 Banded Speed Check


@torch.no_grad()
def bench_trimul_banded_blackwell(device: torch.device) -> list[dict]:
    """Paired timing of BF16, FP8, MXFP8, and NVFP4 on StreamFold's banded TriMul shapes on SM120."""
    if device.type != "cuda":
        return []
    from benchmarks.kernels.blackwell_mx_probe import _run_shape_format

    bus = os.environ.get("SF_CARD_BUS") or None
    shapes = [
        ("band256_n2048", 256, 2048, 2048),
        ("band256_n4096", 256, 4096, 4096),
        ("band256_n6528", 256, 6528, 6528),
        ("full_n4096", 4096, 4096, 4096),
    ]
    rows = []
    for sname, m, n, k in shapes:
        entry: dict = {"shape": sname, "m": m, "n": n, "k": k, "details": {}}
        bf16_ms = None
        for fmt, label in (
            ("bf16", "bf16"),
            ("fp8", "fp8"),
            ("mxfp8_scaled_mm", "mxfp8"),
            ("nvfp4_scaled_mm", "nvfp4"),
        ):
            r = _run_shape_format(sname, m, n, k, fmt, device, bus)
            entry["details"][label] = r
            if r.get("status") == "ok":
                entry[f"{label}_ms"] = r["median_ms"]
                entry[f"{label}_tflops"] = r["tflops"]
                if label == "bf16":
                    bf16_ms = r["median_ms"]
                elif bf16_ms:
                    entry[f"{label}_vs_bf16"] = round(bf16_ms / max(r["median_ms"], 1e-9), 3)
            else:
                entry[f"{label}_error"] = r.get("reason", "not_runnable")
        rows.append(entry)
    return rows


# ------------------------------------------------------------------ Dry-run & CLI


def _load_trimul_weights(weights_path: Path, layer: int, device: torch.device) -> dict[str, TriangleMultiplicationWeights]:
    params = load_official_params(weights_path)
    out = {}
    for orientation in ("outgoing", "incoming"):
        scope = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer).child(f"triangle_multiplication_{orientation}")
        w = bind.triangle_multiplication(scope)
        out[orientation] = TriangleMultiplicationWeights(
            *(getattr(w, f.name).to(device) for f in dataclasses.fields(w))
        )
    return out


def run_dry_probe() -> dict:
    """Synthetic N=96 TriMul self-check on CPU."""
    g = torch.Generator().manual_seed(42)
    n, valid_n, c, band = 96, 84, 32, 16
    act = torch.randn((n, n, c), generator=g) * 0.5
    seq_valid = torch.arange(n) < valid_n
    pair_mask = (seq_valid[:, None] & seq_valid[None, :]).float()
    w = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c), ln_offset=torch.zeros(c),
        w_projection=torch.randn((c, 2 * c), generator=g) * 0.2,
        w_gate=torch.randn((c, 2 * c), generator=g) * 0.2,
        center_scale=torch.ones(c), center_offset=torch.zeros(c),
        w_output=torch.randn((c, c), generator=g) * 0.2,
        w_gating=torch.randn((c, c), generator=g) * 0.2,
    )
    chosen = torch.arange(0, valid_n, max(1, valid_n // band))[:band]
    x = layer_norm(act, w.ln_scale, w.ln_offset, eps=LAYER_NORM_EPS, fast_variance=True)
    glu_w = torch.stack([w.w_gate, w.w_projection], dim=1)
    p = gated_linear_unit(x, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[None]
    a, b = p[0::2], p[1::2]
    gate_sig = torch.sigmoid(linear(x[chosen], w.w_gating))
    return evaluate_trimul_tensors(
        name="dry_synthetic_n96_outgoing",
        left_f32=a[:, chosen, :], right_src=b, gate_sig=gate_sig,
        w=w, seq_valid=seq_valid, chosen=chosen, c_chunk=16,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/fuse4_data/tae/run/sm90_mp_capture_cache"))
    p.add_argument("--weights", type=Path,
                   default=Path(os.environ.get("STREAMFOLD_AF3_WEIGHTS",
                                               "/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst")))
    p.add_argument("--layer", type=int, default=36)
    p.add_argument("--targets", nargs="+", default=["L1", "9RVY", "9GK2"])
    p.add_argument("--orientations", nargs="+", default=["outgoing", "incoming"], choices=["outgoing", "incoming"])
    p.add_argument("--sample-rows", type=int, default=64)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--unclean", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sha, dirty = _repo_clean_state()
    if dirty and not args.unclean and not args.dry_run:
        raise SystemExit("FAIL: uncommitted tracked modifications detected; commit first or pass --unclean.")
    if args.dry_run:
        cell = run_dry_probe()
        payload = {"gate": "gate42c-trimul-kn", "mode": "dry-run", "commit": sha, "unclean": dirty, "cell": cell}
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2))
        print(f"dry-run ok: cell={cell['cell']} arms={len(cell['arms'])}")
        return 0

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("FAIL: --device cuda requested but CUDA is unavailable.")
    if not args.weights.exists():
        raise SystemExit(f"FAIL: missing AF3 weights at {args.weights}")

    t_load = time.perf_counter()
    weights_by_ori = _load_trimul_weights(args.weights, args.layer, device)
    print(f"loaded AF3 layer-{args.layer} TriMul weights in {time.perf_counter() - t_load:.2f}s", flush=True)

    speed_rows = bench_trimul_banded_blackwell(device)
    for r in speed_rows:
        print(f"[speed {r['shape']}] bf16={r.get('bf16_tflops')}TF | "
              f"fp8={r.get('fp8_vs_bf16')}x | mxfp8={r.get('mxfp8_vs_bf16')}x | nvfp4={r.get('nvfp4_vs_bf16')}x",
              flush=True)

    cells = []
    for target in args.targets:
        for ori in args.orientations:
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            res = evaluate_cached_trimul_cell(
                args.cache_dir, target, ori, weights_by_ori[ori], device,
                sample_rows=args.sample_rows, c_chunk=args.c_chunk,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                res["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                res["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            cells.append(res)
            a = res["arms"]
            print(
                f"[{res['cell']}] t={res['elapsed_s']}s alloc={res.get('peak_allocated_gib')}GiB | "
                f"blk_worst/null: fp8_m={a['fp8_per_matrix']['block_vs_null']['worst_ratio']}x "
                f"fp8_32={a['fp8_1x32']['block_vs_null']['worst_ratio']}x "
                f"mxfp8={a['mxfp8_1x32']['block_vs_null']['worst_ratio']}x "
                f"nvfp4={a['nvfp4_1x16']['block_vs_null']['worst_ratio']}x "
                f"nvfp4_smh={a['nvfp4_1x16__ab_smooth_had64']['block_vs_null']['worst_ratio']}x "
                f"i8_32={a['int8_1x32']['block_vs_null']['worst_ratio']}x",
                flush=True,
            )

    payload = {
        "gate": "gate42c-trimul-kn",
        "level": "Level-2 TriMul contraction accuracy + Blackwell banded GEMM speed",
        "commit": sha,
        "unclean": dirty,
        "layer": args.layer,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "banded_speed": speed_rows,
        "cells": cells,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
