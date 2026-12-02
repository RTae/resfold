"""Gate 44 Probe 1: Scientific X-Ray Discovery Probe (H1 Mantissa-vs-Exponent, H2 TriMul N:M Sparsity, H4 2D Symmetry).

Evaluates on cached real AF3 layer-36 captures (L1, 9RVY, 9GK2; starting/ending & outgoing/incoming) plus released
AF3 layer-36 TriMul weights without editing src/:
  - H1: Fixed-bit-width mantissa-vs-exponent Pareto sweep (INT4..8, MXINT4..8, MXFP6 E2M3/E3M2, MXFP8 E4M3/E3M4/E2M5,
        and peak-anchored UFP6/UINT4..8 for TriAttn Bias) on TriAttn (B, Q/K, P/V) and TriMul (a @ b).
  - H2: Fine-grained K-axis N:M structured sparsity (2:4, 4:8, 1:4, 2:8, and 2:4 + diag32) on TriMul a @ b, alone and
        combined with INT8 / MXINT6 / MXFP6 E2M3 / MXFP8 E2M5.
  - H4: 2D symmetric vs antisymmetric energy decomposition (Z, TriAttn B, TriMul a/b) + symmetry-split Bias mixed
        precision (high-bit B_sym + 0..6-bit B_anti under Rule B and Rule 7).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.attention_input_error import (  # noqa: E402
    RULE_7_BAR,
    RULE_B_BAR,
    bf16_ulp,
    int8_max_anchored,
    summary,
)
from benchmarks.accuracy.operation_error import per_vector_errors  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    FP32_BYTES,
    _apply_grouped_last,
    _compute_nulls_and_ref,
    _ratio_dict,
    _repo_clean_state,
    _round_e4m3,
    quant_fp8_1x32,
    quant_mxfp8,
    quant_nvfp4,
)
from benchmarks.accuracy.pair_scaling_probe import subtract_k_mean  # noqa: E402
from benchmarks.accuracy.trimul_precision_probe import (  # noqa: E402
    _epilogue,
    _load_trimul_weights,
    apply_diag_band_keep,
)
from src.kernels.constants import LAYER_NORM_EPS, SM90_KEY_TILE  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triattn_sm90 import LOG2E, MASKED  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

# Format tables: name -> (kind, param1, use_ue8m0)
# For INT: param1 = qmax (sign+mag bits: int8=127 .. int4=7).
# For CUSTOM_FP: param1 = (ebits, mbits, unsigned, finite_all).
INT_QMAX = {
    "int8": 127.0,
    "int7": 63.0,
    "int6": 31.0,
    "int5": 15.0,
    "int4": 7.0,
}

CUSTOM_FP_SPECS = {
    "mxfp8_e3m4_1x32": (3, 4, False, True, True),
    "mxfp8_e2m5_1x32": (2, 5, False, True, True),
    "fp8_e2m5_1x32": (2, 5, False, True, False),
    "mxfp6_e3m2_1x32": (3, 2, False, True, True),
    "mxfp6_e2m3_1x32": (2, 3, False, True, True),
    "fp6_e2m3_1x32": (2, 3, False, True, False),
}

# Unsigned / peak-anchored bias FP specs: (ebits, mbits, unsigned, finite_all, ue8m0)
BIAS_PEAK_FP_SPECS = {
    "bias_ufp6_e2m4_peak": (2, 4, True, True, False),
    "bias_ufp6_e3m3_peak": (3, 3, True, True, False),
    "bias_mxfp6_e2m3_peak": (2, 3, False, True, True),
    "bias_mxfp8_e2m5_peak": (2, 5, False, True, True),
    "bias_mxfp8_e4m3_peak": (4, 3, False, False, True),
}

BIAS_PEAK_INT_QMAX = {
    "bias_uint8_peak": (255.0, False),
    "bias_uint7_peak": (127.0, False),
    "bias_uint6_peak": (63.0, False),
    "bias_uint5_peak": (31.0, False),
    "bias_uint4_peak": (15.0, False),
    "bias_mxuint6_peak": (63.0, True),
    "bias_mxuint5_peak": (31.0, True),
}


# ------------------------------------------------------------------ H1: Custom FP & MX Quantizers


def custom_fp_max(ebits: int, mbits: int, *, finite_all: bool = True) -> float:
    """Maximum finite representable magnitude of a custom IEEE/OCP binary float."""
    if ebits < 1 or mbits < 0:
        raise ValueError(f"invalid custom FP spec ebits={ebits}, mbits={mbits}")
    bias = (1 << (ebits - 1)) - 1
    max_exp_field = (1 << ebits) - 1 if finite_all else (1 << ebits) - 2
    emax = max_exp_field - bias
    return float((2.0 ** emax) * (2.0 - 2.0 ** (-mbits)))


def round_custom_fp(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
    *,
    unsigned: bool = False,
    finite_all: bool = True,
) -> torch.Tensor:
    """Round ``x`` to an arbitrary finite subnormal+normal binary float grid (ties to even)."""
    if ebits == 4 and mbits == 3 and not unsigned and not finite_all:
        return _round_e4m3(x)
    bias = (1 << (ebits - 1)) - 1
    emin = 1 - bias
    max_exp_field = (1 << ebits) - 1 if finite_all else (1 << ebits) - 2
    emax = max_exp_field - bias
    max_val = custom_fp_max(ebits, mbits, finite_all=finite_all)

    xd = x.double()
    if unsigned:
        mag = xd.clamp(min=0.0, max=max_val)
    else:
        mag = xd.abs().clamp(max=max_val)

    safe_floor = 2.0 ** (emin - mbits - 4)
    exp = torch.clamp(torch.floor(torch.log2(mag.clamp_min(safe_floor))), min=float(emin), max=float(emax))
    ulp = torch.pow(2.0, exp - float(mbits))
    q_mag = torch.clamp(torch.round(mag / ulp) * ulp, max=max_val)
    if unsigned:
        return q_mag.to(x.dtype)
    return (torch.where(xd < 0.0, -q_mag, q_mag)).to(x.dtype)


def _ue8m0_scale(amax: torch.Tensor, fmt_max: float) -> torch.Tensor:
    raw = (amax / fmt_max).clamp_min(2.0 ** -127)
    exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
    return torch.where(amax > 0, torch.pow(2.0, exp), torch.ones_like(amax))


def quant_int_grouped(
    x: torch.Tensor,
    qmax: float,
    *,
    group_size: int = 32,
    ue8m0: bool = False,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric signed uniform integer quantization in ``[-qmax, qmax]`` per ``group_size`` elements."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        if ue8m0:
            scale = _ue8m0_scale(amax, qmax)
        else:
            scale = torch.where(amax > 0, amax / qmax, torch.ones_like(amax)).clamp_min(1e-30)
        dec = torch.clamp(torch.round(clean / scale), -qmax, qmax) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_int2_sym(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Balanced 4-level signed 2-bit mid-riser quantizer ``{-1.5, -0.5, +0.5, +1.5} * scale``."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / 1.5, torch.ones_like(amax)).clamp_min(1e-30)
        codes = torch.clamp(torch.round(clean / scale - 0.5), -2.0, 1.0) + 0.5
        dec = codes * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_fp_grouped(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
    *,
    unsigned: bool = False,
    finite_all: bool = True,
    ue8m0: bool = True,
    group_size: int = 32,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped floating-point quantization with OCP ``UE8M0`` or continuous FP32 scale."""
    fmax = 448.0 if (ebits == 4 and mbits == 3 and not unsigned and not finite_all) else custom_fp_max(
        ebits, mbits, finite_all=finite_all
    )

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        if ue8m0:
            scale = _ue8m0_scale(amax, fmax)
        else:
            scale = torch.where(amax > 0, amax / fmax, torch.ones_like(amax)).clamp_min(1e-30)
        dec = round_custom_fp(clean / scale, ebits, mbits, unsigned=unsigned, finite_all=finite_all) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_mx_custom(
    x: torch.Tensor,
    fmt: str,
    group_size: int = 32,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch signed integer and floating-point microscaled formats on arbitrary tensors."""
    if fmt == "bf16":
        return x.to(torch.bfloat16).to(x.dtype)
    if fmt == "nvfp4_1x16":
        return quant_nvfp4(x, 16, valid)
    if fmt == "fp8_1x32":
        return quant_fp8_1x32(x, group_size, valid)
    if fmt in ("mxfp8", "mxfp8_1x32", "mxfp8_e4m3_1x32"):
        return quant_mxfp8(x, group_size, valid)
    if fmt == "int2_1x32":
        return quant_int2_sym(x, group_size, valid)
    for base, qmax in INT_QMAX.items():
        if fmt == f"{base}_1x32":
            return quant_int_grouped(x, qmax, group_size=group_size, ue8m0=False, valid=valid)
        if fmt == f"mx{base}_1x32":
            return quant_int_grouped(x, qmax, group_size=group_size, ue8m0=True, valid=valid)
    if fmt in CUSTOM_FP_SPECS:
        ebits, mbits, unsigned, finite_all, ue8m0 = CUSTOM_FP_SPECS[fmt]
        return quant_fp_grouped(
            x, ebits, mbits, unsigned=unsigned, finite_all=finite_all, ue8m0=ue8m0, group_size=group_size, valid=valid
        )
    raise ValueError(f"unknown custom quantizer format {fmt!r}")


def encode_bias_peak_custom(
    b_nat: torch.Tensor,
    pair_valid: torch.Tensor,
    fmt: str,
    group_size: int = 32,
) -> torch.Tensor:
    """Peak-anchored ``delta = hi_g - b_nat >= 0`` for unsigned UINT/MXUINT/UFP6/MXFP formats."""
    if fmt in BIAS_PEAK_INT_QMAX:
        qmax, use_ue8m0 = BIAS_PEAK_INT_QMAX[fmt]
        mode = "int"
    elif fmt in BIAS_PEAK_FP_SPECS:
        ebits, mbits, unsigned, finite_all, use_ue8m0 = BIAS_PEAK_FP_SPECS[fmt]
        fmax = 448.0 if (ebits == 4 and mbits == 3 and not unsigned and not finite_all) else custom_fp_max(
            ebits, mbits, finite_all=finite_all
        )
        mode = "fp"
    else:
        raise ValueError(f"unknown peak-anchored bias format {fmt!r}")

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        neg = torch.full_like(grp, float("-inf"))
        hi = torch.where(mask_g, grp, neg).amax(dim=-1, keepdim=True)
        has = torch.isfinite(hi)
        hi_s = torch.where(has, hi, torch.zeros_like(hi))
        delta = torch.where(mask_g, (hi_s - grp).clamp_min(0.0), torch.zeros_like(grp))
        dmax = delta.amax(dim=-1, keepdim=True)
        if mode == "int":
            scale = _ue8m0_scale(dmax, qmax) if use_ue8m0 else torch.where(
                dmax > 0, dmax / qmax, torch.ones_like(dmax)
            ).clamp_min(1e-30)
            dq = torch.clamp(torch.round(delta / scale), 0.0, qmax) * scale
        else:
            scale = _ue8m0_scale(dmax, fmax) if use_ue8m0 else torch.where(
                dmax > 0, dmax / fmax, torch.ones_like(dmax)
            ).clamp_min(1e-30)
            dq = round_custom_fp(delta / scale, ebits, mbits, unsigned=unsigned, finite_all=finite_all) * scale
        rec = hi_s - dq
        return torch.where(mask_g & has, rec, grp)

    return _apply_grouped_last(b_nat, group_size, pair_valid, _enc)


def quant_v_naxis_smooth(
    vf: torch.Tensor,
    seq_valid: torch.Tensor,
    fmt: str,
    group_size: int = 32,
) -> torch.Tensor:
    """Apply Gate 42b V-mean centering + N-axis SmoothV + ``quant_mx_custom`` along contraction axis N."""
    v_bool = seq_valid[None, None, :, None].expand_as(vf)
    v_f = seq_valid[None, None, :, None].to(dtype=vf.dtype)
    mu = (vf * v_f).sum(dim=2, keepdim=True) / v_f.sum(dim=2, keepdim=True).clamp_min(1.0)
    vc = torch.where(v_bool, vf - mu, torch.zeros_like(vf))
    s = vc.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-6)
    vt = (vc / s).transpose(-1, -2).contiguous()  # [B, H, D, N]
    v_mask = seq_valid[None, None, None, :].expand_as(vt)
    qt = quant_mx_custom(vt, fmt, group_size=16 if fmt == "nvfp4_1x16" else group_size, valid=v_mask)
    return torch.where(v_bool, qt.transpose(-1, -2) * s + mu, vf)


@torch.no_grad()
def m2_p_custom(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_div_scale: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 32,
    p_fmt: str = "bf16",
    rows_per_step: int | None = None,
) -> torch.Tensor:
    """M2 online-softmax evaluator supporting arbitrary custom formats on softmax probabilities ``P``."""
    band, heads, n, dim = q.shape
    n_kt = -(-n // SM90_KEY_TILE)
    kp = n_kt * SM90_KEY_TILE
    step = band if rows_per_step is None else max(1, rows_per_step)
    out = torch.empty((band, heads, n, dim), dtype=torch.bfloat16, device=q.device)
    scale_log2 = float(scale * LOG2E)
    ftz = 2.0 ** -126
    bias_f = bias_div_scale.float()[None]

    for r0 in range(0, band, step):
        r1 = min(band, r0 + step)
        s = torch.matmul(q[r0:r1].float(), k[r0:r1].float().transpose(-1, -2)) + bias_f
        keep = key_mask[r0:r1].to(torch.bool)
        s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
        if kp > n:
            s = F.pad(s, (0, kp - n), value=float("-inf"))
            vf = F.pad(v[r0:r1].float(), (0, 0, 0, kp - n))
            keep_pad = F.pad(keep, (0, kp - n), value=False)
        else:
            vf = v[r0:r1].float()
            keep_pad = keep

        m_log2 = torch.full((r1 - r0, heads, n), float("-inf"), dtype=torch.float32, device=q.device)
        acc_o = torch.zeros((r1 - r0, heads, n, dim), dtype=torch.float32, device=q.device)
        acc_l = torch.zeros((r1 - r0, heads, n), dtype=torch.float32, device=q.device)
        for c0 in range(0, kp, key_chunk):
            sc = s[..., c0:c0 + key_chunk]
            mx_l2 = sc.amax(dim=-1) * scale_log2
            old = m_log2
            new = torch.maximum(old, mx_l2)
            grow = (new - old) > 0.0
            alpha = torch.where(grow, torch.exp2((old - new).double()).float(), torch.ones_like(old))
            m_log2 = torch.where(grow, new, old)
            acc_o = acc_o * alpha[..., None]
            acc_l = acc_l * alpha
            neg = torch.where(m_log2 == float("-inf"), torch.zeros_like(m_log2), -m_log2)
            p = torch.exp2((sc * scale_log2 + neg[..., None]).double()).float()
            p = torch.where(p < ftz, torch.zeros_like(p), p)
            if p_fmt == "bf16":
                p_q = p.to(torch.bfloat16).float()
            else:
                k_val = keep_pad[:, None, None, c0:c0 + key_chunk]
                gs = 16 if p_fmt == "nvfp4_1x16" else min(32, key_chunk)
                p_q = quant_mx_custom(p, p_fmt, group_size=gs, valid=k_val)
            acc_o = acc_o + torch.matmul(p_q, vf[:, :, c0:c0 + key_chunk])
            acc_l = acc_l + p_q.sum(dim=-1)
        out[r0:r1] = (acc_o * (1.0 / acc_l)[..., None]).to(torch.bfloat16)
    return out


# ------------------------------------------------------------------ H2: Fine-Grained N:M Sparsity


def prune_nm_last(
    x: torch.Tensor,
    n_keep: int,
    m_group: int,
    valid_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep top ``n_keep`` entries by magnitude per ``m_group`` elements along the last axis."""
    if not 0 < n_keep <= m_group:
        raise ValueError(f"need 0 < n_keep <= m_group, got {n_keep}:{m_group}")
    xf = x.float()
    if valid_k is not None:
        xf = torch.where(valid_k.to(device=x.device, dtype=torch.bool).expand_as(xf), xf, torch.zeros_like(xf))
    if n_keep == m_group:
        return xf.to(x.dtype)
    k = xf.shape[-1]
    pad = (-k) % m_group
    xp = F.pad(xf, (0, pad)) if pad else xf
    grp = xp.unflatten(-1, (-1, m_group))
    idx = torch.topk(grp.abs(), k=n_keep, dim=-1).indices
    mask = torch.zeros_like(grp, dtype=torch.bool).scatter_(-1, idx, True)
    pruned = torch.where(mask, grp, torch.zeros_like(grp)).flatten(-2)[..., :k]
    return pruned.to(x.dtype)


def prune_unstructured_last(
    x: torch.Tensor,
    keep_frac: float,
    valid_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep top ``keep_frac`` valid elements by magnitude along each vector's last axis."""
    xf = x.float()
    if valid_k is not None:
        vm = valid_k.to(device=x.device, dtype=torch.bool).expand_as(xf)
        xf = torch.where(vm, xf, torch.zeros_like(xf))
        n_v = int(valid_k.to(torch.bool).reshape(-1, xf.shape[-1])[0].sum().item())
    else:
        n_v = xf.shape[-1]
    if keep_frac >= 1.0 or n_v == 0:
        return xf.to(x.dtype)
    k_keep = max(1, min(xf.shape[-1], int(round(keep_frac * n_v))))
    idx = torch.topk(xf.abs(), k=k_keep, dim=-1).indices
    mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, idx, True)
    return torch.where(mask, xf, torch.zeros_like(xf)).to(x.dtype)


@torch.no_grad()
def trimul_nm_anatomy(
    a_band: torch.Tensor,
    b_full: torch.Tensor,
    chosen: torch.Tensor,
    seq_valid: torch.Tensor,
    diag_half_width: int = 32,
    c_chunk: int = 16,
) -> dict:
    """Measure K-axis energy retention of 2:4, 4:8, 1:4, 2:8 and natural 4-group zero rate on TriMul."""
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    if n_v == 0:
        return {}
    c, band, _ = a_band.shape
    device = a_band.device
    av = a_band[:, :, valid_idx].float()  # [C, band, n_v]
    k_all = torch.arange(seq_valid.shape[0], device=device)
    diag_mask_a = ((chosen[:, None] - k_all[None, :]).abs() <= diag_half_width)[:, valid_idx]

    def _stats_for(tensor: torch.Tensor, dmask: torch.Tensor | None) -> dict:
        tot_e = float(tensor.pow(2).sum().clamp_min(1e-12).item())
        out: dict[str, float] = {}
        for nk, mg in ((2, 4), (4, 8), (1, 4), (2, 8)):
            p = prune_nm_last(tensor, nk, mg)
            out[f"energy_{nk}_{mg}"] = round(float(p.pow(2).sum().item()) / tot_e, 4)
            if dmask is not None:
                e_diag = float(tensor[:, dmask].pow(2).sum().clamp_min(1e-12).item())
                p_diag = float(p[:, dmask].pow(2).sum().item())
                e_far = float(tensor[:, ~dmask].pow(2).sum().clamp_min(1e-12).item())
                p_far = float(p[:, ~dmask].pow(2).sum().item())
                out[f"energy_{nk}_{mg}_diag{diag_half_width}"] = round(p_diag / e_diag, 4)
                out[f"energy_{nk}_{mg}_far{diag_half_width}"] = round(p_far / e_far, 4)
            del p
        # Natural 2:4 readiness per 4-element group
        pad4 = (-tensor.shape[-1]) % 4
        grp = (F.pad(tensor, (0, pad4)) if pad4 else tensor).unflatten(-1, (-1, 4)).abs()
        out["nat_2of4_abs_lt_1e-2"] = round(float(((grp < 1e-2).sum(dim=-1) >= 2).float().mean().item()), 4)
        gmax = grp.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        out["nat_2of4_rel_lt_1e-2"] = round(float(((grp < 0.01 * gmax).sum(dim=-1) >= 2).float().mean().item()), 4)
        return out

    a_stats = _stats_for(av, diag_mask_a)

    # Chunked stats on b_full[C, n_v, n_v] to bound GPU VRAM cleanly on 9GK2
    b_tot = 0.0
    b_diag_tot = 0.0
    b_far_tot = 0.0
    b_keep = {(2, 4): 0.0, (4, 8): 0.0, (1, 4): 0.0, (2, 8): 0.0}
    b_keep_far = {(2, 4): 0.0, (1, 4): 0.0}
    b_nat_abs = 0
    b_nat_rel = 0
    b_grp_tot = 0
    diag_2d = (valid_idx[:, None] - valid_idx[None, :]).abs() <= diag_half_width
    for c0 in range(0, c, c_chunk):
        c1 = min(c, c0 + c_chunk)
        bc = b_full[c0:c1][:, valid_idx][:, :, valid_idx].float()
        e_c = bc.pow(2)
        b_tot += float(e_c.sum().item())
        b_diag_tot += float(e_c[:, diag_2d].sum().item())
        b_far_tot += float(e_c[:, ~diag_2d].sum().item())
        for nk, mg in ((2, 4), (4, 8), (1, 4), (2, 8)):
            pc = prune_nm_last(bc, nk, mg)
            b_keep[(nk, mg)] += float(pc.pow(2).sum().item())
            if (nk, mg) in b_keep_far:
                b_keep_far[(nk, mg)] += float(pc[:, ~diag_2d].pow(2).sum().item())
            del pc
        pad4 = (-bc.shape[-1]) % 4
        grp = (F.pad(bc, (0, pad4)) if pad4 else bc).unflatten(-1, (-1, 4)).abs()
        b_nat_abs += int(((grp < 1e-2).sum(dim=-1) >= 2).sum().item())
        gmax = grp.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        b_nat_rel += int(((grp < 0.01 * gmax).sum(dim=-1) >= 2).sum().item())
        b_grp_tot += int(grp.shape[:-1].numel())
        del bc, e_c, grp

    b_stats = {
        **{f"energy_{nk}_{mg}": round(val / max(b_tot, 1e-12), 4) for (nk, mg), val in b_keep.items()},
        f"energy_2_4_far{diag_half_width}": round(b_keep_far[(2, 4)] / max(b_far_tot, 1e-12), 4),
        f"energy_1_4_far{diag_half_width}": round(b_keep_far[(1, 4)] / max(b_far_tot, 1e-12), 4),
        "nat_2of4_abs_lt_1e-2": round(b_nat_abs / max(b_grp_tot, 1), 4),
        "nat_2of4_rel_lt_1e-2": round(b_nat_rel / max(b_grp_tot, 1), 4),
    }
    return {"left_band": a_stats, "right_full": b_stats}


# ------------------------------------------------------------------ H4: 2D Symmetry Analysis & Eval


@torch.no_grad()
def symmetry_stats_2d(
    x: torch.Tensor,
    valid_idx: torch.Tensor,
    *,
    channels_last: bool = False,
    diag_half_width: int = 32,
    chunk_ch: int = 16,
    device: torch.device | None = None,
) -> dict:
    """Measure exact symmetric/antisymmetric Frobenius energy breakdown over ``valid_idx x valid_idx``."""
    n_v = int(valid_idx.numel())
    if n_v == 0:
        return {}
    c = int(x.shape[-1] if channels_last else x.shape[0])
    dev = x.device if device is None else device
    v_idx = valid_idx.to(device=x.device)
    grid_idx = torch.arange(n_v, device=dev)
    diag_m = (grid_idx[:, None] - grid_idx[None, :]).abs() <= diag_half_width

    tot_sq = 0.0
    sym_sq = 0.0
    far_tot_sq = 0.0
    far_sym_sq = 0.0
    near_tot_sq = 0.0
    near_sym_sq = 0.0
    ch_sym_shares: list[float] = []

    for c0 in range(0, c, chunk_ch):
        c1 = min(c, c0 + chunk_ch)
        if channels_last:
            xc = x[v_idx][:, v_idx, c0:c1].permute(2, 0, 1).to(device=dev, dtype=torch.float32)
        else:
            xc = x[c0:c1][:, v_idx][:, :, v_idx].to(device=dev, dtype=torch.float32)
        xs = 0.5 * (xc + xc.transpose(-1, -2))
        e_c = xc.pow(2)
        es_c = xs.pow(2)

        per_ch_tot = e_c.sum(dim=(-2, -1)).clamp_min(1e-12)
        per_ch_sym = es_c.sum(dim=(-2, -1))
        ch_sym_shares.extend((per_ch_sym / per_ch_tot).tolist())

        tot_sq += float(e_c.sum().item())
        sym_sq += float(es_c.sum().item())
        near_tot_sq += float(e_c[:, diag_m].sum().item())
        near_sym_sq += float(es_c[:, diag_m].sum().item())
        far_tot_sq += float(e_c[:, ~diag_m].sum().item())
        far_sym_sq += float(es_c[:, ~diag_m].sum().item())
        del xc, xs, e_c, es_c

    ch_t = torch.tensor(ch_sym_shares, dtype=torch.float32)
    qs = torch.quantile(ch_t, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]))
    sym_share = sym_sq / max(tot_sq, 1e-12)
    return {
        "channels": c,
        "sym_energy_share": round(sym_share, 5),
        "anti_energy_share": round(max(0.0, 1.0 - sym_share), 5),
        f"near{diag_half_width}_sym_share": round(near_sym_sq / max(near_tot_sq, 1e-12), 5),
        f"far{diag_half_width}_sym_share": round(far_sym_sq / max(far_tot_sq, 1e-12), 5),
        "per_channel_sym_share": {
            "min": round(float(qs[0]), 4),
            "p10": round(float(qs[1]), 4),
            "p50": round(float(qs[2]), 4),
            "p90": round(float(qs[3]), 4),
            "max": round(float(qs[4]), 4),
            "frac_gt_80pct": round(float((ch_t > 0.80).float().mean().item()), 4),
            "frac_lt_20pct": round(float((ch_t < 0.20).float().mean().item()), 4),
        },
    }


@torch.no_grad()
def cross_pair_cosine(
    x: torch.Tensor,
    y: torch.Tensor,
    valid_idx: torch.Tensor,
    *,
    chunk_ch: int = 16,
    device: torch.device | None = None,
) -> dict:
    """Compute ``cos(X, Y)`` and ``cos(X, Y^T)`` over ``[C, N_v, N_v]``."""
    c = int(x.shape[0])
    dev = x.device if device is None else device
    v_idx = valid_idx.to(device=x.device)
    v_idy = valid_idx.to(device=y.device)
    xx = yy = xy = xyt = 0.0
    for c0 in range(0, c, chunk_ch):
        c1 = min(c, c0 + chunk_ch)
        xc = x[c0:c1][:, v_idx][:, :, v_idx].to(device=dev, dtype=torch.float32)
        yc = y[c0:c1][:, v_idy][:, :, v_idy].to(device=dev, dtype=torch.float32)
        xx += float(xc.pow(2).sum(dtype=torch.float64).item())
        yy += float(yc.pow(2).sum(dtype=torch.float64).item())
        xy += float((xc * yc).sum(dtype=torch.float64).item())
        xyt += float((xc * yc.transpose(-1, -2)).sum(dtype=torch.float64).item())
        del xc, yc
    denom = max((xx ** 0.5) * (yy ** 0.5), 1e-12)
    return {
        "cos_xy": round(xy / denom, 5),
        "cos_x_yt": round(xyt / denom, 5),
    }


@torch.no_grad()
def eval_bias_symmetry_arms(
    bias_nat: torch.Tensor,
    bias_bf16: torch.Tensor,
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    ref_out: torch.Tensor,
    null_bias_m: dict,
    rows_per_step: int,
    diag_half_width: int = 32,
) -> dict:
    """Test H4: decompose Bias into B_sym + B_anti and vary precision separately under Rule B & Rule 7."""
    band, heads, n, _ = qh.shape
    valid_q = seq_valid[None].expand(band, n)
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    pair_valid = (seq_valid[:, None] & seq_valid[None, :]).to(device=qh.device, dtype=torch.bool)
    n_v = int(valid_idx.numel())
    b_v = bias_bf16.to(torch.bfloat16).float()[:, valid_idx][:, :, valid_idx]
    b_sym_v = 0.5 * (b_v + b_v.transpose(-1, -2))
    b_anti_v = 0.5 * (b_v - b_v.transpose(-1, -2))

    # Full-shape tensors [H, N, N] for clean quantizers & m2_p_custom
    b_sym_full = torch.zeros_like(bias_nat)
    b_anti_full = torch.zeros_like(bias_nat)
    b_sym_full[:, valid_idx[:, None], valid_idx[None, :]] = b_sym_v
    b_anti_full[:, valid_idx[:, None], valid_idx[None, :]] = b_anti_v

    idx_v = torch.arange(n_v, device=qh.device)
    diag_v = (idx_v[:, None] - idx_v[None, :]).abs() <= diag_half_width
    b_anti_near_full = torch.zeros_like(bias_nat)
    b_anti_near_full[:, valid_idx[:, None], valid_idx[None, :]] = torch.where(
        diag_v[None], b_anti_v, torch.zeros_like(b_anti_v)
    )

    sym_encoders = {
        "bf16": b_sym_full.to(torch.bfloat16).float(),
        "int8_max": int8_max_anchored(b_sym_full.to(torch.bfloat16).float(), 1, 32, valid_k=seq_valid),
        "uint6_peak": encode_bias_peak_custom(b_sym_full, pair_valid, "bias_uint6_peak", 32),
    }
    anti_variants = {
        "drop_0bit": torch.zeros_like(bias_nat),
        "drop_far32": b_anti_near_full,
        "int2_1x32": quant_mx_custom(b_anti_full, "int2_1x32", 32, pair_valid),
        "int4_1x32": quant_mx_custom(b_anti_full, "int4_1x32", 32, pair_valid),
        "int5_1x32": quant_mx_custom(b_anti_full, "int5_1x32", 32, pair_valid),
        "int6_1x32": quant_mx_custom(b_anti_full, "int6_1x32", 32, pair_valid),
    }

    combos = [
        ("bf16", "drop_0bit"),
        ("bf16", "drop_far32"),
        ("bf16", "int2_1x32"),
        ("bf16", "int4_1x32"),
        ("bf16", "int5_1x32"),
        ("bf16", "int6_1x32"),
        ("int8_max", "drop_0bit"),
        ("int8_max", "int4_1x32"),
        ("int8_max", "int5_1x32"),
        ("uint6_peak", "drop_0bit"),
        ("uint6_peak", "int4_1x32"),
        ("uint6_peak", "int5_1x32"),
    ]
    arms: dict[str, dict] = {}
    for sk, ak in combos:
        b_rec = (sym_encoders[sk] + anti_variants[ak]) / scale
        got = m2_p_custom(qh, kh, vh, b_rec, km_b, scale=scale, p_fmt="bf16", rows_per_step=rows_per_step)
        errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref_out.float().transpose(1, 2).flatten(-2), valid_q)
        r = _ratio_dict(summary(errs.cpu()), null_bias_m)
        r["pass_ruleB"] = (r["median_ratio"] <= RULE_B_BAR) and (r["p999_ratio"] <= RULE_B_BAR)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        arms[f"sym_{sk}__anti_{ak}"] = r
    return arms


# ------------------------------------------------------------------ Layer-36 Cell Evaluators


@torch.no_grad()
def evaluate_triattn_xray_tensors(
    *,
    name: str,
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_bf16: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    ref_out: torch.Tensor,
    kept_stat: dict,
    null_bias: list[dict],
    null_qk: list[dict],
    null_v: list[dict],
    rows_per_step: int,
    z_sym: dict | None = None,
    cross_orient_sym: dict | None = None,
) -> dict:
    """Evaluate H1 (mantissa-vs-exponent Pareto) and H4 (symmetry) on one TriAttn cell."""
    band, heads, n, dim = qh.shape
    device = qh.device
    valid_q = seq_valid[None].expand(band, n)
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    pair_valid = (seq_valid[:, None] & seq_valid[None, :]).to(device=device, dtype=torch.bool)
    qk_valid = seq_valid[None, None, :, None].expand(band, heads, n, dim).to(device=device, dtype=torch.bool)

    def vec_stat(got: torch.Tensor) -> dict:
        errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref_out.float().transpose(1, 2).flatten(-2), valid_q)
        return summary(errs.cpu())

    def mean_stats(items: list[dict]) -> dict:
        return {k: statistics.mean(x[k] for x in items) for k in ("median", "p99", "p999", "worst")}

    null_b_m = mean_stats(null_bias)
    null_qk_m = mean_stats(null_qk)
    null_v_m = mean_stats(null_v)

    b_nat = bias_bf16.to(torch.bfloat16).float()
    b_div = (b_nat / scale).contiguous()
    qf, kf, vh_f = qh.float(), kh.float(), vh.float()
    kf_c = subtract_k_mean(kf, seq_valid)

    # 1. H1 Bias Sweep (Rule B <= 1.25x & Rule 7 <= 10.0x)
    bias_arms: dict[str, dict] = {}
    ctrl_i8 = int8_max_anchored(b_nat, 1, 32, valid_k=seq_valid)
    got = m2_p_custom(qh, kh, vh, ctrl_i8 / scale, km_b, scale=scale, p_fmt="bf16", rows_per_step=rows_per_step)
    rb = _ratio_dict(vec_stat(got), null_b_m)
    rb["pass_ruleB"] = (rb["median_ratio"] <= RULE_B_BAR) and (rb["p999_ratio"] <= RULE_B_BAR)
    rb["pass_rule7"] = (rb["median_ratio"] <= RULE_7_BAR) and (rb["worst_ratio"] <= RULE_7_BAR)
    bias_arms["ctrl_int8_max_anchored"] = rb

    for bfmt in (
        "bias_uint8_peak", "bias_uint7_peak", "bias_uint6_peak", "bias_uint5_peak", "bias_uint4_peak",
        "bias_mxuint6_peak", "bias_mxuint5_peak",
        "bias_ufp6_e2m4_peak", "bias_ufp6_e3m3_peak",
        "bias_mxfp6_e2m3_peak", "bias_mxfp8_e2m5_peak", "bias_mxfp8_e4m3_peak",
    ):
        bq = encode_bias_peak_custom(b_nat, pair_valid, bfmt, group_size=32)
        got = m2_p_custom(qh, kh, vh, bq / scale, km_b, scale=scale, p_fmt="bf16", rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_b_m)
        r["pass_ruleB"] = (r["median_ratio"] <= RULE_B_BAR) and (r["p999_ratio"] <= RULE_B_BAR)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        bias_arms[bfmt] = r

    for bfmt in ("mxfp8_e4m3_1x32", "mxfp8_e3m4_1x32", "mxfp8_e2m5_1x32", "mxfp6_e2m3_1x32", "mxfp6_e3m2_1x32"):
        bq = quant_mx_custom(b_nat, bfmt, 32, pair_valid)
        got = m2_p_custom(qh, kh, vh, bq / scale, km_b, scale=scale, p_fmt="bf16", rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_b_m)
        r["pass_ruleB"] = (r["median_ratio"] <= RULE_B_BAR) and (r["p999_ratio"] <= RULE_B_BAR)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        bias_arms[f"signed_{bfmt}"] = r

    # 2. H1 Q/K Pareto Sweep (with K-mean subtraction, Rule 7 <= 10.0x)
    qk_formats = (
        "int8_1x32", "int7_1x32", "int6_1x32", "int5_1x32", "int4_1x32",
        "mxint8_1x32", "mxint7_1x32", "mxint6_1x32", "mxint5_1x32", "mxint4_1x32",
        "mxfp8_e4m3_1x32", "mxfp8_e3m4_1x32", "mxfp8_e2m5_1x32", "fp8_e2m5_1x32",
        "mxfp6_e3m2_1x32", "mxfp6_e2m3_1x32", "fp6_e2m3_1x32", "nvfp4_1x16",
    )
    qk_arms: dict[str, dict] = {}
    for fmt in qk_formats:
        gs = 16 if fmt == "nvfp4_1x16" else 32
        qa = quant_mx_custom(qf, fmt, gs, qk_valid)
        ka = quant_mx_custom(kf_c, fmt, gs, qk_valid)
        got = m2_p_custom(qa, ka, vh, b_div, km_b, scale=scale, p_fmt="bf16", rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_qk_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        qk_arms[fmt] = r

    # 3. H1 P/V Pareto Sweep (N-axis SmoothV + V-mean, Rule 7 <= 10.0x)
    pv_specs = [
        ("bf16p_int8v", "bf16", "int8_1x32"),
        ("bf16p_int6v", "bf16", "int6_1x32"),
        ("bf16p_int5v", "bf16", "int5_1x32"),
        ("bf16p_mxint6v", "bf16", "mxint6_1x32"),
        ("bf16p_mxint5v", "bf16", "mxint5_1x32"),
        ("bf16p_mxfp8_e4m3v", "bf16", "mxfp8_e4m3_1x32"),
        ("bf16p_mxfp8_e2m5v", "bf16", "mxfp8_e2m5_1x32"),
        ("bf16p_mxfp6_e2m3v", "bf16", "mxfp6_e2m3_1x32"),
        ("bf16p_mxfp6_e3m2v", "bf16", "mxfp6_e3m2_1x32"),
        ("int8_pv", "int8_1x32", "int8_1x32"),
        ("int6_pv", "int6_1x32", "int6_1x32"),
        ("int5_pv", "int5_1x32", "int5_1x32"),
        ("mxint6_pv", "mxint6_1x32", "mxint6_1x32"),
        ("mxint5_pv", "mxint5_1x32", "mxint5_1x32"),
        ("mxfp8_e4m3_pv", "mxfp8_e4m3_1x32", "mxfp8_e4m3_1x32"),
        ("mxfp8_e2m5_pv", "mxfp8_e2m5_1x32", "mxfp8_e2m5_1x32"),
        ("mxfp6_e2m3_pv", "mxfp6_e2m3_1x32", "mxfp6_e2m3_1x32"),
        ("mxfp6_e3m2_pv", "mxfp6_e3m2_1x32", "mxfp6_e3m2_1x32"),
        ("nvfp4_pv", "nvfp4_1x16", "nvfp4_1x16"),
    ]
    v_cache: dict[str, torch.Tensor] = {}
    pv_arms: dict[str, dict] = {}
    for pname, pm, vm in pv_specs:
        if vm not in v_cache:
            v_cache[vm] = quant_v_naxis_smooth(vh_f, seq_valid, vm, 32)
        got = m2_p_custom(qh, kh, v_cache[vm], b_div, km_b, scale=scale, p_fmt=pm, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_v_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        pv_arms[pname] = r
    del v_cache

    # 4. H4 Symmetry Stats & Split Bias Precision
    bias_sym = symmetry_stats_2d(b_nat, valid_idx, channels_last=False, chunk_ch=heads, device=device)
    bias_sym_arms = eval_bias_symmetry_arms(
        b_nat, bias_bf16, qh, kh, vh, km_b, seq_valid, scale, ref_out, null_b_m, rows_per_step
    )

    return {
        "cell": name,
        "shape": {"sample_rows": band, "heads": heads, "bucket_n": n, "valid_tokens": int(valid_idx.numel()), "dim": dim},
        "kept_bf16_record": kept_stat,
        "h1_bias_arms": bias_arms,
        "h1_qk_arms": qk_arms,
        "h1_pv_arms": pv_arms,
        "h4_symmetry": {
            "bias": bias_sym,
            **({"pair_z": z_sym} if z_sym is not None else {}),
            **({"cross_orientation": cross_orient_sym} if cross_orient_sym is not None else {}),
        },
        "h4_bias_split_arms": bias_sym_arms,
    }


@torch.no_grad()
def evaluate_trimul_xray_tensors(
    *,
    name: str,
    left_f32: torch.Tensor,   # [C, band, N]
    right_src: torch.Tensor,  # [C, N, N] (bf16/fp32)
    gate_sig: torch.Tensor,   # [band, N, C]
    w,
    seq_valid: torch.Tensor,
    chosen: torch.Tensor,
    c_chunk: int = 16,
    sym_stats: dict | None = None,
) -> dict:
    """Evaluate H1 custom mantissa/FP Pareto + H2 fine-grained N:M sparsity on one TriMul cell."""
    c, band, n = left_f32.shape
    device = left_f32.device
    all_rows = torch.arange(n, device=device)
    pair_valid = seq_valid[None, :].expand(band, n)
    v_k = seq_valid[None, None, :]

    def _run_contract(l_mode: str, r_mode: str, fmt: str = "bf16", *, keep_diag32: bool = False) -> torch.Tensor:
        out = torch.empty((band, n, c), device=device, dtype=torch.float32)
        gs = 16 if fmt == "nvfp4_1x16" else 32
        for c0 in range(0, c, c_chunk):
            c1 = min(c, c0 + c_chunk)
            lc = left_f32[c0:c1]
            rc = right_src[c0:c1].float()

            def _prep(t: torch.Tensor, pmode: str, row_idx: torch.Tensor) -> torch.Tensor:
                t_work = t
                if pmode.startswith("nm_"):
                    _, nk_s, mg_s = pmode.split("_")
                    t_work = prune_nm_last(t, int(nk_s), int(mg_s), v_k)
                elif pmode.startswith("unstr_"):
                    frac = float(int(pmode.split("_")[1])) / 100.0
                    t_work = prune_unstructured_last(t, frac, v_k)
                tq = quant_mx_custom(t_work, fmt, gs, v_k) if fmt != "fp32" else t_work
                if keep_diag32:
                    tq, _ = apply_diag_band_keep(t, tq, row_idx, half_width=32)
                return tq.float()

            ql = _prep(lc, l_mode, chosen)
            qr = _prep(rc, r_mode, all_rows)
            out[:, :, c0:c1] = torch.bmm(ql, qr.transpose(1, 2)).permute(1, 2, 0)
            del rc, ql, qr
        return out

    ref_raw = _run_contract("dense", "dense", "fp32")
    ref_blk = _epilogue(ref_raw, gate_sig, w, bf16_path=False)

    def score_pair(got_raw: torch.Tensor, *, bf16_epi: bool = False) -> tuple[dict, dict]:
        got_blk = _epilogue(got_raw, gate_sig, w, bf16_path=bf16_epi)
        er = per_vector_errors(got_raw.reshape(-1, c), ref_raw.reshape(-1, c), pair_valid.reshape(-1))
        eb = per_vector_errors(got_blk.float().reshape(-1, c), ref_blk.reshape(-1, c), pair_valid.reshape(-1))
        return summary(er.cpu()), summary(eb.cpu())

    # 3-seed genuine BF16 ULP null on left & right operands
    null_raw_list, null_blk_list = [], []
    for seed in (0, 1, 2):
        g = torch.Generator(device=device).manual_seed(1000 + seed)
        y_null = torch.empty((band, n, c), device=device, dtype=torch.float32)
        for c0 in range(0, c, c_chunk):
            c1 = min(c, c0 + c_chunk)
            lc = left_f32[c0:c1]
            rc = right_src[c0:c1].float()
            dl = (torch.rand(lc.shape, generator=g, device=device) - 0.5) * bf16_ulp(lc)
            dr = (torch.rand(rc.shape, generator=g, device=device) - 0.5) * bf16_ulp(rc)
            lc_n = torch.where(v_k, lc + dl, torch.zeros_like(lc))
            rc_n = torch.where(v_k, rc + dr, torch.zeros_like(rc))
            y_null[:, :, c0:c1] = torch.bmm(lc_n, rc_n.transpose(1, 2)).permute(1, 2, 0)
            del rc, dl, dr, lc_n, rc_n
        sr, sb = score_pair(y_null)
        null_raw_list.append(sr)
        null_blk_list.append(sb)
        del y_null

    null_raw_m = {k: statistics.mean(x[k] for x in null_raw_list) for k in ("median", "p99", "p999", "worst")}
    null_blk_m = {k: statistics.mean(x[k] for x in null_blk_list) for k in ("median", "p99", "p999", "worst")}
    bf16_raw_t = _run_contract("dense", "dense", "bf16")
    _, bf16_full_b_stat = score_pair(bf16_raw_t, bf16_epi=True)
    del bf16_raw_t

    def _eval_arm(l_mode: str, r_mode: str, fmt: str, *, keep_diag32: bool = False) -> dict:
        got_raw = _run_contract(l_mode, r_mode, fmt, keep_diag32=keep_diag32)
        sr, sb = score_pair(got_raw)
        del got_raw
        rr = _ratio_dict(sr, null_raw_m)
        rb = _ratio_dict(sb, null_blk_m)
        r_bf16 = _ratio_dict(sb, bf16_full_b_stat)
        return {
            "raw_vs_null": rr,
            "block_vs_null": rb,
            "block_vs_bf16_full": {
                "median_ratio": r_bf16["median_ratio"],
                "worst_ratio": r_bf16["worst_ratio"],
            },
            "pass_rule7_raw": (rr["median_ratio"] <= RULE_7_BAR) and (rr["worst_ratio"] <= RULE_7_BAR),
            "pass_rule7_block": (rb["median_ratio"] <= RULE_7_BAR) and (rb["worst_ratio"] <= RULE_7_BAR),
            "pass_rule7_vs_bf16": (r_bf16["median_ratio"] <= RULE_7_BAR) and (r_bf16["worst_ratio"] <= RULE_7_BAR),
        }

    # H1 Pareto on TriMul a @ b
    h1_arms = {}
    for fmt in (
        "bf16", "int8_1x32", "int7_1x32", "int6_1x32", "int5_1x32",
        "mxint8_1x32", "mxint6_1x32", "mxint5_1x32",
        "mxfp8_e4m3_1x32", "mxfp8_e3m4_1x32", "mxfp8_e2m5_1x32", "fp8_e2m5_1x32",
        "mxfp6_e3m2_1x32", "mxfp6_e2m3_1x32", "nvfp4_1x16",
    ):
        h1_arms[fmt] = _eval_arm("dense", "dense", fmt)

    # H2 Structured N:M Sparsity + Mixed Precision
    nm_anatomy = trimul_nm_anatomy(left_f32, right_src, chosen, seq_valid, c_chunk=c_chunk)
    h2_arms = {}
    nm_specs = [
        ("nm_2_4_right__bf16", "dense", "nm_2_4", "bf16", False),
        ("nm_2_4_left__bf16", "nm_2_4", "dense", "bf16", False),
        ("nm_2_4_both__bf16", "nm_2_4", "nm_2_4", "bf16", False),
        ("nm_2_4_right__int8_1x32", "dense", "nm_2_4", "int8_1x32", False),
        ("nm_2_4_both__int8_1x32", "nm_2_4", "nm_2_4", "int8_1x32", False),
        ("nm_2_4_right__mxint6_1x32", "dense", "nm_2_4", "mxint6_1x32", False),
        ("nm_2_4_both__mxint6_1x32", "nm_2_4", "nm_2_4", "mxint6_1x32", False),
        ("nm_2_4_right__mxfp6_e2m3", "dense", "nm_2_4", "mxfp6_e2m3_1x32", False),
        ("nm_2_4_both__mxfp6_e2m3", "nm_2_4", "nm_2_4", "mxfp6_e2m3_1x32", False),
        ("nm_2_4_right__mxfp8_e2m5", "dense", "nm_2_4", "mxfp8_e2m5_1x32", False),
        ("nm_2_4_both__mxfp8_e2m5", "nm_2_4", "nm_2_4", "mxfp8_e2m5_1x32", False),
        ("nm_2_4_keep_diag32_right__bf16", "dense", "nm_2_4", "bf16", True),
        ("nm_2_4_keep_diag32_both__bf16", "nm_2_4", "nm_2_4", "bf16", True),
        ("nm_2_4_keep_diag32_right__int8", "dense", "nm_2_4", "int8_1x32", True),
        ("nm_2_4_keep_diag32_both__int8", "nm_2_4", "nm_2_4", "int8_1x32", True),
        ("nm_4_8_right__bf16", "dense", "nm_4_8", "bf16", False),
        ("nm_4_8_both__bf16", "nm_4_8", "nm_4_8", "bf16", False),
        ("nm_1_4_right__bf16", "dense", "nm_1_4", "bf16", False),
        ("nm_1_4_both__bf16", "nm_1_4", "nm_1_4", "bf16", False),
        ("nm_2_8_right__bf16", "dense", "nm_2_8", "bf16", False),
        ("unstr_50_right__bf16", "dense", "unstr_50", "bf16", False),
        ("unstr_50_both__bf16", "unstr_50", "unstr_50", "bf16", False),
        ("unstr_25_right__bf16", "dense", "unstr_25", "bf16", False),
    ]
    for aname, lm, rm, fmt, kd in nm_specs:
        h2_arms[aname] = _eval_arm(lm, rm, fmt, keep_diag32=kd)

    n_v = int(seq_valid.sum().item())
    return {
        "cell": name,
        "shape": {"channels": c, "sample_rows": band, "bucket_n": n, "valid_tokens": n_v,
                  "diag32_entry_frac": round(min(1.0, 65.0 / max(n_v, 1)), 4)},
        "h1_trimul_arms": h1_arms,
        "h2_nm_anatomy": nm_anatomy,
        "h2_nm_arms": h2_arms,
        **({"h4_symmetry": sym_stats} if sym_stats is not None else {}),
    }


@torch.no_grad()
def evaluate_cached_triattn_xray(
    cache_dir: Path,
    target: str,
    node: str,
    device: torch.device,
    *,
    sample_rows: int = 32,
    prev_b_start_cpu: torch.Tensor | None = None,
) -> tuple[dict, torch.Tensor | None]:
    """Load real AF3 layer-36 capture and run H1 + H4 TriAttn X-Ray evaluation."""
    cap_path = cache_dir / f"{target}_{node}_nat1.pt"
    if not cap_path.exists():
        raise FileNotFoundError(f"missing capture cache {cap_path}")
    blob = torch.load(cap_path, map_location="cpu", weights_only=False)
    rec = blob["record"]
    act_cpu = blob["act_orig"]
    pair_mask = blob["pair_mask"].to(device)
    wd = blob["weights"]
    w = TriangleAttentionWeights(
        norm_scale=wd["norm_scale"].to(device),
        norm_offset=wd["norm_offset"].to(device),
        pair_bias=wd["pair_bias"].to(device),
        q=wd["q"].to(device),
        k=wd["k"].to(device),
        v=wd["v"].to(device),
        gate=wd["gate"].to(device),
        output=wd["output"].to(device),
        num_heads=int(wd["num_heads"]),
    )
    del blob
    transpose = node == "ending"
    n = act_cpu.shape[0]
    heads, hd = w.num_heads, w.q.shape[1]
    dim = hd // heads
    scale = dim ** -0.5
    dtype = act_cpu.dtype
    backend = "triton" if device.type == "cuda" else "torch"

    key_mask = pair_mask.transpose(0, 1).to(torch.bool)
    seq_valid = key_mask.any(dim=0)
    row_valid = key_mask.any(dim=1)
    valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    step = max(1, len(valid_row_idx) // sample_rows)
    chosen = valid_row_idx[::step][:sample_rows]

    bias = torch.empty((heads, n, n), device=device, dtype=dtype)
    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device)
        layer_norm_linear(chunk, w.norm_scale, w.norm_offset, w.pair_bias,
                          out=bias[:, r0:r1, :].permute(1, 2, 0), fast_variance=True, backend=backend)
        del chunk

    z_sym = None
    if node == "starting":
        z_sym = symmetry_stats_2d(act_cpu, valid_idx, channels_last=True, chunk_ch=16, device=device)

    cross_orient = None
    out_b_cpu = None
    if node == "starting":
        out_b_cpu = bias.to("cpu")
    elif prev_b_start_cpu is not None:
        cross_orient = cross_pair_cosine(prev_b_start_cpu, bias, valid_idx, chunk_ch=heads, device=device)

    chosen_cpu = chosen.cpu()
    rows = (act_cpu[:, chosen_cpu] if transpose else act_cpu[chosen_cpu]).to(device)
    del act_cpu

    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend=backend)
    del rows
    q, k, v, _ = proj.split(hd, dim=-1)
    del proj

    def by_head(t: torch.Tensor) -> torch.Tensor:
        t = t.unflatten(-1, (heads, dim))
        return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

    qh, kh, vh = by_head(q), by_head(k), by_head(v)
    del q, k, v

    km_b = key_mask[chosen]
    rows_per_step = max(1, min(4, int(2 ** 30 // max(1, heads * n * n * FP32_BYTES))))
    acc_path = cache_dir / f"{target}_{node}_nat1_acc32.pt"
    if acc_path.exists():
        ab = torch.load(acc_path, map_location="cpu", weights_only=False)
        ref_out = ab["ref_out"].to(device=device, dtype=torch.float32)
        kept_stat = ab["kept_stat"]
        null_bias, null_qk, null_v = ab["null_bias"], ab["null_qk"], ab["null_v"]
        acc_source = f"cache:{acc_path.name}"
    else:
        ref_out, kept_stat, null_bias, null_qk, null_v = _compute_nulls_and_ref(
            qh, kh, vh, bias, km_b, scale, rows_per_step=rows_per_step
        )
        acc_source = "recomputed"

    res = evaluate_triattn_xray_tensors(
        name=f"{target}/{node}",
        qh=qh, kh=kh, vh=vh, bias_bf16=bias, km_b=km_b, seq_valid=seq_valid, scale=scale,
        ref_out=ref_out, kept_stat=kept_stat, null_bias=null_bias, null_qk=null_qk, null_v=null_v,
        rows_per_step=rows_per_step, z_sym=z_sym, cross_orient_sym=cross_orient,
    )
    res["capture_record"] = {
        "batch_sha256": rec.get("batch_sha256", ""),
        "tokens": rec.get("tokens"),
        "bucket": rec.get("run_bucket"),
        "acc_source": acc_source,
    }
    return res, out_b_cpu


@torch.no_grad()
def evaluate_cached_trimul_xray(
    cache_dir: Path,
    target: str,
    orientation: str,
    w,
    device: torch.device,
    *,
    sample_rows: int = 64,
    c_chunk: int = 16,
) -> dict:
    """Load real AF3 layer-36 capture and run H1 + H2 + H4 TriMul X-Ray evaluation."""
    cap_path = cache_dir / f"{target}_starting_nat1.pt"
    if not cap_path.exists():
        raise FileNotFoundError(f"missing capture cache {cap_path}")
    blob = torch.load(cap_path, map_location="cpu", weights_only=False)
    rec = blob["record"]
    act_cpu = blob["act_orig"]
    pair_mask = blob["pair_mask"].to(device=device, dtype=torch.bool)
    del blob

    n, _, c = act_cpu.shape
    outgoing = orientation == "outgoing"
    seq_valid = pair_mask.any(dim=1)
    valid_rows = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    step = max(1, len(valid_rows) // sample_rows)
    chosen = valid_rows[::step][:sample_rows]
    band = len(chosen)

    glu_w = torch.stack([w.w_gate.float(), w.w_projection.float()], dim=1)
    ln_s, ln_o = w.ln_scale.float(), w.ln_offset.float()
    w_gat = w.w_gating.float()

    right_src = torch.empty((c, n, n), device=device, dtype=torch.bfloat16)
    left_f32 = torch.empty((c, band, n), device=device, dtype=torch.float32)
    other_cpu = torch.empty((c, n, n), device="cpu", dtype=torch.bfloat16) if outgoing else None

    x_chosen = layer_norm(act_cpu[chosen.cpu()].to(device=device, dtype=torch.float32), ln_s, ln_o,
                          eps=LAYER_NORM_EPS, fast_variance=True)
    gate_sig = torch.sigmoid(linear(x_chosen, w_gat))
    if outgoing:
        p_ch = gated_linear_unit(x_chosen, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[chosen][None].float()
        left_f32.copy_(p_ch[0::2])
        del p_ch
    del x_chosen

    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device=device, dtype=torch.float32)
        xc = layer_norm(chunk, ln_s, ln_o, eps=LAYER_NORM_EPS, fast_variance=True)
        pc = gated_linear_unit(xc, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[r0:r1][None].float()
        if outgoing:
            right_src[:, r0:r1, :].copy_(pc[1::2].to(torch.bfloat16))
            if other_cpu is not None:
                other_cpu[:, r0:r1, :].copy_(pc[0::2].to(device="cpu", dtype=torch.bfloat16))
        else:
            left_f32[:, :, r0:r1].copy_(pc[1::2][:, :, chosen].transpose(1, 2))
            right_src[:, :, r0:r1].copy_(pc[0::2].transpose(1, 2).to(torch.bfloat16))
        del chunk, xc, pc
    del act_cpu

    sym_stats = None
    if outgoing and other_cpu is not None:
        sym_stats = {
            "a": symmetry_stats_2d(other_cpu, valid_rows, channels_last=False, chunk_ch=8, device=device),
            "b": symmetry_stats_2d(right_src, valid_rows, channels_last=False, chunk_ch=8, device=device),
            "cross_a_vs_b": cross_pair_cosine(other_cpu, right_src, valid_rows, chunk_ch=8, device=device),
        }
        del other_cpu

    res = evaluate_trimul_xray_tensors(
        name=f"{target}/{orientation}",
        left_f32=left_f32,
        right_src=right_src,
        gate_sig=gate_sig,
        w=w,
        seq_valid=seq_valid,
        chosen=chosen,
        c_chunk=c_chunk,
        sym_stats=sym_stats,
    )
    res["capture_record"] = {
        "batch_sha256": rec.get("batch_sha256", ""),
        "tokens": rec.get("tokens"),
        "bucket": rec.get("run_bucket"),
    }
    return res


def run_dry_probe() -> dict:
    """Synthetic N=64 CPU self-check exercising H1, H2, and H4 without external weights."""
    from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

    g = torch.Generator().manual_seed(42)
    band, heads, n, valid_n, c, dim = 8, 4, 64, 56, 16, 32
    scale = dim ** -0.5
    q = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    k = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    v = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    # Mostly symmetric shifted bias + weak antisymmetric component
    b_raw = torch.randn((heads, n, n), generator=g) * 0.4
    bias = (0.5 * (b_raw + b_raw.transpose(-1, -2)) + 0.05 * (b_raw - b_raw.transpose(-1, -2)) - 6.0).bfloat16()
    seq_valid = torch.arange(n) < valid_n
    km_b = seq_valid[None].expand(band, n).clone()
    ref_out, kept_stat, null_bias, null_qk, null_v = _compute_nulls_and_ref(
        q, k, v, bias, km_b, scale, rows_per_step=4
    )
    triattn_res = evaluate_triattn_xray_tensors(
        name="dry_triattn_n64",
        qh=q, kh=k, vh=v, bias_bf16=bias, km_b=km_b, seq_valid=seq_valid, scale=scale,
        ref_out=ref_out, kept_stat=kept_stat, null_bias=null_bias, null_qk=null_qk, null_v=null_v,
        rows_per_step=4,
    )

    wtm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c), ln_offset=torch.zeros(c),
        w_projection=torch.randn((c, 2 * c), generator=g) * 0.2,
        w_gate=torch.randn((c, 2 * c), generator=g) * 0.2,
        center_scale=torch.ones(c), center_offset=torch.zeros(c),
        w_output=torch.randn((c, c), generator=g) * 0.2,
        w_gating=torch.randn((c, c), generator=g) * 0.2,
    )
    chosen = torch.arange(0, valid_n, max(1, valid_n // 8))[:8]
    # Sparse K-axis TriMul operands (exact 2:4 sparse outside diag32 to verify H2 flow)
    left_tm = torch.randn((c, len(chosen), n), generator=g)
    right_tm = torch.randn((c, n, n), generator=g).bfloat16()
    gate_sig = torch.sigmoid(torch.randn((len(chosen), n, c), generator=g))
    trimul_res = evaluate_trimul_xray_tensors(
        name="dry_trimul_n64",
        left_f32=left_tm, right_src=right_tm, gate_sig=gate_sig, w=wtm,
        seq_valid=seq_valid, chosen=chosen, c_chunk=8,
    )
    return {"triattn": triattn_res, "trimul": trimul_res}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/fuse4_data/tae/run/sm90_mp_capture_cache"))
    p.add_argument("--weights", type=Path,
                   default=Path(os.environ.get("STREAMFOLD_AF3_WEIGHTS",
                                               "/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst")))
    p.add_argument("--layer", type=int, default=36)
    p.add_argument("--targets", nargs="+", default=["L1", "9RVY", "9GK2"])
    p.add_argument("--nodes", nargs="+", default=["starting", "ending"])
    p.add_argument("--orientations", nargs="+", default=["outgoing", "incoming"], choices=["outgoing", "incoming"])
    p.add_argument("--sample-rows", type=int, default=32)
    p.add_argument("--trimul-rows", type=int, default=64)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--unclean", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sha, dirty = _repo_clean_state()
    if dirty and not args.unclean and not args.dry_run:
        print(f"REFUSED: dirty tracked checkout at {sha}; commit first or pass --unclean", file=sys.stderr)
        return 1
    dev_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device("cpu" if args.dry_run else dev_name)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "gate": "gate44-probe1-triop-xray",
        "level": "Level-2 discovery (H1 mantissa/exp, H2 N:M sparsity, H4 2D symmetry)",
        "commit": sha,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "triattn_cells": [],
        "trimul_cells": [],
    }
    if args.dry_run:
        t0 = time.perf_counter()
        report["dry_cell"] = run_dry_probe()
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[dry-run OK] elapsed={report['elapsed_s']}s -> {args.out}")
        return 0

    for target in args.targets:
        b_start_cpu = None
        for node in args.nodes:
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            cell, b_out = evaluate_cached_triattn_xray(
                args.cache_dir, target, node, device, sample_rows=args.sample_rows, prev_b_start_cpu=b_start_cpu
            )
            if node == "starting":
                b_start_cpu = b_out
            cell["elapsed_s"] = round(time.perf_counter() - t0, 2)
            if device.type == "cuda":
                cell["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                cell["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
            report["triattn_cells"].append(cell)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            qk = cell["h1_qk_arms"]
            bsym = cell["h4_symmetry"]["bias"]
            print(
                f"[TriAttn {target}/{node}] {cell['elapsed_s']}s peak={cell.get('peak_allocated_gib')}GiB | "
                f"QK mxint6={qk['mxint6_1x32']['worst_ratio']}x mxfp8={qk['mxfp8_e4m3_1x32']['worst_ratio']}x "
                f"mxfp6_e2m3={qk['mxfp6_e2m3_1x32']['worst_ratio']}x | "
                f"B_sym={bsym['sym_energy_share']} (far32={bsym['far32_sym_share']})",
                flush=True,
            )
        del b_start_cpu

    if args.weights.exists():
        w_by_ori = _load_trimul_weights(args.weights, args.layer, device)
        for target in args.targets:
            for ori in args.orientations:
                t0 = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                tcell = evaluate_cached_trimul_xray(
                    args.cache_dir, target, ori, w_by_ori[ori], device,
                    sample_rows=args.trimul_rows, c_chunk=args.c_chunk,
                )
                tcell["elapsed_s"] = round(time.perf_counter() - t0, 2)
                if device.type == "cuda":
                    tcell["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                    tcell["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
                report["trimul_cells"].append(tcell)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                nm = tcell["h2_nm_arms"]
                print(
                    f"[TriMul {target}/{ori}] {tcell['elapsed_s']}s peak={tcell.get('peak_allocated_gib')}GiB | "
                    f"2:4(R)={nm['nm_2_4_right__bf16']['block_vs_null']['worst_ratio']}x "
                    f"2:4+d32(R)={nm['nm_2_4_keep_diag32_right__bf16']['block_vs_null']['worst_ratio']}x "
                    f"mxint6={tcell['h1_trimul_arms']['mxint6_1x32']['block_vs_null']['worst_ratio']}x",
                    flush=True,
                )
    else:
        print(f"WARN: AF3 weights not found at {args.weights}; skipped TriMul", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
