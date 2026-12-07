"""Gate 60 Level-2 discovery probe: Selective mantissa-split NVFP4 TriMul and bias key compaction TriAttn.

Evaluates on real Pairformer trunk captures of AlphaFold 3 (48 blocks) and Boltz-2 (64 blocks) without editing src/:
  - Part A (TriMul): Tests a*b = a_hi*b_hi + a_hi*b_lo|_S + a_lo*b_hi|_S using NVFP4 1x16 E2M1 bases and NVFP4/INT8
    mantissa residuals across dense (2-term/3-term), diag32, per-channel k-column, diag32+k-column, and element-wise
    selectors under exact FP32 reference and 3-seed BF16-ULP nulls (Rule 7).
  - Part B (TriAttn): Scans exact signed bias distributions and dead-key fractions across all 48 AF3 + 64 Boltz-2
    blocks (starting & ending) under token-granularity compaction (B_q in {1, 16, 32, 64}) vs 2D 64x64 tiles, measures
    single-layer Rule B / Rule 7 attention error, and checks whether stripping dead keys rescues MXFP8 / INT4 bias.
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
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.attention_input_error import (  # noqa: E402
    E4M3_MAX,
    RULE_7_BAR,
    RULE_B_BAR,
    e4m3,
)
from benchmarks.accuracy.attention_input_error import (  # noqa: E402
    summary as error_summary,
)
from benchmarks.accuracy.operation_error import per_vector_errors  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE, FLOAT32_MIN  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

E2M1_MAX = 6.0
GIB = float(2**30)
CHUNK_MAX_ELEMS = 33_554_432
SUPPORTED_MODELS = ("af3", "boltz2")
DEFAULT_BQ_LIST = (1, 16, 32, 64)
DEFAULT_DELTAS = (10.0, 12.0, 16.0, 20.0, 24.0, 30.0)


class _StopAfterPairformer(Exception):
    """Raised cleanly after the trunk pairformer stack finishes."""


def _sampled_blocks(n_blocks: int) -> frozenset[int]:
    if n_blocks <= 5:
        return frozenset(range(n_blocks))
    return frozenset({0, n_blocks // 4, n_blocks // 2, (3 * n_blocks) // 4, n_blocks - 1})


# ------------------------------------------------------------------ Quantizers & ULP Nulls


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to nearest finite OCP FP4 E2M1 value (``±{0, 0.5, 1, 1.5, 2, 3, 4, 6}``)."""
    xf = x.float()
    ax = xf.abs()
    q = torch.full_like(ax, 6.0)
    q = torch.where(ax <= 5.0, torch.full_like(ax, 4.0), q)
    q = torch.where(ax < 3.5, torch.full_like(ax, 3.0), q)
    q = torch.where(ax <= 2.5, torch.full_like(ax, 2.0), q)
    q = torch.where(ax < 1.75, torch.full_like(ax, 1.5), q)
    q = torch.where(ax <= 1.25, torch.full_like(ax, 1.0), q)
    q = torch.where(ax < 0.75, torch.full_like(ax, 0.5), q)
    q = torch.where(ax <= 0.25, torch.zeros_like(ax), q)
    return torch.where(xf < 0, -q, q).to(x.dtype)


def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to finite FP8 E4M3FN saturated at ``±448``."""
    xf = x.float().clamp(-E4M3_MAX, E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return xf.to(torch.float8_e4m3fn).to(x.dtype)
        except (RuntimeError, TypeError):
            pass
    return e4m3(xf).to(x.dtype)


def _group_last(x: torch.Tensor, group_size: int, valid: torch.Tensor | None):
    n = x.shape[-1]
    pad = (-n) % group_size
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    grp = xf.unflatten(-1, (-1, group_size))
    if valid is None:
        mask = torch.ones_like(xf, dtype=torch.bool)
        if pad:
            mask[..., n:] = False
        return grp, mask.unflatten(-1, (-1, group_size)), n
    vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x)
    if pad:
        vm = F.pad(vm, (0, pad), value=False)
    return grp, vm.unflatten(-1, (-1, group_size)), n


def _ungroup_last(grp: torch.Tensor, orig_n: int, dtype: torch.dtype) -> torch.Tensor:
    return grp.flatten(-2)[..., :orig_n].to(dtype)


def _apply_grouped_last(x: torch.Tensor, group_size: int, valid: torch.Tensor | None, encode_fn) -> torch.Tensor:
    if x.numel() <= CHUNK_MAX_ELEMS or x.ndim < 2:
        grp, mask_g, n = _group_last(x, group_size, valid)
        return _ungroup_last(encode_fn(grp, mask_g), n, x.dtype)
    out = torch.empty_like(x)
    slice_dim = 1 if x.shape[1] > 1 else 0
    step = max(1, CHUNK_MAX_ELEMS // max(1, x.numel() // x.shape[slice_dim]))
    v_exp = valid.expand_as(x) if (valid is not None and valid.shape != x.shape) else valid
    for i0 in range(0, x.shape[slice_dim], step):
        slc = [slice(None)] * x.ndim
        slc[slice_dim] = slice(i0, min(x.shape[slice_dim], i0 + step))
        v_slc = v_exp[tuple(slc)] if v_exp is not None else None
        grp, mask_g, n = _group_last(x[tuple(slc)], group_size, v_slc)
        out[tuple(slc)] = _ungroup_last(encode_fn(grp, mask_g), n, x.dtype)
    return out


def quant_nvfp4(x: torch.Tensor, group_size: int = 16, valid: torch.Tensor | None = None) -> torch.Tensor:
    """NVIDIA NVFP4: FP4 E2M1 + E4M3FN local scale per 16 elements + global FP32 tensor scale."""
    if valid is None:
        g_amax = float(x.abs().amax().item()) if x.numel() else 0.0
    else:
        v_exp = valid.expand_as(x)
        if x.numel() <= CHUNK_MAX_ELEMS:
            clean = x[v_exp]
            g_amax = float(clean.abs().amax().item()) if clean.numel() else 0.0
        else:
            g_amax = 0.0
            for h in range(x.shape[0]):
                vh = v_exp[h]
                if bool(vh.any()):
                    g_amax = max(g_amax, float(x[h][vh].abs().amax().item()))
    if g_amax == 0.0:
        return torch.where(valid.expand_as(x), torch.zeros_like(x), x) if valid is not None else torch.zeros_like(x)
    g_scale = max(g_amax / (E2M1_MAX * E4M3_MAX), 1e-30)

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        s_ideal = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
        s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(2.0**-9)
        s_eff = torch.where(amax > 0, s_e4m3 * g_scale, torch.ones_like(amax))
        dec = round_e2m1(clean / s_eff) * s_eff
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_mxfp8(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """OCP MXFP8: E4M3FN values + UE8M0 power-of-two scale per ``group_size`` elements."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        raw = (amax / E4M3_MAX).clamp_min(2.0**-127)
        exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
        scale = torch.where(amax > 0, torch.pow(2.0, exp), torch.ones_like(amax))
        dec = _round_e4m3(clean / scale) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_int8_sym(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Symmetric INT8 ([-127, 127]) with FP32 scale per ``group_size`` elements along last axis."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
        dec = torch.clamp(torch.round(clean / scale), -127.0, 127.0) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_uint4_max_anchored(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Max-anchored unsigned 4-bit (16 levels, ``hi - code * step``) along last axis over valid entries."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        has_v = mask_g.any(dim=-1, keepdim=True)
        hi = torch.where(mask_g, grp, torch.full_like(grp, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(mask_g, grp, torch.full_like(grp, float("inf"))).amin(dim=-1, keepdim=True)
        hi = torch.where(has_v, hi, torch.zeros_like(hi))
        lo = torch.where(has_v, lo, torch.zeros_like(lo))
        step = ((hi - lo) / 15.0).clamp_min(1e-30)
        codes = torch.clamp(torch.round((hi - grp) / step), 0.0, 15.0)
        dec = hi - codes * step
        return torch.where(mask_g, dec, grp)

    return _apply_grouped_last(x, group_size, valid, _enc)


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    e = torch.frexp(xf.abs().clamp_min(1e-30)).exponent
    return torch.where(xf == 0, torch.zeros_like(xf), torch.ldexp(torch.ones_like(xf), e - 8))


def _bf16_ulp_noise(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    u = torch.rand(x.shape, generator=gen, device=x.device, dtype=torch.float32) - 0.5
    return x.float() + u * _bf16_ulp(x)


def _null_mean(seed_stats: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = ("median", "p99", "p999", "worst", "mean")
    return {k: float(sum(s[k] for s in seed_stats) / len(seed_stats)) for k in keys}


def _ratio_record(err: torch.Tensor, null_mean: dict[str, float]) -> dict[str, Any]:
    s = error_summary(err)
    med_r = s["median"] / max(null_mean["median"], 1e-12)
    p99_r = s["p99"] / max(null_mean["p99"], 1e-12)
    p999_r = s["p999"] / max(null_mean["p999"], 1e-12)
    worst_r = s["worst"] / max(null_mean["worst"], 1e-12)
    return {
        "median": round(s["median"], 6),
        "p99": round(s["p99"], 6),
        "p999": round(s["p999"], 6),
        "worst": round(s["worst"], 6),
        "median_ratio": round(med_r, 3),
        "p99_ratio": round(p99_r, 3),
        "p999_ratio": round(p999_r, 3),
        "worst_ratio": round(worst_r, 3),
        "pass_ruleB": bool(med_r <= RULE_B_BAR and p999_r <= RULE_B_BAR),
        "pass_rule7": bool(med_r <= RULE_7_BAR and worst_r <= RULE_7_BAR),
    }


def _kurtosis(x: torch.Tensor) -> float:
    xf = x.float().reshape(-1)
    if xf.numel() > 2_000_000:
        step = max(1, xf.numel() // 2_000_000)
        xf = xf[::step]
    mu = xf.mean()
    diff = xf - mu
    var = (diff * diff).mean().clamp_min(1e-12)
    return round(float(((diff**4).mean() / (var * var)).item()), 2)


def _select_top_mask(score: torch.Tensor, keep_frac: float, dim: int = -1) -> torch.Tensor:
    """Exact deterministic boolean mask keeping top ``keep_frac`` fraction along ``dim``."""
    n = score.shape[dim]
    if keep_frac <= 0.0:
        return torch.zeros_like(score, dtype=torch.bool)
    if keep_frac >= 1.0:
        return torch.ones_like(score, dtype=torch.bool)
    k = max(1, min(n, int(round(keep_frac * n))))
    idx = torch.topk(score.float(), k, dim=dim, largest=True, sorted=False).indices
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask.scatter_(dim, idx, True)
    return mask


# ------------------------------------------------------------------ Part A: TriMul Selective Mantissa Split


def _trimul_epilogue(
    raw: torch.Tensor,
    x_rows: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    fast_variance: bool,
) -> torch.Tensor:
    """Exact FP32 epilogue matching ``reference_triangle_multiplication`` on ``[C, R, N_v]``."""
    out = raw.movedim(0, -1)
    normed = layer_norm(out, w.center_scale.float(), w.center_offset.float(), fast_variance=fast_variance)
    return linear(normed, w.w_output.float()) * torch.sigmoid(linear(x_rows.float(), w.w_gating.float()))


def _project_trimul_slices(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    valid_idx: torch.Tensor,
    row_idx: torch.Tensor,
    *,
    outgoing: bool,
    fast_variance: bool,
    row_chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project sampled left rows, full right operand, row-sliced LN features, and FP32 raw reference contraction."""
    valid_idx = valid_idx.contiguous()
    row_idx = row_idx.contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = int(row_idx.numel())
    c = act.shape[-1]
    glu = torch.stack([w.w_gate, w.w_projection], dim=1)
    act_v = act[valid_idx][:, valid_idx]
    mask_v = pair_mask[valid_idx][:, valid_idx].to(dtype=act.dtype)

    x_rows = layer_norm(act[row_idx][:, valid_idx], w.ln_scale, w.ln_offset, fast_variance=fast_variance)
    row_pos_v = torch.searchsorted(valid_idx, row_idx)
    p_rows = gated_linear_unit(x_rows, glu, "sigmoid") * mask_v[row_pos_v, :][..., None]
    p_rows = p_rows.permute(2, 0, 1).reshape(c, 2, r_cnt, n_v)

    right_all = torch.empty((c, n_v, n_v), device=act.device, dtype=act.dtype)
    if outgoing:
        # outgoing: out[c, i, j] = sum_k a[c, i, k] * b[c, j, k]
        left_all = p_rows[:, 0].contiguous()
        for j0 in range(0, n_v, row_chunk):
            j1 = min(j0 + row_chunk, n_v)
            xj = layer_norm(act_v[j0:j1], w.ln_scale, w.ln_offset, fast_variance=fast_variance)
            pj = (gated_linear_unit(xj, glu, "sigmoid") * mask_v[j0:j1, :, None]).permute(2, 0, 1)
            pj = pj.reshape(c, 2, j1 - j0, n_v)
            right_all[:, j0:j1, :] = pj[:, 1]
    else:
        # incoming: out[c, i, j] = sum_k a[c, k, j] * b[c, k, i] -> left[c, i_row, k]=b, right[c, j, k]=a
        act_cols = act[valid_idx][:, row_idx].transpose(0, 1)  # [R, N_v, C_in] matching [k, i]
        x_cols = layer_norm(act_cols, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        mask_cols = pair_mask[valid_idx][:, row_idx].transpose(0, 1).to(dtype=act.dtype)
        p_cols = (gated_linear_unit(x_cols, glu, "sigmoid") * mask_cols[..., None]).permute(2, 0, 1)
        p_cols = p_cols.reshape(c, 2, r_cnt, n_v)
        left_all = p_cols[:, 1].contiguous()
        for k0 in range(0, n_v, row_chunk):
            k1 = min(k0 + row_chunk, n_v)
            xk = layer_norm(act_v[k0:k1], w.ln_scale, w.ln_offset, fast_variance=fast_variance)
            pk = (gated_linear_unit(xk, glu, "sigmoid") * mask_v[k0:k1, :, None]).permute(2, 0, 1)
            pk = pk.reshape(c, 2, k1 - k0, n_v)
            right_all[:, :, k0:k1] = pk[:, 0].transpose(1, 2)

    return left_all, right_all, x_rows, mask_v


def evaluate_trimul_mantissa_split(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    sample_rows: int = 64,
    c_chunk: int = 32,
    diag_half_width: int = 32,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate selective mantissa-split NVFP4 on one real TriMul activation + weight snapshot."""
    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    left_all, right_all, x_rows, _ = _project_trimul_slices(
        act, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance
    )
    c = left_all.shape[0]
    row_orig_pos = torch.searchsorted(valid_idx, row_idx)

    # Diagonal masks in [1, R, N_v] and [1, N_v, N_v] over valid token coordinate space
    k_pos = torch.arange(n_v, device=act.device)
    diag_l = ((row_orig_pos[:, None] - k_pos[None, :]).abs() <= diag_half_width)[None, :, :]
    diag_r = ((k_pos[:, None] - k_pos[None, :]).abs() <= diag_half_width)[None, :, :]

    arm_names = (
        "nvfp4_only",
        "nvfp4_diag32_bf16",
        "int8_1x32",
        "msplit_nvfp4_dense_2t",
        "msplit_nvfp4_dense_3t",
        "msplit_nvfp4_diag32",
        "msplit_nvfp4_kcol_10",
        "msplit_nvfp4_kcol_15",
        "msplit_nvfp4_kcol_20",
        "msplit_nvfp4_kcol_30",
        "msplit_nvfp4_diag32_plus_kcol_10",
        "msplit_nvfp4_elem_05",
        "msplit_nvfp4_elem_10",
        "msplit_nvfp4_elem_20",
        "msplit_int8_kcol_15",
        "msplit_int8_elem_10",
    )

    raw_ref = torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32)
    raw_nulls = [torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for _ in range(3)]
    raw_arms = {name: torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for name in arm_names}

    res_frac_sums: dict[str, list[float]] = {name: [] for name in arm_names}
    kurt_vals: list[float] = []
    frac_001: list[float] = []
    frac_01: list[float] = []
    diag_energy_num = 0.0
    diag_energy_den = 0.0

    for c0 in range(0, c, c_chunk):
        c1 = min(c0 + c_chunk, c)
        lc = left_all[c0:c1].float()
        rc = right_all[c0:c1].float()
        base_mm = torch.bmm(lc, rc.transpose(1, 2))
        raw_ref[c0:c1] = base_mm

        for s_idx in range(3):
            gen = torch.Generator(device=act.device).manual_seed(seed * 1009 + c0 * 17 + s_idx)
            raw_nulls[s_idx][c0:c1] = torch.bmm(_bf16_ulp_noise(lc, gen), _bf16_ulp_noise(rc, gen).transpose(1, 2))

        if c0 == 0:
            kurt_vals.append(_kurtosis(rc))
            ar = rc.abs()
            frac_001.append(float((ar < 0.01).float().mean().item()))
            frac_01.append(float((ar < 0.1).float().mean().item()))
        diag_energy_num += float((rc.square() * diag_r.float()).sum().item())
        diag_energy_den += float(rc.square().sum().clamp_min(1e-12).item())

        l_hi = quant_nvfp4(lc).float()
        r_hi = quant_nvfp4(rc).float()
        l_lo4 = quant_nvfp4(lc - l_hi).float()
        r_lo4 = quant_nvfp4(rc - r_hi).float()
        l_lo8 = quant_int8_sym(lc - l_hi).float()
        r_lo8 = quant_int8_sym(rc - r_hi).float()

        p_hi_hi = torch.bmm(l_hi, r_hi.transpose(1, 2))
        raw_arms["nvfp4_only"][c0:c1] = p_hi_hi

        l_d32_bf16 = torch.where(diag_l, lc, l_hi)
        r_d32_bf16 = torch.where(diag_r, rc, r_hi)
        raw_arms["nvfp4_diag32_bf16"][c0:c1] = torch.bmm(l_d32_bf16, r_d32_bf16.transpose(1, 2))

        raw_arms["int8_1x32"][c0:c1] = torch.bmm(
            quant_int8_sym(lc).float(), quant_int8_sym(rc).float().transpose(1, 2)
        )

        raw_arms["msplit_nvfp4_dense_2t"][c0:c1] = (
            p_hi_hi + torch.bmm(l_hi, r_lo4.transpose(1, 2)) + torch.bmm(l_lo4, r_hi.transpose(1, 2))
        )
        raw_arms["msplit_nvfp4_dense_3t"][c0:c1] = torch.bmm(l_hi + l_lo4, (r_hi + r_lo4).transpose(1, 2))

        raw_arms["msplit_nvfp4_diag32"][c0:c1] = (
            p_hi_hi
            + torch.bmm(l_hi, (r_lo4 * diag_r.float()).transpose(1, 2))
            + torch.bmm(l_lo4 * diag_l.float(), r_hi.transpose(1, 2))
        )
        diag_f = float(diag_r.float().mean().item())
        res_frac_sums["nvfp4_diag32_bf16"].append(diag_f)
        res_frac_sums["msplit_nvfp4_diag32"].append(diag_f)
        res_frac_sums["msplit_nvfp4_dense_2t"].append(1.0)
        res_frac_sums["msplit_nvfp4_dense_3t"].append(1.0)
        res_frac_sums["nvfp4_only"].append(0.0)
        res_frac_sums["int8_1x32"].append(0.0)

        # Online-computable k-column importance score: ||a[:, :, k]||_2 * ||b[:, :, k]||_2 per channel
        col_score = lc.norm(dim=1) * rc.norm(dim=1)  # [c_sub, N_v]
        for pct, name in ((0.10, "msplit_nvfp4_kcol_10"), (0.15, "msplit_nvfp4_kcol_15"),
                          (0.20, "msplit_nvfp4_kcol_20"), (0.30, "msplit_nvfp4_kcol_30")):
            kmask = _select_top_mask(col_score, pct, dim=-1)[:, None, :]
            raw_arms[name][c0:c1] = (
                p_hi_hi
                + torch.bmm(l_hi, (r_lo4 * kmask.float()).transpose(1, 2))
                + torch.bmm(l_lo4 * kmask.float(), r_hi.transpose(1, 2))
            )
            res_frac_sums[name].append(float(kmask.float().mean().item()))

        kmask10 = _select_top_mask(col_score, 0.10, dim=-1)[:, None, :]
        um_l = diag_l | kmask10
        um_r = diag_r | kmask10
        raw_arms["msplit_nvfp4_diag32_plus_kcol_10"][c0:c1] = (
            p_hi_hi
            + torch.bmm(l_hi, (r_lo4 * um_r.float()).transpose(1, 2))
            + torch.bmm(l_lo4 * um_l.float(), r_hi.transpose(1, 2))
        )
        res_frac_sums["msplit_nvfp4_diag32_plus_kcol_10"].append(float(um_r.float().mean().item()))

        kmask15 = _select_top_mask(col_score, 0.15, dim=-1)[:, None, :]
        raw_arms["msplit_int8_kcol_15"][c0:c1] = (
            p_hi_hi
            + torch.bmm(l_hi, (r_lo8 * kmask15.float()).transpose(1, 2))
            + torch.bmm(l_lo8 * kmask15.float(), r_hi.transpose(1, 2))
        )
        res_frac_sums["msplit_int8_kcol_15"].append(float(kmask15.float().mean().item()))

        # Element-wise top-p% salient residual magnitude per channel
        l_flat_m = l_lo4.abs().flatten(1)
        r_flat_m = r_lo4.abs().flatten(1)
        for pct, name in ((0.05, "msplit_nvfp4_elem_05"), (0.10, "msplit_nvfp4_elem_10"),
                          (0.20, "msplit_nvfp4_elem_20")):
            el = _select_top_mask(l_flat_m, pct, dim=-1).view_as(l_lo4).float()
            er = _select_top_mask(r_flat_m, pct, dim=-1).view_as(r_lo4).float()
            raw_arms[name][c0:c1] = (
                p_hi_hi + torch.bmm(l_hi, (r_lo4 * er).transpose(1, 2)) + torch.bmm(l_lo4 * el, r_hi.transpose(1, 2))
            )
            res_frac_sums[name].append(float(er.mean().item()))

        el10_8 = _select_top_mask(l_lo8.abs().flatten(1), 0.10, dim=-1).view_as(l_lo8).float()
        er10_8 = _select_top_mask(r_lo8.abs().flatten(1), 0.10, dim=-1).view_as(r_lo8).float()
        raw_arms["msplit_int8_elem_10"][c0:c1] = (
            p_hi_hi + torch.bmm(l_hi, (r_lo8 * er10_8).transpose(1, 2)) + torch.bmm(l_lo8 * el10_8, r_hi.transpose(1, 2))
        )
        res_frac_sums["msplit_int8_elem_10"].append(float(er10_8.mean().item()))

    # Vector errors over [R, N_v, C]
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    raw_ref_rnc = raw_ref.movedim(0, -1).contiguous()
    blk_ref = _trimul_epilogue(raw_ref, x_rows, w, fast_variance=fast_variance)

    raw_null_stats = [error_summary(per_vector_errors(rn.movedim(0, -1), raw_ref_rnc, valid_vec)) for rn in raw_nulls]
    blk_null_stats = [
        error_summary(per_vector_errors(_trimul_epilogue(rn, x_rows, w, fast_variance=fast_variance), blk_ref, valid_vec))
        for rn in raw_nulls
    ]
    null_raw = _null_mean(raw_null_stats)
    null_blk = _null_mean(blk_null_stats)

    arm_results: dict[str, Any] = {}
    for name in arm_names:
        arm_raw = raw_arms[name]
        raw_err = per_vector_errors(arm_raw.movedim(0, -1), raw_ref_rnc, valid_vec)
        blk_out = _trimul_epilogue(arm_raw, x_rows, w, fast_variance=fast_variance)
        blk_err = per_vector_errors(blk_out, blk_ref, valid_vec)
        arm_results[name] = {
            "res_frac": round(float(statistics.fmean(res_frac_sums[name])), 4),
            "raw_vs_null": _ratio_record(raw_err, null_raw),
            "block_vs_null": _ratio_record(blk_err, null_blk),
        }

    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "channels": c,
        "outgoing": bool(outgoing),
        "anatomy": {
            "kurtosis": kurt_vals[0] if kurt_vals else 0.0,
            "frac_abs_lt_001": round(frac_001[0], 4) if frac_001 else 0.0,
            "frac_abs_lt_01": round(frac_01[0], 4) if frac_01 else 0.0,
            "diag32_l2_energy_frac": round(diag_energy_num / max(diag_energy_den, 1e-12), 4),
        },
        "null_raw_mean": {k: round(v, 7) for k, v in null_raw.items()},
        "null_block_mean": {k: round(v, 7) for k, v in null_blk.items()},
        "arms": arm_results,
    }


# ------------------------------------------------------------------ Part B: TriAttn Negative-Outlier Bias Compaction


def _subsample_for_quantiles(flat: torch.Tensor, max_elems: int = 2_000_000) -> torch.Tensor:
    if flat.numel() <= max_elems:
        return flat
    step = max(1, flat.numel() // max_elems)
    return flat[::step]


def scan_triattn_bias_anatomy(
    bias: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    bq_list: Sequence[int] = DEFAULT_BQ_LIST,
    deltas: Sequence[float] = DEFAULT_DELTAS,
) -> dict[str, Any]:
    """Scan signed bias quantiles and provable dead-key fractions across B_q and threshold ``delta``."""
    b_v = bias.float() if valid_mask is None else bias[:, valid_mask][:, :, valid_mask].float()
    h, n_v, _ = b_v.shape
    flat = _subsample_for_quantiles(b_v.reshape(-1)).sort().values
    m = flat.numel()

    def _q(p: float) -> float:
        idx = min(m - 1, max(0, int(round(p * (m - 1)))))
        return round(float(flat[idx].item()), 3)

    row_max = b_v.amax(dim=-1, keepdim=True)
    delta = b_v - row_max  # <= 0 everywhere

    dead_by_bq: dict[str, dict[str, float]] = {}
    for bq in bq_list:
        pad_q = (-n_v) % bq
        d_pad = F.pad(delta, (0, 0, 0, pad_q), value=float("-inf")) if pad_q else delta
        tile_max = d_pad.reshape(h, -1, bq, n_v).amax(dim=2)
        dead_by_bq[f"bq_{bq}"] = {
            f"d_{int(thr)}": round(float((tile_max < -float(thr)).float().mean().item()), 4)
            for thr in deltas
        }

    # Compare against 2D 64x64 block granularity (Gate 43 regime)
    pad_q = (-n_v) % 64
    pad_k = (-n_v) % 64
    d_2d = F.pad(delta, (0, pad_k, 0, pad_q), value=float("-inf")) if (pad_q or pad_k) else delta
    tile2d_max = d_2d.reshape(h, -1, 64, d_2d.shape[-1] // 64, 64).amax(dim=(2, 4))
    dead_2d_64x64 = {
        f"d_{int(thr)}": round(float((tile2d_max < -float(thr)).float().mean().item()), 4)
        for thr in deltas
    }

    return {
        "heads": h,
        "n_valid": n_v,
        "signed_quantiles": {
            "min": _q(0.0), "p01": _q(0.01), "p05": _q(0.05), "p10": _q(0.10),
            "p25": _q(0.25), "p50": _q(0.50), "p75": _q(0.75), "p90": _q(0.90),
            "p99": _q(0.99), "max": _q(1.0),
        },
        "frac_neg": round(float((b_v < 0.0).float().mean().item()), 4),
        "frac_lt_m15": round(float((b_v < -15.0).float().mean().item()), 4),
        "frac_lt_m30": round(float((b_v < -30.0).float().mean().item()), 4),
        "dead_key_frac_by_bq": dead_by_bq,
        "dead_2d_64x64_frac": dead_2d_64x64,
    }


def _compute_keep_mask_token(delta_hnn: torch.Tensor, bq: int, thr: float) -> torch.Tensor:
    """Boolean ``[H, N_v, N_v]`` mask keeping keys whose max ``delta`` over the ``B_q`` tile is ``>= -thr``."""
    h, n_v, _ = delta_hnn.shape
    pad_q = (-n_v) % bq
    d_pad = F.pad(delta_hnn, (0, 0, 0, pad_q), value=float("-inf")) if pad_q else delta_hnn
    tile_max = d_pad.reshape(h, -1, bq, n_v).amax(dim=2, keepdim=True)
    kept_pad = (tile_max >= -thr).expand(-1, -1, bq, -1).reshape(h, -1, n_v)
    return kept_pad[:, :n_v, :].contiguous()


def _compute_keep_mask_2d64(delta_hnn: torch.Tensor, thr: float) -> torch.Tensor:
    h, n_v, _ = delta_hnn.shape
    pad_q = (-n_v) % 64
    pad_k = (-n_v) % 64
    d_pad = F.pad(delta_hnn, (0, pad_k, 0, pad_q), value=float("-inf")) if (pad_q or pad_k) else delta_hnn
    nq, nk = d_pad.shape[1] // 64, d_pad.shape[2] // 64
    bmax = d_pad.reshape(h, nq, 64, nk, 64).amax(dim=(2, 4), keepdim=True)
    kept = (bmax >= -thr).expand(h, nq, 64, nk, 64).reshape(h, nq * 64, nk * 64)
    return kept[:, :n_v, :n_v].contiguous()


def _fp32_attn(
    q_sub: torch.Tensor,
    k_sub: torch.Tensor,
    v_sub: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_sub: torch.Tensor | None,
    *,
    mask_mode: str,
    keep_override: torch.Tensor | None = None,
    row_chunk: int = 8,
) -> torch.Tensor:
    """Exact FP32 attention over ``[R, H, N_v, D]`` in row mini-batches to cap VRAM below ~1.5 GiB."""
    r_cnt, h, n_v, d = q_sub.shape
    scale = d**-0.5
    out = torch.empty((r_cnt, h, n_v, d), device=q_sub.device, dtype=torch.float32)
    b_f32 = bias_eff.float()
    if keep_override is not None:
        b_f32 = b_f32.masked_fill(~keep_override, float("-inf"))
    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        logits = torch.einsum("bhqd,bhkd->bhqk", q_sub[r0:r1].float(), k_sub[r0:r1].float()) * scale + b_f32[None]
        if key_mask_sub is not None:
            km = key_mask_sub[r0:r1, None, None, :].bool()
            if mask_mode == "where":
                logits = logits.masked_fill(~km, FLOAT32_MIN)
            else:
                logits = logits - ADDITIVE_MASK_VALUE * (~km).float()
        weights = torch.softmax(logits, dim=-1)
        out[r0:r1] = torch.einsum("bhqk,bhkd->bhqd", weights, v_sub[r0:r1].float())
    return out


def evaluate_triattn_compaction(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    sample_rows: int = 32,
    seed: int = 1,
    bias_full: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate negative-outlier bias key compaction and post-compaction bias quantization."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads

    if bias_full is None:
        bias_full = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
        layer_norm_linear(
            act, w.norm_scale, w.norm_offset, w.pair_bias,
            out=bias_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
        )
    bias_eff = bias_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else bias_full

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    bias_v = bias_eff[:, valid_idx][:, :, valid_idx].contiguous()
    anatomy = scan_triattn_bias_anatomy(bias_v)

    # Project Q, K, V for sampled valid rows exactly like src/ops/triangle.py
    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    rows = act.transpose(0, 1)[row_idx][:, valid_idx] if transpose else act[row_idx][:, valid_idx]
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
    q_sub, k_sub, v_sub = proj.split(hd, dim=-1)
    q_sub = q_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    k_sub = k_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v_sub = v_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    ref_out = _fp32_attn(q_sub, k_sub, v_sub, bias_v, km_sub, mask_mode=mask_mode)
    # Match attention_input_error: vectors of [R, Q, H*D]
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    bias_null_stats = []
    all_null_stats = []
    for s_idx in range(3):
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + s_idx)
        nb = _fp32_attn(q_sub, k_sub, v_sub, _bf16_ulp_noise(bias_v, g_b), km_sub, mask_mode=mask_mode)
        nb_vec = nb.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd)
        bias_null_stats.append(error_summary(per_vector_errors(nb_vec, ref_vec, valid_vec)))

        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_sub, g_q), _bf16_ulp_noise(k_sub, g_k), _bf16_ulp_noise(v_sub, g_v),
            _bf16_ulp_noise(bias_v, g_b), km_sub, mask_mode=mask_mode,
        )
        na_vec = na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd)
        all_null_stats.append(error_summary(per_vector_errors(na_vec, ref_vec, valid_vec)))

    null_bias = _null_mean(bias_null_stats)
    null_all = _null_mean(all_null_stats)

    delta_v = bias_v.float() - bias_v.float().amax(dim=-1, keepdim=True)
    compact_arms: dict[str, Any] = {}
    specs = (
        ("tok_bq16_d12", 16, 12.0),
        ("tok_bq16_d16", 16, 16.0),
        ("tok_bq16_d20", 16, 20.0),
        ("tok_bq16_d24", 16, 24.0),
        ("tok_bq64_d16", 64, 16.0),
        ("tok_bq64_d20", 64, 20.0),
        ("tok_bq64_d24", 64, 24.0),
    )
    for name, bq, thr in specs:
        keep = _compute_keep_mask_token(delta_v, bq, thr)
        dead_frac = 1.0 - float(keep.float().mean().item())
        ao = _fp32_attn(q_sub, k_sub, v_sub, bias_v, km_sub, mask_mode=mask_mode, keep_override=keep)
        ao_vec = ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd)
        err = per_vector_errors(ao_vec, ref_vec, valid_vec)
        compact_arms[name] = {
            "dead_key_frac": round(dead_frac, 4),
            "vs_bias_null": _ratio_record(err, null_bias),
            "vs_all_null": _ratio_record(err, null_all),
        }

    keep_2d = _compute_keep_mask_2d64(delta_v, 20.0)
    ao_2d = _fp32_attn(q_sub, k_sub, v_sub, bias_v, km_sub, mask_mode=mask_mode, keep_override=keep_2d)
    err_2d = per_vector_errors(ao_2d.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
    compact_arms["tile2d_64x64_d20"] = {
        "dead_key_frac": round(1.0 - float(keep_2d.float().mean().item()), 4),
        "vs_bias_null": _ratio_record(err_2d, null_bias),
        "vs_all_null": _ratio_record(err_2d, null_all),
    }

    # Test bias quantization raw vs compacted (with and without softmax floor clamping at row_max - 20)
    keep_alive = _compute_keep_mask_token(delta_v, 16, 20.0)
    b_alive = torch.where(keep_alive, bias_v.float(), torch.zeros_like(bias_v.float()))
    row_max_v = bias_v.float().amax(dim=-1, keepdim=True)
    b_alive_clamped = torch.where(
        keep_alive, torch.maximum(bias_v.float(), row_max_v - 20.0), torch.zeros_like(bias_v.float())
    )
    bias_quant_arms: dict[str, Any] = {}
    for qname, qfn in (
        ("mxfp8_raw", lambda t: quant_mxfp8(t, 32)),
        ("mxfp8_compacted_bq16_d20", lambda t: quant_mxfp8(b_alive, 32, valid=keep_alive)),
        ("mxfp8_clamped_compacted_bq16_d20", lambda t: quant_mxfp8(b_alive_clamped, 32, valid=keep_alive)),
        ("uint4_peak_raw", lambda t: quant_uint4_max_anchored(t, 32)),
        ("uint4_peak_compacted_bq16_d20", lambda t: quant_uint4_max_anchored(b_alive, 32, valid=keep_alive)),
        (
            "uint4_peak_clamped_compacted_bq16_d20",
            lambda t: quant_uint4_max_anchored(b_alive_clamped, 32, valid=keep_alive),
        ),
    ):
        is_comp = "compacted" in qname
        qb = qfn(bias_v.float())
        ao = _fp32_attn(
            q_sub, k_sub, v_sub, qb, km_sub, mask_mode=mask_mode,
            keep_override=keep_alive if is_comp else None,
        )
        err = per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        bias_quant_arms[qname] = _ratio_record(err, null_bias)

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "anatomy": anatomy,
        "null_bias_mean": {k: round(v, 7) for k, v in null_bias.items()},
        "null_all_mean": {k: round(v, 7) for k, v in null_all.items()},
        "compaction_arms": compact_arms,
        "bias_quant_arms": bias_quant_arms,
    }


# ------------------------------------------------------------------ Real Trunk Capture Driver


@contextlib.contextmanager
def _patched_attrs(patches: list[tuple[Any, str, Any]]):
    saved = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in patches]
    for obj, attr, val in patches:
        setattr(obj, attr, val)
    try:
        yield
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)


def _query_gpu_stats(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu", "gpu_name": "cpu", "capability": []}
    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / GIB, 4),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / GIB, 4),
    }


def _aggregate_bias_anatomy(scans: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not scans:
        return {}
    out: dict[str, Any] = {
        "num_scans": len(scans),
        "mean_frac_neg": round(float(statistics.fmean(s["frac_neg"] for s in scans)), 4),
        "mean_frac_lt_m15": round(float(statistics.fmean(s["frac_lt_m15"] for s in scans)), 4),
        "mean_frac_lt_m30": round(float(statistics.fmean(s["frac_lt_m30"] for s in scans)), 4),
        "dead_key_frac_by_bq": {},
        "dead_2d_64x64_frac": {},
    }
    first = scans[0]
    for bq_key in first["dead_key_frac_by_bq"]:
        out["dead_key_frac_by_bq"][bq_key] = {
            thr_k: round(float(statistics.fmean(s["dead_key_frac_by_bq"][bq_key][thr_k] for s in scans)), 4)
            for thr_k in first["dead_key_frac_by_bq"][bq_key]
        }
    for thr_k in first["dead_2d_64x64_frac"]:
        out["dead_2d_64x64_frac"][thr_k] = round(
            float(statistics.fmean(s["dead_2d_64x64_frac"][thr_k] for s in scans)), 4
        )
    return out


def _aggregate_trimul_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    arm_names = list(cells[0]["arms"].keys())
    summary: dict[str, Any] = {}
    for name in arm_names:
        summary[name] = {
            "res_frac_mean": round(float(statistics.fmean(c["arms"][name]["res_frac"] for c in cells)), 4),
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells),
            "worst_ratio_median": round(
                float(statistics.median(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3
            ),
        }
    return summary


def _aggregate_triattn_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    comp_summary: dict[str, Any] = {}
    for name in cells[0]["compaction_arms"]:
        comp_summary[name] = {
            "dead_key_frac_mean": round(
                float(statistics.fmean(c["compaction_arms"][name]["dead_key_frac"] for c in cells)), 4
            ),
            "ruleB_bias_pass": sum(1 for c in cells if c["compaction_arms"][name]["vs_bias_null"]["pass_ruleB"]),
            "rule7_bias_pass": sum(1 for c in cells if c["compaction_arms"][name]["vs_bias_null"]["pass_rule7"]),
            "rule7_all_pass": sum(1 for c in cells if c["compaction_arms"][name]["vs_all_null"]["pass_rule7"]),
            "total": len(cells),
            "worst_vs_bias_max": max(c["compaction_arms"][name]["vs_bias_null"]["worst_ratio"] for c in cells),
        }
    bq_summary: dict[str, Any] = {}
    for name in cells[0]["bias_quant_arms"]:
        bq_summary[name] = {
            "ruleB_pass": sum(1 for c in cells if c["bias_quant_arms"][name]["pass_ruleB"]),
            "rule7_pass": sum(1 for c in cells if c["bias_quant_arms"][name]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["bias_quant_arms"][name]["worst_ratio"] for c in cells),
        }
    return {"compaction": comp_summary, "bias_quant": bq_summary}


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    trimul_rows: int = 64,
    triattn_rows: int = 32,
    c_chunk: int = 32,
    seed: int = 1,
) -> dict[str, Any]:
    """Run one resident pass through the trunk pairformer stack and probe all blocks cleanly."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    args_ns = argparse.Namespace(
        model=model_name, release="preview2", seed=seed, weights=weights_path,
        band_rows=64, trimul_band=256, backend=backend,
    )
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)

    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch in {case_dir}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

    orig_pf_stack = gpu.pairformer_stack
    orig_pf_iter = gpu._pairformer_iteration
    orig_trimul = gpu.triangle_multiplication
    orig_triattn = gpu.triangle_attention

    state = {
        "in_pf": False,
        "block_idx": -1,
        "n_blocks": 0,
        "sampled": frozenset(),
    }
    trimul_cells: list[dict[str, Any]] = []
    triattn_cells: list[dict[str, Any]] = []
    all_block_bias_scans: list[dict[str, Any]] = []

    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs):
        state["in_pf"] = True
        state["block_idx"] = -1
        state["n_blocks"] = len(blocks)
        state["sampled"] = _sampled_blocks(len(blocks))
        try:
            out = orig_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs)
            del out
        finally:
            state["in_pf"] = False
        raise _StopAfterPairformer()

    def wrapped_pf_iter(*args, **kwargs):
        if state["in_pf"]:
            state["block_idx"] += 1
        return orig_pf_iter(*args, **kwargs)

    def wrapped_trimul(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            cell = evaluate_trimul_mantissa_split(
                act, pair_mask, w, outgoing=outgoing,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                sample_rows=trimul_rows, c_chunk=c_chunk, seed=seed + state["block_idx"] * 2 + int(outgoing),
            )
            cell["block"] = state["block_idx"]
            trimul_cells.append(cell)
        return orig_trimul(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if state["in_pf"]:
            n = act.shape[0]
            bias = torch.empty((w.num_heads, n, n), device=act.device, dtype=act.dtype)
            layer_norm_linear(
                act, w.norm_scale, w.norm_offset, w.pair_bias,
                out=bias.permute(1, 2, 0),
                fast_variance=conventions.triangle_attention_fast_variance,
                backend="torch",
            )
            valid_tok = pair_mask.diagonal() > 0.5
            bias_eff = bias.transpose(-1, -2) if (transpose and not conventions.bias_from_untransposed) else bias
            if state["block_idx"] in state["sampled"]:
                ta = evaluate_triattn_compaction(
                    act, pair_mask, w, transpose=transpose,
                    fast_variance=conventions.triangle_attention_fast_variance,
                    bias_from_untransposed=conventions.bias_from_untransposed,
                    key_mask_swapped=conventions.key_mask_swapped,
                    mask_mode=conventions.triangle_mask_mode,
                    sample_rows=triattn_rows,
                    seed=seed + state["block_idx"] * 2 + int(transpose),
                    bias_full=bias,
                )
                ta["block"] = state["block_idx"]
                triattn_cells.append(ta)
                scan = dict(ta["anatomy"])
            else:
                scan = scan_triattn_bias_anatomy(bias_eff, valid_tok)
            scan["block"] = state["block_idx"]
            scan["transpose"] = bool(transpose)
            all_block_bias_scans.append(scan)
            del bias
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches = [
        (gpu, "pairformer_stack", wrapped_pf_stack),
        (gpu, "_pairformer_iteration", wrapped_pf_iter),
        (gpu, "triangle_multiplication", wrapped_trimul),
        (gpu, "triangle_attention", wrapped_triattn),
    ]
    with _patched_attrs(patches), contextlib.suppress(_StopAfterPairformer):
        policy = FastPolicy(backend=backend, dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        if model_name == "af3":
            model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            gathers = model.atom_gathers(batch)
            emb = model.run_trunk(batch, num_recycles=0, generator=torch.Generator(device="cpu").manual_seed(seed), gathers=gathers)
            close_pair(emb)
        else:
            b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=0, sampling_steps=1, samples=1, msa_indices=None,
                draws=draws, mode="recompute", precision=b2_prec, config=config, offload=boltz2_model.Offload(),
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    gpu_stats = _query_gpu_stats(device)
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "n_blocks": int(state["n_blocks"]),
        "sampled_blocks": sorted(state["sampled"]),
        "elapsed_s": elapsed_s,
        **gpu_stats,
        "trimul_summary": _aggregate_trimul_cells(trimul_cells),
        "triattn_summary": _aggregate_triattn_cells(triattn_cells),
        "all_block_bias_summary": _aggregate_bias_anatomy(all_block_bias_scans),
        "trimul_cells": trimul_cells,
        "triattn_cells": triattn_cells,
        "all_block_bias_scans": all_block_bias_scans,
    }


def _run_dry(device: torch.device, seed: int) -> dict[str, Any]:
    """Synthetic CPU/GPU smoke check validating all Part A + Part B paths end-to-end."""
    gen = torch.Generator(device=device).manual_seed(seed)
    n, c, h, d = 64, 32, 4, 32
    act = torch.randn((n, n, c), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    # Inject i == j diagonal spike + heavy tail like real trunk pair grids
    idx = torch.arange(n, device=device)
    act[idx, idx] *= 25.0
    mask = torch.ones((n, n), device=device, dtype=torch.bfloat16)
    mask[58:, :] = 0
    mask[:, 58:] = 0

    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        ln_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_projection=(torch.randn((c, 2 * c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        w_gate=(torch.randn((c, 2 * c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        center_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
    )
    hd = h * d
    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, h), generator=gen, device=device) * 4.0).to(torch.bfloat16),
        q=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((hd, c), generator=gen, device=device) * (hd**-0.5)).to(torch.bfloat16),
        num_heads=h,
    )
    tm_res = evaluate_trimul_mantissa_split(
        act, mask, w_tm, outgoing=True, fast_variance=True, sample_rows=16, c_chunk=16, seed=seed
    )
    ta_res = evaluate_triattn_compaction(
        act, mask, w_ta, transpose=False, fast_variance=True,
        bias_from_untransposed=True, key_mask_swapped=True, mask_mode="where",
        sample_rows=16, seed=seed,
    )
    return {
        "gate": "gate60",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "tokens": n,
                "trimul_summary": _aggregate_trimul_cells([tm_res]),
                "triattn_summary": _aggregate_triattn_cells([ta_res]),
                "all_block_bias_summary": _aggregate_bias_anatomy([ta_res["anatomy"]]),
                "trimul_cells": [tm_res],
                "triattn_cells": [ta_res],
            }
        },
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 60: Selective mantissa-split NVFP4 TriMul & bias key compaction TriAttn")
    p.add_argument("--dry", action="store_true", help="Run fast synthetic CPU/GPU sanity check")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--trimul-rows", type=int, default=64)
    p.add_argument("--triattn-rows", type=int, default=32)
    p.add_argument("--c-chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    if args.dry:
        payload = _run_dry(device, seed=args.seed)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        bad = [m for m in models if m not in SUPPORTED_MODELS]
        if not models or bad:
            raise ValueError(f"unsupported --models {models}; expected subset of {SUPPORTED_MODELS}")
        results: dict[str, Any] = {}
        for model_name in models:
            results[model_name] = run_model_probe(
                model_name,
                case_dir=args.case_dir,
                backend=args.backend,
                device=device,
                weights_path=args.weights,
                trimul_rows=args.trimul_rows,
                triattn_rows=args.triattn_rows,
                c_chunk=args.c_chunk,
                seed=args.seed,
            )
        payload = {
            "gate": "gate60",
            "mode": "real",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "torch": torch.__version__,
            "models": results,
            "passed": True,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
