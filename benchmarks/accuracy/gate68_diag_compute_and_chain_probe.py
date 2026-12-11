"""Gate 68 Level-1/Level-2 probe: Diagonal-Excised O(N^3) Compute & Closed-Loop Chain-Block Control.

Directly tests two compute-first hypotheses on real AlphaFold 3 (48 blocks, 11 passes) and Boltz-2 (64 blocks,
4 passes) Pairformer trunks without editing ``src/``:
  - Lever A1 (Diagonal-Excised TriMul Compute): Measures post-LN gated operand diagonal spikes and kurtosis
    before/after excising ``|i - j| <= w`` (``w in {0, 1, 4, 8}``), and tests whether exact ``O(w * N^2)``
    band excision eliminates ``R_64`` Hadamard rotation for ``perrow_int8``, ``int8_1x128``, ``int8_1x64``,
    ``mxfp8``, and ``nvfp4`` (both from exact ``BF16`` ``Z`` and from ``DiagExcised-2D`` ``4b+4b`` ``Z``).
  - Lever A2 (Diagonal-Excised TriAttn & Full-Z LSE-DEC): Measures ``B_{jk}`` and ``Q/K/V`` diagonal spikes,
    evaluates ``O(w * N^2)`` diagonal-excised ``INT8``/``FP8``/``NVFP4`` ``TriAttn`` vs ``R_32``, and tests
    full-``Z`` ``LSE-DEC`` (``K_sal`` exact ``BF16`` + ``K_bg`` ``FP8``/``NVFP4``/``4x`` pooled ``FP8``) free
    of Gate 67's ``4-bit Z_base`` omission error.
  - Lever B1 (Chain-Graph Compute Anatomy): Partitions multi-chain complexes into ``intra``, ``active_inter``,
    and ``distant_inter`` chain blocks via causal distogram contacts; computes exact ``O(N^2)`` area,
    ``O(N^3)`` triangle FLOP shares, per-category convergence curves ``delta(r)``, and ``TriAttn``/``TriMul``
    signal shares.
  - Lever B2 (Closed-Loop Per-Chain-Block Counterfactuals): Runs paired multi-recycle trunk loops (identical
    MSA shuffles, zero hardcoded pass indices) driven purely by live ``delta_{c1, c2}(r)`` and causal chain
    contacts: ``freeze_intra``, ``freeze_distant``, ``freeze_both``, ``closed_loop_adaptive_prec``, and
    ``closed_loop_early_stop``.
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

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, RULE_B_BAR  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _kurtosis,
    _null_mean,
    _patched_attrs,
    _project_trimul_slices,
    _query_gpu_stats,
    _ratio_record,
    _sampled_blocks,
    _trimul_epilogue,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
    quant_mxfp8,
    quant_nvfp4,
    quant_uint4_max_anchored,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import (  # noqa: E402
    quant_int8_per_row,
    quant_nvfp4_per_channel,
)
from benchmarks.accuracy.gate60c_rhadamard_outlier_trimul_and_2stage_triattn import (  # noqa: E402
    rand_block_hadamard,
)
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    _rel_rmse,
    apply_channel_rotation,
    randomized_hadamard,
)
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    DEFAULT_AF3_RECYCLES,
    DEFAULT_BOLTZ2_RECYCLES,
    DEFAULT_CHUNK_ROWS,
    _boltz2_contact_mass,
    _StopAfterTrunkRecycles,
    bilinear_dec_contraction,
    build_triattn_salient_key_mask,
    lse_dual_precision_attn,
    quantize_any_pair_arm_chunked,
    quantize_diag_excised_2d,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights  # noqa: E402
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

DEFAULT_BAND_WIDTHS = (0, 1, 4, 8)
DEFAULT_TRIMUL_ROWS = 48
DEFAULT_TRIATTN_ROWS = 24
DEFAULT_CHAIN_THRESHOLDS = (0.05, 0.10, 0.25)


# ------------------------------------------------------------------ Lever A1: Diagonal-Excised TriMul Compute


def trimul_operand_diag_anatomy(r_all: torch.Tensor, widths: Sequence[int] = DEFAULT_BAND_WIDTHS) -> dict[str, Any]:
    """Measure post-LN gated TriMul operand diagonal spikes and kurtosis before/after excising |i-j| <= w."""
    # r_all: [C, N_v, N_v]
    c_dim, n_v, _ = r_all.shape
    step = max(1, n_v // 256)
    idx = torch.arange(0, n_v, step, device=r_all.device)
    grid = r_all[:, idx][:, :, idx].float()  # [C, M, M]
    diff = (idx[:, None] - idx[None, :]).abs()

    def _rms(t: torch.Tensor) -> float:
        return round(float(t.square().mean().clamp_min(1e-12).sqrt().item()), 5) if t.numel() else 0.0

    # Exact O(N) diagonal slices from full r_all so subsampling never drops d0/d1/d2.
    d0 = torch.diagonal(r_all, offset=0, dim1=1, dim2=2).float()
    d1 = torch.diagonal(r_all, offset=1, dim1=1, dim2=2).float() if n_v > 1 else d0[:, :0]
    d2 = torch.diagonal(r_all, offset=2, dim1=1, dim2=2).float() if n_v > 2 else d0[:, :0]
    far = grid[:, diff > 16]

    d0_r = _rms(d0)
    d1_r = _rms(d1)
    far_r = _rms(far)
    # Also compute exact kurtosis on full sampled grid with d0 explicitly included + excised.
    kurt_by_w: dict[str, float] = {"raw": _kurtosis(grid)}
    for w in widths:
        off = grid[:, diff > int(w)]
        kurt_by_w[f"excised_w{w}"] = _kurtosis(off) if off.numel() else 0.0

    # Check fraction of L2 energy in |i-j| <= w
    tot_e2 = max(float(grid.square().sum().item()), 1e-12)
    band_energy = {f"w{w}": round(float(grid[:, diff <= int(w)].square().sum().item()) / tot_e2, 4) for w in widths}
    return {
        "channels": c_dim,
        "n_valid": n_v,
        "rms_d0": d0_r,
        "rms_d1": d1_r,
        "rms_d2": _rms(d2),
        "rms_far": far_r,
        "spike_d0_over_d1": round(d0_r / max(d1_r, 1e-8), 3),
        "spike_d0_over_far": round(d0_r / max(far_r, 1e-8), 3),
        "kurtosis": kurt_by_w,
        "band_energy_frac": band_energy,
    }


def diag_excised_trimul_contraction(
    l_chunk: torch.Tensor,
    r_chunk: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    width: int | None,
    fmt: str,
    use_r64: bool = False,
) -> torch.Tensor:
    """Compute exact diagonal-excised TriMul contraction ``[cc, R, N_v] x [cc, N_v, N_v] -> [cc, R, N_v]``.

    When ``width is not None``, entries with ``|i - k| <= width`` are excised into exact FP32/BF16 band
    operands BEFORE computing row/group scales on the off-diagonal bulk, then recombined algebraically:
        ``l @ r^T == l_q @ r_q^T + l_band @ r_q^T + l_q @ r_band^T + l_band @ r_band^T``
    where the 3 band terms cost ``O((2*width + 1) * N^2)`` fused in the epilogue in real kernels.
    """
    lf = l_chunk.float()
    rf = r_chunk.float()
    n_v = rf.shape[-1]
    dev = lf.device

    if use_r64:
        # Reference Gate 60c randomized Hadamard R_64 path (no diagonal excision).
        lr = rand_block_hadamard(lf, block=64, seed=42)
        rr = rand_block_hadamard(rf, block=64, seed=42)
        if fmt == "perrow_int8":
            lq = quant_int8_per_row(lr).float()
            rq = quant_int8_per_row(rr).float()
        elif fmt == "int8_1x128":
            lq = quant_int8_sym(lr, 128).float()
            rq = quant_int8_sym(rr, 128).float()
        elif fmt == "nvfp4":
            lq = quant_nvfp4_per_channel(lr, 16).float()
            rq = quant_nvfp4_per_channel(rr, 16).float()
        else:
            raise ValueError(f"unsupported R64 format {fmt!r}")
        return torch.bmm(lq, rq.transpose(1, 2))

    if width is None:
        m_l = torch.zeros((1, lf.shape[1], n_v), device=dev, dtype=torch.bool)
        m_r = torch.zeros((1, n_v, n_v), device=dev, dtype=torch.bool)
    else:
        col_idx = torch.arange(n_v, device=dev)
        m_l = ((row_pos[:, None] - col_idx[None, :]).abs() <= int(width)).unsqueeze(0)  # [1, R, N_v]
        m_r = ((col_idx[:, None] - col_idx[None, :]).abs() <= int(width)).unsqueeze(0)  # [1, N_v, N_v]

    l_off = lf.masked_fill(m_l, 0.0)
    r_off = rf.masked_fill(m_r, 0.0)
    l_band = lf.masked_fill(~m_l, 0.0)
    r_band = rf.masked_fill(~m_r, 0.0)
    v_l = ~m_l
    v_r = ~m_r

    if fmt == "exact":
        lq, rq = l_off, r_off
    elif fmt == "perrow_int8":
        lq = quant_int8_per_row(l_off).float().masked_fill(m_l, 0.0)
        rq = quant_int8_per_row(r_off).float().masked_fill(m_r, 0.0)
    elif fmt == "int8_1x128":
        lq = quant_int8_sym(l_off, 128, valid=v_l).float().masked_fill(m_l, 0.0)
        rq = quant_int8_sym(r_off, 128, valid=v_r).float().masked_fill(m_r, 0.0)
    elif fmt == "int8_1x64":
        lq = quant_int8_sym(l_off, 64, valid=v_l).float().masked_fill(m_l, 0.0)
        rq = quant_int8_sym(r_off, 64, valid=v_r).float().masked_fill(m_r, 0.0)
    elif fmt == "mxfp8":
        lq = quant_mxfp8(l_off, 32, valid=v_l).float().masked_fill(m_l, 0.0)
        rq = quant_mxfp8(r_off, 32, valid=v_r).float().masked_fill(m_r, 0.0)
    elif fmt == "nvfp4":
        lq = quant_nvfp4_per_channel(l_off, 16).float().masked_fill(m_l, 0.0)
        rq = quant_nvfp4_per_channel(r_off, 16).float().masked_fill(m_r, 0.0)
    else:
        raise ValueError(f"unsupported TriMul format {fmt!r}")

    if width is None:
        return torch.bmm(lq, rq.transpose(1, 2))
    return bilinear_dec_contraction(lq, rq, l_band, r_band)


def evaluate_trimul_diag_excised(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    act_de4b4b: torch.Tensor | None = None,
    chain_cats_2d: torch.Tensor | None = None,
    widths: Sequence[int] = DEFAULT_BAND_WIDTHS,
    sample_rows: int = DEFAULT_TRIMUL_ROWS,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate Lever A1 (Diagonal-Excised TriMul) plus chain-category signal energy."""
    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    l_ex, r_ex, x_rows_ex, _ = _project_trimul_slices(
        act, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance,
    )
    c_dim = l_ex.shape[0]
    anatomy = trimul_operand_diag_anatomy(r_ex, widths=widths)

    # Optional Lever B1 signal share on TriMul right operand by chain category (0=intra, 1=active_inter, 2=distant_inter).
    chain_energy: dict[str, float] | None = None
    if chain_cats_2d is not None:
        r2 = r_ex.float().square().sum(dim=0)  # [j, k] (pair (j,k) if outgoing else (k,j))
        r2_pair = r2 if outgoing else r2.t()
        cc = chain_cats_2d.to(device=act.device)
        tot = max(float(r2_pair.sum().item()), 1e-12)
        chain_energy = {
            "intra": round(float(r2_pair[cc == 0].sum().item()) / tot, 4),
            "active_inter": round(float(r2_pair[cc == 1].sum().item()) / tot, 4),
            "distant_inter": round(float(r2_pair[cc == 2].sum().item()) / tot, 4),
        }

    raw_ref = torch.empty((c_dim, r_cnt, n_v), device=act.device, dtype=torch.float32)
    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        raw_ref[c0:c1] = torch.bmm(l_ex[c0:c1].float(), r_ex[c0:c1].float().transpose(1, 2))

    # Calibrated BF16 ULP null on operands l_ex, r_ex.
    raw_nulls = [torch.empty_like(raw_ref) for _ in range(3)]
    for s_idx in range(3):
        g_l = torch.Generator(device=act.device).manual_seed(seed * 1009 + s_idx * 17)
        g_r = torch.Generator(device=act.device).manual_seed(seed * 1009 + s_idx * 17 + 7)
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            raw_nulls[s_idx][c0:c1] = torch.bmm(
                _bf16_ulp_noise(l_ex[c0:c1], g_l), _bf16_ulp_noise(r_ex[c0:c1], g_r).transpose(1, 2)
            )

    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    raw_ref_rnc = raw_ref.movedim(0, -1).contiguous()
    blk_ref = _trimul_epilogue(raw_ref, x_rows_ex, w, fast_variance=fast_variance)
    null_raw = _null_mean([error_summary(per_vector_errors(rn.movedim(0, -1), raw_ref_rnc, valid_vec)) for rn in raw_nulls])
    null_blk = _null_mean([
        error_summary(per_vector_errors(_trimul_epilogue(rn, x_rows_ex, w, fast_variance=fast_variance), blk_ref, valid_vec))
        for rn in raw_nulls
    ])
    del raw_nulls

    # Specs: (arm_name, fmt, width, use_r64)
    arm_specs: list[tuple[str, str, int | None, bool]] = [
        ("r64_perrow_int8", "perrow_int8", None, True),
        ("r64_int8_1x128", "int8_1x128", None, True),
        ("r64_nvfp4", "nvfp4", None, True),
    ]
    for fmt in ("perrow_int8", "int8_1x128", "int8_1x64", "mxfp8", "nvfp4"):
        arm_specs.append((f"{fmt}_raw", fmt, None, False))
        for bw in widths:
            arm_specs.append((f"{fmt}_w{bw}", fmt, int(bw), False))

    arms_out: dict[str, Any] = {}
    for arm_name, fmt, bw, use_r64 in arm_specs:
        raw_arm = torch.empty_like(raw_ref)
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            raw_arm[c0:c1] = diag_excised_trimul_contraction(
                l_ex[c0:c1], r_ex[c0:c1], row_pos, width=bw, fmt=fmt, use_r64=use_r64,
            )
        r_err = per_vector_errors(raw_arm.movedim(0, -1), raw_ref_rnc, valid_vec)
        b_err = per_vector_errors(_trimul_epilogue(raw_arm, x_rows_ex, w, fast_variance=fast_variance), blk_ref, valid_vec)
        arms_out[arm_name] = {
            "raw_vs_null": _ratio_record(r_err, null_raw),
            "block_vs_null": _ratio_record(b_err, null_blk),
        }
        del raw_arm

    # Composed storage + compute test: DiagExcised-2D 4b+4b Z -> Diagonal-Excised TriMul compute!
    if act_de4b4b is not None:
        l_de, r_de, x_rows_de, _ = _project_trimul_slices(
            act_de4b4b, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance,
        )
        for arm_name, fmt, bw in (
            ("de4b4b_z__bf16", "exact", None),
            ("de4b4b_z__perrow_int8_w4", "perrow_int8", 4),
            ("de4b4b_z__int8_1x64_w0", "int8_1x64", 0),
            ("de4b4b_z__nvfp4_w4", "nvfp4", 4),
        ):
            raw_arm = torch.empty_like(raw_ref)
            for c0 in range(0, c_dim, c_chunk):
                c1 = min(c0 + c_chunk, c_dim)
                raw_arm[c0:c1] = diag_excised_trimul_contraction(
                    l_de[c0:c1], r_de[c0:c1], row_pos, width=bw, fmt=fmt, use_r64=False,
                )
            r_err = per_vector_errors(raw_arm.movedim(0, -1), raw_ref_rnc, valid_vec)
            b_err = per_vector_errors(_trimul_epilogue(raw_arm, x_rows_de, w, fast_variance=fast_variance), blk_ref, valid_vec)
            arms_out[arm_name] = {
                "raw_vs_null": _ratio_record(r_err, null_raw),
                "block_vs_null": _ratio_record(b_err, null_blk),
            }
            del raw_arm
        del l_de, r_de, x_rows_de

    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "outgoing": bool(outgoing),
        "anatomy": anatomy,
        "chain_operand_energy": chain_energy,
        "arms": arms_out,
    }


# ------------------------------------------------------------------ Lever A2: Diagonal-Excised TriAttn & Full-Z LSE-DEC


def triattn_operand_diag_anatomy(
    bias_v: torch.Tensor,
    k_sub: torch.Tensor,
    v_sub: torch.Tensor,
    row_pos: torch.Tensor,
    widths: Sequence[int] = DEFAULT_BAND_WIDTHS,
) -> dict[str, Any]:
    """Measure diagonal spikes & kurtosis in TriAttn ``B_{jk}`` (|j-k|<=w) and ``K_{ik}, V_{ik}`` (|i-k|<=w)."""
    h, n_v, _ = bias_v.shape
    step = max(1, n_v // 256)
    idx = torch.arange(0, n_v, step, device=bias_v.device)
    bg = bias_v[:, idx][:, :, idx].float()
    diff = (idx[:, None] - idx[None, :]).abs()

    def _rms(t: torch.Tensor) -> float:
        return round(float(t.square().mean().clamp_min(1e-12).sqrt().item()), 5) if t.numel() else 0.0

    b_d0 = torch.diagonal(bias_v, offset=0, dim1=1, dim2=2).float()
    b_d1 = torch.diagonal(bias_v, offset=1, dim1=1, dim2=2).float() if n_v > 1 else b_d0[:, :0]
    b_far = bg[:, diff > 16]
    b_kurt = {"raw": _kurtosis(bg)}
    for w in widths:
        off = bg[:, diff > int(w)]
        b_kurt[f"excised_w{w}"] = _kurtosis(off) if off.numel() else 0.0

    # K, V self-row diagonal spike at k == row_pos[r]
    col_idx = torch.arange(n_v, device=k_sub.device)
    row_diff = (row_pos[:, None] - col_idx[None, :]).abs()  # [R, N_v]
    kf = k_sub.float()
    vf = v_sub.float()
    k_d0 = kf.permute(0, 2, 1, 3)[row_diff == 0]
    k_far = kf.permute(0, 2, 1, 3)[row_diff > 16]
    v_d0 = vf.permute(0, 2, 1, 3)[row_diff == 0]
    v_far = vf.permute(0, 2, 1, 3)[row_diff > 16]

    return {
        "heads": h,
        "bias": {
            "rms_d0": _rms(b_d0),
            "rms_d1": _rms(b_d1),
            "rms_far": _rms(b_far),
            "mean_d0": round(float(b_d0.mean().item()), 4) if b_d0.numel() else 0.0,
            "mean_far": round(float(b_far.mean().item()), 4) if b_far.numel() else 0.0,
            "spike_d0_over_d1": round(_rms(b_d0) / max(_rms(b_d1), 1e-8), 3),
            "spike_d0_over_far": round(_rms(b_d0) / max(_rms(b_far), 1e-8), 3),
            "kurtosis": b_kurt,
        },
        "k_self": {
            "rms_d0": _rms(k_d0),
            "rms_far": _rms(k_far),
            "spike_d0_over_far": round(_rms(k_d0) / max(_rms(k_far), 1e-8), 3),
        },
        "v_self": {
            "rms_d0": _rms(v_d0),
            "rms_far": _rms(v_far),
            "spike_d0_over_far": round(_rms(v_d0) / max(_rms(v_far), 1e-8), 3),
        },
    }


def diag_excised_triattn_lse(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_ex: torch.Tensor,
    q_bg: torch.Tensor,
    k_bg: torch.Tensor,
    v_bg: torch.Tensor,
    bias_bg: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    width: int,
    key_mask_sub: torch.Tensor | None = None,
    row_chunk: int = 8,
) -> torch.Tensor:
    """Exact online LSE merge protecting BOTH ``|j-k| <= w`` (bias diag) and ``|i-k| <= w`` (row self-key)."""
    r_cnt, h, n_v, d = q_ex.shape
    scale = d**-0.5
    out = torch.empty((r_cnt, h, n_v, d), device=q_ex.device, dtype=torch.float32)

    col_idx = torch.arange(n_v, device=q_ex.device)
    jk_diag = (col_idx[:, None] - col_idx[None, :]).abs() <= int(width)  # [Q, K]
    ik_diag = (row_pos[:, None] - col_idx[None, :]).abs() <= int(width)  # [R, K]
    b_ex_f = bias_ex.float()
    b_bg_f = bias_bg.float()

    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        # Combined O(w) exact mask: [rc, 1, Q, K]
        sal_cur = jk_diag[None, None, :, :] | ik_diag[r0:r1, None, None, :]
        if key_mask_sub is not None:
            km = key_mask_sub[r0:r1, None, None, :].bool()
            bg_cur = (~sal_cur) & km
            sal_cur = sal_cur & km
        else:
            bg_cur = ~sal_cur

        s_sal = torch.einsum("bhqd,bhkd->bhqk", q_ex[r0:r1].float(), k_ex[r0:r1].float()) * scale + b_ex_f[None]
        s_sal = s_sal.masked_fill(~sal_cur, float("-inf"))
        has_sal = sal_cur.any(dim=-1, keepdim=True)
        lse_sal = torch.where(has_sal, torch.logsumexp(s_sal, dim=-1, keepdim=True), torch.full_like(s_sal[..., :1], float("-inf")))
        p_sal = torch.where(has_sal, torch.exp(s_sal - torch.where(has_sal, lse_sal, torch.zeros_like(lse_sal))), torch.zeros_like(s_sal))
        o_sal = torch.einsum("bhqk,bhkd->bhqd", p_sal, v_ex[r0:r1].float())

        s_bg = torch.einsum("bhqd,bhkd->bhqk", q_bg[r0:r1].float(), k_bg[r0:r1].float()) * scale + b_bg_f[None]
        s_bg = s_bg.masked_fill(~bg_cur, float("-inf"))
        has_bg = bg_cur.any(dim=-1, keepdim=True)
        lse_bg = torch.where(has_bg, torch.logsumexp(s_bg, dim=-1, keepdim=True), torch.full_like(s_bg[..., :1], float("-inf")))
        p_bg = torch.where(has_bg, torch.exp(s_bg - torch.where(has_bg, lse_bg, torch.zeros_like(lse_bg))), torch.zeros_like(s_bg))
        o_bg = torch.einsum("bhqk,bhkd->bhqd", p_bg, v_bg[r0:r1].float())

        m = torch.maximum(lse_sal, lse_bg)
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        w_sal = torch.where(torch.isfinite(lse_sal), torch.exp(lse_sal - m_safe), torch.zeros_like(lse_sal))
        w_bg = torch.where(torch.isfinite(lse_bg), torch.exp(lse_bg - m_safe), torch.zeros_like(lse_bg))
        out[r0:r1] = (w_sal * o_sal + w_bg * o_bg) / (w_sal + w_bg).clamp_min(1e-30)

    return out


def evaluate_triattn_diag_excised_and_fullz_lse(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    act_de4b4b: torch.Tensor | None = None,
    chain_cats_2d: torch.Tensor | None = None,
    widths: Sequence[int] = DEFAULT_BAND_WIDTHS,
    sample_rows: int = DEFAULT_TRIATTN_ROWS,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate Lever A2 (Diagonal-Excised TriAttn + Full-Z LSE-DEC) plus chain-category softmax mass."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    def _project_qkv_bias(z_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_full = torch.empty((heads, n, n), device=z_grid.device, dtype=z_grid.dtype)
        layer_norm_linear(
            z_grid, w.norm_scale, w.norm_offset, w.pair_bias,
            out=b_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
        )
        b_eff = b_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else b_full
        b_v = b_eff[:, valid_idx][:, :, valid_idx].contiguous()
        w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(z_grid.dtype).contiguous()
        rows = z_grid.transpose(0, 1)[row_idx][:, valid_idx] if transpose else z_grid[row_idx][:, valid_idx]
        proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
        q_s, k_s, v_s = proj.split(hd, dim=-1)
        q_s = q_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        k_s = k_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        v_s = v_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        return q_s, k_s, v_s, b_v

    q_ex, k_ex, v_ex, b_ex = _project_qkv_bias(act)
    anatomy = triattn_operand_diag_anatomy(b_ex, k_ex, v_ex, row_pos, widths=widths)

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    ref_out = _fp32_attn(q_ex, k_ex, v_ex, b_ex, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    # Optional Lever B1 softmax mass share by chain category (intra / active_inter / distant_inter).
    chain_mass: dict[str, float] | None = None
    if chain_cats_2d is not None:
        mass_r = min(4, r_cnt)
        s_small = torch.einsum("bhqd,bhkd->bhqk", q_ex[:mass_r].float(), k_ex[:mass_r].float()) * (dim**-0.5) + b_ex[None].float()
        s_small = s_small.masked_fill(~km_sub[:mass_r, None, None, :], float("-inf"))
        p_small = torch.softmax(s_small, dim=-1)  # [mass_r, H, Q, K]
        # Category of key k relative to query j: chain_cats_2d[j, k]
        cc = chain_cats_2d.to(device=act.device)[None, None, :, :]
        chain_mass = {
            "intra": round(float((p_small * (cc == 0).float()).sum(dim=-1).mean().item()), 4),
            "active_inter": round(float((p_small * (cc == 1).float()).sum(dim=-1).mean().item()), 4),
            "distant_inter": round(float((p_small * (cc == 2).float()).sum(dim=-1).mean().item()), 4),
        }
        del s_small, p_small

    # Calibrated BF16 ULP null on Q, K, V, B.
    all_null_stats = []
    for s_idx in range(3):
        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + 400 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_ex, g_q), _bf16_ulp_noise(k_ex, g_k), _bf16_ulp_noise(v_ex, g_v),
            _bf16_ulp_noise(b_ex, g_b), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
    null_all = _null_mean(all_null_stats)

    def _score(ao: torch.Tensor) -> dict[str, Any]:
        return _ratio_record(per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec), null_all)

    qf, kf, vf, bf = q_ex.float(), k_ex.float(), v_ex.float(), b_ex.float()
    q_i8, k_i8, v_i8 = quant_int8_sym(qf, dim), quant_int8_sym(kf, dim), quant_int8_sym(vf, dim)
    q_fp8, k_fp8, v_fp8 = quant_mxfp8(qf, dim), quant_mxfp8(kf, dim), quant_mxfp8(vf, dim)
    q_n4, k_n4, v_n4 = quant_nvfp4(qf, 16), quant_nvfp4(kf, 16), quant_nvfp4(vf, 16)
    b_u4_raw = quant_uint4_max_anchored(bf, 32)

    # Gate 60c weight-folded R_32 controls on Q, K.
    r32 = randomized_hadamard(dim, seed=0, device=act.device)
    qr = apply_channel_rotation(qf, r32, inverse=False)
    kr = apply_channel_rotation(kf, r32, inverse=False)

    arms_out: dict[str, Any] = {
        "qk_int8_raw": _score(_fp32_attn(q_i8, k_i8, vf, bf, km_sub, mask_mode=mask_mode)),
        "qk_int8_r32": _score(_fp32_attn(quant_int8_sym(qr, dim), quant_int8_sym(kr, dim), vf, bf, km_sub, mask_mode=mask_mode)),
        "qkv_int8_raw": _score(_fp32_attn(q_i8, k_i8, v_i8, bf, km_sub, mask_mode=mask_mode)),
        "qk_fp8_raw": _score(_fp32_attn(q_fp8, k_fp8, vf, bf, km_sub, mask_mode=mask_mode)),
        "qk_fp8_r32": _score(_fp32_attn(quant_mxfp8(qr, dim), quant_mxfp8(kr, dim), vf, bf, km_sub, mask_mode=mask_mode)),
        "qkv_fp8_raw": _score(_fp32_attn(q_fp8, k_fp8, v_fp8, bf, km_sub, mask_mode=mask_mode)),
        "qkv_fp8_bu4_raw": _score(_fp32_attn(q_fp8, k_fp8, v_fp8, b_u4_raw, km_sub, mask_mode=mask_mode)),
        "qkv_nvfp4_raw": _score(_fp32_attn(q_n4, k_n4, v_n4, bf, km_sub, mask_mode=mask_mode)),
    }

    # Diagonal-Excised TriAttn (O(w * N^2) exact band merged via online LSE; band excised BEFORE bias quant!)
    col_idx = torch.arange(n_v, device=act.device)
    for bw in widths:
        off_b = ((col_idx[:, None] - col_idx[None, :]).abs() > int(bw)).unsqueeze(0).expand(heads, -1, -1)
        b_u4_ex = quant_uint4_max_anchored(bf, 32, valid=off_b)
        arms_out[f"qk_int8_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_i8, k_i8, vf, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_int8_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_i8, k_i8, v_i8, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qk_fp8_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_fp8, k_fp8, vf, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_fp8_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_fp8, k_fp8, v_fp8, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_fp8_bu4_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_fp8, k_fp8, v_fp8, b_u4_ex, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_nvfp4_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_n4, k_n4, v_n4, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )

    # Full-Z LSE-DEC (NO 4-bit Z_base noise! Isolating FP8/NVFP4/pool4 compute under dual-precision LSE!)
    for sel, fracs in (("bias_top", (0.10, 0.15)), ("bias_tile16", (0.15,))):
        for frac in fracs:
            smask = build_triattn_salient_key_mask(bf, selector=sel, frac=frac, seed=seed)
            tag = f"{sel}__k{int(round(frac * 100)):02d}"
            arms_out[f"fullz_lse_qkv_fp8__{tag}"] = _score(
                lse_dual_precision_attn(qf, kf, vf, bf, q_fp8, k_fp8, v_fp8, bf, smask, key_mask_sub=km_sub, bg_mode="exact")
            )
            arms_out[f"fullz_lse_qkv_fp8_bu4__{tag}"] = _score(
                lse_dual_precision_attn(qf, kf, vf, bf, q_fp8, k_fp8, v_fp8, b_u4_raw, smask, key_mask_sub=km_sub, bg_mode="exact")
            )
            arms_out[f"fullz_lse_qkv_nvfp4__{tag}"] = _score(
                lse_dual_precision_attn(qf, kf, vf, bf, q_n4, k_n4, v_n4, bf, smask, key_mask_sub=km_sub, bg_mode="exact")
            )
            arms_out[f"fullz_lse_pool4_fp8__{tag}"] = _score(
                lse_dual_precision_attn(qf, kf, vf, bf, q_fp8, kf, vf, bf, smask, key_mask_sub=km_sub, bg_mode="pool_fp8")
            )

    # Composed storage + compute: DiagExcised-2D 4b+4b Z -> LSE-DEC FP8 & Diag-Excised FP8!
    if act_de4b4b is not None:
        q_de, k_de, v_de, b_de = _project_qkv_bias(act_de4b4b)
        qd, kd, vd, bd = q_de.float(), k_de.float(), v_de.float(), b_de.float()
        qd_f8, kd_f8, vd_f8 = quant_mxfp8(qd, dim), quant_mxfp8(kd, dim), quant_mxfp8(vd, dim)
        sm15 = build_triattn_salient_key_mask(bd, selector="bias_top", frac=0.15, seed=seed)
        arms_out["de4b4b_z__bf16"] = _score(_fp32_attn(qd, kd, vd, bd, km_sub, mask_mode=mask_mode))
        arms_out["de4b4b_z__qkv_fp8_w4"] = _score(
            diag_excised_triattn_lse(qd, kd, vd, bd, qd_f8, kd_f8, vd_f8, bd, row_pos, width=4, key_mask_sub=km_sub)
        )
        arms_out["de4b4b_z__lse_fp8__bias_top__k15"] = _score(
            lse_dual_precision_attn(qd, kd, vd, bd, qd_f8, kd_f8, vd_f8, bd, sm15, key_mask_sub=km_sub, bg_mode="exact")
        )
        del q_de, k_de, v_de, b_de

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "anatomy": anatomy,
        "chain_softmax_mass": chain_mass,
        "arms": arms_out,
    }


# ------------------------------------------------------------------ Lever B1: Chain-Graph Compute Anatomy


def build_chain_info(asym_v: torch.Tensor) -> tuple[list[torch.Tensor], list[int]]:
    """Return per-chain valid-token index lists and chain lengths sorted by unique chain ID."""
    a = asym_v.reshape(-1).cpu()
    uniq = torch.unique(a, sorted=True).tolist()
    indices = [torch.nonzero(a == cid, as_tuple=False).squeeze(-1) for cid in uniq]
    lengths = [int(ix.numel()) for ix in indices]
    return indices, lengths


def chain_contact_matrix(contact_v: torch.Tensor, chain_indices: Sequence[torch.Tensor]) -> torch.Tensor:
    """Compute symmetric ``[M, M]`` max contact probability between chain blocks."""
    m = len(chain_indices)
    c_cpu = contact_v.detach().cpu().float()
    c_sym = 0.5 * (c_cpu + c_cpu.t())
    out = torch.zeros((m, m), dtype=torch.float32)
    for i in range(m):
        ii = chain_indices[i]
        for j in range(i, m):
            jj = chain_indices[j]
            val = float(c_sym[ii][:, jj].max().item()) if (ii.numel() and jj.numel()) else 0.0
            out[i, j] = val
            out[j, i] = val
    return out


def classify_chain_blocks(
    c_max: torch.Tensor,
    chain_indices: Sequence[torch.Tensor],
    n_v: int,
    *,
    p_thr: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``[M, M]`` block categories and ``[N_v, N_v]`` token-pair categories (0=intra, 1=active_inter, 2=distant_inter)."""
    m = len(chain_indices)
    blk_cat = torch.full((m, m), 2, dtype=torch.int8)
    for i in range(m):
        blk_cat[i, i] = 0
        for j in range(m):
            if i != j and float(c_max[i, j].item()) >= float(p_thr):
                blk_cat[i, j] = 1

    tok_cat = torch.full((n_v, n_v), 2, dtype=torch.int8)
    for i in range(m):
        ii = chain_indices[i]
        for j in range(m):
            jj = chain_indices[j]
            tok_cat[ii[:, None], jj[None, :]] = blk_cat[i, j]
    return blk_cat, tok_cat


def chain_flop_breakdown(chain_lengths: Sequence[int], blk_cat: torch.Tensor) -> dict[str, Any]:
    """Compute exact O(N^2) pair area and O(N^3) triangle FLOP shares across intra / active_inter / distant_inter."""
    m = len(chain_lengths)
    n_tot = sum(chain_lengths)
    n2 = max(n_tot * n_tot, 1)
    n3 = max(n_tot * n_tot * n_tot, 1)

    area = {0: 0, 1: 0, 2: 0}
    block_cnt = {0: 0, 1: 0, 2: 0}
    for i in range(m):
        for j in range(m):
            cat = int(blk_cat[i, j].item())
            area[cat] += chain_lengths[i] * chain_lengths[j]
            block_cnt[cat] += 1

    pure_intra = 0
    out_intra = 0
    out_active = 0
    out_distant = 0
    any_distant_edge = 0
    for i in range(m):
        li = chain_lengths[i]
        for j in range(m):
            lj = chain_lengths[j]
            cij = int(blk_cat[i, j].item())
            for k in range(m):
                lk = chain_lengths[k]
                vol = li * lj * lk
                if i == j == k:
                    pure_intra += vol
                if cij == 0:
                    out_intra += vol
                elif cij == 1:
                    out_active += vol
                else:
                    out_distant += vol
                if cij == 2 or int(blk_cat[i, k].item()) == 2 or int(blk_cat[j, k].item()) == 2:
                    any_distant_edge += vol

    return {
        "num_chains": m,
        "chain_lengths": list(chain_lengths),
        "block_counts": {"intra": block_cnt[0], "active_inter": block_cnt[1], "distant_inter": block_cnt[2]},
        "n2_area_frac": {
            "intra": round(area[0] / n2, 4),
            "active_inter": round(area[1] / n2, 4),
            "distant_inter": round(area[2] / n2, 4),
        },
        "n3_flop_frac": {
            "pure_intra_ccc": round(pure_intra / n3, 4),
            "output_intra": round(out_intra / n3, 4),
            "output_active_inter": round(out_active / n3, 4),
            "output_distant_inter": round(out_distant / n3, 4),
            "any_distant_edge_triangle": round(any_distant_edge / n3, 4),
        },
    }


def compute_chain_block_deltas(
    pair_cur: torch.Tensor,
    pair_prev: torch.Tensor,
    chain_indices: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute ``[M, M]`` per-chain-block relative L2 shift ``||Z_cur - Z_prev|| / ||Z_prev||``."""
    m = len(chain_indices)
    deltas = torch.zeros((m, m), dtype=torch.float32)
    pc = pair_cur.detach().cpu().float()
    pp = pair_prev.detach().cpu().float()
    for i in range(m):
        ii = chain_indices[i]
        for j in range(m):
            jj = chain_indices[j]
            cur_b = pc[ii][:, jj]
            prv_b = pp[ii][:, jj]
            deltas[i, j] = _rel_rmse(cur_b, prv_b)
    return deltas


def _score_pair_by_category(
    pred_v: torch.Tensor,
    ref_v: torch.Tensor,
    tok_cat: torch.Tensor,
) -> dict[str, float | None]:
    p = pred_v.detach().cpu().float()
    r = ref_v.detach().cpu().float()
    out: dict[str, float | None] = {"all": _rel_rmse(p, r)}
    for cat_id, name in ((0, "intra"), (1, "active_inter"), (2, "distant_inter")):
        mask = tok_cat == cat_id
        out[name] = _rel_rmse(p[mask], r[mask]) if bool(mask.any()) else None
    return out


def _score_contact_jaccard(
    c_pred: torch.Tensor,
    c_ref: torch.Tensor,
    tok_cat: torch.Tensor,
) -> dict[str, float]:
    cp = c_pred.detach().cpu().float()
    cr = c_ref.detach().cpu().float()
    out: dict[str, float] = {"l1_all": round(float((cp - cr).abs().mean().item()), 6)}
    for thr in (0.25, 0.50):
        mp = cp >= thr
        mr = cr >= thr
        out[f"j{int(thr * 100):02d}_all"] = round(int((mp & mr).sum().item()) / max(int((mp | mr).sum().item()), 1), 4)
        inter_m = tok_cat != 0
        mp_i = mp & inter_m
        mr_i = mr & inter_m
        out[f"j{int(thr * 100):02d}_inter"] = round(
            int((mp_i & mr_i).sum().item()) / max(int((mp_i | mr_i).sum().item()), 1), 4
        )
    return out


# ------------------------------------------------------------------ Lever B2: Closed-Loop Multi-Recycle Counterfactuals


def _apply_closed_loop_precision_to_grid(
    pair_gpu: torch.Tensor,
    v_idx: torch.Tensor,
    chain_indices: Sequence[torch.Tensor],
    tier_mat: torch.Tensor,
) -> torch.Tensor:
    """Apply per-chain-block precision tier (0=4b0lo, 1=fp8_0lo, 2=4b4b) on valid tokens without hardcoded passes."""
    # Precompute the 3 DiagExcised views ONLY for tiers actually present in tier_mat!
    used_tiers = set(int(x) for x in torch.unique(tier_mat).tolist())
    n_v = int(v_idx.numel())
    zv = pair_gpu[v_idx][:, v_idx]
    out_v = zv.clone()
    tier_arms = {0: "de0_t16_i4_0lo", 1: "de0_t16_fp8_0lo", 2: "de0_t16_i4_i4lo"}
    quant_views: dict[int, torch.Tensor] = {}
    for t_id in used_tiers:
        quant_views[t_id] = quantize_diag_excised_2d(zv, tier_arms[t_id], row_offset=0).to(zv.dtype)

    if len(used_tiers) == 1:
        only_t = next(iter(used_tiers))
        out_v = quant_views[only_t]
    else:
        m = len(chain_indices)
        # Build token-level tier map [N_v, N_v] on device
        tmap = torch.full((n_v, n_v), 2, device=pair_gpu.device, dtype=torch.int8)
        for i in range(m):
            ii = chain_indices[i].to(device=pair_gpu.device)
            for j in range(m):
                jj = chain_indices[j].to(device=pair_gpu.device)
                tmap[ii[:, None], jj[None, :]] = int(tier_mat[i, j].item())
        for t_id, qv in quant_views.items():
            out_v = torch.where((tmap == t_id).unsqueeze(-1), qv, out_v)
        del tmap

    # Write back into full padded pair grid cleanly
    out_full = pair_gpu.clone()
    out_full[v_idx[:, None], v_idx[None, :]] = out_v
    del zv, out_v, quant_views
    return out_full


def _build_frozen_token_mask(
    n_full: int,
    v_idx: torch.Tensor,
    chain_indices: Sequence[torch.Tensor],
    frozen_blocks: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Expand ``[M, M]`` boolean frozen chain-block matrix into ``[N_full, N_full]`` token mask on ``device``."""
    n_v = int(v_idx.numel())
    m_v = torch.zeros((n_v, n_v), device=device, dtype=torch.bool)
    m = len(chain_indices)
    for i in range(m):
        ii = chain_indices[i].to(device=device)
        for j in range(m):
            if bool(frozen_blocks[i, j].item()):
                jj = chain_indices[j].to(device=device)
                m_v[ii[:, None], jj[None, :]] = True
    full = torch.zeros((n_full, n_full), device=device, dtype=torch.bool)
    full[v_idx[:, None], v_idx[None, :]] = m_v
    return full


def _choose_closed_loop_tiers(
    deltas: torch.Tensor | None,
    prev_deltas: torch.Tensor | None,
) -> torch.Tensor:
    """Closed-loop precision tier matrix (0=4b0lo, 1=fp8_0lo, 2=4b4b) purely from live delta_{c1,c2}(r)."""
    if deltas is None:
        raise ValueError("deltas must be provided for r >= 1")
    m = deltas.shape[0]
    tiers = torch.full((m, m), 2, dtype=torch.int8)
    for i in range(m):
        for j in range(m):
            d = float(deltas[i, j].item())
            plateau = False
            if prev_deltas is not None:
                pd = float(prev_deltas[i, j].item())
                if pd > 1e-6 and (d / pd) > 0.85 and d < 0.08:
                    plateau = True
            if plateau or d <= 0.05:
                tiers[i, j] = 2  # DiagExcised 4b+4b polish
            elif d <= 0.10:
                tiers[i, j] = 1  # DiagExcised FP8 GPU-only
            else:
                tiers[i, j] = 0  # DiagExcised 4-bit GPU-only
    return tiers


# ------------------------------------------------------------------ Aggregation & Verdict


def _aggregate_trimul(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    out: dict[str, Any] = {}
    for name in cells[0]["arms"]:
        out[name] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "ruleB_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_ruleB"]),
            "total": len(cells),
            "deep_rule7_pass": sum(1 for c in cells if c.get("block", 0) > 0 and c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "deep_total": sum(1 for c in cells if c.get("block", 0) > 0),
            "worst_ratio_med": round(float(statistics.median(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3),
            "worst_ratio_max": round(float(max(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3),
        }
    return out


def _aggregate_triattn(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    out: dict[str, Any] = {}
    for name in cells[0]["arms"]:
        out[name] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["pass_rule7"]),
            "ruleB_pass": sum(1 for c in cells if c["arms"][name]["pass_ruleB"]),
            "total": len(cells),
            "median_ratio_med": round(float(statistics.median(c["arms"][name]["median_ratio"] for c in cells)), 3),
            "worst_ratio_med": round(float(statistics.median(c["arms"][name]["worst_ratio"] for c in cells)), 3),
            "worst_ratio_max": round(float(max(c["arms"][name]["worst_ratio"] for c in cells)), 3),
        }
    return out


def evaluate_gate68_verdict(models_data: dict[str, Any]) -> dict[str, Any]:
    """Summarize GO/KILL signals for Lever A1, Lever A2, and Lever B."""
    verdict: dict[str, Any] = {}
    for m, md in models_data.items():
        tm = md.get("trimul_summary", {})
        ta = md.get("triattn_summary", {})
        b2 = md.get("b2_counterfactuals", {})

        tm_diag_winners = [
            k
            for k, v in tm.items()
            if any(k.startswith(p) for p in ("perrow_int8_w", "int8_1x128_w", "int8_1x64_w", "mxfp8_w", "nvfp4_w"))
            and v["total"] > 0
            and v["rule7_pass"] >= int(0.8 * v["total"])
        ]
        ta_diag_winners = [
            k
            for k, v in ta.items()
            if any(k.startswith(p) for p in ("qk_int8_w", "qkv_int8_w", "qk_fp8_w", "qkv_fp8_w", "qkv_nvfp4_w", "fullz_lse_"))
            and v["total"] > 0
            and v["rule7_pass"] >= int(0.8 * v["total"])
        ]
        b2_safe = [
            name
            for name, r in b2.items()
            if r.get("contact_scores", {}).get("j50_inter", 0.0) >= 0.98
            and (r.get("single_rel_rmse") is None or r["single_rel_rmse"] <= 0.03)
        ]
        verdict[m] = {
            "lever_a1_trimul_diag_winners": tm_diag_winners,
            "lever_a2_triattn_diag_and_lse_winners": ta_diag_winners,
            "lever_b2_safe_closed_loop_arms": b2_safe,
        }
    return verdict


# ------------------------------------------------------------------ Real Model Driver


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    num_recycles: int | None = None,
    probe_recycle: int = 1,
    trimul_rows: int = DEFAULT_TRIMUL_ROWS,
    triattn_rows: int = DEFAULT_TRIATTN_ROWS,
    skip_b2: bool = False,
) -> dict[str, Any]:
    """Run Lever A1/A2 and Lever B1/B2 on real ``af3`` or ``boltz2`` weights for ``case_dir``."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    recycles = (
        (DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES)
        if num_recycles is None
        else int(num_recycles)
    )
    target_probe_pass = min(max(0, int(probe_recycle)), recycles)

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

    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None
    policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
    af3_model = (
        AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        if model_name == "af3"
        else None
    )
    af3_gathers = af3_model.atom_gathers(batch) if af3_model is not None else None
    b2_prec = (
        boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
        if model_name == "boltz2"
        else None
    )
    # Fixed paired MSA indices for Boltz-2 across baseline and all Lever B2 counterfactuals!
    b2_msa_idx = (
        boltz2_model.msa_indices_for_passes(batch, recycles + 1, generator=torch.Generator("cpu").manual_seed(seed))
        if model_name == "boltz2"
        else None
    )

    params_ref = [params]
    af3_ref = [af3_model]
    batch_ref = [batch]
    config_ref = [config]

    def _compute_contact_valid(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            sm = seq_mask_t if seq_mask_t is not None else pair_t.new_ones(pair_t.shape[0])
            dg = af3_heads.distogram_head(af3_ref[0].distogram_scope, pair_t, sm, band_rows=64)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params_ref[0], pair_t, band_rows=64)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    def _run_trunk_once(pf_wrapper) -> None:
        with _patched_attrs([(trunk_gpu, "pairformer_stack", pf_wrapper)]), contextlib.suppress(_StopAfterTrunkRecycles):
            if model_name == "af3":
                af3_ref[0].run_trunk(
                    batch_ref[0], num_recycles=recycles,
                    generator=torch.Generator("cpu").manual_seed(seed), gathers=af3_gathers,
                )
            else:
                draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
                boltz2_model.fold(
                    params_ref[0], batch_ref[0], recycling_steps=recycles, sampling_steps=2, samples=1,
                    msa_indices=b2_msa_idx, draws=draws, mode="recompute", precision=b2_prec,
                    config=config_ref[0], offload=_boltz2_probe_offload(),
                )

    orig_pf_stack = trunk_gpu.pairformer_stack
    trimul_cells: list[dict[str, Any]] = []
    triattn_cells: list[dict[str, Any]] = []
    b1_pass_logs: list[dict[str, Any]] = []

    base_state: dict[str, Any] = {
        "pass_idx": -1,
        "v_idx": None,
        "chain_indices": None,
        "chain_lengths": None,
        "prev_pair_v": None,
        "prev_c_max": None,
        "prev_blk_cat": None,
        "causal_tok_cat": None,
        "final_pair_v": None,
        "final_single_v": None,
        "final_contact_v": None,
        "final_tok_cat": None,
        "early_stop_candidate": None,
        "pass_snapshots": {},  # pass_idx -> (pair_v, single_v, contact_v) only if early-stop triggers
    }

    @torch.no_grad()
    def baseline_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < 20:
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        base_state["pass_idx"] += 1
        p_idx = int(base_state["pass_idx"])
        n = int(pair.shape[0])
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        v_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        n_v = int(v_idx.numel())
        base_state["v_idx"] = v_idx

        if base_state["chain_indices"] is None:
            asym_v = asym_full[v_idx.cpu()] if (asym_full is not None and int(asym_full.numel()) >= n) else torch.zeros(n_v, dtype=torch.long)
            c_idx, c_len = build_chain_info(asym_v)
            base_state["chain_indices"] = c_idx
            base_state["chain_lengths"] = c_len

        if p_idx != target_probe_pass:
            out_p, out_s = orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        else:
            sampled = _sampled_blocks(len(blocks))
            act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
            causal_cat = base_state["causal_tok_cat"]
            for b_idx, blk in enumerate(blocks):
                if b_idx in sampled:
                    # Build one DiagExcised-2D 4b+4b copy of act for composed storage+compute checks.
                    act_de = quantize_any_pair_arm_chunked(
                        act, "de0_t16_i4_i4lo", valid_mask=(pair_mask > 0.5),
                        chunk_rows=DEFAULT_CHUNK_ROWS, out_dtype=act.dtype,
                    )
                    pw = blk.pair
                    for out_flag, tw in (
                        (True, pw.triangle_multiplication_outgoing),
                        (False, pw.triangle_multiplication_incoming),
                    ):
                        tm_res = evaluate_trimul_diag_excised(
                            act, pair_mask, tw, outgoing=out_flag,
                            fast_variance=conventions.triangle_multiplication_fast_variance,
                            act_de4b4b=act_de, chain_cats_2d=causal_cat,
                            sample_rows=trimul_rows, seed=seed + b_idx * 31 + (0 if out_flag else 1),
                        )
                        tm_res["block"] = b_idx
                        trimul_cells.append(tm_res)

                    for tr_flag, ta_w in (
                        (False, pw.triangle_attention_starting),
                        (True, pw.triangle_attention_ending),
                    ):
                        ta_res = evaluate_triattn_diag_excised_and_fullz_lse(
                            act, pair_mask, ta_w, transpose=tr_flag,
                            fast_variance=conventions.triangle_attention_fast_variance,
                            bias_from_untransposed=conventions.bias_from_untransposed,
                            key_mask_swapped=conventions.key_mask_swapped,
                            mask_mode=conventions.triangle_mask_mode,
                            act_de4b4b=act_de, chain_cats_2d=causal_cat,
                            sample_rows=triattn_rows, seed=seed + b_idx * 47 + (1 if tr_flag else 0),
                        )
                        ta_res["block"] = b_idx
                        triattn_cells.append(ta_res)
                    del act_de

                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias,
                )
            out_p, out_s = act, s_act

        # Log Lever B1 per-pass chain-graph breakdown & category convergence
        cur_p_v = out_p[v_idx][:, v_idx].detach().cpu()
        cur_s_v = out_s[v_idx].detach().cpu() if out_s is not None else None
        cur_contact_v = _compute_contact_valid(out_p, seq_mask, v_idx)
        c_idx = base_state["chain_indices"]
        c_len = base_state["chain_lengths"]
        c_max = chain_contact_matrix(cur_contact_v, c_idx)
        blk_cat10, tok_cat10 = classify_chain_blocks(c_max, c_idx, n_v, p_thr=0.10)

        pass_log: dict[str, Any] = {
            "pass_idx": p_idx,
            "flop_breakdown_by_thr": {
                f"p{int(thr * 100):02d}": chain_flop_breakdown(c_len, classify_chain_blocks(c_max, c_idx, n_v, p_thr=thr)[0])
                for thr in DEFAULT_CHAIN_THRESHOLDS
            },
        }
        if base_state["prev_pair_v"] is not None:
            blk_deltas = compute_chain_block_deltas(cur_p_v, base_state["prev_pair_v"], c_idx)
            prev_cat = base_state["prev_blk_cat"]
            flips = int((blk_cat10 != prev_cat).sum().item()) // 2
            cat_d = _score_pair_by_category(cur_p_v, base_state["prev_pair_v"], tok_cat10)
            c_jac = _score_contact_jaccard(cur_contact_v, base_state["prev_contact_v"], tok_cat10)
            pass_log["edge_flips_p10"] = flips
            pass_log["delta_by_category"] = cat_d
            pass_log["contact_step"] = c_jac
            pass_log["intra_deltas"] = [round(float(blk_deltas[i, i].item()), 4) for i in range(len(c_idx))]
            # Trigger closed-loop early-stop snapshot at first pass where J50 >= 0.990 and active_inter delta < 0.08
            act_d = cat_d["active_inter"] if cat_d["active_inter"] is not None else cat_d["all"]
            if base_state["early_stop_candidate"] is None and c_jac["j50_all"] >= 0.990 and (act_d or 0.0) < 0.08:
                base_state["early_stop_candidate"] = p_idx
                base_state["pass_snapshots"][p_idx] = (cur_p_v.clone(), cur_s_v.clone() if cur_s_v is not None else None, cur_contact_v.clone())
        b1_pass_logs.append(pass_log)

        base_state["prev_pair_v"] = cur_p_v
        base_state["prev_contact_v"] = cur_contact_v
        base_state["prev_c_max"] = c_max
        base_state["prev_blk_cat"] = blk_cat10
        base_state["causal_tok_cat"] = tok_cat10
        if p_idx == recycles:
            base_state["final_pair_v"] = cur_p_v
            base_state["final_single_v"] = cur_s_v
            base_state["final_contact_v"] = cur_contact_v
            base_state["final_tok_cat"] = tok_cat10
            if model_name == "boltz2":
                raise _StopAfterTrunkRecycles()
        return out_p, out_s

    _run_trunk_once(baseline_pf_wrapper)

    # Lever B2: Closed-loop multi-recycle counterfactuals (zero hardcoded pass indices, paired MSA shuffles).
    b2_results: dict[str, Any] = {}
    final_p = base_state["final_pair_v"]
    final_s = base_state["final_single_v"]
    final_c = base_state["final_contact_v"]
    final_cat = base_state["final_tok_cat"]
    c_idx = base_state["chain_indices"]
    c_len = base_state["chain_lengths"]
    v_idx_ref = base_state["v_idx"]
    n_v_ref = int(v_idx_ref.numel())
    n2_tot = max(n_v_ref * n_v_ref, 1)

    if base_state["early_stop_candidate"] is not None:
        es_p = int(base_state["early_stop_candidate"])
        ep, es, ec = base_state["pass_snapshots"][es_p]
        b2_results["closed_loop_early_stop"] = {
            "stopped_at_pass": es_p,
            "passes_run": es_p + 1,
            "passes_total": recycles + 1,
            "compute_saved_frac": round(1.0 - (es_p + 1) / float(recycles + 1), 4),
            "pair_rel_rmse": _score_pair_by_category(ep, final_p, final_cat),
            "single_rel_rmse": _rel_rmse(es, final_s) if (es is not None and final_s is not None) else None,
            "contact_scores": _score_contact_jaccard(ec, final_c, final_cat),
        }
    base_state["pass_snapshots"].clear()

    if not skip_b2 and len(c_idx) >= 2:
        cf_arms = (
            ("freeze_intra_tau08", {"freeze_intra_tau": 0.08, "freeze_distant_p": None, "adaptive_prec": False}),
            ("freeze_distant_p10", {"freeze_intra_tau": None, "freeze_distant_p": 0.10, "adaptive_prec": False}),
            ("freeze_intra08_and_distant10", {"freeze_intra_tau": 0.08, "freeze_distant_p": 0.10, "adaptive_prec": False}),
            ("closed_loop_adaptive_prec", {"freeze_intra_tau": None, "freeze_distant_p": None, "adaptive_prec": True}),
        )
        m_chains = len(c_idx)
        block_areas = torch.tensor([[c_len[i] * c_len[j] for j in range(m_chains)] for i in range(m_chains)], dtype=torch.float32)

        for arm_name, cfg in cf_arms:
            cf_state: dict[str, Any] = {
                "pass_idx": -1,
                "prev_pair_v": None,
                "prev_deltas": None,
                "prev_blk_cat": None,
                "frozen_blocks": torch.zeros((m_chains, m_chains), dtype=torch.bool),
                "tier_mat": torch.zeros((m_chains, m_chains), dtype=torch.int8),  # pass 0 starts coarse if adaptive
                "frozen_area_sum": 0.0,
                "tier_area_sums": {0: 0.0, 1: 0.0, 2: 0.0},
                "final_pair_v": None,
                "final_single_v": None,
                "final_contact_v": None,
            }

            @torch.no_grad()
            def cf_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None, _cfg=cfg, _st=cf_state):
                if len(blocks) < 20:
                    return orig_pf_stack(
                        blocks, pair, single, pair_mask, seq_mask,
                        policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                    )
                _st["pass_idx"] += 1
                p_idx = int(_st["pass_idx"])

                # Apply closed-loop per-chain-block precision quantization to incoming pair before this pass.
                pair_in_pass = pair
                if _cfg["adaptive_prec"]:
                    tmat = _st["tier_mat"]
                    for t_id in (0, 1, 2):
                        _st["tier_area_sums"][t_id] += float(block_areas[tmat == t_id].sum().item())
                    pair_in_pass = _apply_closed_loop_precision_to_grid(pair, v_idx_ref, c_idx, tmat)

                frozen = _st["frozen_blocks"]
                if bool(frozen.any()) and _st["prev_pair_v"] is not None:
                    # True per-block frozen semantics: frozen chain blocks stay pinned across all 48/64 blocks!
                    _st["frozen_area_sum"] += float(block_areas[frozen].sum().item())
                    fmask = _build_frozen_token_mask(int(pair.shape[0]), v_idx_ref, c_idx, frozen, pair.device)
                    act = trunk_gpu.working_copy(pair_in_pass, policy.dtype, inplace=inplace)
                    s_act = (
                        trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
                        if single is not None
                        else None
                    )
                    # Pin frozen blocks to previous pass's settled Z values before block 0 and after every block.
                    prev_gpu = _st["prev_pair_v"].to(device=act.device, dtype=act.dtype)
                    pinned_full = act.clone()
                    pinned_full[v_idx_ref[:, None], v_idx_ref[None, :]] = prev_gpu
                    del prev_gpu
                    act = torch.where(fmask.unsqueeze(-1), pinned_full, act)
                    for blk in blocks:
                        act, s_act = trunk_gpu._pairformer_iteration(
                            blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias,
                        )
                        act = torch.where(fmask.unsqueeze(-1), pinned_full, act)
                    del pinned_full, fmask
                    out_p, out_s = act, s_act
                else:
                    out_p, out_s = orig_pf_stack(
                        blocks, pair_in_pass, single, pair_mask, seq_mask,
                        policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                    )

                # Apply closed-loop adaptive precision to post-pass Z as well (recycle-boundary quantized pass output).
                if _cfg["adaptive_prec"]:
                    out_p = _apply_closed_loop_precision_to_grid(out_p, v_idx_ref, c_idx, _st["tier_mat"])

                cur_p_v = out_p[v_idx_ref][:, v_idx_ref].detach().cpu()
                cur_s_v = out_s[v_idx_ref].detach().cpu() if out_s is not None else None
                cur_c_v = _compute_contact_valid(out_p, seq_mask, v_idx_ref)
                c_max_cf = chain_contact_matrix(cur_c_v, c_idx)
                blk_cat_cf, _ = classify_chain_blocks(c_max_cf, c_idx, n_v_ref, p_thr=float(_cfg["freeze_distant_p"] or 0.10))

                # Update closed-loop decisions for NEXT pass purely from live delta_{c1, c2}(r) & contact graph!
                if _st["prev_pair_v"] is not None:
                    deltas = compute_chain_block_deltas(cur_p_v, _st["prev_pair_v"], c_idx)
                    if _cfg["freeze_intra_tau"] is not None:
                        tau = float(_cfg["freeze_intra_tau"])
                        for i in range(m_chains):
                            if float(deltas[i, i].item()) < tau:
                                _st["frozen_blocks"][i, i] = True
                    if _cfg["freeze_distant_p"] is not None and _st["prev_blk_cat"] is not None:
                        flips = int((blk_cat_cf != _st["prev_blk_cat"]).sum().item()) // 2
                        if flips == 0:
                            _st["frozen_blocks"] |= (blk_cat_cf == 2)
                    if _cfg["adaptive_prec"]:
                        _st["tier_mat"] = _choose_closed_loop_tiers(deltas, _st["prev_deltas"])
                    _st["prev_deltas"] = deltas

                _st["prev_pair_v"] = cur_p_v
                _st["prev_blk_cat"] = blk_cat_cf
                if p_idx == recycles:
                    _st["final_pair_v"] = cur_p_v
                    _st["final_single_v"] = cur_s_v
                    _st["final_contact_v"] = cur_c_v
                    if model_name == "boltz2":
                        raise _StopAfterTrunkRecycles()
                return out_p, out_s

            t_cf = time.perf_counter()
            _run_trunk_once(cf_pf_wrapper)
            tot_pass_area = float((recycles + 1) * n2_tot)
            rec_cf: dict[str, Any] = {
                "elapsed_s": round(time.perf_counter() - t_cf, 2),
                "frozen_n2_area_frac": round(cf_state["frozen_area_sum"] / tot_pass_area, 4),
                "pair_rel_rmse": _score_pair_by_category(cf_state["final_pair_v"], final_p, final_cat),
                "single_rel_rmse": _rel_rmse(cf_state["final_single_v"], final_s)
                if (cf_state["final_single_v"] is not None and final_s is not None)
                else None,
                "contact_scores": _score_contact_jaccard(cf_state["final_contact_v"], final_c, final_cat),
            }
            if cfg["adaptive_prec"]:
                rec_cf["tier_area_frac"] = {
                    "4b_0lo": round(cf_state["tier_area_sums"][0] / tot_pass_area, 4),
                    "fp8_0lo": round(cf_state["tier_area_sums"][1] / tot_pass_area, 4),
                    "4b_4b_polish": round(cf_state["tier_area_sums"][2] / tot_pass_area, 4),
                }
            b2_results[arm_name] = rec_cf
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    params_ref.clear()
    af3_ref.clear()
    batch_ref.clear()
    config_ref.clear()
    del params, config, batch, af3_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "num_recycles": recycles,
        "probe_recycle": target_probe_pass,
        "elapsed_s": elapsed_s,
        **_query_gpu_stats(device),
        "trimul_summary": _aggregate_trimul(trimul_cells),
        "trimul_cells": trimul_cells,
        "triattn_summary": _aggregate_triattn(triattn_cells),
        "triattn_cells": triattn_cells,
        "b1_chain_anatomy": b1_pass_logs,
        "b2_counterfactuals": b2_results,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 68: Diagonal-Excised O(N^3) Compute & Closed-Loop Chain-Block Probe")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate68_diag_chain"))
    p.add_argument("--weights", type=Path, default=None, help="Explicit weights path (single model)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-recycles", type=int, default=None)
    p.add_argument("--probe-recycle", type=int, default=1)
    p.add_argument("--trimul-rows", type=int, default=DEFAULT_TRIMUL_ROWS)
    p.add_argument("--triattn-rows", type=int, default=DEFAULT_TRIATTN_ROWS)
    p.add_argument("--skip-b2", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"gate68_{args.case_dir.name}_results.json"

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    if args.weights is not None and len(models) != 1:
        raise ValueError("--weights applies only when running a single model")
    dev = torch.device(args.device)

    results: dict[str, Any] = {}
    for model_name in models:
        res = run_model_probe(
            model_name,
            case_dir=args.case_dir,
            backend=args.backend,
            device=dev,
            weights_path=args.weights,
            seed=args.seed,
            num_recycles=args.num_recycles,
            probe_recycle=args.probe_recycle,
            trimul_rows=args.trimul_rows,
            triattn_rows=args.triattn_rows,
            skip_b2=args.skip_b2,
        )
        results[model_name] = res
        tms = res["trimul_summary"]
        tas = res["triattn_summary"]
        print(
            f"[{model_name}] TriMul perrow_i8 raw={tms['perrow_int8_raw']['rule7_pass']}/{tms['perrow_int8_raw']['total']} "
            f"w0={tms['perrow_int8_w0']['rule7_pass']}/{tms['perrow_int8_w0']['total']} "
            f"w4={tms['perrow_int8_w4']['rule7_pass']}/{tms['perrow_int8_w4']['total']} | "
            f"TriAttn qkv_fp8 raw={tas['qkv_fp8_raw']['rule7_pass']}/{tas['qkv_fp8_raw']['total']} "
            f"w4={tas['qkv_fp8_w4']['rule7_pass']}/{tas['qkv_fp8_w4']['total']} "
            f"lse_k15={tas['fullz_lse_qkv_fp8__bias_top__k15']['rule7_pass']}/{tas['fullz_lse_qkv_fp8__bias_top__k15']['total']}"
        )

    verdict = evaluate_gate68_verdict(results)
    payload = {
        "gate": "gate68_diag_compute_and_chain",
        "rule_b_bar": RULE_B_BAR,
        "rule_7_bar": RULE_7_BAR,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "case": args.case_dir.name,
        "models": results,
        "verdict": verdict,
        "passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Gate 68 verdict={verdict} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
