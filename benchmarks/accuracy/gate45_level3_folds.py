"""Gate 45 Part A: Level-3 paired full-model AF3 folds (Track B1 vs Track B2 Fork Decider).

Runs full DeepMind-settings StreamFold AF3 (11 trunk passes, 5 diffusion samples, 200 steps, same featurized batch,
released af3.bin.zst weights, GPU, and generator seed) without editing src/, comparing exact untouched BF16 control
against full-op quantized Pairformer arms:
  - control_bf16     : exact untouched FastPolicy() BF16 control
  - mxfp8_e4m3_full  : negative control (OCP MXFP8 E4M3 1x32 UE8M0 on TriMul a/b, TriAttn Q/K/V/B, and Z across 11/11)
  - e2m5_full        : Track B2 hero (MXFP8 E2M5 1x32 UE8M0 across all 11/11 passes)
  - symsplit_6bit    : Track B1+B2 hero (upper-triangle S=INT8 + A=INT4 = 6.0 eff bits/entry on Z and TriAttn B, 11/11)
  - h5_mxfp8_p0_pol2 : Track B1 contraction (Pass 0 clean BF16 + Passes 1..8 MXFP8 E4M3 + Passes 9..10 clean BF16)
  - h5_nvfp4_p0_pol2 : Track B1 moonshot (Pass 0 clean BF16 + Passes 1..8 NVFP4 1x16 + Passes 9..10 clean BF16)
  - h5_int8_p0_pol2  : Track B1 commodity floor (Pass 0 clean BF16 + Passes 1..8 INT8 1x32 + Passes 9..10 clean BF16)

Writes real mmCIFs (benchmarks/fuse/write_mmcif.py), scores TM-score / CA lDDT / ranking_score via USalign
(benchmarks/accuracy/score_structures.py --all-samples), and scores heavy-atom clashes / bond-distance / bond-angle
outliers against the pinned CCP4 monomer library (SHA256 5d8548eb...). Saves JSON incrementally after every arm.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch, output_arrays, padded_batch, save_outputs  # noqa: E402

from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _repo_clean_state,
    _round_e4m3,
    quant_nvfp4,
)
from benchmarks.accuracy.triop_xray_probe import CUSTOM_FP_SPECS, INT_QMAX, custom_fp_max  # noqa: E402
from benchmarks.kernels.triattn_mp_fold_check import (  # noqa: E402
    _read_accuracy_csv,
    _run_cmd,
    _score_geometry_rows,
)
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationStages  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 2**30

TARGET_SPECS: dict[str, dict[str, str]] = {
    "7NU0": {
        "name": "7nu0",
        "bundle": "run/accuracy_t3/features/7NU0",
        "batch_tpl": "7nu0_seed-{seed}_batch.pkl.zst",
        "fold_input": "run/accuracy_t3/inputs/7NU0.json",
        "targets_tsv": "run/accuracy_t3/targets_fuse.tsv",
    },
    "L1": {
        "name": "7uxt-assembly1",
        "bundle": "run/accuracy_long_20260924/features/L1",
        "batch_tpl": "7uxt-assembly1_seed-{seed}_batch.pkl.zst",
        "fold_input": "run/accuracy_long_20260924/inputs/L1.json",
        "targets_tsv": "run/accuracy_long_20260924/targets.tsv",
    },
}


@dataclass(frozen=True)
class Gate45Arm:
    name: str
    kind: str  # "control" | "full_op" | "symsplit"
    fmt: str | None = None
    quant_passes: tuple[int, ...] | None = None  # None -> all passes
    sym_fmt: str = "int8_1x32"
    anti_fmt: str = "int4_1x32"


GATE45_ARMS: dict[str, Gate45Arm] = {
    "control_bf16": Gate45Arm(name="control_bf16", kind="control"),
    "mxfp8_e4m3_full": Gate45Arm(name="mxfp8_e4m3_full", kind="full_op", fmt="mxfp8_e4m3_1x32", quant_passes=None),
    "e2m5_full": Gate45Arm(name="e2m5_full", kind="full_op", fmt="mxfp8_e2m5_1x32", quant_passes=None),
    "symsplit_6bit": Gate45Arm(
        name="symsplit_6bit", kind="symsplit", sym_fmt="int8_1x32", anti_fmt="int4_1x32", quant_passes=None
    ),
    "nvfp4_full": Gate45Arm(name="nvfp4_full", kind="full_op", fmt="nvfp4_1x16", quant_passes=None),
    "h5_mxfp8_p0_pol2": Gate45Arm(
        name="h5_mxfp8_p0_pol2", kind="full_op", fmt="mxfp8_e4m3_1x32", quant_passes=(1, 2, 3, 4, 5, 6, 7, 8)
    ),
    "h5_nvfp4_p0_pol2": Gate45Arm(
        name="h5_nvfp4_p0_pol2", kind="full_op", fmt="nvfp4_1x16", quant_passes=(1, 2, 3, 4, 5, 6, 7, 8)
    ),
    "h5_int8_p0_pol2": Gate45Arm(
        name="h5_int8_p0_pol2", kind="full_op", fmt="int8_1x32", quant_passes=(1, 2, 3, 4, 5, 6, 7, 8)
    ),
}


def should_quantize_pass(arm: Gate45Arm, pass_idx: int) -> bool:
    if arm.kind == "control":
        return False
    if arm.quant_passes is None:
        return True
    return pass_idx in arm.quant_passes


# ------------------------------------------------------------------ Fast GPU FP32 Quantizers (exact grid match)


def round_custom_fp_f32(
    x: torch.Tensor,
    ebits: int,
    mbits: int,
    *,
    finite_all: bool = True,
) -> torch.Tensor:
    """Fast FP32 rounding to an arbitrary finite subnormal+normal binary float grid (ties to even)."""
    if ebits == 4 and mbits == 3 and not finite_all:
        return _round_e4m3(x)
    bias = (1 << (ebits - 1)) - 1
    emin = 1 - bias
    max_val = custom_fp_max(ebits, mbits, finite_all=finite_all)
    xf = x.float()
    mag = xf.abs().clamp(max=max_val)
    exp = torch.floor(torch.log2(mag.clamp_min(2.0 ** (emin - mbits - 4)))).clamp(min=emin)
    step = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), (exp - mbits).to(torch.int32))
    q_mag = torch.round(mag / step) * step
    q_mag = torch.where(mag == 0.0, torch.zeros_like(q_mag), q_mag.clamp(max=max_val))
    return torch.copysign(q_mag, xf)


def quant_last_dim_f32(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Fast GPU fake-quantization along the last axis in exact Gate 44 format semantics."""
    if fmt == "nvfp4_1x16":
        return quant_nvfp4(x.float(), group_size=16).to(x.dtype)

    orig_shape = x.shape
    last = orig_shape[-1]
    group = 32
    pad = (-last) % group
    xf = x.float()
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    g = xf.reshape(-1, xf.shape[-1] // group, group)
    amax = g.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0

    if fmt in ("int8_1x32", "int4_1x32", "mxint8_1x32", "mxint6_1x32"):
        use_ue8m0 = fmt.startswith("mx")
        base = fmt.removeprefix("mx").split("_")[0]
        qmax = INT_QMAX[base]
        raw_scale = amax / qmax
        if use_ue8m0:
            scale_exp = torch.ceil(torch.log2(raw_scale.clamp_min(2.0**-126))).to(torch.int32)
            scale = torch.where(
                nz,
                torch.ldexp(torch.ones_like(raw_scale, dtype=torch.float32), scale_exp),
                torch.ones_like(amax),
            )
        else:
            scale = torch.where(nz, raw_scale.clamp_min(1e-12), torch.ones_like(amax))
        q = torch.round(g / scale).clamp(-qmax, qmax) * scale
    elif fmt == "mxfp8_e4m3_1x32":
        max_val = 448.0
        raw_scale = amax / max_val
        scale_exp = torch.ceil(torch.log2(raw_scale.clamp_min(2.0**-126))).to(torch.int32)
        scale = torch.where(
            nz,
            torch.ldexp(torch.ones_like(raw_scale, dtype=torch.float32), scale_exp),
            torch.ones_like(amax),
        )
        q = _round_e4m3(g / scale) * scale
    elif fmt in CUSTOM_FP_SPECS:
        ebits, mbits, _unsigned, finite_all, use_ue8m0 = CUSTOM_FP_SPECS[fmt]
        max_val = custom_fp_max(ebits, mbits, finite_all=finite_all)
        raw_scale = amax / max_val
        if use_ue8m0:
            scale_exp = torch.ceil(torch.log2(raw_scale.clamp_min(2.0**-126))).to(torch.int32)
            scale = torch.where(
                nz,
                torch.ldexp(torch.ones_like(raw_scale, dtype=torch.float32), scale_exp),
                torch.ones_like(amax),
            )
        else:
            scale = torch.where(nz, raw_scale.clamp_min(1e-12), torch.ones_like(amax))
        q = round_custom_fp_f32(g / scale, ebits, mbits, finite_all=finite_all) * scale
    else:
        raise ValueError(f"unsupported Gate 45 format {fmt!r}")

    q = q.reshape(*xf.shape)
    if pad:
        q = q[..., :last]
    return q.reshape(orig_shape).to(x.dtype)


def quant_axis_f32(x: torch.Tensor, fmt: str, *, dim: int) -> torch.Tensor:
    if dim == -1 or dim == x.ndim - 1:
        return quant_last_dim_f32(x, fmt)
    xt = x.movedim(dim, -1).contiguous()
    return quant_last_dim_f32(xt, fmt).movedim(-1, dim).contiguous()


def quant_symmetry_split_2d(
    x: torch.Tensor,
    valid_2d: torch.Tensor | None,
    *,
    sym_fmt: str = "int8_1x32",
    anti_fmt: str = "int4_1x32",
    channels_last: bool = True,
) -> torch.Tensor:
    """Symmetry-split quantization simulating upper-triangle storage of S (sym_fmt) + A (anti_fmt).

    For a 2D pair grid [N, N, C] (channels_last=True) or [H, N, N] (channels_last=False):
      S = 0.5 * (X + X^T), A = 0.5 * (X - X^T).
    We quantize only the upper triangle (i <= j) in sym_fmt / anti_fmt, mirror S_ji = S_ij and A_ji = -A_ij
    (with A_ii = 0), and reconstruct X_hat = S_q + A_q. This guarantees exact upper-triangular residency semantics.
    """
    dtype = x.dtype
    xf = x.float()
    if channels_last:
        n = xf.shape[0]
        if valid_2d is not None:
            xf = xf * valid_2d[:, :, None].to(torch.float32)
        s = 0.5 * (xf + xf.transpose(0, 1))
        a = 0.5 * (xf - xf.transpose(0, 1))
        # Quantize upper triangle (i <= j) along channel axis, then mirror cleanly.
        sq_all = quant_last_dim_f32(s, sym_fmt)
        aq_all = quant_last_dim_f32(a, anti_fmt)
        triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool))
        strict_triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
        sq = torch.where(triu[:, :, None], sq_all, sq_all.transpose(0, 1))
        aq = torch.where(strict_triu[:, :, None], aq_all, -aq_all.transpose(0, 1))
        aq = torch.where(torch.eye(n, device=x.device, dtype=torch.bool)[:, :, None], torch.zeros_like(aq), aq)
        out = sq + aq
        if valid_2d is not None:
            out = torch.where(valid_2d[:, :, None], out, x.float())
        return out.to(dtype)

    # [H, N, N] pair bias: quantize along last axis k in upper triangle (i <= j), mirror S_ji = S_ij, A_ji = -A_ij.
    n = xf.shape[-1]
    if valid_2d is not None:
        xf = xf * valid_2d[None, :, :].to(torch.float32)
    s = 0.5 * (xf + xf.transpose(-1, -2))
    a = 0.5 * (xf - xf.transpose(-1, -2))
    sq_all = quant_last_dim_f32(s, sym_fmt)
    aq_all = quant_last_dim_f32(a, anti_fmt)
    triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool))
    strict_triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
    sq = torch.where(triu[None], sq_all, sq_all.transpose(-1, -2))
    aq = torch.where(strict_triu[None], aq_all, -aq_all.transpose(-1, -2))
    aq = torch.where(torch.eye(n, device=x.device, dtype=torch.bool)[None], torch.zeros_like(aq), aq)
    out = sq + aq
    if valid_2d is not None:
        out = torch.where(valid_2d[None], out, x.float())
    return out.to(dtype)


# ------------------------------------------------------------------ Full-Op Quantized TriMul & TriAttn Mirrors


def quantized_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    outgoing: bool,
    policy: FastPolicy,
    conventions,
    fmt: str | None,
) -> torch.Tensor:
    """Bit-exact mirror of src/ops/triangle.py:triangle_multiplication when fmt=None; else quantizes a, b along k."""
    if fmt is None:
        return gpu.triangle_multiplication(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    if policy.backend == "torch":
        c = act.shape[-1]
        fv = conventions.triangle_multiplication_fast_variance
        from src.kernels.primitives import gated_linear_unit, layer_norm, linear

        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fv)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * pair_mask[None].to(act.dtype)
        p = p.reshape(c, 2, *p.shape[1:])
        a, b = p[:, 0], p[:, 1]
        k_dim = -1 if outgoing else 1
        a = quant_axis_f32(a, fmt, dim=k_dim)
        b = quant_axis_f32(b, fmt, dim=k_dim)
        out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a, b)
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fv)
        update = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(update)

    n, _, c = act.shape
    band = n if policy.trimul_band_rows is None else min(policy.trimul_band_rows, n)
    stages = TriangleMultiplicationStages(
        w, act, contraction=policy.trimul_contraction, fast_variance=conventions.triangle_multiplication_fast_variance
    )
    mask = pair_mask.to(act.dtype)
    k_dim = -1 if outgoing else 1
    b = stages.operand(act, mask).view(c, n, n)
    b = quant_axis_f32(b, fmt, dim=k_dim)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, mask_rows = act[r0 : r0 + rb], mask[r0 : r0 + rb]
            a = stages.operand_a(rows, mask_rows).view(c, rb, n)
            a = quant_axis_f32(a, fmt, dim=-1)
            cij = stages.bmm(a, b.transpose(1, 2))
        else:
            rows, mask_rows = act[:, r0 : r0 + rb], mask[:, r0 : r0 + rb]
            a = stages.operand_a(rows, mask_rows).view(c, n, rb)
            a = quant_axis_f32(a, fmt, dim=1)
            cij = stages.bmm(b.transpose(1, 2), a)
        del a
        stages._epilogue(cij, rows, rows, True)
        del cij
    del b
    return act


def quantized_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    policy: FastPolicy,
    conventions,
    qkv_fmt: str | None,
    bias_mode: str,  # "none" | "fmt" | "symsplit"
    bias_fmt: str | None = None,
    sym_fmt: str = "int8_1x32",
    anti_fmt: str = "int4_1x32",
    valid_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact mirror of src/ops/triangle.py:triangle_attention when qkv_fmt=None and bias_mode='none'."""
    if qkv_fmt is None and bias_mode == "none":
        return gpu.triangle_attention(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    n = act.shape[0]
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=policy.backend,
        **conventions.triangle_attention(),
    )
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    if bias_mode == "fmt":
        assert bias_fmt is not None
        bias = quant_last_dim_f32(bias, bias_fmt)
    elif bias_mode == "symsplit":
        bias = quant_symmetry_split_2d(bias, valid_2d, sym_fmt=sym_fmt, anti_fmt=anti_fmt, channels_last=False)
    elif bias_mode != "none":
        raise ValueError(f"unknown bias_mode {bias_mode!r}")

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    key_mask = attn.key_mask
    if transpose and not attn.key_mask_swapped:
        key_mask = key_mask.transpose(0, 1).contiguous()
    use_bias = bias.transpose(-1, -2) if (transpose and not attn.bias_from_untransposed) else bias

    for r0 in range(0, n, policy.band_rows):
        band = min(policy.band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]

        def by_head(t: torch.Tensor) -> torch.Tensor:
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        proj = layer_norm_linear(
            rows, attn.w.norm_scale, attn.w.norm_offset, attn.w_qkvg,
            fast_variance=attn.fast_variance, backend=attn.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        qh, kh, vh = by_head(q), by_head(k), by_head(v)
        if qkv_fmt is not None:
            qh = quant_last_dim_f32(qh.contiguous(), qkv_fmt)
            kh = quant_last_dim_f32(kh.contiguous(), qkv_fmt)
            # Quantize V along contraction axis N (-2) to mirror hardware PV contraction.
            vh = quant_axis_f32(vh.contiguous(), qkv_fmt, dim=-2)
        out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=rows.dtype)
        flash_attention(
            qh, kh, vh,
            bias=use_bias[None].expand(band, heads, n, n),
            key_mask=key_mask[r0 : r0 + band],
            mask_mode=attn.mask_mode,
            backend=attn.backend,
            out=by_head(out),
            batch_group=attn.batch_group,
            **attn._tile_keywords,
        )
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=attn.backend)
        del proj, q, k, v, gate, qh, kh, vh, out
    del bias
    return act


def run_quantized_pairformer_block(
    w_blk,
    pair_w: torch.Tensor,
    pair_mask: torch.Tensor,
    single_w: torch.Tensor,
    s_mask: torch.Tensor,
    policy: FastPolicy,
    arm: Gate45Arm,
    valid_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one AF3 Pairformer block under the requested Gate 45 quantization arm."""
    pw = w_blk.pair
    if arm.kind == "full_op":
        assert arm.fmt is not None
        pair_w = quant_last_dim_f32(pair_w, arm.fmt)
        quantized_triangle_multiplication(
            pair_w, pair_mask, pw.triangle_multiplication_outgoing,
            outgoing=True, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, fmt=arm.fmt,
        )
        quantized_triangle_multiplication(
            pair_w, pair_mask, pw.triangle_multiplication_incoming,
            outgoing=False, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, fmt=arm.fmt,
        )
        quantized_triangle_attention(
            pair_w, pair_mask, pw.triangle_attention_starting,
            transpose=False, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
            qkv_fmt=arm.fmt, bias_mode="fmt", bias_fmt=arm.fmt, valid_2d=valid_2d,
        )
        quantized_triangle_attention(
            pair_w, pair_mask, pw.triangle_attention_ending,
            transpose=True, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
            qkv_fmt=arm.fmt, bias_mode="fmt", bias_fmt=arm.fmt, valid_2d=valid_2d,
        )
        gpu.transition(pw.pair_transition, pair_w, policy, AF3_TRUNK_CONVENTIONS)
    elif arm.kind == "symsplit":
        pair_w = quant_symmetry_split_2d(
            pair_w, valid_2d, sym_fmt=arm.sym_fmt, anti_fmt=arm.anti_fmt, channels_last=True
        )
        gpu.triangle_multiplication(
            pw.triangle_multiplication_outgoing, pair_w, pair_mask,
            outgoing=True, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
        )
        gpu.triangle_multiplication(
            pw.triangle_multiplication_incoming, pair_w, pair_mask,
            outgoing=False, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
        )
        quantized_triangle_attention(
            pair_w, pair_mask, pw.triangle_attention_starting,
            transpose=False, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
            qkv_fmt=None, bias_mode="symsplit", sym_fmt=arm.sym_fmt, anti_fmt=arm.anti_fmt, valid_2d=valid_2d,
        )
        quantized_triangle_attention(
            pair_w, pair_mask, pw.triangle_attention_ending,
            transpose=True, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
            qkv_fmt=None, bias_mode="symsplit", sym_fmt=arm.sym_fmt, anti_fmt=arm.anti_fmt, valid_2d=valid_2d,
        )
        gpu.transition(pw.pair_transition, pair_w, policy, AF3_TRUNK_CONVENTIONS)
    else:
        return gpu._pairformer_iteration(w_blk, pair_w, pair_mask, single_w, s_mask, policy, AF3_TRUNK_CONVENTIONS)

    # Single track unchanged (BF16/FP32 exact as in gpu._pairformer_iteration)
    pair_logits = gpu._single_pair_logits(w_blk, pair_w, policy, AF3_TRUNK_CONVENTIONS)
    single_w = gpu.single_attention(w_blk.single_attention, single_w, s_mask, pair_logits, policy, AF3_TRUNK_CONVENTIONS)
    del pair_logits
    single_w = gpu.transition(w_blk.single_transition, single_w, policy, AF3_TRUNK_CONVENTIONS, update_mask=s_mask)
    return pair_w, single_w


# ------------------------------------------------------------------ Full Level-3 Fold + Scoring Driver


def _build_arm_trunk_ops(base_ops, fast_pol: FastPolicy, arm: Gate45Arm, valid_2d: torch.Tensor):
    if arm.kind == "control":
        return base_ops
    pass_counter = {"idx": 0}

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1
        if not should_quantize_pass(arm, pidx):
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
        for w_blk in blocks:
            pair_w, single_w = run_quantized_pairformer_block(
                w_blk, pair_w, pair_mask, single_w, s_mask, fast_pol, arm, valid_2d
            )
        return pair_w, single_w

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def _fold_and_score_arm(
    *,
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    batch: dict,
    valid_2d: torch.Tensor,
    bucket: int,
    run_bucket: int,
    draws: dict,
    features_sha256: str | None,
    arm: Gate45Arm,
    tid: str,
    spec: dict[str, str],
    seed: int,
    num_recycles: int,
    num_samples: int,
    num_steps: int,
    out_dir: Path,
    repo: Path,
    data: Path,
    monlib: Path | None,
    monlib_sha: str | None,
) -> dict:
    af3_repo = repo / "benchmarks-models/alphafold3"
    af3_py = af3_repo / ".venv/bin/python"
    usalign = data / "tools/USalign/USalign"
    bundle = data / spec["bundle"]
    fold_input = data / spec["fold_input"]
    targets_tsv = data / spec["targets_tsv"]

    arm_dir = out_dir / f"{tid}_seed{seed}" / arm.name
    prog_dir = arm_dir / "streamfold" / tid
    raw_dir = prog_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_npz = raw_dir / f"{spec['name']}_seed-{seed}_output.npz"

    device = batch["seq_mask"].device
    model.trunk_ops = _build_arm_trunk_ops(base_ops, fast_pol, arm, valid_2d)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    g = torch.Generator(device=device).manual_seed(seed)
    outputs = model(
        batch,
        num_recycles=num_recycles,
        generator=g,
        sampling={
            "num_samples": num_samples,
            "num_steps": num_steps,
            "cache_pair_logits": True,
            "cache_pair_cond": True,
            "cache_static": True,
            **draws,
        },
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    arrays = output_arrays(outputs, run_bucket, bucket, model.params.identifier)
    save_outputs(out_npz, arrays)
    pos_key = "diffusion_samples/atom_positions"
    pos_finite = bool(np.isfinite(arrays[pos_key]).all()) if pos_key in arrays else True
    meta_sidecar = {
        "fold_input_sha256": hashlib.sha256(fold_input.read_bytes()).hexdigest(),
        "seed": seed,
        "bucket": bucket,
        "positions_finite": pos_finite,
        "arm": arm.name,
        "wall_s": wall_s,
    }
    if features_sha256:
        meta_sidecar["features_sha256"] = features_sha256
    out_npz.with_suffix(".json").write_text(json.dumps(meta_sidecar, indent=2) + "\n", encoding="utf-8")
    del outputs, arrays
    if device.type == "cuda":
        torch.cuda.empty_cache()

    (prog_dir / "job.txt").write_text(f"slurm_job={os.environ.get('SLURM_JOB_ID', 'local')}\n", encoding="utf-8")
    cpu_env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(af3_repo / "src"),
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    _run_cmd(
        [
            str(af3_py), str(repo / "benchmarks/fuse/write_mmcif.py"),
            "--af3-repo", str(af3_repo), "--fold-input", str(fold_input),
            "--features", str(bundle), "--results", str(raw_dir),
            "--output-dir", str(prog_dir), "--seeds", str(seed),
        ],
        cwd=repo, env=cpu_env, log=arm_dir / "write.log",
    )
    acc_csv = arm_dir / "accuracy.csv"
    single_tsv = arm_dir / f"{tid}.tsv"
    matched = [ln for ln in targets_tsv.read_text(encoding="utf-8").splitlines() if ln.split() and ln.split()[0] == tid]
    if not matched:
        raise RuntimeError(f"target {tid} not found in {targets_tsv}")
    single_tsv.write_text("\n".join(matched) + "\n", encoding="utf-8")
    _run_cmd(
        [
            str(af3_py), str(repo / "benchmarks/accuracy/score_structures.py"),
            "--root", str(arm_dir), "--targets", str(single_tsv),
            "--programs", "streamfold", "--residue-match", "align",
            "--reference-numbering", "label", "--usalign", str(usalign),
            "--csv", str(acc_csv), "--all-samples",
        ],
        cwd=repo, env=cpu_env, log=arm_dir / "score.log",
    )
    rows = _read_accuracy_csv(acc_csv)
    geom = None
    geom_error = None
    if monlib is not None and monlib.is_dir():
        try:
            geom = _score_geometry_rows(
                rows, repo=repo, data=data, monlib=monlib, monlib_sha=monlib_sha, out_dir=arm_dir
            )
        except RuntimeError as exc:
            # Targets with metal ions (e.g. 7NU0 Mg) are outside geometry_mapping's heavy-element set;
            # record the exact refusal honestly rather than discarding the scored USalign TM/lDDT rows.
            lines = [ln for ln in str(exc).splitlines() if ln.strip()]
            geom_error = lines[-1] if lines else str(exc)
    top = next((r for r in rows if r["top_ranked"]), rows[0])
    geom_summary = None
    if geom:
        clashes = [geom[r["sample"]]["atom_pair_clashes"]["affected"] for r in rows]
        bonds = [geom[r["sample"]]["bond_distance_outliers"]["affected"] for r in rows]
        angles = [geom[r["sample"]]["bond_angle_outliers"]["affected"] for r in rows]
        geom_summary = {
            "mean_clashes": round(statistics.mean(clashes), 2),
            "max_clashes": max(clashes),
            "max_bond_outliers": max(bonds),
            "max_angle_outliers": max(angles),
            "per_sample": geom,
        }
    elif geom_error:
        geom_summary = {"skipped_reason": geom_error}
    return {
        "arm": arm.name,
        "kind": arm.kind,
        "fmt": arm.fmt,
        "quant_passes": list(arm.quant_passes) if arm.quant_passes is not None else "all",
        "wall_s": wall_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "top_tm_score": top["tm_score"],
        "mean_tm_score": round(statistics.mean(r["tm_score"] for r in rows), 5),
        "top_lddt": top["lddt"],
        "mean_lddt": round(statistics.mean(r["lddt"] for r in rows), 5),
        "top_ranking_score": top["ranking_score"],
        "top_sample": top["sample"],
        "samples": rows,
        "geometry": geom_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--repo", type=Path, default=Path("/home/tae/boltz-cp"))
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--targets", default="7NU0,L1")
    ap.add_argument(
        "--arms-7nu0",
        default="control_bf16,mxfp8_e4m3_full,e2m5_full,symsplit_6bit,h5_mxfp8_p0_pol2,h5_nvfp4_p0_pol2,h5_int8_p0_pol2",
    )
    ap.add_argument(
        "--arms-l1",
        default="control_bf16,mxfp8_e4m3_full,e2m5_full,symsplit_6bit,h5_mxfp8_p0_pol2,h5_nvfp4_p0_pol2",
    )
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
    args = ap.parse_args()

    commit, dirty = _repo_clean_state()
    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 45-A] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)

    cfg = OfficialAF3Config()
    fast_pol = FastPolicy(backend="triton" if device.type == "cuda" else "torch", dtype=torch.bfloat16)
    model = Model(params, config=cfg, policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    payload: dict = {
        "gate": "gate45_partA_level3_folds",
        "level": "Level-3 (whole-model AF3 folds, USalign TM-score & CA lDDT, pinned CCP4 geometry)",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "seed": args.seed,
        "recycles": args.recycles,
        "samples": args.samples,
        "steps": args.steps,
        "targets": {},
    }

    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    for tid in target_list:
        spec = TARGET_SPECS[tid]
        arm_names_str = args.arms_7nu0 if tid == "7NU0" else args.arms_l1
        arm_names = [x.strip() for x in arm_names_str.replace(":", ",").split(",") if x.strip()]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_batch(batch_path)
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
        payload["targets"][tid] = t_rec

        for aname in arm_names:
            arm = GATE45_ARMS[aname]
            print(f"\n[Gate 45-A] folding {tid} (N={n_valid}) arm={aname} ...", flush=True)
            rec = _fold_and_score_arm(
                model=model, base_ops=base_ops, fast_pol=fast_pol,
                batch=batch, valid_2d=valid_2d, bucket=bucket, run_bucket=run_b, draws=draws,
                features_sha256=raw_payload.get("features_sha256"), arm=arm,
                tid=tid, spec=spec, seed=args.seed,
                num_recycles=args.recycles, num_samples=args.samples, num_steps=args.steps,
                out_dir=args.out_dir, repo=args.repo, data=args.data,
                monlib=args.monlib if args.monlib.is_dir() else None,
                monlib_sha=args.monlib_sha256,
            )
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
            if rec["geometry"]:
                gs = rec["geometry"]
                if "mean_clashes" in gs:
                    g_str = f" clashes={gs['mean_clashes']} bonds={gs['max_bond_outliers']} angles={gs['max_angle_outliers']}"
                elif "skipped_reason" in gs:
                    g_str = f" geom_skipped=({gs['skipped_reason']})"
            d_str = ""
            if aname in t_rec["deltas_vs_control"]:
                dv = t_rec["deltas_vs_control"][aname]
                d_str = f" | dMeanTM={dv['d_mean_tm']:+.4f} dTopTM={dv['d_top_tm']:+.4f}"
            print(
                f"  -> [{tid} {aname}] {rec['wall_s']}s alloc={rec['peak_allocated_gib']}GiB "
                f"topTM={rec['top_tm_score']:.4f} meanTM={rec['mean_tm_score']:.4f} "
                f"meanLDDT={rec['mean_lddt']:.4f}{g_str}{d_str}",
                flush=True,
            )
            # Save incrementally after every single arm!
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del batch, raw_payload, padded_arrays, valid_2d
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== Gate 45-A complete: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
