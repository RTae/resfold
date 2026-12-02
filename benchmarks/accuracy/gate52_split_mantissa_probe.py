"""Gate 52: Unified Split-Mantissa CPU/GPU Co-Execution Gate (Part A Trunk + Part B Diffusion).

Tests the two highest-risk scientific claims of a unified whole-pipeline GPU+CPU split-mantissa architecture
across BOTH AlphaFold 3 phases on paired full-model folds (7NU0 N=918 and L1 N=1,872; 11 trunk passes,
5 diffusion samples x 200 steps, seed 1, USalign TM-score & CA lDDT, pinned CCP4 geometry) with ZERO edits to src/:

  Part A (Trunk — Split-Mantissa Pair State Z with CPU Error-Feedback + 4-bit TriAttn Bias B):
    - control_bf16         : Exact untouched FastPolicy(BF16) control.
    - z_mxfp8_sub_no_ef    : Negative control — sublayer MXFP8 E4M3 (1x32) on Z across 11/11, NO error feedback.
    - z_mxfp8_sub_ef       : Sublayer MXFP8 E4M3 Z_hi + FP32 CPU mantissa error-feedback Z_lo across 11/11.
    - z_int4_sub_no_ef     : Negative control — sublayer INT4 (1x32) on Z across 11/11, NO error feedback.
    - z_int4_sub_ef        : Sublayer INT4 (1x32) Z_hi + FP32 CPU mantissa error-feedback Z_lo across 11/11.
    - z_int4_p1_8_no_ef    : Control — p1..p8 block-quantized INT4 Z (NO error feedback) + p9..p10 BF16 polish.
    - z_int4_p1_8_ef_blk   : Hero — p1..p8 INT4 Z_hi + block-level CPU error-feedback Z_lo + p9..p10 BF16 restore.
    - triattn_b_int4_all   : Clean Z + INT4 (1x32) Trunk TriAttn pair bias B across all 11/11 passes.
    - triattn_b_u4max_all  : Clean Z + 4-bit peak-anchored u4_max (1x32) Trunk TriAttn pair bias B across 11/11.

  Part B (Diffusion — Ultra-Compact 2-bit/3-bit GPU Base + Tighter 3D vs 1D Separation, Cached Clean Trunk):
    - control_bf16              : Exact untouched Diffusion L reference.
    - l_u2max_all200_nores      : Negative control — 2-bit peak-anchored u2_max (1x32) alone (0% PCIe).
    - l_int3_all200_nores       : Negative control — 3-bit signed INT3 (1x32) alone (0% PCIe).
    - decdec_u2max_s16_3d_r12_t32 : u2_max GPU base + 4-bit INT4 residual (<=16 A, 3D <12 A, 32x32 tiles).
    - decdec_u2max_s16_3d_r12_t16 : Hero — u2_max GPU base + 4-bit INT4 residual (<=16 A, 3D <12 A, 16x16 tiles).
    - decdec_u2max_s16_3d_r16_t16 : u2_max GPU base + 4-bit INT4 residual (<=16 A, 3D <16 A, 16x16 tiles).
    - decdec_u2max_s16_seq_matched: Equal-budget 1D sequence-diagonal baseline (matched to r12_t16).
    - decdec_u2max_s16_mag_matched: Equal-budget static residual-error baseline (matched to r12_t16).
    - decdec_int3_s16_3d_r12_t16  : INT3 GPU base + 4-bit INT4 residual (<=16 A, 3D <12 A, 16x16 tiles).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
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

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    Gate45Arm,
    _fold_and_score_arm,
)
from benchmarks.accuracy.gate49_blackwell_mx_probe import _bf16_ceil  # noqa: E402
from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _repo_clean_state,
    quant_mxfp8,
)
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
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

Z_ROW_CHUNK = 256  # Bound transient FP32 quantization buffers to <0.5 GiB at N=2048

# Effective bits/entry for new Part B base formats (including 1x32 scale metadata).
G52_BASE_BITS_PER_ENTRY: dict[str, float] = {
    **g51.BASE_BITS_PER_ENTRY,
    "u2_max_1x32": 3.0,  # 2b codes + (16b hi + 16b step)/32 = 3.0 b/entry (2.5b at 1x64)
    "int3_1x32": 3.5,  # 3b INT3 + 16b FP16 scale/32 = 3.5 b/entry
    "u4_max_1x32": 5.0,  # 4b codes + (16b hi + 16b step)/32 = 5.0 b/entry
}


@dataclass(frozen=True)
class Gate52TrunkArm:
    name: str
    kind: str  # "control" | "z_split" | "triattn_bias"
    z_fmt: str | None = None  # "mxfp8_e4m3_1x32" | "int4_1x32"
    cadence: str = "sublayer"  # "sublayer" | "block"
    error_feedback: bool = False
    active_passes: tuple[int, ...] | None = None  # None -> all passes
    bias_fmt: str | None = None  # "int4_1x32" | "u4_max_1x32"


PART_A_ARMS: dict[str, Gate52TrunkArm] = {
    "control_bf16": Gate52TrunkArm(name="control_bf16", kind="control"),
    "z_mxfp8_sub_no_ef": Gate52TrunkArm(
        name="z_mxfp8_sub_no_ef",
        kind="z_split",
        z_fmt="mxfp8_e4m3_1x32",
        cadence="sublayer",
        error_feedback=False,
        active_passes=None,
    ),
    "z_mxfp8_sub_ef": Gate52TrunkArm(
        name="z_mxfp8_sub_ef",
        kind="z_split",
        z_fmt="mxfp8_e4m3_1x32",
        cadence="sublayer",
        error_feedback=True,
        active_passes=None,
    ),
    "z_mxfp8_blk_no_ef": Gate52TrunkArm(
        name="z_mxfp8_blk_no_ef",
        kind="z_split",
        z_fmt="mxfp8_e4m3_1x32",
        cadence="block",
        error_feedback=False,
        active_passes=None,
    ),
    "z_mxfp8_blk_ef": Gate52TrunkArm(
        name="z_mxfp8_blk_ef",
        kind="z_split",
        z_fmt="mxfp8_e4m3_1x32",
        cadence="block",
        error_feedback=True,
        active_passes=None,
    ),
    "z_mxfp8_p1_8_ef_blk": Gate52TrunkArm(
        name="z_mxfp8_p1_8_ef_blk",
        kind="z_split",
        z_fmt="mxfp8_e4m3_1x32",
        cadence="block",
        error_feedback=True,
        active_passes=(1, 2, 3, 4, 5, 6, 7, 8),
    ),
    "z_int4_sub_no_ef": Gate52TrunkArm(
        name="z_int4_sub_no_ef",
        kind="z_split",
        z_fmt="int4_1x32",
        cadence="sublayer",
        error_feedback=False,
        active_passes=None,
    ),
    "z_int4_sub_ef": Gate52TrunkArm(
        name="z_int4_sub_ef",
        kind="z_split",
        z_fmt="int4_1x32",
        cadence="sublayer",
        error_feedback=True,
        active_passes=None,
    ),
    "z_int4_p1_8_no_ef": Gate52TrunkArm(
        name="z_int4_p1_8_no_ef",
        kind="z_split",
        z_fmt="int4_1x32",
        cadence="block",
        error_feedback=False,
        active_passes=(1, 2, 3, 4, 5, 6, 7, 8),
    ),
    "z_int4_p1_8_ef_blk": Gate52TrunkArm(
        name="z_int4_p1_8_ef_blk",
        kind="z_split",
        z_fmt="int4_1x32",
        cadence="block",
        error_feedback=True,
        active_passes=(1, 2, 3, 4, 5, 6, 7, 8),
    ),
    "triattn_b_int4_all": Gate52TrunkArm(
        name="triattn_b_int4_all",
        kind="triattn_bias",
        bias_fmt="int4_1x32",
        active_passes=None,
    ),
    "triattn_b_u4max_all": Gate52TrunkArm(
        name="triattn_b_u4max_all",
        kind="triattn_bias",
        bias_fmt="u4_max_1x32",
        active_passes=None,
    ),
}

PART_B_ARMS: dict[str, g51.Gate51Arm] = {
    "control_bf16": g51.Gate51Arm(name="control_bf16", base_fmt="exact", res_fmt="none", selector="none"),
    "l_u2max_all200_nores": g51.Gate51Arm(name="l_u2max_all200_nores", base_fmt="u2_max_1x32", res_fmt="none"),
    "l_int3_all200_nores": g51.Gate51Arm(name="l_int3_all200_nores", base_fmt="int3_1x32", res_fmt="none"),
    "decdec_u2max_s16_3d_r12_t32": g51.Gate51Arm(
        name="decdec_u2max_s16_3d_r12_t32",
        base_fmt="u2_max_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=12.0,
        tile_size=32,
    ),
    "decdec_u2max_s16_3d_r12_t16": g51.Gate51Arm(
        name="decdec_u2max_s16_3d_r12_t16",
        base_fmt="u2_max_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=12.0,
        tile_size=16,
    ),
    "decdec_u2max_s16_3d_r16_t16": g51.Gate51Arm(
        name="decdec_u2max_s16_3d_r16_t16",
        base_fmt="u2_max_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=16.0,
        tile_size=16,
    ),
    "decdec_u2max_s16_seq_matched": g51.Gate51Arm(
        name="decdec_u2max_s16_seq_matched",
        base_fmt="u2_max_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="seq_diag",
        tile_size=16,
        match_arm="decdec_u2max_s16_3d_r12_t16",
        default_frac=0.15,
    ),
    "decdec_u2max_s16_mag_matched": g51.Gate51Arm(
        name="decdec_u2max_s16_mag_matched",
        base_fmt="u2_max_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="mag_topk",
        tile_size=16,
        match_arm="decdec_u2max_s16_3d_r12_t16",
        default_frac=0.15,
    ),
    "decdec_int3_s16_3d_r12_t16": g51.Gate51Arm(
        name="decdec_int3_s16_3d_r12_t16",
        base_fmt="int3_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=12.0,
        tile_size=16,
    ),
}


# ------------------------------------------------------------------ Peak-Anchored u{2,3,4,8}_max & Signed INT{3,4,8}


def quant_int_sym_any(
    x: torch.Tensor,
    bits: int,
    *,
    group_size: int = 32,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric signed integer fake-quantization along last axis for ``bits in {3, 4, 8}`` with FP16 scales."""
    if bits not in (3, 4, 8):
        raise ValueError(f"unsupported signed integer bit width {bits}")
    qmax = float((1 << (bits - 1)) - 1)  # 3 for INT3, 7 for INT4, 127 for INT8
    orig_dtype = x.dtype
    orig_shape = x.shape
    last = orig_shape[-1]
    pad = (-last) % group_size

    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    grp = xf.unflatten(-1, (-1, group_size))

    if valid is not None:
        vm = valid.to(device=x.device, dtype=torch.bool).expand(orig_shape)
        if pad:
            vm = F.pad(vm, (0, pad), value=False)
        mask_g = vm.unflatten(-1, (-1, group_size))
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
    else:
        mask_g = None
        clean = grp

    amax = clean.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_scale = torch.where(nz, amax / qmax, torch.ones_like(amax))
    scale_fp16 = raw_scale.to(torch.float16).float()
    scale = torch.where(
        nz,
        torch.where(scale_fp16 > 0.0, scale_fp16, raw_scale.clamp_min(1e-30)),
        torch.ones_like(amax),
    )
    dec = torch.clamp(torch.round(clean / scale), -qmax, qmax) * scale

    if mask_g is not None:
        out_g = torch.where(mask_g, torch.where(nz, dec, torch.zeros_like(dec)), grp)
    else:
        out_g = torch.where(nz, dec, torch.zeros_like(dec))

    out = out_g.flatten(-2)
    if pad:
        out = out[..., :last]
    return out.reshape(orig_shape).to(orig_dtype)


def quant_u_max_anchored_1x32(
    bias: torch.Tensor,
    *,
    bits: int,
    valid_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generalized peak-anchored unsigned quantization of ``bias [H, N, M]`` per ``1x32`` key group.

    Supports ``bits in {2, 3, 4, 8}`` (qmax = 3, 7, 15, 255). ``bits=8`` matches
    ``gate49_blackwell_mx_probe.quant_u8_max_anchored_1x32`` bit-for-bit.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"unsupported peak-anchored bit width {bits}")
    if bias.ndim != 3:
        raise ValueError(f"bias must be [H, N, M], got {tuple(bias.shape)}")
    qmax = float((1 << bits) - 1)
    orig_dtype = bias.dtype
    h, n, m = bias.shape
    group = 32
    pad = (-m) % group

    bf = bias.to(torch.bfloat16).to(torch.float32)
    if pad:
        bf = F.pad(bf, (0, pad), value=0.0)
    ng = bf.shape[-1] // group
    g = bf.view(h, n, ng, group)

    if valid_k is not None:
        vk = valid_k.to(device=bias.device, dtype=torch.bool)
        if vk.shape != (m,):
            raise ValueError(f"valid_k must have shape ({m},), got {tuple(vk.shape)}")
        if pad:
            vk = F.pad(vk, (0, pad), value=False)
        vk_g = vk.view(1, 1, ng, group)
        has_valid = vk_g.any(dim=-1, keepdim=True)
        hi = g.masked_fill(~vk_g, -math.inf).amax(dim=-1, keepdim=True)
        lo = g.masked_fill(~vk_g, math.inf).amin(dim=-1, keepdim=True)
        hi = torch.where(has_valid, hi, torch.zeros_like(hi))
        lo = torch.where(has_valid, lo, torch.zeros_like(lo))
    else:
        hi = g.amax(dim=-1, keepdim=True)
        lo = g.amin(dim=-1, keepdim=True)

    step = _bf16_ceil(((hi - lo) / qmax).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - qmax * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    codes = torch.clamp(torch.round((hi - g) / step), 0.0, qmax)
    rec = (hi - codes * step).view(h, n, ng * group)
    if pad:
        rec = rec[..., :m]
    if valid_k is not None:
        rec = torch.where(valid_k.to(device=bias.device, dtype=torch.bool)[None, None, :], rec, bias.to(torch.float32))
    return rec.to(orig_dtype)


# ------------------------------------------------------------------ Part A: Trunk Split-Mantissa Z Error-Feedback


def split_mantissa_update_z(
    z_hi: torch.Tensor,
    z_lo: torch.Tensor | None,
    *,
    z_fmt: str,
    valid_2d: torch.Tensor,
    error_feedback: bool,
    row_chunk: int = Z_ROW_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor | None, float, float]:
    """Row-chunked split-mantissa update simulating CPU FP32 master accumulation + carry into GPU ``z_hi``.

    Algebra: before this call, an in-place GPU op turned ``z_hi`` into ``z_hi_prev + delta``.
    Therefore ``z_master = z_hi.float() + z_lo == (z_hi_prev + z_lo) + delta`` without needing a separate
    ``z_hi_prev`` copy. Returns ``(z_hi_new, z_lo_new, quant_rel_l2, lo_norm_ratio)``.
    """
    n = z_hi.shape[0]
    v2 = valid_2d.to(device=z_hi.device, dtype=torch.bool)
    z_next = torch.empty_like(z_hi)
    z_lo_next = torch.empty_like(z_hi, dtype=torch.float32) if error_feedback else None

    master_sq = 0.0
    err_sq = 0.0

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        hi_c = z_hi[r0:r1].float()
        if error_feedback and z_lo is not None:
            master_c = hi_c + z_lo[r0:r1]
        else:
            master_c = hi_c

        if z_fmt == "mxfp8_e4m3_1x32":
            q_c = quant_mxfp8(master_c, group_size=32, valid=vc).to(z_hi.dtype)
        elif z_fmt == "int4_1x32":
            q_c = quant_int_sym_any(master_c, 4, group_size=32, valid=vc).to(z_hi.dtype)
        elif z_fmt == "int3_1x32":
            q_c = quant_int_sym_any(master_c, 3, group_size=32, valid=vc).to(z_hi.dtype)
        else:
            raise ValueError(f"unsupported Z format {z_fmt!r}")

        z_next[r0:r1] = q_c
        rem_c = torch.where(vc, master_c - q_c.float(), torch.zeros_like(master_c))
        if z_lo_next is not None:
            z_lo_next[r0:r1] = rem_c

        valid_m = master_c[vc.expand_as(master_c)]
        valid_e = rem_c[vc.expand_as(rem_c)]
        master_sq += float((valid_m * valid_m).sum().item())
        err_sq += float((valid_e * valid_e).sum().item())

    denom = math.sqrt(max(master_sq, 1e-30))
    rel = math.sqrt(err_sq) / denom
    return z_next, z_lo_next, rel, rel


def quant_bias_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    policy: FastPolicy,
    conventions,
    bias_fmt: str,
    seq_mask: torch.Tensor,
    valid_2d: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16 Q/K/V Trunk TriAttn with 4-bit quantized pair bias B (INT4 or peak-anchored u4_max)."""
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
    heads, dim, hd = attn.heads, attn.dim, attn.hd
    key_mask = attn.key_mask
    if transpose and not attn.key_mask_swapped:
        key_mask = key_mask.transpose(0, 1).contiguous()
    use_bias = bias.transpose(-1, -2).contiguous() if (transpose and not attn.bias_from_untransposed) else bias

    if bias_fmt == "int4_1x32":
        use_bias = quant_int_sym_any(use_bias, 4, group_size=32, valid=valid_2d[None])
    elif bias_fmt == "u4_max_1x32":
        use_bias = quant_u_max_anchored_1x32(use_bias, bits=4, valid_k=seq_mask)
    else:
        raise ValueError(f"unsupported Trunk TriAttn bias_fmt {bias_fmt!r}")

    for r0 in range(0, n, policy.band_rows):
        band = min(policy.band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]

        def by_head(t: torch.Tensor) -> torch.Tensor:
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        proj = layer_norm_linear(
            rows,
            attn.w.norm_scale,
            attn.w.norm_offset,
            attn.w_qkvg,
            fast_variance=attn.fast_variance,
            backend=attn.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=rows.dtype)
        flash_attention(
            by_head(q),
            by_head(k),
            by_head(v),
            bias=use_bias[None].expand(band, heads, n, n),
            key_mask=key_mask[r0 : r0 + band],
            mask_mode=attn.mask_mode,
            backend=attn.backend,
            out=by_head(out),
            batch_group=attn.batch_group,
            **attn._tile_keywords,
        )
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=attn.backend)
        del proj, q, k, v, gate, out
    del bias, use_bias
    return act


def _build_gate52_trunk_ops(
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate52TrunkArm,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    trunk_stats: dict,
):
    if arm.kind == "control":
        return base_ops

    pass_counter = {"idx": 0}
    pass_logs: list[dict] = []
    trunk_stats["passes"] = pass_logs

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1
        active = arm.active_passes is None or (pidx in arm.active_passes)
        if not active:
            pass_logs.append({"pass": pidx, "mode": "bf16_exact"})
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        if arm.kind == "triattn_bias":
            assert arm.bias_fmt is not None
            for w_blk in blocks:
                pw = w_blk.pair
                gpu.triangle_multiplication(
                    pw.triangle_multiplication_outgoing,
                    pair_w,
                    pair_mask,
                    outgoing=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                )
                gpu.triangle_multiplication(
                    pw.triangle_multiplication_incoming,
                    pair_w,
                    pair_mask,
                    outgoing=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                )
                quant_bias_triangle_attention(
                    pair_w,
                    pair_mask,
                    pw.triangle_attention_starting,
                    transpose=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    bias_fmt=arm.bias_fmt,
                    seq_mask=seq_mask,
                    valid_2d=valid_2d,
                )
                quant_bias_triangle_attention(
                    pair_w,
                    pair_mask,
                    pw.triangle_attention_ending,
                    transpose=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    bias_fmt=arm.bias_fmt,
                    seq_mask=seq_mask,
                    valid_2d=valid_2d,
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
            pass_logs.append({"pass": pidx, "mode": f"triattn_bias_{arm.bias_fmt}"})
            return pair_w, single_w

        # Split-Mantissa Z (GPU Z_hi + optional CPU FP32 mantissa residual Z_lo)
        assert arm.kind == "z_split" and arm.z_fmt is not None
        z_hi, z_lo, init_rel, _ = split_mantissa_update_z(
            pair_w,
            None,
            z_fmt=arm.z_fmt,
            valid_2d=valid_2d,
            error_feedback=arm.error_feedback,
        )
        del pair_w
        sync_rels: list[float] = [init_rel]

        for w_blk in blocks:
            pw = w_blk.pair
            sub_ops = (
                lambda z, _pw=pw: gpu.triangle_multiplication(
                    _pw.triangle_multiplication_outgoing,
                    z,
                    pair_mask,
                    outgoing=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.triangle_multiplication(
                    _pw.triangle_multiplication_incoming,
                    z,
                    pair_mask,
                    outgoing=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.triangle_attention(
                    _pw.triangle_attention_starting,
                    z,
                    pair_mask,
                    transpose=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.triangle_attention(
                    _pw.triangle_attention_ending,
                    z,
                    pair_mask,
                    transpose=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.transition(_pw.pair_transition, z, fast_pol, AF3_TRUNK_CONVENTIONS),
            )
            for fn in sub_ops:
                fn(z_hi)
                if arm.cadence == "sublayer":
                    z_hi, z_lo, rel, _ = split_mantissa_update_z(
                        z_hi,
                        z_lo,
                        z_fmt=arm.z_fmt,
                        valid_2d=valid_2d,
                        error_feedback=arm.error_feedback,
                    )
                    sync_rels.append(rel)

            if arm.cadence == "block":
                z_hi, z_lo, rel, _ = split_mantissa_update_z(
                    z_hi,
                    z_lo,
                    z_fmt=arm.z_fmt,
                    valid_2d=valid_2d,
                    error_feedback=arm.error_feedback,
                )
                sync_rels.append(rel)

            pair_logits = gpu._single_pair_logits(w_blk, z_hi, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(
                w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS, update_mask=s_mask
            )

        # At pass exit, if CPU holds Z_lo, recombine Z_hi + Z_lo -> exact restored BF16 Z for next pass / heads.
        if arm.error_feedback and z_lo is not None:
            pair_out = (z_hi.float() + z_lo).to(z_hi.dtype)
            del z_hi, z_lo
        else:
            pair_out = z_hi
            del z_lo

        pass_logs.append(
            {
                "pass": pidx,
                "mode": f"z_{arm.z_fmt}_{arm.cadence}_{'ef' if arm.error_feedback else 'noef'}",
                "n_syncs": len(sync_rels),
                "mean_z_lo_rel": round(statistics.mean(sync_rels), 5),
                "max_z_lo_rel": round(max(sync_rels), 5),
            }
        )
        return pair_out, single_w

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


# ------------------------------------------------------------------ Part B: Diffusion 2-bit / 3-bit Quantizer Hook


def quant_block_decdec_split_g52(
    blk_logits: torch.Tensor,
    valid_2d: torch.Tensor | None,
    *,
    base_fmt: str,
    res_fmt: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extend Gate 51's block quantizer with ``u2_max_1x32``, ``int3_1x32``, and ``u4_max_1x32``."""
    if base_fmt not in ("u2_max_1x32", "int3_1x32", "u4_max_1x32"):
        return g51.quant_block_decdec_split(blk_logits, valid_2d, base_fmt=base_fmt, res_fmt=res_fmt)

    ref_bf16 = blk_logits.to(torch.bfloat16)
    v_arg = None if valid_2d is None else valid_2d.to(device=blk_logits.device, dtype=torch.bool)[None]
    seq_mask = None if valid_2d is None else valid_2d.to(device=blk_logits.device, dtype=torch.bool).any(dim=0)

    if base_fmt == "u2_max_1x32":
        base = quant_u_max_anchored_1x32(ref_bf16, bits=2, valid_k=seq_mask)
    elif base_fmt == "u4_max_1x32":
        base = quant_u_max_anchored_1x32(ref_bf16, bits=4, valid_k=seq_mask)
    else:
        base = quant_int_sym_any(ref_bf16.float(), 3, group_size=32, valid=v_arg).to(torch.bfloat16)

    if res_fmt == "none":
        return base, None
    if res_fmt == "bf16":
        return base, ref_bf16
    if res_fmt == "int4_1x32":
        residual = ref_bf16.float() - base.float()
        res_q = quant_int_sym_any(residual, 4, group_size=32, valid=v_arg)
        restored = (base.float() + res_q).to(torch.bfloat16)
        if v_arg is not None:
            restored = torch.where(v_arg, restored, ref_bf16)
        return base, restored
    raise ValueError(f"unsupported res_fmt {res_fmt!r} for base_fmt {base_fmt!r}")


def _run_part_a(
    *,
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    target_list: list[str],
    arm_list: list[str],
    args: argparse.Namespace,
    payload: dict,
    device: torch.device,
) -> None:
    part_a_data: dict = {}
    payload["part_a_trunk"] = part_a_data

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
        part_a_data[tid] = t_rec

        for aname in arm_list:
            arm = PART_A_ARMS[aname]
            trunk_stats: dict = {}
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt=arm.z_fmt or arm.bias_fmt)
            custom_ops = _build_gate52_trunk_ops(base_ops, fast_pol, arm, valid_2d, seq_mask, trunk_stats)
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
                num_recycles=args.num_recycles,
                num_samples=args.num_samples,
                num_steps=args.num_steps,
                out_dir=args.out_dir / "part_a",
                repo=args.repo,
                data=args.data,
                monlib=args.monlib if args.monlib.is_dir() else None,
                monlib_sha=args.monlib_sha256,
            )
            rec["trunk_split_stats"] = trunk_stats
            t_rec["arms"][aname] = rec

            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]
                t_rec["deltas_vs_control"][aname] = {
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                    "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                }

            g_str = ""
            if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                gm = rec["geometry"]
                g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
            print(
                f"[Gate 52-A {tid} {aname}] wall={rec['wall_s']}s topTM={rec['top_tm_score']:.4f} "
                f"meanLDDT={rec['mean_lddt']:.4f}{g_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        model.trunk_ops = base_ops
        del batch, padded_arrays, raw_payload
        torch.cuda.empty_cache()


def _run_part_b(
    *,
    model: Model,
    base_ops,
    target_list: list[str],
    arm_list: list[str],
    args: argparse.Namespace,
    payload: dict,
    device: torch.device,
) -> None:
    model.trunk_ops = base_ops
    part_b_data: dict = {}
    payload["part_b_diffusion"] = part_b_data

    # Temporarily extend Gate 51's quantizer & base bit table for u2_max / int3 / u4_max.
    orig_quant = g51.quant_block_decdec_split
    orig_bits = dict(g51.BASE_BITS_PER_ENTRY)
    g51.quant_block_decdec_split = quant_block_decdec_split_g52
    g51.BASE_BITS_PER_ENTRY.update(G52_BASE_BITS_PER_ENTRY)
    try:
        for tid in target_list:
            spec = TARGET_SPECS[tid]
            batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
            raw_payload = load_af3_batch(batch_path)
            padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
            batch = batch_from_arrays(padded_arrays, device=device)
            seq_mask = batch["seq_mask"].to(torch.bool)
            valid_2d = seq_mask[:, None] & seq_mask[None, :]
            n_valid = int(seq_mask.sum().item())

            torch.cuda.synchronize(device)
            t_trunk0 = time.perf_counter()
            trunk_cache = g51.run_cached_trunk_once(model, batch, num_recycles=args.num_recycles, seed=args.seed)
            torch.cuda.synchronize(device)
            trunk_s = round(time.perf_counter() - t_trunk0, 2)
            print(f"\n[Gate 52-B {tid}] cached clean BF16 trunk + static L (N={n_valid}) in {trunk_s}s", flush=True)

            t_rec: dict = {
                "target": tid,
                "batch": str(batch_path),
                "valid_tokens": n_valid,
                "bucket": int(seq_mask.shape[0]),
                "cached_trunk_plus_static_s": trunk_s,
                "arms": {},
                "deltas_vs_control": {},
            }
            part_b_data[tid] = t_rec

            for aname in arm_list:
                arm = PART_B_ARMS[aname]
                matched_frac = None
                if arm.match_arm is not None and arm.match_arm in t_rec["arms"]:
                    matched_frac = float(t_rec["arms"][arm.match_arm]["decdec_telemetry"]["low_sigma_tile_frac_mean"])

                rec = g51._fold_and_score_gate51_arm(
                    model=model,
                    batch=batch,
                    trunk_cache=trunk_cache,
                    valid_2d=valid_2d,
                    seq_mask=seq_mask,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=arm,
                    matched_frac=matched_frac,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    out_dir=args.out_dir / "part_b",
                    repo=args.repo,
                    data=args.data,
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
                        "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                    }

                tel = rec["decdec_telemetry"]
                g_str = ""
                if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                    gm = rec["geometry"]
                    g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
                print(
                    f"[Gate 52-B {tid} {aname}] t={rec['diff_and_heads_s']}s topTM={rec['top_tm_score']:.4f} "
                    f"meanLDDT={rec['mean_lddt']:.4f}{g_str} "
                    f"lowTile={tel['low_sigma_tile_frac_mean']*100:.1f}% effPCIe={tel['eff_pcie_vs_bf16_pct']:.2f}%",
                    flush=True,
                )
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            del trunk_cache, batch, padded_arrays, raw_payload
            torch.cuda.empty_cache()
    finally:
        g51.quant_block_decdec_split = orig_quant
        g51.BASE_BITS_PER_ENTRY.clear()
        g51.BASE_BITS_PER_ENTRY.update(orig_bits)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=("a", "b", "all", "dry-run"), default="all")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument(
        "--monlib",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"),
    )
    ap.add_argument(
        "--monlib-sha256",
        default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c",
    )
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--targets", type=str, default="7NU0,L1")
    ap.add_argument("--arms-a", type=str, default=",".join(PART_A_ARMS.keys()))
    ap.add_argument("--arms-b", type=str, default=",".join(PART_B_ARMS.keys()))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    arms_a = [x.strip() for x in args.arms_a.replace(":", ",").split(",") if x.strip()]
    arms_b = [x.strip() for x in args.arms_b.replace(":", ",").split(",") if x.strip()]
    for t in target_list:
        if t not in TARGET_SPECS:
            raise ValueError(f"unknown target {t!r}; choices: {sorted(TARGET_SPECS)}")
    for a in arms_a:
        if a not in PART_A_ARMS:
            raise ValueError(f"unknown Part A arm {a!r}; choices: {sorted(PART_A_ARMS)}")
    for b in arms_b:
        if b not in PART_B_ARMS:
            raise ValueError(f"unknown Part B arm {b!r}; choices: {sorted(PART_B_ARMS)}")

    if args.part == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5200)
        z = torch.randn((32, 32, 128), generator=g, dtype=torch.bfloat16)
        v2 = (torch.arange(32) < 28)[:, None] & (torch.arange(32) < 28)[None, :]
        zh, zl, rel_z, _ = split_mantissa_update_z(z, None, z_fmt="int4_1x32", valid_2d=v2, error_feedback=True)
        assert zl is not None
        x = torch.randn((4, 64, 64), generator=g, dtype=torch.bfloat16) * 2.5
        v2b = (torch.arange(64) < 56)[:, None] & (torch.arange(64) < 56)[None, :]
        b2, r2 = quant_block_decdec_split_g52(x, v2b, base_fmt="u2_max_1x32", res_fmt="int4_1x32")
        assert r2 is not None
        denom = float(x.float()[:, v2b].norm().item())
        payload = {
            "gate": "gate52_split_mantissa",
            "part": "dry-run",
            "commit": commit,
            "targets": target_list,
            "part_a_arms": arms_a,
            "part_b_arms": arms_b,
            "dry": {
                "z_int4_ef_rel": round(rel_z, 5),
                "u2max_base_rel_l2": round(float((b2.float() - x.float())[:, v2b].norm().item()) / denom, 5),
                "u2max_plus_int4_res_rel_l2": round(float((r2.float() - x.float())[:, v2b].norm().item()) / denom, 5),
            },
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 52 dry-run] ok part_a={len(arms_a)} part_b={len(arms_b)} dry={payload['dry']}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": "gate52_split_mantissa",
        "level": "Level-2/Level-3 (Trunk Split-Mantissa Z Error-Feedback + 4-bit Bias B; Diffusion INT2/INT3 + 3D vs 1D)",
        "part": args.part,
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 52] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    if args.part in ("a", "all"):
        _run_part_a(
            model=model,
            base_ops=base_ops,
            fast_pol=fast_pol,
            target_list=target_list,
            arm_list=arms_a,
            args=args,
            payload=payload,
            device=device,
        )
    if args.part in ("b", "all"):
        _run_part_b(
            model=model,
            base_ops=base_ops,
            target_list=target_list,
            arm_list=arms_b,
            args=args,
            payload=payload,
            device=device,
        )

    print(f"\n=== Gate 52 DONE (part={args.part}): wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
