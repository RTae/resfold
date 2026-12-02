"""Gate 49: Blackwell MX (MXFP8 / MXFP6 / NVFP4) Trunk + Diffusion Level-3 Accuracy Gate.

Tests exact 1-to-1 Blackwell SM120 native microscaling instruction combinations on paired full-model AF3 folds
(7NU0 N=918 and L1 N=1,872; 11 trunk passes, 5 samples x 200 steps, seed 1, US-align + pinned CCP4 monlib)
with zero src/ edits:

  Part A (Trunk Blackwell MX: p1..p8 MX, p0/p9/p10 clean BF16, persistent Z kept clean BF16, faithful Q/K/P/V MX):
    - control_bf16                   : Exact untouched FastPolicy(BF16) control.
    - trunk_mxfp8_qkvp_bf16b         : TriMul NVFP4 (1x16) + TriAttn Q,K,P,V MXFP8 E4M3 (1x32) + Bias B BF16.
    - trunk_mxfp8_qkvp_u8b           : TriMul NVFP4 (1x16) + TriAttn Q,K,P,V MXFP8 E4M3 (1x32) + Bias B 1B u8_max.
    - trunk_mxfp6_qkvp_u8b           : TriMul NVFP4 (1x16) + TriAttn Q,K,P,V MXFP6 E2M3 (1x32) + Bias B 1B u8_max.
    - trunk_hybrid_mx8qk_nv4pv_u8b   : TriMul NVFP4 (1x16) + TriAttn Q,K MXFP8 (k32) + P,V NVFP4 (k64) + Bias B 1B u8.

  Part B (Diffusion Blackwell MX: clean BF16 Trunk, AdaLN K=384 ALWAYS exact BF16, TokenTransformer K>=768 GEMMs):
    - control_bf16                   : Exact untouched FastPolicy(BF16) control.
    - diff_mxfp8_all200              : W8A8 MXFP8 E4M3 (1x32) on all 200/200 steps (100%).
    - diff_mxfp8_pol39               : W8A8 MXFP8 E4M3 (1x32) on 161/200 steps (t_hat > 1.0 A) + 39 BF16 polish.
    - diff_nvfp4_s16_bf16            : W4A4 NVFP4 (1x16) on 132/200 steps (t_hat > 16.0 A) + 68 BF16 steps.
    - diff_nvfp4_s16_mxfp8_s1        : 3-stage MX ladder: NVFP4 (>16 A, 132) -> MXFP8 (1..16 A, 29) -> BF16 (39).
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
import math  # noqa: E402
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

from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    TARGET_SPECS,
    Gate45Arm,
    _fold_and_score_arm,
    quant_axis_f32,
    quant_last_dim_f32,
    quantized_triangle_multiplication,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

PART_A_ARMS = (
    "control_bf16",
    "trunk_mxfp8_qkvp_bf16b",
    "trunk_mxfp8_qkvp_u8b",
    "trunk_mxfp6_qkvp_u8b",
    "trunk_hybrid_mx8qk_nv4pv_u8b",
)

PART_B_ARMS = (
    "control_bf16",
    "diff_mxfp8_all200",
    "diff_mxfp8_pol39",
    "diff_nvfp4_s16_bf16",
    "diff_nvfp4_s16_mxfp8_s1",
)

DIFF_MIN_K = 768  # Exclude AdaLN conditioning (K=384); keep QKV/O/FFN TokenTransformer GEMMs (K=768, 1536).


@dataclass(frozen=True)
class Gate49Arm:
    name: str
    kind: str  # "control" | "trunk_mx" | "diff_mx"
    # Trunk MX settings (p1..p8 coarse, p0/p9/p10 clean BF16, persistent Z always clean BF16)
    trunk_mx_passes: tuple[int, ...] = ()
    trimul_fmt: str | None = None
    triattn_qk_fmt: str | None = None
    triattn_pv_fmt: str | None = None
    triattn_bias_mode: str = "bf16"  # "bf16" | "u8_max"
    # Diffusion MX schedule: ordered list of (min_sigma_exclusive, fmt) pairs; first match wins, else BF16.
    diff_schedule: tuple[tuple[float, str], ...] = ()
    diff_min_k: int = DIFF_MIN_K

    def diff_fmt_for_sigma(self, sigma: float) -> str | None:
        for min_sigma, fmt in self.diff_schedule:
            if sigma > min_sigma:
                return fmt
        return None


GATE49_ARMS: dict[str, Gate49Arm] = {
    "control_bf16": Gate49Arm(name="control_bf16", kind="control"),
    # Part A: Trunk Blackwell MX
    "trunk_mxfp8_qkvp_bf16b": Gate49Arm(
        name="trunk_mxfp8_qkvp_bf16b",
        kind="trunk_mx",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trimul_fmt="nvfp4_1x16",
        triattn_qk_fmt="mxfp8_e4m3_1x32",
        triattn_pv_fmt="mxfp8_e4m3_1x32",
        triattn_bias_mode="bf16",
    ),
    "trunk_mxfp8_qkvp_u8b": Gate49Arm(
        name="trunk_mxfp8_qkvp_u8b",
        kind="trunk_mx",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trimul_fmt="nvfp4_1x16",
        triattn_qk_fmt="mxfp8_e4m3_1x32",
        triattn_pv_fmt="mxfp8_e4m3_1x32",
        triattn_bias_mode="u8_max",
    ),
    "trunk_mxfp6_qkvp_u8b": Gate49Arm(
        name="trunk_mxfp6_qkvp_u8b",
        kind="trunk_mx",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trimul_fmt="nvfp4_1x16",
        triattn_qk_fmt="mxfp6_e2m3_1x32",
        triattn_pv_fmt="mxfp6_e2m3_1x32",
        triattn_bias_mode="u8_max",
    ),
    "trunk_hybrid_mx8qk_nv4pv_u8b": Gate49Arm(
        name="trunk_hybrid_mx8qk_nv4pv_u8b",
        kind="trunk_mx",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trimul_fmt="nvfp4_1x16",
        triattn_qk_fmt="mxfp8_e4m3_1x32",
        triattn_pv_fmt="nvfp4_1x16",
        triattn_bias_mode="u8_max",
    ),
    # Part B: Diffusion Blackwell MX (AdaLN K=384 always BF16)
    "diff_mxfp8_all200": Gate49Arm(
        name="diff_mxfp8_all200",
        kind="diff_mx",
        diff_schedule=((-1.0, "mxfp8_e4m3_1x32"),),
    ),
    "diff_mxfp8_pol39": Gate49Arm(
        name="diff_mxfp8_pol39",
        kind="diff_mx",
        diff_schedule=((1.0, "mxfp8_e4m3_1x32"),),
    ),
    "diff_nvfp4_s16_bf16": Gate49Arm(
        name="diff_nvfp4_s16_bf16",
        kind="diff_mx",
        diff_schedule=((16.0, "nvfp4_1x16"),),
    ),
    "diff_nvfp4_s16_mxfp8_s1": Gate49Arm(
        name="diff_nvfp4_s16_mxfp8_s1",
        kind="diff_mx",
        diff_schedule=((16.0, "nvfp4_1x16"), (1.0, "mxfp8_e4m3_1x32")),
    ),
}


# ------------------------------------------------------------------ 1B Peak-Anchored u8_max Bias Quantizer


def _bf16_ceil(x: torch.Tensor) -> torch.Tensor:
    """Smallest BF16 value >= x (exact directed rounding in FP32, works on CPU & CUDA)."""
    xf = x.to(torch.float32)
    b = xf.to(torch.bfloat16)
    bf = b.to(torch.float32)
    up = torch.nextafter(b, torch.full_like(b, math.inf)).to(torch.float32)
    return torch.where(bf < xf, up, bf)


def quant_u8_max_anchored_1x32(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> torch.Tensor:
    """Exact 1B peak-anchored uint8 quantization of ``bias [H, N, M]`` per ``1x32`` key group.

    Mirrors ``benchmarks/accuracy/attention_input_error.py:int8_max_anchored``:
    ``hi`` is the exact BF16 maximum over valid keys in each 32-key group, ``step`` is the smallest
    BF16 step covering ``[lo, hi]`` in 255 steps, and ``b_hat = hi - round((hi - b) / step) * step``.
    """
    if bias.ndim != 3:
        raise ValueError(f"bias must be [H, N, M], got {tuple(bias.shape)}")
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

    step = _bf16_ceil(((hi - lo) / 255.0).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - 255.0 * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    codes = torch.clamp(torch.round((hi - g) / step), 0.0, 255.0)
    rec = (hi - codes * step).view(h, n, ng * group)
    if pad:
        rec = rec[..., :m]
    if valid_k is not None:
        rec = torch.where(valid_k.to(device=bias.device, dtype=torch.bool)[None, None, :], rec, bias.to(torch.float32))
    return rec.to(orig_dtype)


# ------------------------------------------------------------------ Faithful 4-Operand Blackwell MX TriAttn


def mx_attention_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    qk_fmt: str | None,
    pv_fmt: str | None,
    sub_band: int = 16,
) -> torch.Tensor:
    """Faithful 4-operand Blackwell MX attention core: quantizes Q, K (D), softmax P (K), and V (K).

    Args:
        q, k, v: ``[band, H, N, D]`` tensors (BF16/FP32).
        bias: ``[H, N, N]`` shared pair bias.
        key_mask: ``[band, N]`` bool mask (True = valid key, False = masked/padded key).
        qk_fmt: MX format along D for Q and K (e.g. ``"mxfp8_e4m3_1x32"``, ``"mxfp6_e2m3_1x32"``, or None).
        pv_fmt: MX format along contraction axis K for softmax P and V (e.g. ``"mxfp8_e4m3_1x32"``, ``"nvfp4_1x16"``, or None).
        sub_band: Row sub-batch to bound temporary score/P memory (~1 GiB at sub_band=16, N=2048).
    Returns:
        ``[band, H, N, D]`` output tensor in ``q.dtype``.
    """
    band, h, n, d = q.shape
    scale = d**-0.5
    km = key_mask.to(torch.bool)
    out = torch.empty_like(q)
    bias_f = bias.float()

    for s0 in range(0, band, sub_band):
        s1 = min(band, s0 + sub_band)
        qs = q[s0:s1].contiguous()
        ks = k[s0:s1].contiguous()
        vs = v[s0:s1].contiguous()
        kms = km[s0:s1]  # [sb, N]

        if qk_fmt is not None:
            qs = quant_last_dim_f32(qs, qk_fmt)
            ks = quant_last_dim_f32(ks, qk_fmt)

        # Mask invalid keys in V to 0 before MX block scaling so padding values never skew tail scales.
        vs_masked = vs.masked_fill(~kms[:, None, :, None], 0.0)
        if pv_fmt is not None:
            vs_q = quant_axis_f32(vs_masked, pv_fmt, dim=-2)
        else:
            vs_q = vs_masked

        scores = torch.matmul(qs.float(), ks.float().transpose(-1, -2)) * scale + bias_f[None]
        scores = scores.masked_fill(~kms[:, None, None, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        del scores
        # Ensure masked key probabilities are exact zero before P-quantization
        probs = probs.masked_fill(~kms[:, None, None, :], 0.0)

        if pv_fmt is not None:
            probs = quant_last_dim_f32(probs, pv_fmt)

        out[s0:s1] = torch.matmul(probs.float(), vs_q.float()).to(q.dtype)
        del qs, ks, vs, vs_masked, vs_q, probs

    return out


def mx_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    policy: FastPolicy,
    conventions,
    qk_fmt: str | None,
    pv_fmt: str | None,
    bias_mode: str,
    seq_mask: torch.Tensor,
) -> torch.Tensor:
    """Faithful 4-operand Blackwell MX TriAttn mirror of ``src/ops/triangle.py:triangle_attention``."""
    if qk_fmt is None and pv_fmt is None and bias_mode == "bf16":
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

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    key_mask = attn.key_mask
    if transpose and not attn.key_mask_swapped:
        key_mask = key_mask.transpose(0, 1).contiguous()
    use_bias = bias.transpose(-1, -2).contiguous() if (transpose and not attn.bias_from_untransposed) else bias

    if bias_mode == "u8_max":
        use_bias = quant_u8_max_anchored_1x32(use_bias, valid_k=seq_mask)
    elif bias_mode != "bf16":
        raise ValueError(f"unsupported bias_mode {bias_mode!r}")

    sub_band = 16 if n >= 1536 else 32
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
        qh, kh, vh = by_head(q), by_head(k), by_head(v)
        o_bh = mx_attention_core(
            qh,
            kh,
            vh,
            use_bias,
            key_mask[r0 : r0 + band],
            qk_fmt=qk_fmt,
            pv_fmt=pv_fmt,
            sub_band=sub_band,
        )
        if transpose:
            # o_bh is [band, H, N, D] -> rows is [N, band, C]
            out = o_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
        else:
            # o_bh is [band, H, N, D] -> rows is [band, N, C]
            out = o_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=attn.backend)
        del proj, q, k, v, gate, qh, kh, vh, o_bh, out

    del bias, use_bias
    return act


# ------------------------------------------------------------------ Diffusion MX Hooks (AdaLN K=384 Always Exact BF16)


def _mx_linear(
    orig_linear,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    *,
    fmt: str,
    min_k: int = DIFF_MIN_K,
    num_input_dims: int = 1,
    transpose: bool = False,
    highest: bool = False,
    w_cache: dict | None = None,
    stats: dict | None = None,
):
    """MX linear wrapper for TokenTransformer: skips AdaLN (K < min_k) and highest-precision calls."""
    k = x.shape[-1]
    if highest or num_input_dims != 1 or k < min_k or (k % 32 != 0):
        if stats is not None and not highest and num_input_dims == 1 and k < min_k:
            stats["skipped_adaln_calls"] = stats.get("skipped_adaln_calls", 0) + 1
        return orig_linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)

    xq = quant_last_dim_f32(x, fmt)
    key = (weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), transpose, x.dtype, fmt)
    if w_cache is not None and key in w_cache:
        wq = w_cache[key]
    else:
        w_t = weight.to(x.dtype)
        wq = quant_last_dim_f32(w_t, fmt) if transpose else quant_axis_f32(w_t, fmt, dim=0)
        if w_cache is not None:
            w_cache[key] = wq
    if stats is not None:
        stats["quantized_linear_calls"] = stats.get("quantized_linear_calls", 0) + 1
    return orig_linear(xq, wq, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)


def _mx_glu(
    orig_glu,
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str,
    *,
    fmt: str,
    min_k: int = DIFF_MIN_K,
    w_cache: dict | None = None,
    stats: dict | None = None,
):
    """MX SwiGLU wrapper for TokenTransformer FFN (K=768 -> 2x1536)."""
    k = x.shape[-1]
    if k < min_k or (k % 32 != 0):
        return orig_glu(x, weight, activation)
    xq = quant_last_dim_f32(x, fmt)
    key = ("glu", weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), x.dtype, fmt)
    if w_cache is not None and key in w_cache:
        wq = w_cache[key]
    else:
        wq = quant_axis_f32(weight.to(x.dtype), fmt, dim=0)
        if w_cache is not None:
            w_cache[key] = wq
    if stats is not None:
        stats["quantized_glu_calls"] = stats.get("quantized_glu_calls", 0) + 1
    return orig_glu(xq, wq, activation)


@contextlib.contextmanager
def _patch_diffusion_mx(arm: Gate49Arm, stats: dict):
    """Patch diffusion_head + TokenTransformer linear/GLU with noise-level MX schedule (AdaLN K=384 exact BF16)."""
    if not arm.diff_schedule:
        yield
        return

    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer
    orig_blk_linear = af3_blocks.linear
    orig_blk_glu = af3_blocks.gated_linear_unit

    state: dict[str, object] = {"in_token_transformer": False, "active_fmt": None}
    w_cache: dict = {}
    fmt_calls: dict[str, int] = {}
    stats["fmt_denoiser_calls"] = fmt_calls

    def _wrapped_linear(x, weight, bias=None, *, num_input_dims: int = 1, transpose: bool = False, highest: bool = False):
        fmt = state["active_fmt"]
        if state["in_token_transformer"] and fmt is not None:
            return _mx_linear(
                orig_blk_linear,
                x,
                weight,
                bias,
                fmt=str(fmt),
                min_k=arm.diff_min_k,
                num_input_dims=num_input_dims,
                transpose=transpose,
                highest=highest,
                w_cache=w_cache,
                stats=stats,
            )
        return orig_blk_linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)

    def _wrapped_glu(x, weight, activation: str):
        fmt = state["active_fmt"]
        if state["in_token_transformer"] and fmt is not None:
            return _mx_glu(
                orig_blk_glu,
                x,
                weight,
                activation,
                fmt=str(fmt),
                min_k=arm.diff_min_k,
                w_cache=w_cache,
                stats=stats,
            )
        return orig_blk_glu(x, weight, activation)

    def _wrapped_dtrans(*args, **kwargs):
        state["in_token_transformer"] = True
        try:
            return orig_dtrans(*args, **kwargs)
        finally:
            state["in_token_transformer"] = False

    def _wrapped_head(p, positions_noisy, noise_level, *args, **kwargs):
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        fmt = arm.diff_fmt_for_sigma(sigma)
        state["active_fmt"] = fmt
        label = "bf16" if fmt is None else fmt
        fmt_calls[label] = fmt_calls.get(label, 0) + 1
        stats["total_denoiser_calls"] = stats.get("total_denoiser_calls", 0) + 1
        try:
            return orig_head(p, positions_noisy, noise_level, *args, **kwargs)
        finally:
            state["active_fmt"] = None

    af3_diffusion.diffusion_head = _wrapped_head
    af3_diffusion.diffusion_transformer = _wrapped_dtrans
    af3_blocks.linear = _wrapped_linear
    af3_blocks.gated_linear_unit = _wrapped_glu
    try:
        yield
    finally:
        af3_diffusion.diffusion_head = orig_head
        af3_diffusion.diffusion_transformer = orig_dtrans
        af3_blocks.linear = orig_blk_linear
        af3_blocks.gated_linear_unit = orig_blk_glu
        w_cache.clear()


# ------------------------------------------------------------------ Trunk MX Hook (Clean Persistent Z)


def _build_gate49_trunk_ops(
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate49Arm,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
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
        is_mx_pass = arm.kind == "trunk_mx" and (pidx in arm.trunk_mx_passes)

        if not is_mx_pass:
            pair_out, single_out = base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
            mode_label = "bf16_polish_cleanZ" if (arm.kind == "trunk_mx" and pidx > 0) else "bf16_exact"
        else:
            mode_label = f"mx_{arm.triattn_qk_fmt}_{arm.triattn_pv_fmt}_{arm.triattn_bias_mode}"
            blocks = [
                pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
                for layer_idx in _layers(p_params, scope, num_layers)
            ]
            # Persistent Z stays clean BF16 (never re-quantized between blocks).
            pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
            single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
            for w_blk in blocks:
                pw = w_blk.pair
                quantized_triangle_multiplication(
                    pair_w,
                    pair_mask,
                    pw.triangle_multiplication_outgoing,
                    outgoing=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    fmt=arm.trimul_fmt,
                )
                quantized_triangle_multiplication(
                    pair_w,
                    pair_mask,
                    pw.triangle_multiplication_incoming,
                    outgoing=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    fmt=arm.trimul_fmt,
                )
                mx_triangle_attention(
                    pair_w,
                    pair_mask,
                    pw.triangle_attention_starting,
                    transpose=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    qk_fmt=arm.triattn_qk_fmt,
                    pv_fmt=arm.triattn_pv_fmt,
                    bias_mode=arm.triattn_bias_mode,
                    seq_mask=seq_mask,
                )
                mx_triangle_attention(
                    pair_w,
                    pair_mask,
                    pw.triangle_attention_ending,
                    transpose=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    qk_fmt=arm.triattn_qk_fmt,
                    pv_fmt=arm.triattn_pv_fmt,
                    bias_mode=arm.triattn_bias_mode,
                    seq_mask=seq_mask,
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

        z_cur = pair_out.float() * valid_2d[:, :, None].float()
        prev = prev_z_holder["z"]
        delta_val = (
            None
            if prev is None
            else round(float((z_cur - prev).norm().item() / z_cur.norm().clamp_min(1e-12).item()), 5)
        )
        prev_z_holder["z"] = z_cur.detach().clone()
        delta_log.append({"pass": pidx, "mode": mode_label, "delta_p": delta_val})
        return pair_out, single_out

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


# ------------------------------------------------------------------ Runner & Dry-Run


def _resolve_arms(part: str, arms_arg: str | None) -> list[str]:
    if arms_arg:
        names = [x.strip() for x in arms_arg.replace(":", ",").split(",") if x.strip()]
    elif part == "a":
        names = list(PART_A_ARMS)
    elif part == "b":
        names = list(PART_B_ARMS)
    else:
        names = list(dict.fromkeys([*PART_A_ARMS, *PART_B_ARMS]))
    for n in names:
        if n not in GATE49_ARMS:
            raise ValueError(f"unknown Gate 49 arm {n!r}; choices: {sorted(GATE49_ARMS)}")
    return names


def run_dry_check() -> dict:
    g = torch.Generator().manual_seed(49)
    b = torch.randn((4, 64, 64), generator=g, dtype=torch.bfloat16)
    vk = torch.arange(64) < 52
    bu8 = quant_u8_max_anchored_1x32(b, valid_k=vk)
    q = torch.randn((2, 4, 64, 32), generator=g, dtype=torch.bfloat16) * 0.5
    k = torch.randn((2, 4, 64, 32), generator=g, dtype=torch.bfloat16) * 0.5
    v = torch.randn((2, 4, 64, 32), generator=g, dtype=torch.bfloat16) * 0.5
    km = vk[None].expand(2, 64)
    o_ref = mx_attention_core(q, k, v, b, km, qk_fmt=None, pv_fmt=None, sub_band=2)
    o_mx = mx_attention_core(q, k, v, bu8, km, qk_fmt="mxfp8_e4m3_1x32", pv_fmt="mxfp8_e4m3_1x32", sub_band=2)
    rel = float((o_mx.float() - o_ref.float()).norm().item() / o_ref.float().norm().clamp_min(1e-12).item())
    return {
        "u8_bias_rel_err": round(float((bu8[:, :, :52].float() - b[:, :, :52].float()).norm().item() / b[:, :, :52].float().norm().item()), 6),
        "mx8_triattn_rel_err": round(rel, 6),
        "part_a_arms": list(PART_A_ARMS),
        "part_b_arms": list(PART_B_ARMS),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=("a", "b", "all", "dry-run"), default="a")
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
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.part == "dry-run":
        dry = run_dry_check()
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gate": "gate49_blackwell_mx", "part": "dry-run", "commit": commit, "dry": dry}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 49 dry-run] ok u8_err={dry['u8_bias_rel_err']} mx8_err={dry['mx8_triattn_rel_err']}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    arm_list = _resolve_arms(args.part, args.arms)
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": "gate49_blackwell_mx",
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
        "arms_requested": arm_list,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 49 part={args.part}] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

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
        payload["targets"][tid] = t_rec

        for aname in arm_list:
            arm = GATE49_ARMS[aname]
            delta_log: list[dict] = []
            diff_stats: dict = {}
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt=None, quant_passes=arm.trunk_mx_passes)
            custom_ops = _build_gate49_trunk_ops(base_ops, fast_pol, arm, valid_2d, seq_mask, delta_log)

            with _patch_diffusion_mx(arm, diff_stats):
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
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=args.monlib if args.monlib.is_dir() else None,
                    monlib_sha=args.monlib_sha256,
                )
            rec["contraction_delta_trace"] = delta_log
            rec["diffusion_step_stats"] = diff_stats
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
            d_str = ""
            if diff_stats:
                d_str = (
                    f" diff_calls={diff_stats.get('fmt_denoiser_calls')} "
                    f"q_lin={diff_stats.get('quantized_linear_calls', 0)} "
                    f"skip_adaln={diff_stats.get('skipped_adaln_calls', 0)}"
                )
            print(
                f"[Gate 49 {args.part} {tid} {aname}] wall={rec['wall_s']}s topTM={rec['top_tm_score']:.4f} "
                f"meanTM={rec['mean_tm_score']:.4f} meanLDDT={rec['mean_lddt']:.4f}{g_str}{d_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del batch, padded_arrays, raw_payload
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== Gate 49 part={args.part} DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
