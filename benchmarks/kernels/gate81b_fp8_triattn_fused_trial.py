"""Gate 81B: Fused LN-QKVG-to-FP8 & SM120 Tile/Occupancy Trial for Pure-Bulk CuTe FP8 TriAttn.

Standalone Blackwell ``sm_120`` operation trial strictly outside ``src/`` addressing the two
bottlenecks diagnosed in Gate 78 (Job 42156, 1.240x/1.229x kernel vs 1.061x/1.133x full-op):

  1. Eliminates Gate 78's 25.3 ms (4k) / 110.7 ms (8k) unfused 3-pass ``prequant_qkv_fp8_triton``
     overhead via a single-pass fused Triton kernel ``_ln_qkvg_fp8_fused_kernel`` that reads
     ``rows [band, N, 128]`` once, applies LayerNorm in registers, computes ``Q, K, V, Gate``,
     and writes ``q_fp8`` (exact per-row ``s_q``), ``k_fp8`` (static Cauchy-Schwarz ``s_k``),
     ``v_fp8_perm`` (static Cauchy-Schwarz ``s_v`` with exact ``V_K16_PERM``), and BF16 ``gate``
     directly with zero intermediate BF16 ``Q/K/V`` HBM materialization.
  2. Sweeps ``_FlashFwdFp8Kernel`` SM120 tile shapes ``(bq, rows)`` including ``R=4`` bias reuse
     (``(128, 2)``, ``(64, 4)``, ``(128, 3)``, ``(128, 4)``) and queries ``cuFuncGetAttribute``
     (``NUM_REGS``, ``SHARED_SIZE_BYTES``, ``MAX_THREADS_PER_BLOCK``) to quantify the exact SM120
     microarchitectural ceiling.
  3. Computes ``cosine_sim`` in ``float64`` (fixing Gate 78's 8k BF16/FP32 rounding artifact).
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
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.kernels.gate75_diagtile_triattn_trial import (  # noqa: E402
    DEFAULT_CASES,
    DEFAULT_ORIENTATIONS,
    DEFAULT_PREPARED_DIR,
    GIB,
    SYNTHETIC_CASE_TOKENS,
    _check_determinism_5x,
    _validate_card_pin,
    _write_json_atomic,
    load_real_af3_block0_triattn_input,
    make_synthetic_triattn_input,
)
from src.kernels import constants  # noqa: E402
from src.kernels._cute_common import (  # noqa: E402
    DTYPE_BF16,
    DTYPE_FP32,
    ceil_div,
    check_cute_device,
    cute_dsl_version,
    dtype_code,
    is_cute_dsl_available,
    launch_compiled,
    raw_cuda_stream,
)
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.ops.triangle import TriangleAttentionBands, triangle_attention  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

# ------------------------------------------------------------------ Constants

FP8_E4M3_MAX = gate78.FP8_E4M3_MAX
FP8_SCALE_FLOOR = gate78.FP8_SCALE_FLOOR
V_K16_PERM = gate78.V_K16_PERM
TILE_VARIANTS: tuple[tuple[str, int, int], ...] = (
    ("v0_bq128_r2", 128, 2),
    ("v1_bq64_r4", 64, 4),
    ("v2_bq128_r3", 128, 3),
    ("v3_bq128_r4", 128, 4),
)

_COMPILED_FLASH_FP8_VAR: dict = {}


def _log(msg: str) -> None:
    print(f"[gate81b-fp8-ta] {msg}", flush=True)


# ------------------------------------------------------------------ Static Cauchy-Schwarz K/V FP8 Scales


@torch.no_grad()
def compute_static_kv_fp8_scales(
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    *,
    heads: int,
    dim: int,
    safety_margin: float = 1.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact weight-only Cauchy-Schwarz FP8 E4M3 scales for ``K`` (per-head) and ``V`` (per-(head, dim)).

    For any pair vector ``z in R^C``, normalized ``u = (z - mean(z)) / sqrt(var(z) + eps)``
    satisfies ``||u||_2 <= sqrt(C)``. With ``LayerNorm(z) = gamma * u + beta``, every column
    ``w`` obeys the exact upper bound:
      ``|LayerNorm(z) . w| <= sqrt(C) * ||gamma * w||_2 + |beta . w|``.
    Dividing by ``448.0`` guarantees zero FP8 E4M3 clipping while preserving full 3-bit mantissa
    precision across normal E4M3 exponents (no runtime ``amax`` reduction pass).
    """
    c = int(ln_scale.shape[0])
    d_pad = gate78._pad_dim_fp8(dim)
    dev = ln_scale.device
    gamma = ln_scale.float().view(c, 1)
    beta = ln_offset.float().view(c, 1)
    sqrt_c = math.sqrt(float(c))

    wk_f = w_k.float()
    wv_f = w_v.float()
    k_col_bound = sqrt_c * (wk_f * gamma).norm(dim=0) + (wk_f * beta).sum(dim=0).abs()
    v_col_bound = sqrt_c * (wv_f * gamma).norm(dim=0) + (wv_f * beta).sum(dim=0).abs()

    k_head_bound = k_col_bound.view(heads, dim).amax(dim=-1) * float(safety_margin)
    s_k = torch.div(k_head_bound.clamp_min(FP8_SCALE_FLOOR), FP8_E4M3_MAX).contiguous()

    v_bound_pad = torch.full((heads, d_pad), FP8_SCALE_FLOOR, device=dev, dtype=torch.float32)
    v_bound_pad[:, :dim] = (v_col_bound.view(heads, dim) * float(safety_margin)).clamp_min(FP8_SCALE_FLOOR)
    s_v = torch.div(v_bound_pad, FP8_E4M3_MAX).contiguous()
    return s_k, s_v


@torch.no_grad()
def ln_qkvg_fp8_static_torch(
    rows: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_gate: torch.Tensor,
    *,
    heads: int,
    dim: int,
    transpose: bool,
    fast_variance: bool = AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
    s_k_static: torch.Tensor | None = None,
    s_v_static: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for fused single-pass ``LN -> QKVG -> (q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v, gate)``."""
    if s_k_static is None or s_v_static is None:
        s_k_static, s_v_static = compute_static_kv_fp8_scales(
            ln_scale, ln_offset, w_k, w_v, heads=heads, dim=dim
        )
    x_ln = layer_norm(rows, ln_scale, ln_offset, fast_variance=fast_variance)
    q_raw = linear(x_ln, w_q)
    k_raw = linear(x_ln, w_k)
    v_raw = linear(x_ln, w_v)
    gate = linear(x_ln, w_gate).to(rows.dtype)

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    q_bh = _by_head(q_raw).float()
    k_bh = _by_head(k_raw).float()
    v_bh = _by_head(v_raw).float()

    b, h, n, d = (int(s) for s in q_bh.shape)
    d_pad = gate78._pad_dim_fp8(d)
    tk_pad = gate78._pad_tk_fp8(n)
    dev = rows.device

    q_pad = torch.zeros((b, h, n, d_pad), device=dev, dtype=torch.float32)
    q_pad[:, :, :, :d].copy_(q_bh)
    s_q = torch.div(q_pad.abs().amax(dim=-1).clamp_min(FP8_SCALE_FLOOR), FP8_E4M3_MAX).contiguous()
    q_fp8 = torch.div(q_pad, s_q.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()

    s_k = s_k_static.to(device=dev, dtype=torch.float32)[None, :].expand(b, h).contiguous()
    s_v = s_v_static.to(device=dev, dtype=torch.float32)[None, :, :].expand(b, h, d_pad).contiguous()

    k_pad = torch.zeros((b, h, tk_pad, d_pad), device=dev, dtype=torch.float32)
    v_pad = torch.zeros((b, h, tk_pad, d_pad), device=dev, dtype=torch.float32)
    if n > 0:
        k_pad[:, :, :n, :d].copy_(k_bh)
        v_pad[:, :, :n, :d].copy_(v_bh)

    k_fp8 = (
        torch.div(k_pad, s_k[:, :, None, None])
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    v_q = torch.div(v_pad, s_v[:, :, None, :]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    if tk_pad > 0:
        perm16 = torch.tensor(V_K16_PERM, dtype=torch.long, device=dev)
        v_fp8_perm = (
            v_q.view(b, h, tk_pad // 16, 16, d_pad)[:, :, :, perm16, :]
            .reshape(b, h, tk_pad, d_pad)
            .transpose(-1, -2)
            .contiguous()
        )
    else:
        v_fp8_perm = torch.empty((b, h, d_pad, 0), device=dev, dtype=torch.float8_e4m3fn)

    return q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v, gate


# ------------------------------------------------------------------ Fused Single-Pass Triton Kernel


if gate78._triton_available():
    import triton
    import triton.language as tl

    _T_E4M3_MAX = tl.constexpr(FP8_E4M3_MAX)
    _T_SCALE_FLOOR = tl.constexpr(FP8_SCALE_FLOOR)
    _T_LN_EPS = tl.constexpr(float(constants.LAYER_NORM_EPS))

    @triton.jit(do_not_specialize=("B", "N", "TK_pad"))
    def _ln_qkvg_fp8_fused_kernel(
        X_ptr,
        LN_S_ptr,
        LN_B_ptr,
        WQ_ptr,
        WK_ptr,
        WV_ptr,
        WG_ptr,
        INV_SK_ptr,
        INV_SV_ptr,
        Q_FP8_ptr,
        S_Q_ptr,
        K_FP8_ptr,
        V_FP8_PERM_ptr,
        GATE_ptr,
        B,
        N,
        TK_pad,
        sx_b,
        sx_t,
        sx_c,
        sg_b,
        sg_t,
        sg_c,
        FAST_VARIANCE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        C_DIM: tl.constexpr,
        H_DIM: tl.constexpr,
        D_DIM: tl.constexpr,
    ):
        """Single-pass fused ``LN(X) -> Q_fp8, s_q, K_fp8, V_fp8_perm (V_K16_PERM), Gate (BF16)``.

        Grid: ``(B, cdiv(TK_pad, 64))`` where ``BLOCK_T == 64``, ``C_DIM == 128``, ``H_DIM == 4``,
        ``D_DIM == 32``. Each CTA reads its ``[64, 128]`` slice of ``X`` once (handles both
        row-band ``starting`` and column-band ``ending`` via ``(sx_b, sx_t, sx_c)``), writes zero
        intermediate BF16 Q/K/V, and emits coalesced FP8 outputs directly.
        """
        b_idx = tl.program_id(0).to(tl.int64)
        t_blk = tl.program_id(1).to(tl.int64)

        t_loc = tl.arange(0, BLOCK_T).to(tl.int64)
        t_off = t_blk * BLOCK_T + t_loc
        t_mask = t_off < N
        c_off = tl.arange(0, C_DIM).to(tl.int64)

        # 1. Load X [64, 128] once -> FP32 LayerNorm -> BF16 operand for Tensor Core dots.
        x_ptrs = X_ptr + b_idx * sx_b + t_off[:, None] * sx_t + c_off[None, :] * sx_c
        x_f = tl.load(x_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

        mean = tl.sum(x_f, axis=1) * (1.0 / C_DIM)
        if FAST_VARIANCE:
            sq_mean = tl.sum(x_f * x_f, axis=1) * (1.0 / C_DIM)
            var = tl.maximum(sq_mean - mean * mean, 0.0)
        else:
            diff = x_f - mean[:, None]
            var = tl.sum(diff * diff, axis=1) * (1.0 / C_DIM)
        inv_std = tl.rsqrt(var + _T_LN_EPS)
        ln_s = tl.load(LN_S_ptr + c_off).to(tl.float32)
        ln_b = tl.load(LN_B_ptr + c_off).to(tl.float32)
        x_ln_bf16 = (((x_f - mean[:, None]) * inv_std[:, None]) * ln_s[None, :] + ln_b[None, :]).to(tl.bfloat16)

        # Exact inverse of V_K16_PERM within each 16-token group:
        # V_K16_PERM = [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
        # inv(t_lo16) = ((t_lo16 & 8) >> 2) | ((t_lo16 & 6) << 1) | (t_lo16 & 1)
        t_blk16 = (t_loc >> 4) << 4
        t_lo16 = t_loc & 15
        v_dst_loc = t_blk16 + (((t_lo16 & 8) >> 2) | ((t_lo16 & 6) << 1) | (t_lo16 & 1))
        v_dst_off = t_blk * BLOCK_T + v_dst_loc

        d_off = tl.arange(0, D_DIM).to(tl.int64)

        # 2. Loop over H=4 heads: compute Q_h, K_h, V_h, G_h [64, 32] in registers -> direct FP8/BF16 store.
        for h in tl.static_range(0, H_DIM):
            hd_off = h * D_DIM + d_off
            bh = b_idx * H_DIM + h

            # Q_h -> exact per-row s_q + Q_fp8 [B, H, N, 32]
            wq = tl.load(WQ_ptr + c_off[:, None] * (H_DIM * D_DIM) + hd_off[None, :]).to(tl.bfloat16)
            q_tile = tl.dot(x_ln_bf16, wq, out_dtype=tl.float32)
            q_amax = tl.max(tl.abs(q_tile), axis=1)
            s_q = tl.maximum(q_amax, _T_SCALE_FLOOR) * (1.0 / 448.0)
            inv_sq = tl.div_rn(1.0, s_q)
            q_fp8 = tl.minimum(tl.maximum(q_tile * inv_sq[:, None], -_T_E4M3_MAX), _T_E4M3_MAX).to(tl.float8e4nv)
            tl.store(Q_FP8_ptr + (bh * N + t_off[:, None]) * D_DIM + d_off[None, :], q_fp8, mask=t_mask[:, None])
            tl.store(S_Q_ptr + bh * N + t_off, s_q, mask=t_mask)

            # K_h -> static per-head scale -> K_fp8 [B, H, TK_pad, 32] (zero-padded in N..TK_pad)
            wk = tl.load(WK_ptr + c_off[:, None] * (H_DIM * D_DIM) + hd_off[None, :]).to(tl.bfloat16)
            k_tile = tl.dot(x_ln_bf16, wk, out_dtype=tl.float32)
            inv_sk = tl.load(INV_SK_ptr + h)
            k_zeroed = tl.where(t_mask[:, None], k_tile * inv_sk, 0.0)
            k_fp8 = tl.minimum(tl.maximum(k_zeroed, -_T_E4M3_MAX), _T_E4M3_MAX).to(tl.float8e4nv)
            tl.store(K_FP8_ptr + (bh * TK_pad + t_off[:, None]) * D_DIM + d_off[None, :], k_fp8)

            # V_h -> static per-(h,d) scale -> V_K16_PERM + transpose -> V_fp8_perm [B, H, 32, TK_pad]
            wv = tl.load(WV_ptr + c_off[:, None] * (H_DIM * D_DIM) + hd_off[None, :]).to(tl.bfloat16)
            v_tile = tl.dot(x_ln_bf16, wv, out_dtype=tl.float32)
            inv_sv = tl.load(INV_SV_ptr + h * D_DIM + d_off)
            v_zeroed = tl.where(t_mask[:, None], v_tile * inv_sv[None, :], 0.0)
            v_fp8_kd = tl.minimum(tl.maximum(v_zeroed, -_T_E4M3_MAX), _T_E4M3_MAX).to(tl.float8e4nv)
            v_fp8_dk = tl.trans(v_fp8_kd)
            tl.store(V_FP8_PERM_ptr + (bh * D_DIM + d_off[:, None]) * TK_pad + v_dst_off[None, :], v_fp8_dk)

            # Gate_h -> BF16 directly into Gate [band, N, 128] or [N, band, 128]
            wg = tl.load(WG_ptr + c_off[:, None] * (H_DIM * D_DIM) + hd_off[None, :]).to(tl.bfloat16)
            g_tile = tl.dot(x_ln_bf16, wg, out_dtype=tl.float32).to(tl.bfloat16)
            tl.store(
                GATE_ptr + b_idx * sg_b + t_off[:, None] * sg_t + hd_off[None, :] * sg_c,
                g_tile,
                mask=t_mask[:, None],
            )


def ln_qkvg_fp8_triton(
    rows: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_gate: torch.Tensor,
    inv_sk: torch.Tensor,
    inv_sv: torch.Tensor,
    s_k_buf: torch.Tensor,
    s_v_buf: torch.Tensor,
    *,
    heads: int,
    dim: int,
    transpose: bool,
    fast_variance: bool = AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
    out_bufs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused single-pass ``_ln_qkvg_fp8_fused_kernel`` (CUDA only; requires C=128, H=4, D=32)."""
    if not gate78._triton_available():
        raise RuntimeError("ln_qkvg_fp8_triton requires triton on CUDA; no silent fallback")
    if rows.device.type != "cuda":
        raise RuntimeError(f"ln_qkvg_fp8_triton requires CUDA tensors, got {rows.device}")
    c = int(rows.shape[-1])
    if c != 128 or heads != 4 or dim != 32:
        raise ValueError(f"fused kernel requires C=128, H=4, D=32, got C={c}, H={heads}, D={dim}")

    b = int(rows.shape[1] if transpose else rows.shape[0])
    n = int(rows.shape[0] if transpose else rows.shape[1])
    tk_pad = gate78._pad_tk_fp8(n)
    sx_b, sx_t, sx_c = (rows.stride(1), rows.stride(0), rows.stride(2)) if transpose else rows.stride()

    q_fp8 = out_bufs["q_fp8"][:b]
    s_q = out_bufs["s_q"][:b]
    k_fp8 = out_bufs["k_fp8"][:b]
    v_fp8_perm = out_bufs["v_fp8_perm"][:b]
    hd = heads * dim
    gate = (
        out_bufs["gate"].view(-1)[: n * b * hd].view(n, b, hd)
        if transpose
        else out_bufs["gate"][:b]
    )
    sg_b, sg_t, sg_c = (gate.stride(1), gate.stride(0), gate.stride(2)) if transpose else gate.stride()

    n_t64 = ceil_div(tk_pad, 64)
    if b > 0 and n_t64 > 0:
        _ln_qkvg_fp8_fused_kernel[(b, n_t64)](
            rows,
            ln_scale,
            ln_offset,
            w_q,
            w_k,
            w_v,
            w_gate,
            inv_sk,
            inv_sv,
            q_fp8,
            s_q,
            k_fp8,
            v_fp8_perm,
            gate,
            b,
            n,
            tk_pad,
            sx_b,
            sx_t,
            sx_c,
            sg_b,
            sg_t,
            sg_c,
            FAST_VARIANCE=bool(fast_variance),
            BLOCK_T=64,
            C_DIM=128,
            H_DIM=4,
            D_DIM=32,
            num_warps=4,
            num_stages=2,
        )
    return q_fp8, s_q, k_fp8, s_k_buf[:b], v_fp8_perm, s_v_buf[:b], gate


# ------------------------------------------------------------------ CuTe Tile Variant Launcher & Register Audit


def launch_flash_fp8_variant(
    q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_fp8_perm: torch.Tensor,
    s_v: torch.Tensor,
    *,
    tk: int,
    d: int,
    bq: int,
    rows: int,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    bias_prescaled_log2: bool = True,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    batch_group: int | None = None,
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """Launch ``gate78._FlashFwdFp8Kernel`` with explicit ``(bq, rows)`` tile configuration."""
    check_cute_device(q_fp8.device)
    if not is_cute_dsl_available():
        raise RuntimeError("launch_flash_fp8_variant requires nvidia-cutlass-dsl; no silent fallback")

    batch, heads, tq, d_pad = (int(x) for x in q_fp8.shape)
    if out is None:
        out = torch.empty((batch, heads, tq, d), device=q_fp8.device, dtype=out_dtype)
    if batch == 0 or heads == 0 or tq == 0 or d == 0:
        return out, ()
    if tk == 0:
        out.zero_()
        return out, ()

    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    out_dt = dtype_code(out.dtype)
    has_bias = bias is not None
    if has_bias and tuple(bias.shape) != (batch, heads, tq, tk):
        bias = bias.expand(batch, heads, tq, tk)
    bias_dt = dtype_code(bias.dtype) if has_bias else DTYPE_BF16
    bias_arg = bias if has_bias else q_fp8
    bias_strides = bias.stride() if has_bias else (0, 0, 0, 0)

    has_mask = key_mask is not None
    if has_mask:
        mask_arg = key_mask if key_mask.dtype == torch.uint8 else (key_mask != 0).to(torch.uint8)
        mask_strides = mask_arg.stride()
    else:
        mask_arg = q_fp8
        mask_strides = (0, 0)

    def _is_16b_half_4d(t: torch.Tensor) -> bool:
        return (
            t.stride(3) == 1
            and t.stride(0) >= 0
            and t.stride(1) >= 0
            and t.stride(2) >= 0
            and (t.data_ptr() % 16) == 0
            and ((t.stride(0) * 2) % 16 == 0)
            and ((t.stride(1) * 2) % 16 == 0)
            and ((t.stride(2) * 2) % 16 == 0)
        )

    vec_bias = has_bias and (bias_dt != DTYPE_FP32) and _is_16b_half_4d(bias)
    vec_out = (
        (out_dt != DTYPE_FP32)
        and (out.stride(3) == 1)
        and ((out.data_ptr() % 4) == 0)
        and ((out.stride(0) * 2) % 4 == 0)
        and ((out.stride(1) * 2) % 4 == 0)
        and ((out.stride(2) * 2) % 4 == 0)
        and (d % 2 == 0)
    )
    vec_mask = (
        has_mask
        and (mask_arg.stride(1) == 1)
        and (mask_arg.stride(0) >= 0)
        and ((mask_arg.data_ptr() % 16) == 0)
        and ((mask_arg.stride(0) % 16) == 0)
    )

    eff_bq = int(bq)
    eff_rows = int(rows)
    grouped = batch_group is not None
    g_val = int(batch_group) if grouped else 1
    nq = ceil_div(tq, eff_bq)
    num_b = ceil_div(batch, eff_rows)
    grid_x = (heads * num_b * nq) if grouped else nq
    grid_y = 1 if grouped else (num_b * heads)
    tk_aligned_bias = (not vec_bias) or ((tk % 8) == 0)
    tk_aligned_mask = (not vec_mask) or ((tk % 16) == 0)
    stream = raw_cuda_stream(q_fp8.device)

    key = (
        "gate81b_flash_fp8",
        bias_dt,
        out_dt,
        d_pad,
        eff_rows,
        has_bias,
        has_mask,
        mask_mode == "additive",
        grouped,
        vec_bias,
        vec_out,
        eff_bq,
        vec_mask,
        tk_aligned_bias,
        tk_aligned_mask,
        bool(bias_prescaled_log2),
    )
    launch_compiled(
        _COMPILED_FLASH_FP8_VAR,
        key,
        lambda: gate78._FlashFwdFp8Kernel(
            bias_dt,
            out_dt,
            d_pad,
            eff_rows,
            has_bias,
            has_mask,
            mask_mode == "additive",
            grouped,
            vec_bias,
            vec_out,
            eff_bq,
            vec_mask,
            tk_aligned_bias,
            tk_aligned_mask,
            bool(bias_prescaled_log2),
        ),
        gate78._FLASH_FP8_ABI_FMT,
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8_perm.data_ptr(),
        s_q.data_ptr(),
        s_k.data_ptr(),
        s_v.data_ptr(),
        bias_arg.data_ptr(),
        mask_arg.data_ptr(),
        out.data_ptr(),
        batch,
        heads,
        tq,
        tk,
        d,
        num_b,
        nq,
        g_val,
        float(sc),
        float(mask_value),
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_fp8.stride(2),
        v_fp8_perm.stride(0),
        v_fp8_perm.stride(1),
        v_fp8_perm.stride(2),
        s_q.stride(0),
        s_q.stride(1),
        s_k.stride(0),
        s_k.stride(1),
        s_v.stride(0),
        s_v.stride(1),
        bias_strides[0],
        bias_strides[1],
        bias_strides[2],
        bias_strides[3],
        mask_strides[0],
        mask_strides[1],
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        grid_x,
        grid_y,
        stream,
        device=q_fp8.device,
    )
    return out, key


def query_compiled_kernel_attrs(cache: dict, key: tuple[Any, ...], *, bq: int, rows: int) -> dict[str, Any]:
    """Query CUDA driver kernel attributes (``numRegs``, ``sharedSizeBytes``, ``maxThreads``) if exposed."""
    smem_info = gate78.compute_fp8_cute_smem_bytes(bq=bq, d_pad=32, rows=rows)
    out: dict[str, Any] = {
        "bq": int(bq),
        "rows": int(rows),
        "threads": 256 if bq == 128 else 128,
        "formula_smem_bytes": smem_info["smem_bytes"],
        "formula_q_in_reg": smem_info["q_in_reg"],
        "formula_stages": smem_info["stages"],
        "num_regs": None,
        "driver_shared_bytes": None,
        "driver_local_bytes": None,
        "max_threads_per_block": None,
        "est_ctas_per_sm": None,
    }
    entry = cache.get(key)
    if entry is None:
        return out
    try:
        import cuda.bindings.driver as cuda_driver

        # Extract CUfunction handle from cached launch wrapper / cute compiled object.
        cufunc = None
        queue = [entry]
        visited: set[int] = set()
        while queue and cufunc is None:
            obj = queue.pop(0)
            if obj is None or id(obj) in visited:
                continue
            visited.add(id(obj))
            if type(obj).__name__ == "CUfunction":
                cufunc = obj
                break
            if isinstance(obj, (tuple, list)):
                queue.extend(obj)
            elif isinstance(obj, dict):
                queue.extend(obj.values())
            elif hasattr(obj, "__dict__"):
                queue.extend(vars(obj).values())
        if cufunc is not None:
            attr_enum = cuda_driver.CUfunction_attribute
            rc_r, nregs = cuda_driver.cuFuncGetAttribute(attr_enum.CU_FUNC_ATTRIBUTE_NUM_REGS, cufunc)
            rc_s, shmem = cuda_driver.cuFuncGetAttribute(attr_enum.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, cufunc)
            rc_l, lmem = cuda_driver.cuFuncGetAttribute(attr_enum.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, cufunc)
            rc_m, maxt = cuda_driver.cuFuncGetAttribute(attr_enum.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, cufunc)
            if int(rc_r) == 0:
                out["num_regs"] = int(nregs)
            if int(rc_s) == 0:
                out["driver_shared_bytes"] = int(shmem)
            if int(rc_l) == 0:
                out["driver_local_bytes"] = int(lmem)
            if int(rc_m) == 0:
                out["max_threads_per_block"] = int(maxt)
            if out["num_regs"] is not None and out["num_regs"] > 0:
                # SM120: 65,536 32-bit regs/SM, 101,376 B max SMEM/SM.
                reg_ctas = 65536 // (out["threads"] * max(out["num_regs"], 1))
                smem_ctas = 101376 // max(smem_info["smem_bytes"], 1)
                out["est_ctas_per_sm"] = int(min(reg_ctas, smem_ctas))
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ Full-Op Fused FP8 TriAttn Runner


class FusedFP8CuteTriAttnRunner:
    """Full-op FP8 CuTe ``TriAttn`` using single-pass ``_ln_qkvg_fp8_fused_kernel`` and selectable ``(bq, rows)``."""

    def __init__(
        self,
        *,
        n_tok: int,
        band_rows: int,
        heads: int = 4,
        dim: int = 32,
        bq: int = 128,
        rows: int = 2,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.n_tok = int(n_tok)
        self.band_rows = int(band_rows)
        self.heads = int(heads)
        self.dim = int(dim)
        self.bq = int(bq)
        self.rows = int(rows)
        self.d_pad = gate78._pad_dim_fp8(self.dim)
        self.tk_pad = gate78._pad_tk_fp8(self.n_tok)
        self.device = device
        self.dtype = dtype

        b, h, n, dp, tkp = self.band_rows, self.heads, self.n_tok, self.d_pad, self.tk_pad
        hd = h * self.dim
        self.bufs_row: dict[str, torch.Tensor] = {
            "q_fp8": torch.empty((b, h, n, dp), device=device, dtype=torch.float8_e4m3fn),
            "s_q": torch.empty((b, h, n), device=device, dtype=torch.float32),
            "k_fp8": torch.empty((b, h, tkp, dp), device=device, dtype=torch.float8_e4m3fn),
            "v_fp8_perm": torch.empty((b, h, dp, tkp), device=device, dtype=torch.float8_e4m3fn),
            "gate": torch.empty((b, n, hd), device=device, dtype=dtype),
            "out": torch.empty((b, n, hd), device=device, dtype=dtype),
        }
        self.bufs_col: dict[str, torch.Tensor] = {
            **self.bufs_row,
            "gate": torch.empty((n, b, hd), device=device, dtype=dtype),
            "out": torch.empty((n, b, hd), device=device, dtype=dtype),
        }

    def run_full_op(
        self,
        act: torch.Tensor,
        pair_mask: torch.Tensor,
        w: TriangleAttentionWeights,
        *,
        transpose: bool,
        bias_prescaled_log2: bool = True,
        batch_group: int | None = constants.TRIANGLE_ATTENTION_BATCH_GROUP,
    ) -> torch.Tensor:
        """Execute ``act += Fused_FP8_TriAttn(act)`` with zero intermediate BF16 Q/K/V."""
        n = int(act.shape[0])
        heads, dim = self.heads, self.dim
        attn_bands = TriangleAttentionBands(
            pair_mask,
            w,
            dtype=act.dtype,
            backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bias = attn_bands.new_bias(n, act.device)
        w_bias = (
            (w.pair_bias.float() * constants.LOG2_E).to(act.dtype).contiguous()
            if bias_prescaled_log2
            else w.pair_bias.to(act.dtype)
        )
        layer_norm_linear(
            act,
            w.norm_scale,
            w.norm_offset,
            w_bias,
            out=bias.permute(1, 2, 0),
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            backend="cute",
        )
        staged_bias = attn_bands.prepare_bias(bias, transpose=transpose)
        del bias
        key_mask = attn_bands.key_mask
        w_out = attn_bands.w_out

        # Precompute weight-only static Cauchy-Schwarz FP8 scales for K and V (microseconds, zero data reads).
        s_k_stat, s_v_stat = compute_static_kv_fp8_scales(
            w.norm_scale, w.norm_offset, w.k, w.v, heads=heads, dim=dim
        )
        inv_sk = torch.div(1.0, s_k_stat).contiguous()
        inv_sv = torch.div(1.0, s_v_stat).contiguous()
        s_k_buf = s_k_stat[None, :].expand(self.band_rows, heads).contiguous()
        s_v_buf = s_v_stat[None, :, :].expand(self.band_rows, heads, self.d_pad).contiguous()

        wq_c = w.q.to(act.dtype).contiguous()
        wk_c = w.k.to(act.dtype).contiguous()
        wv_c = w.v.to(act.dtype).contiguous()
        wg_c = w.gate.to(act.dtype).contiguous()
        bufs = self.bufs_col if transpose else self.bufs_row

        for r0 in range(0, n, self.band_rows):
            band = min(self.band_rows, n - r0)
            rows_slc = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
            q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v, gate = ln_qkvg_fp8_triton(
                rows_slc,
                w.norm_scale,
                w.norm_offset,
                wq_c,
                wk_c,
                wv_c,
                wg_c,
                inv_sk,
                inv_sv,
                s_k_buf,
                s_v_buf,
                heads=heads,
                dim=dim,
                transpose=transpose,
                fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                out_bufs=bufs,
            )
            out_band = (
                bufs["out"].view(-1)[: n * band * heads * dim].view(n, band, heads * dim)
                if transpose
                else bufs["out"][:band]
            )
            out_bh = (
                out_band.unflatten(-1, (heads, dim)).permute(1, 2, 0, 3)
                if transpose
                else out_band.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
            )
            launch_flash_fp8_variant(
                q_fp8,
                s_q,
                k_fp8,
                s_k,
                v_fp8_perm,
                s_v,
                tk=n,
                d=dim,
                bq=self.bq,
                rows=self.rows,
                bias=staged_bias[None].expand(band, heads, n, n),
                key_mask=key_mask[r0 : r0 + band],
                mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                bias_prescaled_log2=bias_prescaled_log2,
                out=out_bh,
                batch_group=batch_group,
            )
            gated_projection(out_band, gate, w_out, residual=rows_slc, out=rows_slc, backend="cute")
        del staged_bias, attn_bands
        return act


# ------------------------------------------------------------------ Float64 Accuracy Metrics


@torch.no_grad()
def sampled_accuracy_metrics_f64(pred: torch.Tensor, ref: torch.Tensor, *, max_rows: int = 256) -> dict[str, float]:
    """Exact float64 sampled RMSE, rel-RMSE, max-abs, and cosine similarity (fixes Gate 78 FP32 cos>1 artifact)."""
    n = int(pred.shape[0])
    step = max(1, n // max_rows)
    p = pred[::step].to(torch.float64)
    r = ref[::step].to(torch.float64)
    diff = p - r
    rmse = math.sqrt(float(diff.square().mean().item()))
    ref_rms = math.sqrt(max(float(r.square().mean().item()), 1e-30))
    p_norm = math.sqrt(max(float(p.square().sum().item()), 1e-30))
    r_norm = math.sqrt(max(float(r.square().sum().item()), 1e-30))
    cos = float((p * r).sum().item() / (p_norm * r_norm))
    cos = max(-1.0, min(1.0, cos))
    return {
        "rmse": round(rmse, 6),
        "rel_rmse": round(rmse / ref_rms, 6),
        "max_abs": round(float(diff.abs().max().item()), 6),
        "cosine_sim": round(cos, 6),
    }


# ------------------------------------------------------------------ Check, Kernel & Full-Op Stages


def run_stage_check() -> dict[str, Any]:
    """CPU-safe verification of Cauchy-Schwarz bound, V_K16_PERM inverse bijection, static-scale parity, & SMEM."""
    # 1. Verify inverse V_K16_PERM formula matches V_K16_PERM exactly on 0..15.
    inv_ok = True
    for t_lo in range(16):
        k_dst = ((t_lo & 8) >> 2) | ((t_lo & 6) << 1) | (t_lo & 1)
        if V_K16_PERM[k_dst] != t_lo:
            inv_ok = False

    # 2. Verify Cauchy-Schwarz bound guarantees zero FP8 clipping on adversarial LN inputs & matches reference TriAttn.
    parity_checks: list[dict[str, Any]] = []
    all_ok = inv_ok
    for n_tok in (16, 73):
        act, pmask, ws, we = make_synthetic_triattn_input(n_tok, torch.device("cpu"), seed=8110 + n_tok)
        pmask = pmask.clone()
        pmask[:, n_tok - 3 :] = False
        for orient, w_op, tr in (("starting", ws, False), ("ending", we, True)):
            s_k, s_v = compute_static_kv_fp8_scales(w_op.norm_scale, w_op.norm_offset, w_op.k, w_op.v, heads=4, dim=32)
            rows = act[:, : min(16, n_tok)] if tr else act[: min(16, n_tok)]
            q_fp8, s_q, k_fp8, sk_b, v_perm, sv_b, gate = ln_qkvg_fp8_static_torch(
                rows,
                w_op.norm_scale,
                w_op.norm_offset,
                w_op.q,
                w_op.k,
                w_op.v,
                w_op.gate,
                heads=4,
                dim=32,
                transpose=tr,
                s_k_static=s_k,
                s_v_static=s_v,
            )
            # Check zero clipping on K and V relative to static Cauchy-Schwarz bound.
            x_ln = layer_norm(rows, w_op.norm_scale, w_op.norm_offset, fast_variance=True)
            k_raw = linear(x_ln, w_op.k).unflatten(-1, (4, 32))
            v_raw = linear(x_ln, w_op.v).unflatten(-1, (4, 32))
            k_ratio = float((k_raw.abs().amax(dim=(0, 1, 3)) / (s_k * FP8_E4M3_MAX)).max().item())
            v_ratio = float((v_raw.abs().amax(dim=(0, 1)) / (s_v * FP8_E4M3_MAX)).max().item())
            no_clip = (k_ratio <= 1.0) and (v_ratio <= 1.0)

            # Compare BOTH static Cauchy-Schwarz FP8 and dynamic-scale FP8 against exact BF16 reference_attention.
            b_sz = int(q_fp8.shape[0])
            q_bh = (
                linear(x_ln, w_op.q).unflatten(-1, (4, 32)).permute(1, 2, 0, 3)
                if tr
                else linear(x_ln, w_op.q).unflatten(-1, (4, 32)).permute(0, 2, 1, 3)
            )
            k_bh = k_raw.permute(1, 2, 0, 3) if tr else k_raw.permute(0, 2, 1, 3)
            v_bh = v_raw.permute(1, 2, 0, 3) if tr else v_raw.permute(0, 2, 1, 3)

            bias_raw = layer_norm_linear(
                act, w_op.norm_scale, w_op.norm_offset, w_op.pair_bias.to(act.dtype), fast_variance=True, backend="torch"
            )
            bias_ref_h = bias_raw.permute(2, 0, 1).contiguous()
            w_b = (w_op.pair_bias.float() * constants.LOG2_E).to(act.dtype)
            bias_all = layer_norm_linear(act, w_op.norm_scale, w_op.norm_offset, w_b, fast_variance=True, backend="torch")
            bias_h = bias_all.permute(2, 0, 1).contiguous()
            km = pmask.transpose(0, 1).bool() if AF3_TRUNK_CONVENTIONS.key_mask_swapped else pmask.bool()
            if tr and not AF3_TRUNK_CONVENTIONS.key_mask_swapped:
                km = km.transpose(0, 1)

            out_ref = reference_attention(
                q_bh, k_bh, v_bh,
                bias=bias_ref_h[None].expand(b_sz, 4, n_tok, n_tok),
                key_mask=km[:b_sz],
                mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
            )
            out_fp8 = gate78.fp8_flash_attention_reference_torch(
                q_fp8, s_q, k_fp8, sk_b, v_perm, sv_b,
                tk=n_tok, d=32, bias=bias_h[None].expand(b_sz, 4, n_tok, n_tok),
                key_mask=km[:b_sz], mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                bias_prescaled_log2=True, out_dtype=act.dtype,
            )
            q_d, sq_d, k_d, sk_d, v_d, sv_d = gate78.prequant_qkv_fp8_torch(q_bh, k_bh, v_bh)
            out_dyn = gate78.fp8_flash_attention_reference_torch(
                q_d, sq_d, k_d, sk_d, v_d, sv_d,
                tk=n_tok, d=32, bias=bias_h[None].expand(b_sz, 4, n_tok, n_tok),
                key_mask=km[:b_sz], mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                bias_prescaled_log2=True, out_dtype=act.dtype,
            )
            acc = sampled_accuracy_metrics_f64(out_fp8, out_ref)
            acc_dyn = sampled_accuracy_metrics_f64(out_dyn, out_ref)
            ok = (
                no_clip
                and acc["rel_rmse"] < 0.05
                and acc["rel_rmse"] <= acc_dyn["rel_rmse"] * 1.15 + 0.005
                and 0.995 < acc["cosine_sim"] <= 1.0
            )
            all_ok = all_ok and ok
            parity_checks.append({
                "n_tok": n_tok,
                "orientation": orient,
                "k_max_over_bound": round(k_ratio, 5),
                "v_max_over_bound": round(v_ratio, 5),
                "no_clip": no_clip,
                "dyn_rel_rmse": acc_dyn["rel_rmse"],
                **acc,
                "ok": ok,
            })

    # 3. Verify all 4 tile variants fit 99 KiB SMEM.
    tile_smem = {}
    for name, bq, rows in TILE_VARIANTS:
        info = gate78.compute_fp8_cute_smem_bytes(bq=bq, d_pad=32, rows=rows)
        tile_smem[name] = info
        all_ok = all_ok and bool(info["fits_rtx4090_99kib"])

    return {
        "passed": all_ok,
        "inv_v_k16_perm_ok": inv_ok,
        "static_kv_parity": parity_checks,
        "tile_smem_budgets": tile_smem,
    }


def _time_cuda_paired_ms(fn_a, fn_b, *, warmup: int, repeats: int, device: torch.device) -> tuple[dict, dict]:
    """Interleaved A/B CUDA event timing (warm-up, synchronize, median + spread)."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize(device)
    times_a: list[float] = []
    times_b: list[float] = []
    for rep in range(repeats):
        order = ("a", "b") if (rep % 2 == 0) else ("b", "a")
        for tag in order:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            ev0.record()
            if tag == "a":
                fn_a()
            else:
                fn_b()
            ev1.record()
            torch.cuda.synchronize(device)
            dt = float(ev0.elapsed_time(ev1))
            if tag == "a":
                times_a.append(dt)
            else:
                times_b.append(dt)

    def _stats(vals: list[float]) -> dict[str, Any]:
        med = statistics.median(vals)
        sp = ((max(vals) - min(vals)) / max(med, 1e-9)) * 100.0
        return {
            "median_ms": round(med, 4),
            "min_ms": round(min(vals), 4),
            "max_ms": round(max(vals), 4),
            "spread_pct": round(sp, 3),
            "repeats": len(vals),
        }

    return _stats(times_a), _stats(times_b)


def evaluate_gate81b_verdict(fullop_cells: dict[str, Any]) -> dict[str, Any]:
    """Evaluate honest GO / MARGINAL / NO_GO verdict on 8k full-op TriAttn speedup."""
    s8k = [
        float(v["speedup_best_vs_bf16"])
        for k, v in fullop_cells.items()
        if "8k" in k and v.get("speedup_best_vs_bf16") is not None
    ]
    s4k = [
        float(v["speedup_best_vs_bf16"])
        for k, v in fullop_cells.items()
        if "4k" in k and v.get("speedup_best_vs_bf16") is not None
    ]
    min_8k = min(s8k) if s8k else 0.0
    min_4k = min(s4k) if s4k else 0.0
    if min_8k >= 1.25:
        verdict = "GO_FP8_TRIATTN"
    elif min_8k >= 1.18:
        verdict = "MARGINAL_ROOFLINE_BOUND"
    else:
        verdict = "NO_GO_KEEP_BF16_TRIATTN"
    return {
        "verdict": verdict,
        "min_fullop_speedup_4k": round(min_4k, 4),
        "min_fullop_speedup_8k": round(min_8k, 4),
    }


def _run_case_kernel_sweep(
    *,
    case_name: str,
    act0: torch.Tensor,
    pmask: torch.Tensor,
    ws: TriangleAttentionWeights,
    band_rows: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> tuple[dict[str, Any], tuple[str, int, int]]:
    """Run 1-band SM120 tile/register sweep and Stage-1 unfused vs fused comparison."""
    n_tok = int(act0.shape[0])
    rows0 = act0[:band_rows]
    s_k_s, s_v_s = compute_static_kv_fp8_scales(ws.norm_scale, ws.norm_offset, ws.k, ws.v, heads=4, dim=32)
    runner0 = FusedFP8CuteTriAttnRunner(n_tok=n_tok, band_rows=band_rows, device=device, dtype=act0.dtype)
    wq_c = ws.q.to(act0.dtype).contiguous()
    wk_c = ws.k.to(act0.dtype).contiguous()
    wv_c = ws.v.to(act0.dtype).contiguous()
    wg_c = ws.gate.to(act0.dtype).contiguous()
    inv_sk = torch.div(1.0, s_k_s).contiguous()
    inv_sv = torch.div(1.0, s_v_s).contiguous()
    s_k_buf = s_k_s[None, :].expand(band_rows, 4).contiguous()
    s_v_buf = s_v_s[None, :, :].expand(band_rows, 4, 32).contiguous()

    q_fp8, s_q, k_fp8, s_k, v_perm, s_v, _ = ln_qkvg_fp8_triton(
        rows0, ws.norm_scale, ws.norm_offset, wq_c, wk_c, wv_c, wg_c,
        inv_sk, inv_sv, s_k_buf, s_v_buf, heads=4, dim=32, transpose=False, out_bufs=runner0.bufs_row,
    )
    proj_bf = layer_norm_linear(
        rows0, ws.norm_scale, ws.norm_offset, torch.cat([ws.q, ws.k, ws.v], dim=1).to(act0.dtype),
        fast_variance=True, backend="cute",
    )
    qb_f, kb_f, vb_f = proj_bf.split(128, dim=-1)
    qb_bh = qb_f.unflatten(-1, (4, 32)).permute(0, 2, 1, 3).contiguous()
    kb_bh = kb_f.unflatten(-1, (4, 32)).permute(0, 2, 1, 3).contiguous()
    vb_bh = vb_f.unflatten(-1, (4, 32)).permute(0, 2, 1, 3).contiguous()

    attn_b = TriangleAttentionBands(
        pmask, ws, dtype=act0.dtype, backend="cute",
        fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
        key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
        bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
        mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
    )
    bias_raw = attn_b.new_bias(n_tok, device)
    layer_norm_linear(
        act0, ws.norm_scale, ws.norm_offset, ws.pair_bias.to(act0.dtype),
        out=bias_raw.permute(1, 2, 0), fast_variance=True, backend="cute",
    )
    bias_bf = attn_b.prepare_bias(bias_raw, transpose=False)
    bias_l2 = (bias_bf.float() * constants.LOG2_E).to(act0.dtype).contiguous()
    km_band = attn_b.key_mask[:band_rows]
    out_bf = torch.empty((band_rows, 4, n_tok, 32), device=device, dtype=act0.dtype)
    out_fp8 = torch.empty((band_rows, 4, n_tok, 32), device=device, dtype=act0.dtype)

    ref_k_out = flash_attention(
        qb_bh, kb_bh, vb_bh, bias=bias_bf[None].expand(band_rows, 4, n_tok, n_tok),
        key_mask=km_band, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        backend="cute", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
    )

    var_records: dict[str, Any] = {}
    best_v = ("v0_bq128_r2", 128, 2)
    best_ms = float("inf")
    for vname, bq, rows_v in TILE_VARIANTS:
        try:
            _, key_v = launch_flash_fp8_variant(
                q_fp8, s_q, k_fp8, s_k, v_perm, s_v,
                tk=n_tok, d=32, bq=bq, rows=rows_v,
                bias=bias_l2[None].expand(band_rows, 4, n_tok, n_tok),
                key_mask=km_band, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                bias_prescaled_log2=True, out=out_fp8,
                batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            )
            torch.cuda.synchronize(device)
            acc_v = sampled_accuracy_metrics_f64(out_fp8, ref_k_out, max_rows=band_rows)
            attrs = query_compiled_kernel_attrs(_COMPILED_FLASH_FP8_VAR, key_v, bq=bq, rows=rows_v)

            def _bf_call():
                flash_attention(
                    qb_bh, kb_bh, vb_bh, bias=bias_bf[None].expand(band_rows, 4, n_tok, n_tok),
                    key_mask=km_band, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    backend="cute", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP, out=out_bf,
                )

            def _fp_call(bq_=bq, rv_=rows_v):
                launch_flash_fp8_variant(
                    q_fp8, s_q, k_fp8, s_k, v_perm, s_v,
                    tk=n_tok, d=32, bq=bq_, rows=rv_,
                    bias=bias_l2[None].expand(band_rows, 4, n_tok, n_tok),
                    key_mask=km_band, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    bias_prescaled_log2=True, out=out_fp8,
                    batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
                )

            t_bf, t_fp = _time_cuda_paired_ms(_bf_call, _fp_call, warmup=warmup, repeats=repeats, device=device)
            sp = round(t_bf["median_ms"] / max(t_fp["median_ms"], 1e-9), 4)
            var_records[vname] = {
                "status": "ok",
                "bf16_ms": t_bf,
                "fp8_ms": t_fp,
                "speedup_vs_bf16": sp,
                "accuracy": acc_v,
                "attrs": attrs,
            }
            _log(
                f"  kernel {case_name}/{vname} (bq={bq},r={rows_v}): "
                f"bf16={t_bf['median_ms']:.3f}ms fp8={t_fp['median_ms']:.3f}ms "
                f"speedup={sp:.3f}x regs={attrs['num_regs']} ctas/sm={attrs['est_ctas_per_sm']} "
                f"rel_rmse={acc_v['rel_rmse']:.5f}"
            )
            if t_fp["median_ms"] < best_ms and acc_v["rel_rmse"] < 0.06:
                best_ms = t_fp["median_ms"]
                best_v = (vname, bq, rows_v)
        except Exception as exc:
            var_records[vname] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            _log(f"  kernel {case_name}/{vname} FAILED: {exc}")

    g78_runner = gate78.FP8CuteTriAttnRunner(n_tok=n_tok, band_rows=band_rows, device=device, dtype=act0.dtype)
    w_qkvg_cat = torch.cat([ws.q, ws.k, ws.v, ws.gate], dim=1).to(act0.dtype).contiguous()

    def _unfused_stage1():
        p = layer_norm_linear(rows0, ws.norm_scale, ws.norm_offset, w_qkvg_cat, fast_variance=True, backend="cute")
        q_, k_, v_, _ = p.split(128, dim=-1)
        gate78.prequant_qkv_fp8_triton(
            q_.unflatten(-1, (4, 32)).permute(0, 2, 1, 3),
            k_.unflatten(-1, (4, 32)).permute(0, 2, 1, 3),
            v_.unflatten(-1, (4, 32)).permute(0, 2, 1, 3),
            out_bufs=g78_runner.prequant_bufs,
        )

    def _fused_stage1():
        ln_qkvg_fp8_triton(
            rows0, ws.norm_scale, ws.norm_offset, wq_c, wk_c, wv_c, wg_c,
            inv_sk, inv_sv, s_k_buf, s_v_buf, heads=4, dim=32, transpose=False, out_bufs=runner0.bufs_row,
        )

    t_s1_unfused, t_s1_fused = _time_cuda_paired_ms(
        _unfused_stage1, _fused_stage1, warmup=warmup, repeats=repeats, device=device
    )
    n_bands = ceil_div(n_tok, band_rows)
    s1_saved_total_ms = round((t_s1_unfused["median_ms"] - t_s1_fused["median_ms"]) * n_bands, 3)
    _log(
        f"  stage1 {case_name} (1 band): unfused={t_s1_unfused['median_ms']:.3f}ms "
        f"fused={t_s1_fused['median_ms']:.3f}ms ({t_s1_unfused['median_ms']/max(t_s1_fused['median_ms'],1e-9):.2f}x, "
        f"full-op saved ~{s1_saved_total_ms:.1f}ms across {n_bands} bands)"
    )
    rec = {
        "tokens": n_tok,
        "band_rows": band_rows,
        "best_variant": {"name": best_v[0], "bq": best_v[1], "rows": best_v[2]},
        "variants": var_records,
        "stage1_1band_unfused": t_s1_unfused,
        "stage1_1band_fused": t_s1_fused,
        "stage1_fullop_est_saved_ms": s1_saved_total_ms,
    }
    return rec, best_v


def _run_case_fullop_ab(
    *,
    cell_key: str,
    act0: torch.Tensor,
    pmask: torch.Tensor,
    w_op: TriangleAttentionWeights,
    orient: str,
    tr: bool,
    band_rows: int,
    v_best_name: str,
    best_bq: int,
    best_rows: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run paired full-op A/B (bf16 vs unfused Gate 78 vs fused v0 vs fused best) + peak VRAM + det5x."""
    n_tok = int(act0.shape[0])
    g78_runner = gate78.FP8CuteTriAttnRunner(n_tok=n_tok, band_rows=band_rows, device=device, dtype=act0.dtype)
    fused_v0_runner = FusedFP8CuteTriAttnRunner(
        n_tok=n_tok, band_rows=band_rows, bq=128, rows=2, device=device, dtype=act0.dtype
    )
    fused_best_runner = (
        fused_v0_runner
        if (best_bq == 128 and best_rows == 2)
        else FusedFP8CuteTriAttnRunner(
            n_tok=n_tok, band_rows=band_rows, bq=best_bq, rows=best_rows, device=device, dtype=act0.dtype
        )
    )

    work_bf = act0.clone()
    triangle_attention(
        work_bf, pmask, w_op, transpose=tr, band_rows=band_rows, backend="cute",
        fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
        key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
        bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
        mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
    )
    work_fbest = act0.clone()
    fused_best_runner.run_full_op(work_fbest, pmask, w_op, transpose=tr)
    acc_full = sampled_accuracy_metrics_f64(work_fbest, work_bf)
    det5 = _check_determinism_5x(
        lambda wf=work_fbest: fused_best_runner.run_full_op(wf, pmask, w_op, transpose=tr),
        act0,
        work_fbest,
        device,
    )
    del work_bf, work_fbest

    def _timed_clean(fn_bf, fn_cand) -> tuple[dict[str, Any], dict[str, Any]]:
        work = torch.empty_like(act0)
        for _ in range(warmup):
            work.copy_(act0)
            fn_bf(work)
            work.copy_(act0)
            fn_cand(work)
        torch.cuda.synchronize(device)
        ta: list[float] = []
        tb: list[float] = []
        for rep in range(repeats):
            seq = ("a", "b") if (rep % 2 == 0) else ("b", "a")
            for tag in seq:
                work.copy_(act0)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(device)
                ev0.record()
                if tag == "a":
                    fn_bf(work)
                else:
                    fn_cand(work)
                ev1.record()
                torch.cuda.synchronize(device)
                (ta if tag == "a" else tb).append(float(ev0.elapsed_time(ev1)))
        med_a = statistics.median(ta)
        med_b = statistics.median(tb)
        sp_a = ((max(ta) - min(ta)) / max(med_a, 1e-9)) * 100.0
        sp_b = ((max(tb) - min(tb)) / max(med_b, 1e-9)) * 100.0
        return (
            {"median_ms": round(med_a, 3), "spread_pct": round(sp_a, 3), "repeats": len(ta)},
            {"median_ms": round(med_b, 3), "spread_pct": round(sp_b, 3), "repeats": len(tb)},
        )

    def _bf_fn(buf: torch.Tensor) -> None:
        triangle_attention(
            buf, pmask, w_op, transpose=tr, band_rows=band_rows, backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )

    t_bf_u, t_unfused = _timed_clean(_bf_fn, lambda b: g78_runner.run_full_op(b, pmask, w_op, transpose=tr))
    t_bf_v0, t_fv0 = _timed_clean(_bf_fn, lambda b: fused_v0_runner.run_full_op(b, pmask, w_op, transpose=tr))
    if fused_best_runner is fused_v0_runner:
        t_bf_best, t_fbest = t_bf_v0, t_fv0
    else:
        t_bf_best, t_fbest = _timed_clean(_bf_fn, lambda b: fused_best_runner.run_full_op(b, pmask, w_op, transpose=tr))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    m_bf = act0.clone()
    _bf_fn(m_bf)
    torch.cuda.synchronize(device)
    bf_peak = round(torch.cuda.max_memory_allocated(device) / GIB, 4)
    del m_bf
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)
    m_fb = act0.clone()
    fused_best_runner.run_full_op(m_fb, pmask, w_op, transpose=tr)
    torch.cuda.synchronize(device)
    fb_peak = round(torch.cuda.max_memory_allocated(device) / GIB, 4)
    del m_fb

    sp_unfused = round(t_bf_u["median_ms"] / max(t_unfused["median_ms"], 1e-9), 4)
    sp_v0 = round(t_bf_v0["median_ms"] / max(t_fv0["median_ms"], 1e-9), 4)
    sp_best = round(t_bf_best["median_ms"] / max(t_fbest["median_ms"], 1e-9), 4)
    _log(
        f"FULL-OP {cell_key}: bf16={t_bf_best['median_ms']:.2f}ms "
        f"unfused={t_unfused['median_ms']:.2f}ms ({sp_unfused:.3f}x) "
        f"fused_v0={t_fv0['median_ms']:.2f}ms ({sp_v0:.3f}x) "
        f"fused_best({v_best_name})={t_fbest['median_ms']:.2f}ms ({sp_best:.3f}x) "
        f"rel_rmse={acc_full['rel_rmse']:.5f} cos={acc_full['cosine_sim']:.6f} det5x={det5}"
    )
    return {
        "tokens": n_tok,
        "orientation": orient,
        "best_tile_variant": v_best_name,
        "bf16_ms": t_bf_best,
        "fp8_unfused_gate78_ms": t_unfused,
        "fp8_fused_v0_ms": t_fv0,
        "fp8_fused_best_ms": t_fbest,
        "speedup_unfused_vs_bf16": sp_unfused,
        "speedup_fused_v0_vs_bf16": sp_v0,
        "speedup_best_vs_bf16": sp_best,
        "bf16_peak_allocated_gib": bf_peak,
        "fp8_fused_peak_allocated_gib": fb_peak,
        "accuracy_f64": acc_full,
        "det5x": det5,
    }


def run_stage_cuda(args: argparse.Namespace) -> dict[str, Any]:
    """Run GPU parity precheck + SM120 tile/register sweep + paired full-op A/B on real AF3 4k/8k inputs."""
    device = torch.device(args.device)
    check_cute_device(device)
    _validate_card_pin(args.node, args.card, device)

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    orientations = [o.strip() for o in args.orientations.split(",") if o.strip()]

    # 1. GPU Triton fused LN-QKVG-FP8 parity check vs Torch reference on non-16 N=73.
    act_t_cpu, pmask_t, ws_t, we_t = make_synthetic_triattn_input(73, device, seed=8120)
    act_t = act_t_cpu.to(device)
    precheck: dict[str, Any] = {}
    for orient, w_op, tr in (("starting", ws_t, False), ("ending", we_t, True)):
        b_sz = 16
        rows_slc = act_t[:, :b_sz] if tr else act_t[:b_sz]
        s_k_s, s_v_s = compute_static_kv_fp8_scales(w_op.norm_scale, w_op.norm_offset, w_op.k, w_op.v, heads=4, dim=32)
        q_r, sq_r, k_r, sk_r, vp_r, sv_r, g_r = ln_qkvg_fp8_static_torch(
            rows_slc, w_op.norm_scale, w_op.norm_offset, w_op.q, w_op.k, w_op.v, w_op.gate,
            heads=4, dim=32, transpose=tr, s_k_static=s_k_s, s_v_static=s_v_s,
        )
        runner = FusedFP8CuteTriAttnRunner(n_tok=73, band_rows=b_sz, device=device, dtype=act_t.dtype)
        bufs = runner.bufs_col if tr else runner.bufs_row
        q_g, sq_g, k_g, sk_g, vp_g, sv_g, g_g = ln_qkvg_fp8_triton(
            rows_slc, w_op.norm_scale, w_op.norm_offset,
            w_op.q.to(act_t.dtype).contiguous(), w_op.k.to(act_t.dtype).contiguous(),
            w_op.v.to(act_t.dtype).contiguous(), w_op.gate.to(act_t.dtype).contiguous(),
            torch.div(1.0, s_k_s).contiguous(), torch.div(1.0, s_v_s).contiguous(),
            s_k_s[None, :].expand(b_sz, 4).contiguous(), s_v_s[None, :, :].expand(b_sz, 4, 32).contiguous(),
            heads=4, dim=32, transpose=tr, out_bufs=bufs,
        )
        q_diff = float((q_g.float() - q_r.float()).abs().max().item())
        k_diff = float((k_g.float() - k_r.float()).abs().max().item())
        v_diff = float((vp_g.float() - vp_r.float()).abs().max().item())
        g_diff = float((g_g.float() - g_r.float()).abs().max().item())
        precheck[orient] = {
            "q_fp8_max_abs": round(q_diff, 5),
            "k_fp8_max_abs": round(k_diff, 5),
            "v_perm_max_abs": round(v_diff, 5),
            "gate_max_abs": round(g_diff, 5),
            "ok": bool(g_diff < 0.08),
        }
        _log(f"L1 fused LN-QKVG-FP8 precheck ({orient}, N=73): {precheck[orient]}")

    # 2. Per-case kernel sweep (bq, rows) + register audit + paired full-op A/B.
    kernel_sweep: dict[str, Any] = {}
    fullop_results: dict[str, Any] = {}
    best_variant_by_case: dict[str, tuple[str, int, int]] = {}

    for case_name in cases:
        if args.synthetic:
            n_tok = SYNTHETIC_CASE_TOKENS.get(case_name, 4096)
            act0_cpu, pmask, ws, we = make_synthetic_triattn_input(n_tok, device, seed=8130)
        else:
            act0_cpu, pmask, ws, we = load_real_af3_block0_triattn_input(
                args.prepared_dir / case_name, args.weights, device
            )
        act0 = act0_cpu.to(device)
        del act0_cpu
        n_tok = int(act0.shape[0])
        band_rows = int(args.band_rows)
        _log(f"Loaded {case_name}: N={n_tok}, band={band_rows}")

        # 2a. Kernel-only sweep over TILE_VARIANTS + stage-1 timing in isolated helper scope (zero del-closure issues).
        sweep_rec, best_v = _run_case_kernel_sweep(
            case_name=case_name,
            act0=act0,
            pmask=pmask,
            ws=ws,
            band_rows=band_rows,
            warmup=int(args.warmup),
            repeats=int(args.repeats),
            device=device,
        )
        kernel_sweep[case_name] = sweep_rec
        best_variant_by_case[case_name] = best_v
        gc.collect()
        torch.cuda.empty_cache()

        # 2b. Full-op paired A/B in isolated helper scope.
        v_best_name, best_bq, best_rows = best_variant_by_case[case_name]
        for orient in orientations:
            tr = orient == "ending"
            w_op = we if tr else ws
            cell_key = f"{case_name}/{orient}"
            fullop_results[cell_key] = _run_case_fullop_ab(
                cell_key=cell_key,
                act0=act0,
                pmask=pmask,
                w_op=w_op,
                orient=orient,
                tr=tr,
                band_rows=band_rows,
                v_best_name=v_best_name,
                best_bq=best_bq,
                best_rows=best_rows,
                warmup=int(args.warmup),
                repeats=int(args.repeats),
                device=device,
            )
            gc.collect()
            torch.cuda.empty_cache()

        del act0, pmask, ws, we
        gc.collect()
        torch.cuda.empty_cache()

    verdict = evaluate_gate81b_verdict(fullop_results)
    return {
        "gate": "gate81b_fp8_triattn_fused",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "cute_dsl_version": cute_dsl_version(),
        "gpu_telemetry": _query_gpu_telemetry(_active_pci_bus_id(device)),
        "precheck": precheck,
        "kernel_sweep": kernel_sweep,
        "fullop": fullop_results,
        "verdict": verdict,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 81B: Fused LN-QKVG-FP8 & SM120 Tile/Occupancy TriAttn Trial")
    p.add_argument("--stage", default="check", choices=("check", "all"))
    p.add_argument("--node", default="fuse3")
    p.add_argument("--card", default="pro6000-any")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES))
    p.add_argument("--orientations", default=",".join(DEFAULT_ORIENTATIONS))
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    chk = run_stage_check()
    if args.stage == "check":
        doc = {"gate": "gate81b_fp8_triattn_fused", "stage": "check", "wall_s": round(time.perf_counter() - t0, 3), **chk}
        if args.out is not None:
            _write_json_atomic(args.out, doc)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if chk["passed"] else 1
    if not chk["passed"]:
        raise RuntimeError(f"Gate 81B CPU check failed: {chk}")
    cuda_doc = run_stage_cuda(args)
    doc = {"check": chk, **cuda_doc, "wall_s": round(time.perf_counter() - t0, 2)}
    if args.out is not None:
        _write_json_atomic(args.out, doc)
    print(json.dumps(doc["verdict"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
