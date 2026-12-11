"""Gate 70: Level-3 End-to-End Structure and CCP4 Geometry Accuracy Gate for DiagExcised Trunk Compute + Closed-Loop Control.

Verifies our Gate 68/69 Level-2 winners at Level 3 (whole-model multi-recycle folding with 5 samples x 200 diffusion
steps, paired seeds/MSA draws against ``control_bf16``, scored with USalign heavy-atom TM-score, BioIR CA lDDT,
third-party DockQ v2, and pinned CCP4 MonLib clashes/bond/angle outliers) without editing ``src/``:

  1. ``control_bf16``: Exact shipping BF16 control.
  2. ``diag_compute_fp8``: ``TriMul int8_1x64_w1`` + ``TriAttn qkv_fp8s_r32qk_w4`` (zero runtime rotation, 30/30 L2).
  3. ``diag_compute_int8``: ``TriMul int8_1x64_w1`` + ``TriAttn qkv_int8_w4`` (zero rotation at all, 30/30 L2).
  4. ``closed_loop_ctrl``: Pass-boundary role-aware ``DiagExcised-2D`` storage tiers (``adaptive_prec_inter_guard``)
     plus 2-consecutive-pass interface-guarded early stop.
  5. ``full_gate70_combo``: ``diag_compute_fp8`` + ``closed_loop_ctrl`` together.
  6. ``pos_ctrl_nvfp4_no_diag``: Known-bad positive failure control (raw NVFP4 TriMul + TriAttn, 0/30 L2) that MUST
     fail the Level-3 accuracy/geometry guard.

Optional ablation arms (via ``--arms``): ``ablation_no_diag_fp8``, ``closed_loop_prec_only``,
``closed_loop_early_stop_only``, and ``diag_compute_fp8_tile64``.

This gate emulates low-bit DiagExcised compute and pass-boundary storage tiers numerically on a resident BF16 pair
grid to prove Level-3 structure and covalent geometry accuracy only. It makes no Level-4 GPU VRAM or wall-time claims.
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
import math  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import crosscheck_third_party, score_structures  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    quant_int8_sym,
    quant_nvfp4,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import (  # noqa: E402
    quant_nvfp4_per_channel,
)
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    apply_channel_rotation,
    quantize_pair_arm,
    randomized_hadamard,
)
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    _boltz2_contact_mass,
    quantize_diag_excised_2d,
)
from benchmarks.accuracy.gate68_diag_compute_and_chain_probe import (  # noqa: E402
    _score_contact_jaccard,
    _score_pair_by_category,
    build_chain_info,
    chain_contact_matrix,
    classify_chain_blocks,
    compute_chain_block_deltas,
)
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    DEFAULT_TILE_K,
    apply_closed_loop_precision_chunked,
    choose_role_aware_tiers,
    quant_fp8_fp32scale_last,
    quant_fp8_tile_token,
)
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kernel_constants  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline import score_baseline  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

GIB = float(2**30)
DEFAULT_PREPARED_DIR = bench_driver.DEFAULT_PREPARED_DIR
DEFAULT_USALIGN = bench_driver.DEFAULT_USALIGN
MAIN_TRUNK_MIN_BLOCKS = 20
DEFAULT_CHUNK_ROWS = 128

# Default 2-consecutive-pass interface-guarded early-stop thresholds (gate-chosen, not case-tuned).
DEFAULT_EARLY_STOP_J50_ALL = 0.990
DEFAULT_EARLY_STOP_J50_INTER = 0.960
DEFAULT_EARLY_STOP_ACTIVE_DELTA = 0.070
DEFAULT_EARLY_STOP_CONSEC = 2


@dataclass(frozen=True)
class Gate70Arm:
    name: str
    trimul_fmt: str | None = None
    trimul_width: int | None = None
    triattn_fmt: str | None = None
    triattn_r32_qk: bool = False
    triattn_width: int | None = None
    adaptive_prec: bool = False
    early_stop: bool = False
    is_positive_control: bool = False
    # Optional per-sublayer streamed pair-grid storage emulation (4b GPU + {0b, 4b, 8b} host):
    #   "de0_t16_i4_i4lo"   -> DiagExcised-2D 4b GPU + 4b host (128.5 B/pair, zero Hadamard)
    #   "int4_i8lo_full"    -> shipping ResFold 4b GPU + 8b host (208 B/pair)
    #   "closed_loop_de4b4b"-> role-aware per-sublayer 4b_0lo / fp8_0lo / de0_t16_i4_i4lo
    sublayer_z_fmt: str | None = None


L3_GATE70_ARMS: dict[str, Gate70Arm] = {
    "control_bf16": Gate70Arm("control_bf16"),
    "diag_compute_fp8": Gate70Arm(
        "diag_compute_fp8",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8s",
        triattn_r32_qk=True,
        triattn_width=4,
    ),
    "diag_compute_int8": Gate70Arm(
        "diag_compute_int8",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="int8",
        triattn_r32_qk=False,
        triattn_width=4,
    ),
    "closed_loop_ctrl": Gate70Arm(
        "closed_loop_ctrl",
        adaptive_prec=True,
        early_stop=True,
    ),
    "full_gate70_combo": Gate70Arm(
        "full_gate70_combo",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8s",
        triattn_r32_qk=True,
        triattn_width=4,
        adaptive_prec=True,
        early_stop=True,
    ),
    "pos_ctrl_nvfp4_no_diag": Gate70Arm(
        "pos_ctrl_nvfp4_no_diag",
        trimul_fmt="nvfp4",
        trimul_width=None,
        triattn_fmt="nvfp4",
        triattn_r32_qk=False,
        triattn_width=None,
        is_positive_control=True,
    ),
    # Optional ablation arms selectable via --arms
    "ablation_no_diag_fp8": Gate70Arm(
        "ablation_no_diag_fp8",
        trimul_fmt="int8_1x64",
        trimul_width=None,
        triattn_fmt="fp8s",
        triattn_r32_qk=False,
        triattn_width=None,
    ),
    "closed_loop_prec_only": Gate70Arm(
        "closed_loop_prec_only",
        adaptive_prec=True,
        early_stop=False,
    ),
    "closed_loop_early_stop_only": Gate70Arm(
        "closed_loop_early_stop_only",
        adaptive_prec=False,
        early_stop=True,
    ),
    "diag_compute_fp8_tile64": Gate70Arm(
        "diag_compute_fp8_tile64",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8_tile64",
        triattn_r32_qk=True,
        triattn_width=4,
    ),
    # Per-sublayer 4-bit GPU + {0b, 4b, 8b} host pair-memory arms composed with DiagExcised compute
    "z_de4b4b_bf16_compute": Gate70Arm(
        "z_de4b4b_bf16_compute",
        sublayer_z_fmt="de0_t16_i4_i4lo",
    ),
    "z_de4b4b_diag_compute_fp8": Gate70Arm(
        "z_de4b4b_diag_compute_fp8",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8s",
        triattn_r32_qk=True,
        triattn_width=4,
        sublayer_z_fmt="de0_t16_i4_i4lo",
    ),
    "z_i4i8_diag_compute_fp8": Gate70Arm(
        "z_i4i8_diag_compute_fp8",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8s",
        triattn_r32_qk=True,
        triattn_width=4,
        sublayer_z_fmt="int4_i8lo_full",
    ),
    "z_de4b4b_diag_compute_int8": Gate70Arm(
        "z_de4b4b_diag_compute_int8",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="int8",
        triattn_r32_qk=False,
        triattn_width=4,
        sublayer_z_fmt="de0_t16_i4_i4lo",
    ),
    "full_resfold_de4b4b_cl_fp8": Gate70Arm(
        "full_resfold_de4b4b_cl_fp8",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8s",
        triattn_r32_qk=True,
        triattn_width=4,
        adaptive_prec=True,
        early_stop=True,
        sublayer_z_fmt="closed_loop_de4b4b",
    ),
}

DEFAULT_GATE70_ARMS: tuple[str, ...] = (
    "control_bf16",
    "diag_compute_fp8",
    "diag_compute_int8",
    "closed_loop_ctrl",
    "full_gate70_combo",
    "pos_ctrl_nvfp4_no_diag",
)

SUBLAYER_4B_GATE70_ARMS: tuple[str, ...] = (
    "control_bf16",
    "z_de4b4b_bf16_compute",
    "z_de4b4b_diag_compute_fp8",
    "z_i4i8_diag_compute_fp8",
    "full_resfold_de4b4b_cl_fp8",
)


class _EarlyStopAF3(Exception):
    def __init__(self, embeddings: dict[str, torch.Tensor]):
        super().__init__("early_stop_af3")
        self.embeddings = embeddings


class _EarlyStopBoltz2(Exception):
    def __init__(self, single: torch.Tensor, pair: torch.Tensor):
        super().__init__("early_stop_boltz2")
        self.single = single
        self.pair = pair


# ------------------------------------------------------------------ Fast GPU/CPU DiagExcised TriMul


def quantize_trimul_operand_diag_excised(
    op: torch.Tensor,
    *,
    fmt: str,
    width: int | None,
    axis_k: int,
    row_offset: int = 0,
    mask_2d: torch.Tensor | None = None,
    c_chunk: int = 16,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply diagonal-excised quantization along the TriMul reduction axis ``axis_k`` in channel chunks.

    ``op`` has shape ``[C, R, N]`` with ``axis_k=2`` (outgoing) or ``[C, N, R]`` with ``axis_k=1`` (incoming).
    Entries with ``|(row_offset + outer_idx) - k_idx| <= width`` are preserved verbatim in ``op.dtype`` while
    the off-diagonal bulk is quantized with unmasked-only group scales (excluding diagonal and padded entries).
    Algebraically, ``(a_q + a_band) @ (b_q + b_band)^T`` matches Gate 68's 4-term ``bilinear_dec_contraction``.
    """
    if axis_k not in (1, 2):
        raise ValueError(f"axis_k must be 1 or 2, got {axis_k}")
    if fmt not in ("int8_1x64", "nvfp4"):
        raise ValueError(f"unsupported TriMul format {fmt!r}")

    out = op if inplace else op.clone()
    view = out if axis_k == 2 else out.transpose(1, 2)  # [C, Outer, K]
    c_dim, n_outer, n_k = view.shape
    dev = view.device

    m_diag: torch.Tensor | None = None
    if width is not None:
        outer_pos = torch.arange(row_offset, row_offset + n_outer, device=dev)
        k_pos = torch.arange(n_k, device=dev)
        m_diag = ((outer_pos[:, None] - k_pos[None, :]).abs() <= int(width)).unsqueeze(0)  # [1, Outer, K]

    valid_base: torch.Tensor | None = None
    if mask_2d is not None:
        m_ok = (mask_2d > 0.5) if axis_k == 2 else (mask_2d.transpose(0, 1) > 0.5)
        valid_base = m_ok.unsqueeze(0)  # [1, Outer, K]
    if m_diag is not None:
        valid_off = (~m_diag) if valid_base is None else ((~m_diag) & valid_base)
    else:
        valid_off = valid_base

    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        sub_f = view[c0:c1].float()
        x_off = sub_f.masked_fill(m_diag, 0.0) if m_diag is not None else sub_f
        if valid_base is not None:
            x_off = x_off.masked_fill(~valid_base, 0.0)

        if fmt == "int8_1x64":
            q_off = quant_int8_sym(x_off, 64, valid=valid_off).float()
        else:
            q_off = quant_nvfp4_per_channel(x_off, 16).float()

        if m_diag is not None:
            q_hat = torch.where(m_diag, sub_f, q_off)
        else:
            q_hat = q_off
        if valid_base is not None:
            q_hat = torch.where(valid_base, q_hat, torch.zeros_like(q_hat))
        view[c0:c1].copy_(q_hat.to(view.dtype))
        del sub_f, x_off, q_off, q_hat
    return out


def diag_excised_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fmt: str,
    width: int | None,
    band_rows: int | None,
    contraction: str,
    backend: str,
    fast_variance: bool,
    residual: bool = True,
) -> torch.Tensor:
    """Drop-in ``TriangleMultiplication`` with diagonal-excised quantized contraction operands."""
    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)

    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a = p[:, 0].contiguous()
        b = p[:, 1].contiguous()
        axis_k = 2 if outgoing else 1
        quantize_trimul_operand_diag_excised(
            a, fmt=fmt, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
        )
        quantize_trimul_operand_diag_excised(
            b, fmt=fmt, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
        )
        out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a, b)
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    band = n if band_rows is None else min(int(band_rows), n)
    stages = TriangleMultiplicationStages(
        w, act, contraction=contraction, fast_variance=fast_variance, backend=backend
    )
    b = stages.new_operand(n, act.device)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share

    axis_k = 2 if outgoing else 1
    quantize_trimul_operand_diag_excised(
        b, fmt=fmt, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
    )
    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
            pm_rows = pair_mask[r0 : r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
            pm_rows = pair_mask[:, r0 : r0 + rb]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        quantize_trimul_operand_diag_excised(
            a, fmt=fmt, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, inplace=True
        )
        if outgoing:
            cij = stages.bmm(a, b.transpose(1, 2))
        else:
            cij = stages.bmm(b.transpose(1, 2), a)
        del a
        stages._epilogue(cij, rows, dest, residual)
        del cij
    del b
    return out


# ------------------------------------------------------------------ Fast GPU/CPU DiagExcised TriAttn


@lru_cache(maxsize=1)
def _get_triton_diag_attn_kernel():
    import triton
    import triton.language as tl

    log2_e_c = tl.constexpr(kernel_constants.LOG2_E)
    ln2_c = tl.constexpr(math.log(2.0))

    @triton.jit(do_not_specialize=["B", "G", "ROW_START"])
    def _flash_fwd_diag_excised_bg(
        Q, K, V, BIAS, MASK, OUT, LSE,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sbb, sbh, sbq, sbk,
        smb, smk,
        sob, soh, sot, sod,
        slb, slh, slt,
        H, TQ, TK, scale, B, G, ROW_START,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        W: tl.constexpr, HAS_MASK: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        """FlashAttention-2 bulk pass excluding exact salient band ``(|q-k| <= W) | (|row_idx-k| <= W)``.

        Returns normalized ``OUT`` (float32) and natural-log ``LSE`` (float32, ``-inf`` when no off-band key
        is active) so the caller can merge exact ``O(w)`` band attention without subtraction cancellation.
        """
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        per_head = B * nq
        h = (pid // per_head).to(tl.int64)
        rem = pid - (pid // per_head) * per_head
        per_group = G * nq
        gi = rem // per_group
        g0 = gi * G
        gs = tl.minimum(B - g0, G)
        rem = rem - gi * per_group
        pid_q = rem // gs
        b = (g0 + rem % gs).to(tl.int64)
        row_idx = ROW_START.to(tl.int64) + b

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        q_valid = offs_q < TQ
        d_valid = (offs_d < D) | (D == BLOCK_D)

        q = tl.load(
            Q + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
            mask=q_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
        qk_scale = scale * log2_e_c

        for start in range(0, TK, BLOCK_K):
            offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_valid = (offs_k < TK) | EVEN_K
            k = tl.load(
                K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k)) * qk_scale
            s += (
                tl.load(
                    BIAS + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0.0,
                ).to(tl.float32)
                * log2_e_c
            )
            is_sal = (tl.abs(offs_q[:, None] - offs_k[None, :]) <= W) | (tl.abs(row_idx - offs_k[None, :]) <= W)
            bg_ok = k_valid[None, :] & (~is_sal)
            if HAS_MASK:
                keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
                bg_ok = bg_ok & keep[None, :]
            s = tl.where(bg_ok, s, float("-inf"))

            tile_max = tl.max(s, 1)
            m_new = tl.maximum(m_i, tile_max)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            p = tl.where(bg_ok, tl.exp2(s - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.exp2(m_i - m_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(
                V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        has_bg = (l_i > 0.0) & (m_i > -1.0e30)
        l_safe = tl.where(has_bg, l_i, 1.0)
        out_val = tl.where(has_bg[:, None], acc / l_safe[:, None], 0.0)
        lse_val = tl.where(has_bg, m_i * ln2_c + tl.log(l_safe), float("-inf"))
        tl.store(
            OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
            out_val.to(OUT.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )
        tl.store(
            LSE + b * slb + h * slh + offs_q * slt,
            lse_val,
            mask=q_valid,
        )

    return triton, _flash_fwd_diag_excised_bg


def _bulk_diag_excised_attn_bg(
    q_bg: torch.Tensor,
    k_bg: torch.Tensor,
    v_bg: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    *,
    row_start: int,
    width: int,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute off-band ``(o_bg [B, H, N, D], lse_bg [B, H, N])`` excluding ``|q-k|<=w`` and ``|i-k|<=w``."""
    band, heads, n, dim = q_bg.shape
    scale = dim**-0.5
    if backend == "triton" and q_bg.is_cuda:
        triton, kernel = _get_triton_diag_attn_kernel()
        q_c = q_bg.contiguous()
        k_c = k_bg.contiguous()
        v_c = v_bg.contiguous()
        b_exp = bias_eff[None].expand(band, heads, n, n)
        km_u8 = key_mask_band.to(torch.bool).contiguous().view(torch.uint8)
        out_bg = torch.empty((band, heads, n, dim), device=q_bg.device, dtype=torch.float32)
        lse_bg = torch.empty((band, heads, n), device=q_bg.device, dtype=torch.float32)
        block_q, block_k = 64, 64
        block_d = 1 << (dim - 1).bit_length()
        group = max(1, min(band, int(kernel_constants.TRIANGLE_ATTENTION_BATCH_GROUP or 8)))
        grid = (heads * band * triton.cdiv(n, block_q),)
        kernel[grid](
            q_c, k_c, v_c, b_exp, km_u8, out_bg, lse_bg,
            *q_c.stride(),
            *k_c.stride(),
            *v_c.stride(),
            *b_exp.stride(),
            *km_u8.stride(),
            *out_bg.stride(),
            *lse_bg.stride(),
            heads, n, n, scale, band, group, int(row_start),
            D=dim, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k,
            W=int(width), HAS_MASK=True, EVEN_K=(n % block_k == 0),
            num_warps=4, num_stages=2,
        )
        return out_bg, lse_bg

    # Pure-PyTorch fallback (used by CPU unit tests and backend="torch").
    dev = q_bg.device
    col_idx = torch.arange(n, device=dev)
    row_pos = torch.arange(row_start, row_start + band, device=dev)
    jk_diag = (col_idx[:, None] - col_idx[None, :]).abs() <= int(width)  # [N, N]
    ik_diag = (row_pos[:, None] - col_idx[None, :]).abs() <= int(width)  # [B, N]
    sal = jk_diag[None, None, :, :] | ik_diag[:, None, None, :]
    bg_ok = (~sal) & key_mask_band[:, None, None, :].bool()

    s_bg = torch.einsum("bhqd,bhkd->bhqk", q_bg.float(), k_bg.float()) * scale + bias_eff.float()[None]
    s_bg = s_bg.masked_fill(~bg_ok, float("-inf"))
    has_bg = bg_ok.any(dim=-1, keepdim=True)
    m_bg = torch.where(has_bg, s_bg.amax(dim=-1, keepdim=True), torch.zeros_like(s_bg[..., :1]))
    exp_bg = torch.where(bg_ok, torch.exp(s_bg - m_bg), torch.zeros_like(s_bg))
    sum_bg = exp_bg.sum(dim=-1, keepdim=True)
    lse_bg = torch.where(
        has_bg, m_bg + torch.log(sum_bg.clamp_min(1e-30)), torch.full_like(m_bg, float("-inf"))
    ).squeeze(-1)
    p_bg = exp_bg / sum_bg.clamp_min(1e-30)
    o_bg = torch.einsum("bhqk,bhkd->bhqd", p_bg, v_bg.float())
    return o_bg, lse_bg


def _merge_salient_band_lse(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    o_bg: torch.Tensor,
    lse_bg: torch.Tensor,
    *,
    row_start: int,
    width: int,
    sub_rows: int = 8,
) -> torch.Tensor:
    """Compute exact ``O(w N^2)`` salient-key attention and merge with ``(o_bg, lse_bg)`` via online LSE."""
    band, heads, n, dim = q_ex.shape
    dev = q_ex.device
    scale = dim**-0.5
    offsets = torch.arange(-int(width), int(width) + 1, device=dev, dtype=torch.long)  # [2w+1]
    q_idx = torch.arange(n, device=dev, dtype=torch.long)  # [N]
    b_qn_h = bias_eff.permute(1, 2, 0).contiguous()  # [N_q, N_k, H]
    km_bool = key_mask_band.to(torch.bool)  # [B, N]

    # Precompute static jk candidate keys: [1, N, 2w+1]
    k_jk_raw = q_idx[None, :, None] + offsets[None, None, :]
    jk_in_bounds = (k_jk_raw >= 0) & (k_jk_raw < n)
    k_jk_clamped = k_jk_raw.clamp(0, n - 1)

    out_f = torch.empty((band, heads, n, dim), device=dev, dtype=torch.float32)

    for s0 in range(0, band, sub_rows):
        s1 = min(s0 + sub_rows, band)
        rc = s1 - s0
        row_pos = torch.arange(row_start + s0, row_start + s1, device=dev, dtype=torch.long)  # [rc]
        b_local = torch.arange(rc, device=dev, dtype=torch.long)
        km_sub = km_bool[s0:s1]  # [rc, N]

        k_jk_c = k_jk_clamped.expand(rc, n, -1)
        ok_jk = jk_in_bounds.expand(rc, n, -1) & km_sub[b_local[:, None, None], k_jk_c]

        # Row self-keys |i - k| <= w, strictly excluding any key already in |j - k| <= w to prevent double counting.
        k_ik_raw = row_pos[:, None, None] + offsets[None, None, :]  # [rc, 1, 2w+1]
        k_ik_c = k_ik_raw.clamp(0, n - 1).expand(rc, n, -1)
        ik_in_bounds = (k_ik_raw >= 0) & (k_ik_raw < n)
        not_in_jk = (k_ik_raw - q_idx[None, :, None]).abs() > int(width)
        ok_ik = ik_in_bounds & not_in_jk & km_sub[b_local[:, None, None], k_ik_c]

        k_cand = torch.cat((k_jk_c, k_ik_c), dim=-1)  # [rc, N, 2*(2w+1)]
        k_ok = torch.cat((ok_jk, ok_ik), dim=-1)  # [rc, N, 2*(2w+1)]

        # Gather exact K, V, and bias on the <= 2*(2w+1) salient keys.
        k_sub_nh = k_ex[s0:s1].permute(0, 2, 1, 3)  # [rc, N, H, D]
        v_sub_nh = v_ex[s0:s1].permute(0, 2, 1, 3)  # [rc, N, H, D]
        k_sel = k_sub_nh[b_local[:, None, None], k_cand].permute(0, 3, 1, 2, 4).float()  # [rc, H, N, M_s, D]
        v_sel = v_sub_nh[b_local[:, None, None], k_cand].permute(0, 3, 1, 2, 4).float()  # [rc, H, N, M_s, D]
        b_sel = b_qn_h[q_idx[None, :, None], k_cand].permute(0, 3, 1, 2).float()  # [rc, H, N, M_s]

        q_sub_f = q_ex[s0:s1].float()  # [rc, H, N, D]
        s_sal = (q_sub_f.unsqueeze(3) * k_sel).sum(dim=-1) * scale + b_sel
        ok_4d = k_ok[:, None, :, :]  # [rc, 1, N, M_s]
        s_sal = s_sal.masked_fill(~ok_4d, float("-inf"))
        has_sal = ok_4d.any(dim=-1, keepdim=True)  # [rc, 1, N, 1]
        m_sal = torch.where(has_sal, s_sal.amax(dim=-1, keepdim=True), torch.zeros_like(s_sal[..., :1]))
        exp_sal = torch.where(ok_4d, torch.exp(s_sal - m_sal), torch.zeros_like(s_sal))
        sum_sal = exp_sal.sum(dim=-1, keepdim=True)
        lse_sal = torch.where(
            has_sal, m_sal + torch.log(sum_sal.clamp_min(1e-30)), torch.full_like(m_sal, float("-inf"))
        )
        p_sal = exp_sal / sum_sal.clamp_min(1e-30)
        o_sal = (p_sal.unsqueeze(-1) * v_sel).sum(dim=-2)  # [rc, H, N, D]

        lse_bg_sub = lse_bg[s0:s1].unsqueeze(-1)  # [rc, H, N, 1]
        m_all = torch.maximum(lse_sal, lse_bg_sub)
        m_safe = torch.where(torch.isfinite(m_all), m_all, torch.zeros_like(m_all))
        w_sal = torch.where(torch.isfinite(lse_sal), torch.exp(lse_sal - m_safe), torch.zeros_like(lse_sal))
        w_bg = torch.where(torch.isfinite(lse_bg_sub), torch.exp(lse_bg_sub - m_safe), torch.zeros_like(lse_bg_sub))
        denom = w_sal + w_bg
        out_f[s0:s1] = torch.where(
            denom > 0.0,
            (w_sal * o_sal + w_bg * o_bg[s0:s1].float()) / denom.clamp_min(1e-30),
            torch.zeros_like(o_sal),
        )
        del k_sel, v_sel, b_sel, s_sal, exp_sal, p_sal, o_sal
    return out_f


def diag_excised_triattn_band(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    *,
    row_start: int,
    fmt: str,
    r32_qk: bool,
    width: int | None,
    mask_mode: str,
    backend: str,
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run quantized bulk + exact diagonal-band ``TriAttn`` for one band ``[B, H, N, D]``."""
    band, heads, n, dim = q_ex.shape
    dtype = q_ex.dtype
    q_src = q_ex.float()
    k_src = k_ex.float()
    v_src = v_ex.float()

    if r32_qk:
        ckey = (str(q_ex.device), int(dim))
        r32 = r32_cache.get(ckey) if r32_cache is not None else None
        if r32 is None:
            r32 = randomized_hadamard(dim, seed=0, device=q_ex.device)
            if r32_cache is not None:
                r32_cache[ckey] = r32
        q_src = apply_channel_rotation(q_src, r32, inverse=False)
        k_src = apply_channel_rotation(k_src, r32, inverse=False)

    if fmt == "fp8s":
        q_bg = quant_fp8_fp32scale_last(q_src).to(dtype)
        k_bg = quant_fp8_fp32scale_last(k_src).to(dtype)
        v_bg = quant_fp8_fp32scale_last(v_src).to(dtype)
    elif fmt == "int8":
        q_bg = quant_int8_sym(q_src, dim).to(dtype)
        k_bg = quant_int8_sym(k_src, dim).to(dtype)
        v_bg = quant_int8_sym(v_src, dim).to(dtype)
    elif fmt == "fp8_tile64":
        q_bg = quant_fp8_tile_token(q_src, DEFAULT_TILE_K).to(dtype)
        k_bg = quant_fp8_tile_token(k_src, DEFAULT_TILE_K).to(dtype)
        v_bg = quant_fp8_tile_token(v_src, DEFAULT_TILE_K).to(dtype)
    elif fmt == "nvfp4":
        q_bg = quant_nvfp4(q_src, 16).to(dtype)
        k_bg = quant_nvfp4(k_src, 16).to(dtype)
        v_bg = quant_nvfp4(v_src, 16).to(dtype)
    else:
        raise ValueError(f"unsupported TriAttn format {fmt!r}")
    del q_src, k_src, v_src

    if width is None:
        return flash_attention(
            q_bg,
            k_bg,
            v_bg,
            bias=bias_eff[None].expand(band, heads, n, n),
            key_mask=key_mask_band.to(torch.bool),
            mask_mode=mask_mode,
            backend=backend,
        )

    o_bg, lse_bg = _bulk_diag_excised_attn_bg(
        q_bg,
        k_bg,
        v_bg,
        bias_eff,
        key_mask_band,
        row_start=row_start,
        width=int(width),
        backend=backend,
    )
    del q_bg, k_bg, v_bg
    out_f = _merge_salient_band_lse(
        q_ex,
        k_ex,
        v_ex,
        bias_eff,
        key_mask_band,
        o_bg,
        lse_bg,
        row_start=row_start,
        width=int(width),
    )
    del o_bg, lse_bg
    return out_f.to(dtype)


def diag_excised_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fmt: str,
    r32_qk: bool,
    width: int | None,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Drop-in ``TriangleAttention`` updating ``act`` in place with diagonal-excised low-bit attention."""
    n = int(act.shape[0])
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    km_bool = pair_mask.transpose(0, 1).to(torch.bool) if key_mask_swapped else pair_mask.to(torch.bool)
    if transpose and not key_mask_swapped:
        km_bool = km_bool.transpose(0, 1)
    km_bool = km_bool.contiguous()

    heads, dim, hd = attn.heads, attn.dim, attn.hd

    def by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out_bh = diag_excised_triattn_band(
            by_head(q),
            by_head(k),
            by_head(v),
            bias_eff,
            km_bool[r0 : r0 + band],
            row_start=r0,
            fmt=fmt,
            r32_qk=r32_qk,
            width=width,
            mask_mode=mask_mode,
            backend=backend,
            r32_cache=r32_cache,
        )
        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated_projection(out_band, gate, attn.w_out, residual=rows, out=rows, backend=backend)
        del proj, q, k, v, gate, out_bh, out_band
    del bias, bias_eff
    return act


# ------------------------------------------------------------------ Pass-Boundary Closed-Loop Controller


class ClosedLoopController:
    """Pass-boundary role-aware precision-tier selector and 2-consecutive-pass early-stop controller."""

    def __init__(
        self,
        *,
        adaptive_prec: bool,
        early_stop: bool,
        total_passes: int,
        asym_full: torch.Tensor | None = None,
        contact_fn: Callable[[torch.Tensor, torch.Tensor | None, torch.Tensor], torch.Tensor] | None = None,
        j50_all_thr: float = DEFAULT_EARLY_STOP_J50_ALL,
        j50_inter_thr: float = DEFAULT_EARLY_STOP_J50_INTER,
        active_delta_thr: float = DEFAULT_EARLY_STOP_ACTIVE_DELTA,
        consec_required: int = DEFAULT_EARLY_STOP_CONSEC,
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
    ) -> None:
        if consec_required < 1:
            raise ValueError(f"consec_required must be >= 1, got {consec_required}")
        self.adaptive_prec = bool(adaptive_prec)
        self.early_stop = bool(early_stop)
        self.total_passes = int(total_passes)
        self.asym_full = asym_full.reshape(-1).detach().cpu() if asym_full is not None else None
        self.contact_fn = contact_fn
        self.j50_all_thr = float(j50_all_thr)
        self.j50_inter_thr = float(j50_inter_thr)
        self.active_delta_thr = float(active_delta_thr)
        self.consec_required = int(consec_required)
        self.chunk_rows = int(chunk_rows)

        self.pass_idx: int = -1
        self.v_idx: torch.Tensor | None = None
        self.chain_indices: list[torch.Tensor] | None = None
        self.chain_lengths: list[int] | None = None
        self.block_areas: torch.Tensor | None = None
        self.tier_mat: torch.Tensor | None = None
        self.prev_pair_v: torch.Tensor | None = None
        self.prev_contact_v: torch.Tensor | None = None
        self.prev_deltas: torch.Tensor | None = None
        self.consec_stable: int = 0
        self.early_stopped: bool = False
        self.stopped_at_pass: int | None = None
        self.tier_area_sums: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
        self.pass_logs: list[dict[str, Any]] = []

    def _ensure_chain_meta(self, pair: torch.Tensor, pair_mask: torch.Tensor, seq_mask: torch.Tensor | None) -> None:
        if self.chain_indices is not None:
            return
        n = int(pair.shape[0])
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        v_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        n_v = int(v_idx.numel())
        self.v_idx = v_idx
        if self.asym_full is not None and int(self.asym_full.numel()) >= n:
            asym_v = self.asym_full[v_idx.cpu()]
        else:
            asym_v = torch.zeros(n_v, dtype=torch.long)
        c_idx, c_len = build_chain_info(asym_v)
        self.chain_indices = c_idx
        self.chain_lengths = c_len
        m = len(c_idx)
        self.block_areas = torch.tensor([[c_len[i] * c_len[j] for j in range(m)] for i in range(m)], dtype=torch.float32)
        # Start pass 0 with role-agnostic safe GPU-only tier 1 (de0_t16_fp8_0lo) before contact graph exists.
        self.tier_mat = torch.ones((m, m), dtype=torch.int8)

    def on_stack_entry(
        self, pair: torch.Tensor, pair_mask: torch.Tensor, seq_mask: torch.Tensor | None, *, inplace: bool = False
    ) -> torch.Tensor:
        """Prepare pair grid entering a main Pairformer pass."""
        self.pass_idx += 1
        self._ensure_chain_meta(pair, pair_mask, seq_mask)
        if not self.adaptive_prec:
            return pair
        assert self.v_idx is not None and self.chain_indices is not None
        assert self.tier_mat is not None and self.block_areas is not None
        for t_id in (0, 1, 2):
            self.tier_area_sums[t_id] += float(self.block_areas[self.tier_mat == t_id].sum().item())
        return apply_closed_loop_precision_chunked(
            pair, self.v_idx, self.chain_indices, self.tier_mat, chunk_rows=self.chunk_rows, inplace=inplace
        )

    def update_from_pass_metrics(
        self,
        *,
        p_idx: int,
        d_all: float,
        d_intra: float | None,
        d_active_inter: float | None,
        j50_all: float,
        j50_inter: float | None,
        deltas: torch.Tensor | None = None,
        blk_cat: torch.Tensor | None = None,
    ) -> bool:
        """Update consecutive stability counter and tier matrix from one completed pass's diagnostics."""
        act_d = d_active_inter if d_active_inter is not None else d_all
        j50_i = j50_inter if j50_inter is not None else 1.0
        stable = (
            (j50_all >= self.j50_all_thr)
            and (j50_i >= self.j50_inter_thr)
            and (act_d < self.active_delta_thr)
        )
        self.consec_stable = (self.consec_stable + 1) if stable else 0

        if self.adaptive_prec and deltas is not None and blk_cat is not None:
            self.tier_mat = choose_role_aware_tiers(deltas, self.prev_deltas, blk_cat)
        if deltas is not None:
            self.prev_deltas = deltas

        trigger_stop = bool(
            self.early_stop
            and self.consec_stable >= self.consec_required
            and (p_idx + 1) < self.total_passes
        )
        if trigger_stop and not self.early_stopped:
            self.early_stopped = True
            self.stopped_at_pass = int(p_idx)

        self.pass_logs.append({
            "pass_idx": int(p_idx),
            "d_all": round(float(d_all), 6),
            "d_intra": None if d_intra is None else round(float(d_intra), 6),
            "d_active_inter": None if d_active_inter is None else round(float(d_active_inter), 6),
            "j50_all": round(float(j50_all), 4),
            "j50_inter": None if j50_inter is None else round(float(j50_inter), 4),
            "stable": bool(stable),
            "consec_stable": int(self.consec_stable),
            "early_stop_triggered": bool(trigger_stop),
        })
        return trigger_stop

    def on_stack_exit(
        self, out_p: torch.Tensor, seq_mask: torch.Tensor | None, *, skip_quant: bool = False
    ) -> tuple[torch.Tensor, bool]:
        """Quantize exiting pair (when ``adaptive_prec``), update controller, and return ``(out_p, should_stop)``."""
        assert self.v_idx is not None and self.chain_indices is not None and self.tier_mat is not None
        if self.adaptive_prec and not skip_quant:
            out_p = apply_closed_loop_precision_chunked(
                out_p, self.v_idx, self.chain_indices, self.tier_mat, chunk_rows=self.chunk_rows, inplace=True
            )
        if not (self.adaptive_prec or self.early_stop):
            return out_p, False
        if self.contact_fn is None:
            raise RuntimeError("ClosedLoopController requires contact_fn when adaptive_prec or early_stop is active")

        n_v = int(self.v_idx.numel())
        cur_p_v = out_p[self.v_idx][:, self.v_idx].detach().cpu()
        cur_c_v = self.contact_fn(out_p, seq_mask, self.v_idx)
        c_max = chain_contact_matrix(cur_c_v, self.chain_indices)
        blk_cat, tok_cat = classify_chain_blocks(c_max, self.chain_indices, n_v, p_thr=0.10)

        should_stop = False
        if self.prev_pair_v is not None and self.prev_contact_v is not None:
            deltas = compute_chain_block_deltas(cur_p_v, self.prev_pair_v, self.chain_indices)
            cat_d = _score_pair_by_category(cur_p_v, self.prev_pair_v, tok_cat)
            c_jac = _score_contact_jaccard(cur_c_v, self.prev_contact_v, tok_cat)
            should_stop = self.update_from_pass_metrics(
                p_idx=self.pass_idx,
                d_all=float(cat_d["all"] or 0.0),
                d_intra=cat_d["intra"],
                d_active_inter=cat_d["active_inter"],
                j50_all=float(c_jac["j50_all"]),
                j50_inter=c_jac.get("j50_inter"),
                deltas=deltas,
                blk_cat=blk_cat,
            )

        self.prev_pair_v = cur_p_v
        self.prev_contact_v = cur_c_v
        return out_p, should_stop

    def summary(self) -> dict[str, Any]:
        passes_run = int(self.pass_idx + 1) if self.pass_idx >= 0 else 0
        tot_area = sum(self.tier_area_sums.values())
        tier_frac = (
            {
                "4b_0lo": round(self.tier_area_sums[0] / tot_area, 4),
                "fp8_0lo": round(self.tier_area_sums[1] / tot_area, 4),
                "4b_4b_polish": round(self.tier_area_sums[2] / tot_area, 4),
                "zero_host_total": round((self.tier_area_sums[0] + self.tier_area_sums[1]) / tot_area, 4),
            }
            if tot_area > 0.0
            else None
        )
        return {
            "passes_run": passes_run,
            "passes_total": self.total_passes,
            "compute_saved_frac": round(1.0 - passes_run / float(max(self.total_passes, 1)), 4),
            "early_stopped": bool(self.early_stopped),
            "stopped_at_pass": self.stopped_at_pass,
            "tier_area_frac": tier_frac,
            "early_stop_thresholds": {
                "j50_all": self.j50_all_thr,
                "j50_inter": self.j50_inter_thr,
                "active_delta": self.active_delta_thr,
                "consec_required": self.consec_required,
            },
            "pass_logs": list(self.pass_logs),
        }


# ------------------------------------------------------------------ Per-Sublayer 4-bit GPU + {0b, 4b, 8b} Host Z Storage


def quantize_sublayer_pair_inplace(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    fmt: str,
    controller: ClosedLoopController | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> torch.Tensor:
    """In-place row-chunked pair-grid quantization simulating 4b GPU + {0b, 4b, 8b} host residency per sublayer."""
    n = int(act.shape[0])
    if fmt == "closed_loop_de4b4b":
        if controller is None or controller.v_idx is None or controller.chain_indices is None or controller.tier_mat is None:
            raise RuntimeError("closed_loop_de4b4b requires an initialized ClosedLoopController")
        return apply_closed_loop_precision_chunked(
            act,
            controller.v_idx,
            controller.chain_indices,
            controller.tier_mat,
            chunk_rows=chunk_rows,
            inplace=True,
        )

    pm_bool = pair_mask > 0.5
    if fmt == "de0_t16_i4_i4lo":
        step = max(16, (int(chunk_rows) // 16) * 16)
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            q_chunk = quantize_diag_excised_2d(
                act[r0:r1], "de0_t16_i4_i4lo", row_offset=r0, valid_mask=pm_bool[r0:r1]
            ).to(act.dtype)
            act[r0:r1].copy_(q_chunk)
            del q_chunk
        return act

    if fmt == "int4_i8lo_full":
        step = max(1, int(chunk_rows))
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            q_chunk = quantize_pair_arm(act[r0:r1], "int4_i8lo_full").to(act.dtype)
            q_chunk.mul_(pm_bool[r0:r1].unsqueeze(-1).to(act.dtype))
            act[r0:r1].copy_(q_chunk)
            del q_chunk
        return act

    raise ValueError(f"unsupported sublayer_z_fmt {fmt!r}")


# ------------------------------------------------------------------ Context Manager Patching src.stacks.gpu


@contextlib.contextmanager
def patch_gate70_trunk(
    arm: Gate70Arm,
    counts: dict[str, int],
    *,
    controller: ClosedLoopController | None = None,
    boltz2_early_stop: bool = False,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
):
    """Patch ``src.stacks.gpu`` (and ``boltz2.trunk.trunk`` when early stop is active) without editing ``src/``."""
    need_ops = (arm.trimul_fmt is not None) or (arm.triattn_fmt is not None)
    need_z = arm.sublayer_z_fmt is not None
    need_ctrl = (arm.adaptive_prec or arm.early_stop) and (controller is not None)
    if not (need_ops or need_z or need_ctrl):
        yield
        return

    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_pair_updates = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention
    orig_b2_trunk = boltz2_trunk.trunk

    in_main_trunk = [False]
    r32_cache: dict[tuple[str, int], torch.Tensor] = {}

    def patched_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if in_main_trunk[0] and arm.trimul_fmt is not None and int(act.shape[-1]) == 128:
            counts["trimul_diag_calls"] = counts.get("trimul_diag_calls", 0) + 1
            return diag_excised_triangle_multiplication(
                act,
                pair_mask,
                w,
                outgoing=outgoing,
                fmt=arm.trimul_fmt,
                width=arm.trimul_width,
                band_rows=policy.trimul_band_rows,
                contraction=policy.trimul_contraction,
                backend=policy.backend,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                residual=True,
            )
        counts["trimul_passthrough"] = counts.get("trimul_passthrough", 0) + 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def patched_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        dim = int(w.q.shape[1]) // int(w.num_heads)
        if in_main_trunk[0] and arm.triattn_fmt is not None and dim == 32:
            counts["triattn_diag_calls"] = counts.get("triattn_diag_calls", 0) + 1
            return diag_excised_triangle_attention(
                act,
                pair_mask,
                w,
                transpose=transpose,
                fmt=arm.triattn_fmt,
                r32_qk=arm.triattn_r32_qk,
                width=arm.triattn_width,
                band_rows=policy.band_rows,
                backend=policy.backend,
                r32_cache=r32_cache,
                **conventions.triangle_attention(),
            )
        counts["triattn_passthrough"] = counts.get("triattn_passthrough", 0) + 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    def patched_pair_updates(w, act, pair_mask, policy: FastPolicy, conventions) -> None:
        if not (in_main_trunk[0] and arm.sublayer_z_fmt is not None):
            orig_pair_updates(w, act, pair_mask, policy, conventions)
            return
        z_fmt = arm.sublayer_z_fmt
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy, conventions=conventions
        )
        quantize_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, controller=controller, chunk_rows=chunk_rows)
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy, conventions=conventions
        )
        quantize_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, controller=controller, chunk_rows=chunk_rows)
        trunk_gpu.triangle_attention(
            w.triangle_attention_starting, act, pair_mask, transpose=False, policy=policy, conventions=conventions
        )
        quantize_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, controller=controller, chunk_rows=chunk_rows)
        trunk_gpu.triangle_attention(
            w.triangle_attention_ending, act, pair_mask, transpose=True, policy=policy, conventions=conventions
        )
        quantize_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, controller=controller, chunk_rows=chunk_rows)
        trunk_gpu.transition(w.pair_transition, act, policy, conventions)
        quantize_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, controller=controller, chunk_rows=chunk_rows)
        counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 5

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )

        pair_in = (
            controller.on_stack_entry(pair, pair_mask, seq_mask, inplace=inplace)
            if need_ctrl and controller is not None
            else pair
        )
        if need_z and arm.sublayer_z_fmt != "closed_loop_de4b4b":
            pair_in = trunk_gpu.working_copy(pair_in, policy.dtype, inplace=inplace)
            quantize_sublayer_pair_inplace(
                pair_in, pair_mask, fmt=str(arm.sublayer_z_fmt), controller=controller, chunk_rows=chunk_rows
            )
            counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 1
            stack_inplace = True
        else:
            stack_inplace = inplace

        in_main_trunk[0] = True
        try:
            out_p, out_s = orig_pf_stack(
                blocks,
                pair_in,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=stack_inplace,
                extra_logit_bias=extra_logit_bias,
            )
        finally:
            in_main_trunk[0] = False

        counts["pf_calls"] = counts.get("pf_calls", 0) + 1
        counts["pf_blocks"] = counts.get("pf_blocks", 0) + len(blocks)

        if need_ctrl and controller is not None:
            out_p, should_stop = controller.on_stack_exit(
                out_p, seq_mask, skip_quant=(arm.sublayer_z_fmt == "closed_loop_de4b4b")
            )
            if should_stop and boltz2_early_stop:
                raise _EarlyStopBoltz2(out_s, out_p)
        return out_p, out_s

    @torch.no_grad()
    def wrapped_b2_trunk(*t_args, **t_kwargs):
        try:
            return orig_b2_trunk(*t_args, **t_kwargs)
        except _EarlyStopBoltz2 as exc:
            return exc.single[None].float(), exc.pair[None].float()

    trunk_gpu.pairformer_stack = wrapped_pf_stack
    if need_z:
        trunk_gpu.pair_updates = patched_pair_updates
    if arm.trimul_fmt is not None:
        trunk_gpu.triangle_multiplication = patched_tm
    if arm.triattn_fmt is not None:
        trunk_gpu.triangle_attention = patched_ta
    if boltz2_early_stop and arm.early_stop:
        boltz2_trunk.trunk = wrapped_b2_trunk
    try:
        yield
    finally:
        trunk_gpu.pairformer_stack = orig_pf_stack
        trunk_gpu.pair_updates = orig_pair_updates
        trunk_gpu.triangle_multiplication = orig_tm
        trunk_gpu.triangle_attention = orig_ta
        boltz2_trunk.trunk = orig_b2_trunk
        r32_cache.clear()


# ------------------------------------------------------------------ Subprocess Worker Execution


def _execute_cell_forward(
    model_name: str,
    params,
    config,
    batch: dict[str, torch.Tensor],
    arm: Gate70Arm,
    args,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int], dict[str, Any]]:
    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {
        "pf_calls": 0,
        "pf_blocks": 0,
        "pf_bypassed_small": 0,
        "trimul_diag_calls": 0,
        "triattn_diag_calls": 0,
        "sublayer_z_quant_calls": 0,
    }
    total_passes = int(args.recycles) + 1
    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None

    af3_model: AF3Model | None = None
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=args.band_rows,
            trimul_band_rows=args.trimul_band,
        )
        af3_model = AF3Model(
            params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
        )

    def _contact_fn(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            assert af3_model is not None
            sm = seq_mask_t if seq_mask_t is not None else pair_t.new_ones(pair_t.shape[0])
            dg = af3_heads.distogram_head(af3_model.distogram_scope, pair_t, sm, band_rows=args.band_rows)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params, pair_t, band_rows=args.band_rows)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    controller: ClosedLoopController | None = None
    if arm.adaptive_prec or arm.early_stop:
        controller = ClosedLoopController(
            adaptive_prec=arm.adaptive_prec,
            early_stop=arm.early_stop,
            total_passes=total_passes,
            asym_full=asym_full,
            contact_fn=_contact_fn,
            j50_all_thr=float(args.early_stop_j50_all),
            j50_inter_thr=float(args.early_stop_j50_inter),
            active_delta_thr=float(args.early_stop_active_delta),
            consec_required=int(args.early_stop_consec),
            chunk_rows=int(args.chunk_rows),
        )

    t0 = time.perf_counter()
    tracker.start_run()

    with patch_gate70_trunk(
        arm,
        counts,
        controller=controller,
        boltz2_early_stop=(model_name == "boltz2"),
        chunk_rows=int(args.chunk_rows),
    ):
        if model_name == "af3":
            assert af3_model is not None
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            gathers = af3_model.atom_gathers(batch)

            def _af3_on_pass(_idx: int, emb: dict[str, torch.Tensor]) -> None:
                if controller is not None and controller.early_stopped:
                    raise _EarlyStopAF3(emb)

            try:
                embeddings = af3_model.run_trunk(
                    batch,
                    num_recycles=args.recycles,
                    generator=gen,
                    gathers=gathers,
                    on_pass=_af3_on_pass if (controller is not None and arm.early_stop) else None,
                )
            except _EarlyStopAF3 as exc:
                embeddings = exc.embeddings
            tracker.mark("trunk")

            sampling: dict[str, Any] = {
                "num_steps": args.steps,
                "num_samples": args.samples,
                "attention_backend": args.backend,
                "token_bias_projection": "triton",
                "band_rows": args.band_rows,
                "offload_whole": True,
                "cache_dtype": torch.bfloat16,
                "generator": gen,
            }
            if gathers is not None:
                sampling["gathers"] = gathers
            try:
                diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
                tracker.mark("diffusion")
                restore_pair(embeddings, embeddings["single"].device)
                confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                distogram = af3_model.distogram_head(batch, embeddings)
                out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                out.update(af3_model.confidence_scores(batch, confidence))
                tracker.mark("heads")
            finally:
                close_pair(embeddings)
        else:
            precision = boltz2_model.Boltz2Precision(
                "native", backend=args.backend, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
            )
            offload = parse_offload("pair:diffusion+confidence", BOLTZ2_RULES, mode="recompute")
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))

            def _mark_norm(name: str) -> None:
                tracker.mark("heads" if name == "confidence" else name)

            out = boltz2_model.fold(
                params,
                batch,
                recycling_steps=args.recycles,
                sampling_steps=args.steps,
                samples=args.samples,
                msa_indices=None,
                draws=draws,
                mode="recompute",
                precision=precision,
                config=config,
                offload=offload,
                phase_hook=_mark_norm,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)

    if arm.trimul_fmt is not None and counts["trimul_diag_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected DiagExcised TriMul invocations, got 0 ({counts})")
    if arm.triattn_fmt is not None and counts["triattn_diag_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected DiagExcised TriAttn invocations, got 0 ({counts})")
    if arm.sublayer_z_fmt is not None and counts["sublayer_z_quant_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected per-sublayer Z quantization invocations, got 0 ({counts})")
    if (arm.adaptive_prec or arm.early_stop) and counts["pf_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected closed-loop Pairformer passes, got 0 ({counts})")

    ctrl_summary = (
        controller.summary()
        if controller is not None
        else {
            "passes_run": total_passes,
            "passes_total": total_passes,
            "compute_saved_frac": 0.0,
            "early_stopped": False,
            "stopped_at_pass": None,
            "tier_area_frac": None,
            "pass_logs": [],
        }
    )
    return out, tracker, float(wall), counts, ctrl_summary


def _config_sig(args, model_name: str, arm: Gate70Arm, case_name: str, tokens: int, seed: int) -> dict[str, Any]:
    sig: dict[str, Any] = {
        "gate": "gate70_l3",
        "model": model_name,
        "arm": arm.name,
        "trimul_fmt": arm.trimul_fmt,
        "trimul_width": arm.trimul_width,
        "triattn_fmt": arm.triattn_fmt,
        "triattn_r32_qk": arm.triattn_r32_qk,
        "triattn_width": arm.triattn_width,
        "adaptive_prec": arm.adaptive_prec,
        "early_stop": arm.early_stop,
        "early_stop_j50_all": float(args.early_stop_j50_all),
        "early_stop_j50_inter": float(args.early_stop_j50_inter),
        "early_stop_active_delta": float(args.early_stop_active_delta),
        "early_stop_consec": int(args.early_stop_consec),
        "backend": args.backend,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "chunk_rows": int(args.chunk_rows),
        "emulated_precision_only": True,
    }
    if arm.sublayer_z_fmt is not None:
        sig["sublayer_z_fmt"] = arm.sublayer_z_fmt
    return sig


def _run_worker(args) -> int:
    arm = L3_GATE70_ARMS[args.worker_arm]
    model_name = args.worker_model
    args.model = model_name
    args.seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    sig = _config_sig(args, model_name, arm, args.worker_case, int(args.worker_tokens), args.seed)
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_total_gib = (
        round(float(torch.cuda.get_device_properties(device).total_memory) / GIB, 3)
        if device.type == "cuda"
        else None
    )
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate70-{arm.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": arm.name,
        "emulated_precision_only": True,
        "is_positive_control": bool(arm.is_positive_control),
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "rng_device": "cpu",
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_total_gib,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch_path = Path(args.worker_batch)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, batch_path, device)
        base_record["tokens"] = int(tokens_actual)

        out, tracker, wall, counts, ctrl_summary = _execute_cell_forward(
            model_name, params, config, batch, arm, args, device
        )
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 70 E2E forward")

        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        phase_seconds = {
            pk: (round(float(pv["seconds"]), 6) if pv.get("seconds") is not None else None)
            for pk, pv in norm_phases.items()
        }
        phase_memory = {
            pk: {
                "peak_allocated_gib": (
                    round(float(pv["peak_allocated_gib"]), 6)
                    if pv.get("peak_allocated_gib") is not None
                    else None
                ),
                "peak_reserved_gib": (
                    round(float(pv["peak_reserved_gib"]), 6)
                    if pv.get("peak_reserved_gib") is not None
                    else None
                ),
            }
            for pk, pv in norm_phases.items()
        }
        all_alloc = [
            float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None
        ]
        all_resv = [
            float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None
        ]

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "phase_seconds": phase_seconds,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_memory,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate70_call_counts": counts,
            "gate70_closed_loop": ctrl_summary,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "tokens": record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        del params, config, batch, out
        gc.collect()
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        alloc_now = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6) if device.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6) if device.type == "cuda" else None
        record = {
            **base_record,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "timing": timing_summary([], warmup=False),
            "phase_seconds": {},
            "memory": {"peak_allocated_gib": alloc_now, "peak_reserved_gib": resv_now},
            "phase_memory": {},
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "coords_finite": False,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "tokens": base_record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        print(f"GATE70_WORKER_FAILED [{status}] {model_name}/{arm.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _build_worker_cmd(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> list[str]:
    bpath = case.batch_for(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model",
        model_name,
        "--worker-arm",
        arm_name,
        "--worker-seed",
        str(int(args.seed)),
        "--worker-case",
        case.name,
        "--worker-pdb-id",
        case.pdb_id or "",
        "--worker-tokens",
        str(case.tokens),
        "--worker-batch",
        "" if bpath is None else str(bpath),
        "--worker-fold-input",
        "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif",
        "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir",
        str(cell_dir),
        "--recycles",
        str(wl["recycles"]),
        "--steps",
        str(wl["steps"]),
        "--samples",
        str(wl["samples"]),
        "--band-rows",
        str(args.band_rows),
        "--trimul-band",
        str(args.trimul_band),
        "--chunk-rows",
        str(args.chunk_rows),
        "--early-stop-j50-all",
        str(args.early_stop_j50_all),
        "--early-stop-j50-inter",
        str(args.early_stop_j50_inter),
        "--early-stop-active-delta",
        str(args.early_stop_active_delta),
        "--early-stop-consec",
        str(args.early_stop_consec),
        "--device",
        args.device,
        "--backend",
        args.backend,
        "--out",
        str(args.out),
    ]
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.resume:
        cmd.append("--resume")
    return cmd


def _run_cell_subprocess(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    w_args = argparse.Namespace(**vars(args))
    w_args.recycles, w_args.steps, w_args.samples = wl["recycles"], wl["steps"], wl["samples"]
    expected_sig = _config_sig(w_args, model_name, L3_GATE70_ARMS[arm_name], case.name, case.tokens, int(args.seed))
    if args.resume and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit" and existing.get("config_signature") == expected_sig:
            return existing

    status_path.unlink(missing_ok=True)
    cmd = _build_worker_cmd(args, model_name, arm_name, case, wl, cell_dir)
    timeout_s = None if args.cell_timeout_s <= 0 else float(args.cell_timeout_s)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    (cell_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (cell_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    fclass, fline = bench_driver.classify_failure(f"{proc.stderr or ''}\n{proc.stdout or ''}", returncode=proc.returncode)
    status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
    doc = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "status": status,
        "failure_class": fclass,
        "first_error_line": fline,
        "tokens": case.tokens,
        "config_signature": expected_sig,
        "record_path": str(record_path),
    }
    bench_driver._write_json_atomic(status_path, doc)
    return doc


# ------------------------------------------------------------------ Scoring Augmentation (DockQ + Telemetry) & Verdict


def _resolve_top_cif(structure_root: Path, seed: int, top_sample_hint: int) -> Path | None:
    ranking_csv = score_baseline._ranking_csv_in(structure_root)
    if ranking_csv is None:
        return None
    name = ranking_csv.name.removesuffix("_ranking_scores.csv")
    seed_rows = [r for r in score_structures.every_sample(ranking_csv) if r[0] == int(seed)]
    if not seed_rows:
        return None
    best = max(seed_rows, key=lambda r: float(r[2]))
    sample_idx = int(best[1]) if best is not None else int(top_sample_hint)
    cif = score_structures.model_cif(structure_root, name, int(seed), sample_idx)
    return cif if cif.is_file() else None


def augment_rows_with_records_and_dockq(
    rows: list[dict[str, Any]],
    *,
    dockq_bin: str | None = None,
    dockq_n_cpu: int | None = None,
) -> list[dict[str, Any]]:
    """Attach Gate 70 record telemetry (``coords_finite``, closed-loop stats) and optional top-sample DockQ v2."""
    out_rows: list[dict[str, Any]] = []
    ctrl_dockq: dict[tuple[str, str, int], float] = {}

    for row in rows:
        enriched = dict(row)
        rec_path = Path(str(row.get("record_path") or ""))
        rec: dict[str, Any] = {}
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
        enriched["coords_finite"] = bool(rec.get("coords_finite", row.get("status") == "fit"))
        enriched["gate70_call_counts"] = rec.get("gate70_call_counts")
        enriched["gate70_closed_loop"] = rec.get("gate70_closed_loop")
        enriched["is_positive_control"] = bool(
            rec.get("is_positive_control", L3_GATE70_ARMS.get(str(row.get("arm")), Gate70Arm("")).is_positive_control)
        )

        dockq_info: dict[str, Any] = {
            "dockq_status": "not_requested",
            "dockq_global": None,
            "dockq_mean": None,
            "dockq_min": None,
            "dockq_pass_rate": None,
            "dockq_delta_vs_control": None,
        }
        if dockq_bin and row.get("status") == "fit":
            sroot_str = (rec.get("structures") or {}).get("structure_root")
            ref_str = rec.get("reference_cif")
            top_hint = int((rec.get("structures") or {}).get("top_sample") or 0)
            if sroot_str and ref_str and Path(ref_str).is_file():
                top_cif = _resolve_top_cif(Path(sroot_str), int(row["seed"]), top_hint)
                if top_cif is not None:
                    with tempfile.TemporaryDirectory(prefix="gate70_dockq_") as tmpd:
                        try:
                            dq = crosscheck_third_party.run_dockq_cli(
                                dockq_bin, top_cif, Path(ref_str), Path(tmpd), n_cpu=dockq_n_cpu
                            )
                            dockq_info.update({
                                "dockq_status": dq.get("dockq_status"),
                                "dockq_global": dq.get("dockq_global"),
                                "dockq_mean": dq.get("dockq_mean"),
                                "dockq_min": dq.get("dockq_min"),
                                "dockq_pass_rate": dq.get("dockq_pass_rate"),
                            })
                        except Exception as exc:
                            dockq_info["dockq_status"] = "error"
                            dockq_info["dockq_error"] = f"{type(exc).__name__}: {exc}"
        enriched.update(dockq_info)
        if enriched.get("arm") == "control_bf16" and enriched.get("dockq_global") is not None:
            ctrl_dockq[(str(enriched["model"]), str(enriched["case"]), int(enriched["seed"]))] = float(
                enriched["dockq_global"]
            )
        out_rows.append(enriched)

    for row in out_rows:
        if row.get("arm") == "control_bf16" or row.get("dockq_global") is None:
            continue
        key = (str(row["model"]), str(row["case"]), int(row["seed"]))
        if key in ctrl_dockq:
            row["dockq_delta_vs_control"] = round(float(row["dockq_global"]) - ctrl_dockq[key], 5)
    return out_rows


def evaluate_gate70_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    tm_tol: float = 0.015,
    lddt_tol: float = 0.015,
    dockq_tol: float = 0.030,
    bond_margin: int = 5,
    angle_margin: int = 10,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
) -> dict[str, Any]:
    """Evaluate Gate 70 Level-3 per-(model, case) pass/fail across TM-score, lDDT, DockQ, CCP4 geometry, and pos-ctrl."""
    if not rows:
        return {
            "gate": "gate70_l3",
            "go": False,
            "verdict": "NO-GO",
            "reason": "no rows found",
            "margin_origin": "gate_chosen_not_measured_floor",
            "cells": {},
        }

    grouped: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((str(r["model"]), str(r["case"])), {})[str(r["arm"])] = r

    cells_out: dict[str, Any] = {}
    all_candidate_ok = True
    all_pos_ctrl_ok = True
    any_candidate = False
    any_pos_ctrl = False

    for (model_name, case_name), arm_map in sorted(grouped.items()):
        cell_key = f"{model_name}/{case_name}"
        ctrl = arm_map.get("control_bf16")
        if ctrl is None or ctrl.get("status") != "fit" or ctrl.get("geometry_status") != "ok":
            cells_out[cell_key] = {
                "pass": False,
                "reason": "missing or failed control_bf16",
                "arms": {},
            }
            all_candidate_ok = False
            continue

        ctrl_tm = ctrl.get("tm_score")
        ctrl_lddt = ctrl.get("lddt")
        ctrl_dq = ctrl.get("dockq_global")
        ctrl_clashes = ctrl.get("clashes_top")
        ctrl_bonds = ctrl.get("bond_outliers_top")
        ctrl_angles = ctrl.get("angle_outliers_top")

        arm_verdicts: dict[str, Any] = {}
        cell_ok = True

        for arm_name, cand in sorted(arm_map.items()):
            if arm_name == "control_bf16":
                continue
            is_pos = bool(
                cand.get(
                    "is_positive_control",
                    L3_GATE70_ARMS.get(arm_name, Gate70Arm("")).is_positive_control,
                )
            )
            coords_ok = bool(cand.get("coords_finite", cand.get("status") == "fit"))
            fit_ok = (
                cand.get("status") == "fit"
                and coords_ok
                and cand.get("geometry_status") == "ok"
            )
            tm_ok = (
                fit_ok
                and ctrl_tm is not None
                and cand.get("tm_score") is not None
                and float(cand["tm_score"]) >= float(ctrl_tm) - tm_tol
            )
            lddt_ok = (
                fit_ok
                and ctrl_lddt is not None
                and cand.get("lddt") is not None
                and float(cand["lddt"]) >= float(ctrl_lddt) - lddt_tol
            )
            geom_ok = False
            if (
                fit_ok
                and None not in (ctrl_clashes, ctrl_bonds, ctrl_angles)
                and None not in (cand.get("clashes_top"), cand.get("bond_outliers_top"), cand.get("angle_outliers_top"))
            ):
                clash_cap = float(ctrl_clashes) * clash_ratio + clash_margin
                bond_cap = int(ctrl_bonds) + bond_margin
                angle_cap = int(ctrl_angles) + angle_margin
                geom_ok = (
                    float(cand["clashes_top"]) <= clash_cap
                    and int(cand["bond_outliers_top"]) <= bond_cap
                    and int(cand["angle_outliers_top"]) <= angle_cap
                )

            dockq_ok: bool | None = None
            if (
                ctrl.get("dockq_status") == "ok"
                and ctrl_dq is not None
                and cand.get("dockq_status") == "ok"
                and cand.get("dockq_global") is not None
            ):
                dockq_ok = bool(fit_ok and float(cand["dockq_global"]) >= float(ctrl_dq) - dockq_tol)
            elif ctrl.get("dockq_status") == "ok" and cand.get("dockq_status") not in ("not_requested", None):
                dockq_ok = False

            passes_bar = bool(fit_ok and tm_ok and lddt_ok and geom_ok and (dockq_ok is not False))

            if is_pos:
                any_pos_ctrl = True
                guard_caught = not passes_bar
                if not guard_caught:
                    all_pos_ctrl_ok = False
                    cell_ok = False
                arm_verdicts[arm_name] = {
                    "role": "positive_failure_control",
                    "guard_triggered": guard_caught,
                    "pass": guard_caught,
                    "fit_ok": fit_ok,
                    "tm_ok": tm_ok,
                    "lddt_ok": lddt_ok,
                    "dockq_ok": dockq_ok,
                    "geom_ok": geom_ok,
                    "tm_score": cand.get("tm_score"),
                    "lddt": cand.get("lddt"),
                    "dockq_global": cand.get("dockq_global"),
                    "clashes_top": cand.get("clashes_top"),
                    "bond_outliers_top": cand.get("bond_outliers_top"),
                    "angle_outliers_top": cand.get("angle_outliers_top"),
                }
            else:
                any_candidate = True
                if not passes_bar:
                    all_candidate_ok = False
                    cell_ok = False
                cl = cand.get("gate70_closed_loop") or {}
                arm_verdicts[arm_name] = {
                    "role": "candidate",
                    "pass": passes_bar,
                    "fit_ok": fit_ok,
                    "tm_ok": tm_ok,
                    "lddt_ok": lddt_ok,
                    "dockq_ok": dockq_ok,
                    "geom_ok": geom_ok,
                    "tm_score": cand.get("tm_score"),
                    "ctrl_tm_score": ctrl_tm,
                    "tm_delta": cand.get("tm_delta_vs_control"),
                    "lddt": cand.get("lddt"),
                    "ctrl_lddt": ctrl_lddt,
                    "lddt_delta": cand.get("lddt_delta_vs_control"),
                    "dockq_global": cand.get("dockq_global"),
                    "ctrl_dockq_global": ctrl_dq,
                    "dockq_delta": cand.get("dockq_delta_vs_control"),
                    "coord_rmsd_vs_control": cand.get("coord_rmsd_vs_control"),
                    "clashes_top": cand.get("clashes_top"),
                    "bond_outliers_top": cand.get("bond_outliers_top"),
                    "angle_outliers_top": cand.get("angle_outliers_top"),
                    "passes_run": cl.get("passes_run"),
                    "passes_total": cl.get("passes_total"),
                    "compute_saved_frac": cl.get("compute_saved_frac"),
                    "tier_area_frac": cl.get("tier_area_frac"),
                }

        cells_out[cell_key] = {
            "pass": cell_ok,
            "control": {
                "tm_score": ctrl_tm,
                "lddt": ctrl_lddt,
                "dockq_global": ctrl_dq,
                "clashes_top": ctrl_clashes,
                "bond_outliers_top": ctrl_bonds,
                "angle_outliers_top": ctrl_angles,
            },
            "arms": arm_verdicts,
        }

    go = bool(any_candidate and all_candidate_ok and all_pos_ctrl_ok)
    return {
        "gate": "gate70_l3",
        "go": go,
        "verdict": "GO" if go else "NO-GO",
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {
            "tm_tol": tm_tol,
            "lddt_tol": lddt_tol,
            "dockq_tol": dockq_tol,
            "bond_margin": bond_margin,
            "angle_margin": angle_margin,
            "clash_ratio": clash_ratio,
            "clash_margin": clash_margin,
        },
        "positive_control_present": any_pos_ctrl,
        "positive_control_guard_ok": all_pos_ctrl_ok if any_pos_ctrl else None,
        "cells": cells_out,
    }


def _render_gate70_markdown(rows: Sequence[Mapping[str, Any]], verdict: Mapping[str, Any]) -> str:
    def _f(v: Any, spec: str = ".4f") -> str:
        return "—" if v is None else format(float(v), spec)

    lines = [
        "# Gate 70 Level-3 End-to-End Structure and Geometry Verification",
        "",
        f"- **Verdict:** `{verdict['verdict']}` (`margin_origin`: `{verdict['margin_origin']}`)",
        "- **Scope:** Emulated low-bit `DiagExcised` compute + pass-boundary closed-loop control on resident BF16 pair grid (Level-3 accuracy only; no Level-4 VRAM/wall-time claims).",
        "",
        "| Case | Model | Arm | Status | TM (dTM) | CA lDDT (dlDDT) | GlobalDockQ (dDQ) | Clashes/Bonds/Angles | RMSD vs ctrl | Passes | Zero-host % |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: |",
    ]
    for r in rows:
        geom = (
            f"{r.get('clashes_top')}/{r.get('bond_outliers_top')}/{r.get('angle_outliers_top')}"
            if r.get("geometry_status") == "ok"
            else "—"
        )
        cl = r.get("gate70_closed_loop") or {}
        passes_s = f"{cl['passes_run']}/{cl['passes_total']}" if cl.get("passes_run") is not None else "—"
        zh = (cl.get("tier_area_frac") or {}).get("zero_host_total")
        zh_s = f"{100.0 * float(zh):.1f}%" if zh is not None else "—"
        tm_s = f"{_f(r.get('tm_score'))} ({_f(r.get('tm_delta_vs_control'), '+.4f')})"
        ld_s = f"{_f(r.get('lddt'))} ({_f(r.get('lddt_delta_vs_control'), '+.4f')})"
        dq_s = f"{_f(r.get('dockq_global'))} ({_f(r.get('dockq_delta_vs_control'), '+.4f')})"
        lines.append(
            f"| `{r.get('case')}` | `{r.get('model')}` | `{r.get('arm')}` | `{r.get('status')}` | "
            f"{tm_s} | {ld_s} | {dq_s} | {geom} | {_f(r.get('coord_rmsd_vs_control'), '.3f')} | {passes_s} | {zh_s} |"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 70: Level-3 E2E structure & CCP4 geometry gate for DiagExcised trunk compute + closed-loop control",
        allow_abbrev=False,
    )
    p.add_argument("--dry", action="store_true")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--cases", default="2k_30gd")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_GATE70_ARMS))
    p.add_argument("--stage", default="fold", choices=("fold", "score", "all"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument("--early-stop-j50-all", type=float, default=DEFAULT_EARLY_STOP_J50_ALL)
    p.add_argument("--early-stop-j50-inter", type=float, default=DEFAULT_EARLY_STOP_J50_INTER)
    p.add_argument("--early-stop-active-delta", type=float, default=DEFAULT_EARLY_STOP_ACTIVE_DELTA)
    p.add_argument("--early-stop-consec", type=int, default=DEFAULT_EARLY_STOP_CONSEC)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="triton", choices=("torch", "triton"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=float, default=7200.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", type=str, default=DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=None)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    # Hidden worker flags
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="control_bf16", choices=tuple(L3_GATE70_ARMS), help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_worker(args)

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    bad_m = [m for m in models if m not in SUPPORTED_MODELS]
    if bad_m:
        raise ValueError(f"unsupported --models {bad_m}; expected subset of {SUPPORTED_MODELS}")
    arms = bench_driver.parse_csv_strings(args.arms, flag_name="--arms")
    bad_a = [a for a in arms if a not in L3_GATE70_ARMS]
    if bad_a:
        raise ValueError(f"unsupported --arms {bad_a}; expected subset of {tuple(L3_GATE70_ARMS)}")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")

    if args.dry:
        counts: dict[str, int] = {}
        orig_pf = trunk_gpu.pairformer_stack
        orig_tm = trunk_gpu.triangle_multiplication
        orig_ta = trunk_gpu.triangle_attention
        ctrl = ClosedLoopController(adaptive_prec=True, early_stop=True, total_passes=11)
        with patch_gate70_trunk(L3_GATE70_ARMS["full_gate70_combo"], counts, controller=ctrl):
            patched_ok = (
                trunk_gpu.pairformer_stack is not orig_pf
                and trunk_gpu.triangle_multiplication is not orig_tm
                and trunk_gpu.triangle_attention is not orig_ta
            )
        restored_ok = (
            trunk_gpu.pairformer_stack is orig_pf
            and trunk_gpu.triangle_multiplication is orig_tm
            and trunk_gpu.triangle_attention is orig_ta
        )
        args.out.mkdir(parents=True, exist_ok=True)
        dry_doc = {
            "gate": "gate70_l3",
            "mode": "dry",
            "hostname": socket.gethostname(),
            "models": models,
            "arms": arms,
            "cases": cases_filter,
            "stage": args.stage,
            "patched_ok": patched_ok and restored_ok,
            "passed": bool(patched_ok and restored_ok),
        }
        bench_driver._write_json_atomic(args.out / "dry_summary.json", dry_doc)
        print(f"wrote {args.out / 'dry_summary.json'}")
        return 0

    cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=cases_filter)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage in ("fold", "all"):
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for arm_name in arms:
                for case in cases:
                    st = _run_cell_subprocess(
                        args,
                        model_name,
                        arm_name,
                        case,
                        wl,
                        args.out / model_name / arm_name / case.name / f"seed-{int(args.seed)}",
                    )
                    print(f"[gate70-l3] {model_name}/{arm_name}/{case.name}: {st.get('status')}", flush=True)

    if args.stage in ("score", "all"):
        payload = bench_driver._score_and_aggregate(
            out_dir=args.out,
            models=models,
            arms=arms,
            cases=cases,
            seeds=(int(args.seed),),
            usalign_bin=args.usalign,
            monlib_dir=args.monlib,
            ceilings=None,
            score_workers=int(args.score_workers),
        )
        enriched_rows = augment_rows_with_records_and_dockq(
            payload["rows"],
            dockq_bin=args.dockq_bin,
            dockq_n_cpu=args.dockq_n_cpu,
        )
        verdict = evaluate_gate70_verdict(enriched_rows)
        verdict_doc = {
            **verdict,
            "rows": enriched_rows,
        }
        bench_driver._write_json_atomic(args.out / "gate70_verdict.json", verdict_doc)
        md_text = _render_gate70_markdown(enriched_rows, verdict)
        (args.out / "gate70_summary.md").write_text(md_text, encoding="utf-8")
        print(
            f"[gate70-score] {len(enriched_rows)} row(s), verdict={verdict['verdict']} -> "
            f"{args.out / 'gate70_verdict.json'}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
