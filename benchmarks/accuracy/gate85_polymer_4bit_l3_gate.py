"""Gate 85 (Decision 35a): Level-3 End-to-End Accuracy & Geometry Gate for Polymer 4-Bit (L+B+4/6 NVFP4).

Standalone Level-3 harness strictly outside ``src/`` testing whether the Gate 84 Level-2 breakthrough
(Zero-SVD polymer split ``L + B(W=16) + 4/6 NVFP4``, which beat 8-bit ``MXFP8`` on persistent ``Z``
across all 4/4 cells and cut ``TriMul`` RMSE 2.2x to 7.2x with zero ``RHT-16``) passes full
end-to-end structure and covalent-geometry verification on ``4k_10fd`` (``AF3`` + ``Boltz-2``).

Compares two zero-patch, zero-RHT 4-bit arms (reusing existing ``ctrl_bf16`` folds on ``fuse``):
  1. ``polymer_4b_gpu_only_w16``:
     - Persistent ``Z``: **100% GPU-only 4-bit** (``L`` rank-2 row/col means + ``B`` ``|i-j| <= 16``
       BF16 band + ``4/6 NVFP4`` far-field; discards writeback rounding remainder -> zero CPU RAM,
       zero PCIe offload).
     - ``TriMul``: exact bilinear ``L + B(W=16) + 4/6 NVFP4`` (per-channel ``alpha_c``, no ``RHT-16``).
     - ``TriAttn``: ``FP8 E4M3`` (same as Gate 83).
  2. ``polymer_4b_epilogue_w16``:
     - Persistent ``Z``: identical **zero-H2D GPU 4-bit forward read** + **async 4-bit INT4 epilogue
       residual** on ``Z_far`` only (``~8-bit`` effective accumulation across 2,640 sublayers).
     - ``TriMul`` & ``TriAttn``: identical to Arm 1.

Both arms emulate storage/compute precision numerically on resident GPU buffers to establish Level-3
accuracy and covalent geometry only (no Level-4 VRAM or wall-time deployment claims).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES, allocator_in_effect  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU macOS without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "fold", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
INT4_QMAX: float = 7.0
INT8_QMAX: float = 127.0
SCALE_FLOOR_LO: float = 1e-7
FP16_MAX: float = 65504.0


@dataclass(frozen=True)
class Gate85Arm:
    name: str
    band_w: int
    epilogue_bits: int = 0
    is_ctrl: bool = False
    trimul_band_w: int | None = None

    @property
    def epilogue_residual(self) -> bool:
        return self.epilogue_bits > 0

    @property
    def effective_trimul_band_w(self) -> int:
        return self.band_w if self.trimul_band_w is None else int(self.trimul_band_w)


GATE85_ARMS: tuple[Gate85Arm, ...] = (
    Gate85Arm("ctrl_bf16", band_w=16, epilogue_bits=0, is_ctrl=True),
    Gate85Arm("polymer_4b_gpu_only_w16", band_w=16, epilogue_bits=0),
    Gate85Arm("polymer_4b_epilogue_w16", band_w=16, epilogue_bits=4),
    Gate85Arm("polymer_4b_epilogue_i8_w16", band_w=16, epilogue_bits=8),
    Gate85Arm("polymer_4b_epilogue_i8_z16_tmrc", band_w=16, epilogue_bits=8, trimul_band_w=-1),
    Gate85Arm("polymer_4b_epilogue_i8_z16_tmw0", band_w=16, epilogue_bits=8, trimul_band_w=0),
)
GATE85_ARM_MAP: dict[str, Gate85Arm] = {a.name: a for a in GATE85_ARMS}


def _dir_arm_label(arm_name: str) -> str:
    return gate83._dir_arm_label(arm_name)


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = "ctrl_bf16" if raw in ("ctrl_bf16", "control_bf16") else str(raw)
        if a not in GATE85_ARM_MAP:
            raise ValueError(f"unsupported arm {raw!r}; expected subset of {tuple(GATE85_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


# ------------------------------------------------------------------ Exact Torch & Fused Triton 4/6 Polymer Pack


def _compute_rc_and_far_amax(
    x_cnn: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
    valid2d: torch.Tensor | None = None,
    far_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact doubly-centered ``(r, c)`` and per-channel ``far_amax`` on ``[Cc, N, N]``."""
    n = int(x_cnn.shape[-1])
    xf = x_cnn.to(torch.float32)
    if valid2d is None:
        valid2d = m1d[:, None] & m1d[None, :]
    if far_mask is None:
        _, far_mask = gate84._band_and_far_masks(n, m1d, band_w)

    xf = torch.where(valid2d, xf, 0.0)
    row_cnt_far = far_mask.sum(dim=-1).to(torch.float32)
    all_valid_have_far_row = bool(((~m1d) | (row_cnt_far > 0)).all().item())
    if all_valid_have_far_row:
        row_num = torch.where(far_mask, xf, 0.0).sum(dim=-1)
        row_den = row_cnt_far.clamp(min=1.0)
    else:
        use_far_row = row_cnt_far > 0
        row_num = torch.where(use_far_row, torch.where(far_mask, xf, 0.0).sum(dim=-1), xf.sum(dim=-1))
        row_den = torch.where(use_far_row, row_cnt_far, valid2d.sum(dim=-1).to(torch.float32).clamp(min=1.0))
    r = torch.where(m1d, row_num / row_den, 0.0)

    x1 = torch.where(valid2d, xf - r.unsqueeze(-1), 0.0)
    col_cnt_far = far_mask.sum(dim=-2).to(torch.float32)
    all_valid_have_far_col = bool(((~m1d) | (col_cnt_far > 0)).all().item())
    if all_valid_have_far_col:
        col_num = torch.where(far_mask, x1, 0.0).sum(dim=-2)
        col_den = col_cnt_far.clamp(min=1.0)
    else:
        use_far_col = col_cnt_far > 0
        col_num = torch.where(use_far_col, torch.where(far_mask, x1, 0.0).sum(dim=-2), x1.sum(dim=-2))
        col_den = torch.where(use_far_col, col_cnt_far, valid2d.sum(dim=-2).to(torch.float32).clamp(min=1.0))
    c = torch.where(m1d, col_num / col_den, 0.0)

    far_r = torch.where(far_mask, x1 - c.unsqueeze(-2), 0.0)
    far_amax = far_r.abs().amax(dim=(-2, -1))
    return r.contiguous(), c.contiguous(), far_amax.contiguous()


def _epilogue_qmax(epilogue_bits: int) -> float:
    if epilogue_bits == 0:
        return 0.0
    if epilogue_bits == 4:
        return INT4_QMAX
    if epilogue_bits == 8:
        return INT8_QMAX
    raise ValueError(f"unsupported epilogue_bits={epilogue_bits}; expected 0, 4, or 8")


def _quantize_int_1x16_torch(rem: torch.Tensor, *, qmax: float) -> torch.Tensor:
    """Exact 1x16 symmetric INT4/INT8 ([-qmax, qmax] + FP16 scale) on far-field residual ``rem[..., N]``."""
    orig_k = int(rem.shape[-1])
    pad_k = (16 - (orig_k % 16)) % 16
    rf = rem.to(torch.float32)
    if pad_k:
        rf = torch.nn.functional.pad(rf, (0, pad_k))
    nb = rf.shape[-1] // 16
    rb = rf.reshape(*rf.shape[:-1], nb, 16)
    amax = rb.abs().amax(dim=-1)
    s_f16 = (amax / qmax).clamp(min=SCALE_FLOOR_LO, max=FP16_MAX).to(torch.float16).to(torch.float32)
    safe_s = torch.where(s_f16 > 0.0, s_f16, torch.ones_like(s_f16))
    q = torch.where(
        (amax > 0.0).unsqueeze(-1),
        torch.round(rb / safe_s.unsqueeze(-1)).clamp(-qmax, qmax),
        torch.zeros_like(rb),
    )
    dq = (q * s_f16.unsqueeze(-1)).reshape(*rf.shape[:-1], nb * 16)
    return dq[..., :orig_k] if pad_k else dq


def _polymer_46_pack_torch(
    x_cnn: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    far_amax: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
    epilogue_bits: int,
    strip_rc: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact PyTorch reference for polymer ``L + B(W) + 4/6 NVFP4`` (+ optional 1x16 INT4/INT8 epilogue)."""
    qmax = _epilogue_qmax(epilogue_bits)
    n = int(x_cnn.shape[-1])
    xf = x_cnn.to(torch.float32)
    valid2d = m1d[:, None] & m1d[None, :]
    band_mask, far_mask = gate84._band_and_far_masks(n, m1d, band_w)

    rc = r.unsqueeze(-1) + c.unsqueeze(-2)
    e = torch.where(valid2d, xf - rc, torch.zeros_like(xf))
    band_d = torch.where(band_mask, e, torch.zeros_like(e))
    far_r = torch.where(far_mask, e, torch.zeros_like(e))

    far_q, _ = gate84.quantize_dequant_nvfp4(far_r, global_amax=far_amax, four_over_six=True, rht16=None)
    far_q = torch.where(far_mask, far_q, torch.zeros_like(far_q))

    if strip_rc:
        fwd_f = torch.where(band_mask, band_d.to(torch.bfloat16).to(torch.float32), far_q)
    else:
        fwd_f = torch.where(band_mask, xf, torch.where(far_mask, rc + far_q, torch.zeros_like(xf)))
    fwd_bf16 = torch.where(valid2d, fwd_f, torch.zeros_like(fwd_f)).to(torch.bfloat16)

    if epilogue_bits == 0:
        return fwd_bf16, None

    far_rem = torch.where(far_mask, far_r - far_q, torch.zeros_like(far_r))
    far_lo = torch.where(far_mask, _quantize_int_1x16_torch(far_rem, qmax=qmax), torch.zeros_like(far_rem))
    if strip_rc:
        comp_f = torch.where(band_mask, band_d.to(torch.bfloat16).to(torch.float32), far_q + far_lo)
    else:
        comp_f = torch.where(band_mask, xf, torch.where(far_mask, rc + far_q + far_lo, torch.zeros_like(xf)))
    comp_fp32 = torch.where(valid2d, comp_f, torch.zeros_like(comp_f)).to(torch.float32)
    return fwd_bf16, comp_fp32


if _HAS_TRITON:

    @triton.jit
    def _t_round_even_sym(x, QMAX: tl.constexpr):
        ax = tl.abs(x)
        f = tl.floor(ax)
        frac = ax - f
        is_odd = (f.to(tl.int32) & 1) != 0
        r = tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)
        r = tl.minimum(r, QMAX)
        return tl.where(x < 0.0, -r, r)

    @triton.jit
    def _t_quantize_e2m1(x):
        ax = tl.minimum(tl.abs(x), 6.0)
        q = tl.zeros_like(ax)
        q = tl.where(ax > 0.25, 0.5, q)
        q = tl.where(ax >= 0.75, 1.0, q)
        q = tl.where(ax > 1.25, 1.5, q)
        q = tl.where(ax >= 1.75, 2.0, q)
        q = tl.where(ax > 2.50, 3.0, q)
        q = tl.where(ax >= 3.50, 4.0, q)
        q = tl.where(ax > 5.00, 6.0, q)
        return tl.where(x < 0.0, -q, q)

    @triton.jit
    def _polymer_46_pack_triton_kernel(
        X_ptr,
        R_ptr,
        C_ptr,
        ALPHA_ptr,
        M1D_ptr,
        OUT_FWD_ptr,
        OUT_COMP_ptr,
        N,
        BAND_W: tl.constexpr,
        COMPUTE_COMP: tl.constexpr,
        EPILOGUE_QMAX: tl.constexpr,
        STRIP_RC: tl.constexpr,
    ):
        """Fused 0-SMEM 1-pass kernel: 4 groups of 16 elements (64 cols) per program."""
        row_id = tl.program_id(0)  # c_idx * N + i_idx
        blk_id = tl.program_id(1)  # k-block of 64 (4 x 16)
        c_idx = row_id // N
        i_idx = row_id - c_idx * N

        k_offs = blk_id * 64 + tl.arange(0, 64)
        k_offs_64 = k_offs.to(tl.int64)
        k_in = k_offs < N

        mi = tl.load(M1D_ptr + i_idx) != 0
        mk = tl.load(M1D_ptr + k_offs_64, mask=k_in, other=0) != 0
        valid = mi & mk & k_in

        dist = tl.abs(i_idx - k_offs)
        is_band = valid & (dist <= BAND_W)
        is_far = valid & (dist > BAND_W)

        row_base = row_id.to(tl.int64) * N
        x_val = tl.load(X_ptr + row_base + k_offs_64, mask=k_in, other=0.0).to(tl.float32)
        r_val = tl.load(R_ptr + row_id.to(tl.int64)).to(tl.float32)
        c_val = tl.load(C_ptr + c_idx.to(tl.int64) * N + k_offs_64, mask=k_in, other=0.0).to(tl.float32)
        alpha = tl.load(ALPHA_ptr + c_idx.to(tl.int64)).to(tl.float32)

        rc_val = r_val + c_val
        e_val = tl.where(valid, x_val - rc_val, 0.0)
        far_val = tl.where(is_far, e_val, 0.0)

        # Reshape 64 -> (4, 16) for exact 1x16 NVFP4 + Four Over Six in registers.
        fb = tl.reshape(far_val, (4, 16))
        b_max = tl.max(tl.abs(fb), axis=1)  # [4]
        alpha_v = tl.full((4,), 1.0, tl.float32) * alpha
        alpha_pos = alpha_v > 0.0
        safe_alpha = tl.where(alpha_pos, alpha_v, 1.0)

        s6_raw = tl.where(alpha_pos, tl.div_rn(b_max, tl.full((4,), 6.0, tl.float32) * safe_alpha), 0.0)
        s6_fp8 = tl.minimum(tl.maximum(s6_raw, 0.0), 448.0).to(tl.float8e4nv).to(tl.float32)
        eff6 = alpha_v * s6_fp8
        safe_eff6 = tl.where(eff6 > 0.0, eff6, 1.0)
        q6 = tl.where((eff6 > 0.0)[:, None], _t_quantize_e2m1(tl.div_rn(fb, safe_eff6[:, None])), 0.0)
        dq6 = q6 * eff6[:, None]

        s4_raw = tl.where(alpha_pos, tl.div_rn(b_max, tl.full((4,), 4.0, tl.float32) * safe_alpha), 0.0)
        s4_fp8 = tl.minimum(tl.maximum(s4_raw, 0.0), 448.0).to(tl.float8e4nv).to(tl.float32)
        eff4 = alpha_v * s4_fp8
        safe_eff4 = tl.where(eff4 > 0.0, eff4, 1.0)
        q4 = tl.where((eff4 > 0.0)[:, None], _t_quantize_e2m1(tl.div_rn(fb, safe_eff4[:, None])), 0.0)
        dq4 = q4 * eff4[:, None]

        d6 = fb - dq6
        d4 = fb - dq4
        mse6 = tl.sum(d6 * d6, axis=1)
        mse4 = tl.sum(d4 * d4, axis=1)
        dq_b = tl.where((mse4 < mse6)[:, None], dq4, dq6)
        far_q = tl.where(is_far, tl.reshape(dq_b, (64,)), 0.0)

        if STRIP_RC:
            band_bf = tl.where(is_band, e_val, 0.0).to(tl.bfloat16).to(tl.float32)
            fwd_out = tl.where(is_band, band_bf, far_q)
        else:
            fwd_out = tl.where(is_band, x_val, tl.where(is_far, rc_val + far_q, 0.0))
        tl.store(OUT_FWD_ptr + row_base + k_offs_64, fwd_out.to(tl.bfloat16), mask=k_in)

        if COMPUTE_COMP:
            rem = tl.where(is_far, far_val - far_q, 0.0)
            rb = tl.reshape(rem, (4, 16))
            r_amax = tl.max(tl.abs(rb), axis=1)
            s_lo = (
                tl.minimum(tl.maximum(tl.div_rn(r_amax, tl.full((4,), EPILOGUE_QMAX, tl.float32)), 1e-7), 65504.0)
                .to(tl.float16)
                .to(tl.float32)
            )
            safe_slo = tl.where(s_lo > 0.0, s_lo, 1.0)
            q_lo = tl.where(
                (r_amax > 0.0)[:, None], _t_round_even_sym(tl.div_rn(rb, safe_slo[:, None]), EPILOGUE_QMAX), 0.0
            )
            far_lo = tl.where(is_far, tl.reshape(q_lo * s_lo[:, None], (64,)), 0.0)
            if STRIP_RC:
                band_bf2 = tl.where(is_band, e_val, 0.0).to(tl.bfloat16).to(tl.float32)
                comp_out = tl.where(is_band, band_bf2, far_q + far_lo)
            else:
                comp_out = tl.where(is_band, x_val, tl.where(is_far, rc_val + far_q + far_lo, 0.0))
            tl.store(OUT_COMP_ptr + row_base + k_offs_64, comp_out.to(tl.float32), mask=k_in)


def polymer_46_pack(
    x_cnn: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    far_amax: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
    epilogue_bits: int = 0,
    strip_rc: bool,
    use_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dispatch polymer ``L + B(W) + 4/6 NVFP4`` pack to Triton (CUDA) or exact PyTorch reference."""
    qmax = _epilogue_qmax(epilogue_bits)
    compute_comp = epilogue_bits > 0
    if not use_triton:
        return _polymer_46_pack_torch(
            x_cnn, r, c, far_amax, m1d, band_w=band_w, epilogue_bits=epilogue_bits, strip_rc=strip_rc
        )
    if not (_HAS_TRITON and x_cnn.is_cuda):
        raise RuntimeError(f"Triton polymer_46_pack requested without CUDA+Triton (device={x_cnn.device})")
    cc, n, _ = x_cnn.shape
    x_in = x_cnn.to(torch.float32).contiguous()
    alpha = (far_amax.to(torch.float32) / (gate84.E2M1_MAX * gate84.UE4M3_MAX)).contiguous()
    m1d_u8 = m1d.to(torch.uint8).contiguous()
    out_fwd = torch.empty((cc, n, n), device=x_cnn.device, dtype=torch.bfloat16)
    out_comp = torch.empty((cc, n, n), device=x_cnn.device, dtype=torch.float32) if compute_comp else out_fwd
    grid = (cc * n, (n + 63) // 64)
    _polymer_46_pack_triton_kernel[grid](
        x_in,
        r.contiguous(),
        c.contiguous(),
        alpha,
        m1d_u8,
        out_fwd,
        out_comp,
        N=n,
        BAND_W=int(band_w),
        COMPUTE_COMP=bool(compute_comp),
        EPILOGUE_QMAX=float(qmax if compute_comp else INT4_QMAX),
        STRIP_RC=bool(strip_rc),
        num_warps=2,
    )
    return out_fwd, (out_comp if compute_comp else None)


# ------------------------------------------------------------------ Persistent Polymer 4-Bit State Manager


class _PolymerPairStateManager:
    """Emulates persistent ``L + B(W) + 4/6 NVFP4`` pair state (GPU-only or + 4-bit INT4 epilogue).

    Caches the exact forward-read (``z_fwd_nnc``) and optional compensated (``z_comp_nnc``) tensors
    at each ``integrate_delta`` writeback so repeated forward reads copy directly in 1 HBM pass.
    """

    def __init__(
        self,
        pair_nnc: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        band_w: int,
        epilogue_bits: int,
        use_triton: bool,
        c_chunk: int = 16,
    ) -> None:
        _epilogue_qmax(epilogue_bits)
        self.n, _, self.c = (int(s) for s in pair_nnc.shape)
        self.device = pair_nnc.device
        self.band_w = int(band_w)
        self.epilogue_bits = int(epilogue_bits)
        self.epilogue_residual = self.epilogue_bits > 0
        self.use_triton = bool(use_triton and pair_nnc.is_cuda)
        self.c_chunk = int(c_chunk)
        self.m1d = self._extract_m1d(pair_mask)
        self.valid2d = self.m1d[:, None] & self.m1d[None, :]
        _, self.far_mask = gate84._band_and_far_masks(self.n, self.m1d, self.band_w)
        self.z_fwd_nnc = torch.empty((self.n, self.n, self.c), device=self.device, dtype=torch.bfloat16)
        self.z_comp_nnc: torch.Tensor | None = (
            torch.empty((self.n, self.n, self.c), device=self.device, dtype=torch.float32)
            if self.epilogue_residual
            else None
        )
        self._pack_from_nnc(pair_nnc)

    def _extract_m1d(self, pair_mask: torch.Tensor | None) -> torch.Tensor:
        if pair_mask is None:
            return torch.ones((self.n,), device=self.device, dtype=torch.bool)
        return gate84._valid_1d_mask(pair_mask.to(device=self.device))

    def close(self) -> None:
        self.z_fwd_nnc = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
        self.z_comp_nnc = None

    def _pack_from_nnc(self, src_nnc: torch.Tensor) -> None:
        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            xc = src_nnc[:, :, c0:c1].permute(2, 0, 1).contiguous()
            r, col, far_amax = _compute_rc_and_far_amax(
                xc, self.m1d, band_w=self.band_w, valid2d=self.valid2d, far_mask=self.far_mask
            )
            fwd_c, comp_c = polymer_46_pack(
                xc,
                r,
                col,
                far_amax,
                self.m1d,
                band_w=self.band_w,
                epilogue_bits=self.epilogue_bits,
                strip_rc=False,
                use_triton=self.use_triton,
            )
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_c.permute(1, 2, 0))
            if self.z_comp_nnc is not None and comp_c is not None:
                self.z_comp_nnc[:, :, c0:c1].copy_(comp_c.permute(1, 2, 0))

    def reconstruct_fwd_into(self, dst_nnc: torch.Tensor) -> torch.Tensor:
        dst_nnc.copy_(self.z_fwd_nnc.to(dst_nnc.dtype))
        return dst_nnc

    def reconstruct_comp_into(self, dst_nnc: torch.Tensor) -> torch.Tensor:
        src = self.z_comp_nnc if self.z_comp_nnc is not None else self.z_fwd_nnc
        dst_nnc.copy_(src.to(dst_nnc.dtype))
        return dst_nnc

    def integrate_delta(self, delta_nnc: torch.Tensor) -> None:
        """Writeback ``Z <- Z_base + delta`` (GPU-only 4b for Arm 1; 4b+4b compensated for Arm 2)."""
        base = self.z_comp_nnc if self.z_comp_nnc is not None else self.z_fwd_nnc
        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            xc = (
                base[:, :, c0:c1].to(torch.float32) + delta_nnc[:, :, c0:c1].to(torch.float32)
            ).permute(2, 0, 1).contiguous()
            r, col, far_amax = _compute_rc_and_far_amax(
                xc, self.m1d, band_w=self.band_w, valid2d=self.valid2d, far_mask=self.far_mask
            )
            fwd_c, comp_c = polymer_46_pack(
                xc,
                r,
                col,
                far_amax,
                self.m1d,
                band_w=self.band_w,
                epilogue_bits=self.epilogue_bits,
                strip_rc=False,
                use_triton=self.use_triton,
            )
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_c.permute(1, 2, 0))
            if self.z_comp_nnc is not None and comp_c is not None:
                self.z_comp_nnc[:, :, c0:c1].copy_(comp_c.permute(1, 2, 0))


# ------------------------------------------------------------------ Fast Exact 1-BMM Polymer NVFP4 TriMul


@torch.no_grad()
def polymer_nvfp4_trimul_delta(
    act_nnc: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    fast_variance: bool,
    band_w: int,
    use_triton: bool,
    c_chunk: int = 16,
    row_chunk: int = 256,
) -> torch.Tensor:
    """Exact bilinear ``L + B(W) + 4/6 NVFP4`` TriMul update ``[N, N, C]`` using 1 BF16 BMM per chunk.

    Algebraic identity: because ``D_bf16`` (``|i-k|<=W``) and ``A_far_q`` (``|i-k|>W``) are disjoint,
    ``(D_A + A_far_q)(D_B + B_far_q)^T == A_far_q B_far_q^T + D_A B_far_q^T + A_far_q D_B^T + D_A D_B^T``,
    which executes in one fast Tensor Core ``bmm`` plus the exact ``O(N^2)`` rank-5 FP32 epilogue.
    """
    n, _, c_tot = act_nnc.shape
    m1d = gate84._valid_1d_mask(pair_mask)
    m_f = m1d.to(torch.float32)
    m_count = float(m_f.sum().item())
    valid2d = m1d[:, None] & m1d[None, :]
    _, far_mask = gate84._band_and_far_masks(n, m1d, band_w)

    a_cnn, b_cnn = gate84.project_trimul_operands(
        act_nnc, pair_mask, w, outgoing=outgoing, fast_variance=fast_variance, row_chunk=row_chunk
    )
    o_nnc = torch.empty((n, n, c_tot), device=act_nnc.device, dtype=torch.bfloat16)

    for c0 in range(0, c_tot, c_chunk):
        c1 = min(c0 + c_chunk, c_tot)
        ac = a_cnn[c0:c1]
        bc = b_cnn[c0:c1]

        r_a, c_a, amax_a = _compute_rc_and_far_amax(ac, m1d, band_w=band_w, valid2d=valid2d, far_mask=far_mask)
        r_b, c_b, amax_b = _compute_rc_and_far_amax(bc, m1d, band_w=band_w, valid2d=valid2d, far_mask=far_mask)

        # Strip (r, c) -> E_eff = D_bf16(|i-k|<=W) + Q_46_nvfp4(far) directly in BF16.
        ea_eff, _ = polymer_46_pack(
            ac, r_a, c_a, amax_a, m1d, band_w=band_w, epilogue_bits=0, strip_rc=True, use_triton=use_triton
        )
        eb_eff, _ = polymer_46_pack(
            bc, r_b, c_b, amax_b, m1d, band_w=band_w, epilogue_bits=0, strip_rc=True, use_triton=use_triton
        )

        # Single fast Tensor Core BMM for far-field NVFP4 + banded BF16 cross-terms.
        oc = torch.bmm(ea_eff, eb_eff.transpose(-1, -2)).to(torch.float32)

        # Exact O(N^2) rank-5 FP32 epilogue using exact centered E_a = A - L_A, E_b = B - L_B.
        ea_exact = torch.where(valid2d, ac.to(torch.float32) - r_a.unsqueeze(-1) - c_a.unsqueeze(-2), 0.0)
        eb_exact = torch.where(valid2d, bc.to(torch.float32) - r_b.unsqueeze(-1) - c_b.unsqueeze(-2), 0.0)
        s_a = torch.einsum("cik,k->ci", ea_exact, m_f)
        s_b = torch.einsum("cjk,k->cj", eb_exact, m_f)
        mc_b = torch.einsum("k,ck->c", m_f, c_b)
        mc_a = torch.einsum("k,ck->c", m_f, c_a)
        u = torch.einsum("cik,ck->ci", ea_exact, c_b) + mc_b.unsqueeze(-1) * r_a
        v = torch.einsum("cjk,ck->cj", eb_exact, c_a) + mc_a.unsqueeze(-1) * r_b
        gamma = (c_a * c_b).sum(dim=-1)

        epilogue = (
            m_count * (r_a.unsqueeze(-1) * r_b.unsqueeze(-2))
            + s_a.unsqueeze(-1) * r_b.unsqueeze(-2)
            + r_a.unsqueeze(-1) * s_b.unsqueeze(-2)
            + u.unsqueeze(-1) * m_f.view(1, 1, -1)
            + m_f.view(1, -1, 1) * v.unsqueeze(-2)
            + gamma.view(-1, 1, 1) * (m_f.view(1, -1, 1) * m_f.view(1, 1, -1))
        )
        oc = torch.where(valid2d, oc + epilogue, torch.zeros_like(oc))
        o_nnc[:, :, c0:c1].copy_(oc.permute(1, 2, 0).to(torch.bfloat16))
        del ea_eff, eb_eff, ea_exact, eb_exact, oc, epilogue

    del a_cnn, b_cnn

    # Stage 3: center_norm -> W_out * sigmoid(x @ W_gating) in row bands.
    delta_out = torch.empty((n, n, c_tot), device=act_nnc.device, dtype=act_nnc.dtype)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        x_band = layer_norm(act_nnc[r0:r1], w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        cn = layer_norm(o_nnc[r0:r1], w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(cn, w.w_output) * torch.sigmoid(linear(x_band, w.w_gating))
        delta_out[r0:r1] = upd.to(act_nnc.dtype)
    del o_nnc
    return delta_out


# ------------------------------------------------------------------ Patched Trunk Context Manager


@contextlib.contextmanager
def patch_gate85_trunk(
    arm: Gate85Arm | str,
    *,
    counts: dict[str, int],
    c_chunk: int = 16,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` for Gate 85 polymer 4-bit L3 evaluation."""
    arm_obj = GATE85_ARM_MAP[arm] if isinstance(arm, str) else arm
    orig_pf_stack = trunk_gpu.pairformer_stack

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy: FastPolicy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        if arm_obj.is_ctrl:
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            counts["ctrl_blocks"] = counts.get("ctrl_blocks", 0) + len(blocks)
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        )
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"
        use_triton = bool(pair_buf.is_cuda and _HAS_TRITON)
        ta_conv = conventions.triangle_attention()
        fv = bool(conventions.triangle_multiplication_fast_variance)

        mgr = _PolymerPairStateManager(
            pair_buf,
            pair_mask,
            band_w=arm_obj.band_w,
            epilogue_bits=arm_obj.epilogue_bits,
            use_triton=use_triton,
            c_chunk=c_chunk,
        )
        counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
        try:
            for w in blocks:
                # 1. TriMulOut
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = polymer_nvfp4_trimul_delta(
                    pair_buf, pair_mask, w.pair.triangle_multiplication_outgoing,
                    outgoing=True, fast_variance=fv, band_w=arm_obj.effective_trimul_band_w,
                    use_triton=use_triton, c_chunk=c_chunk,
                )
                counts["trimul_polymer_46_calls"] = counts.get("trimul_polymer_46_calls", 0) + 1
                mgr.integrate_delta(delta)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 2. TriMulIn
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = polymer_nvfp4_trimul_delta(
                    pair_buf, pair_mask, w.pair.triangle_multiplication_incoming,
                    outgoing=False, fast_variance=fv, band_w=arm_obj.effective_trimul_band_w,
                    use_triton=use_triton, c_chunk=c_chunk,
                )
                counts["trimul_polymer_46_calls"] = counts.get("trimul_polymer_46_calls", 0) + 1
                mgr.integrate_delta(delta)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 3. TriAttnStart
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
                    pair_buf, pair_mask, w.pair.triangle_attention_starting,
                    transpose=False, band_rows=policy.band_rows, backend=eff_backend, residual=False, **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                mgr.integrate_delta(delta)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 4. TriAttnEnd
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
                    pair_buf, pair_mask, w.pair.triangle_attention_ending,
                    transpose=True, band_rows=policy.band_rows, backend=eff_backend, residual=False, **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                mgr.integrate_delta(delta)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 5. PairTransition
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79._pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                counts["pair_transition_calls"] = counts.get("pair_transition_calls", 0) + 1
                mgr.integrate_delta(delta)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 6. Single track
                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf)
                    counts["single_track_calls"] = counts.get("single_track_calls", 0) + 1
                    single_buf = gate79._run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )

            mgr.reconstruct_comp_into(pair_buf)
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf
        finally:
            mgr.close()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


# ------------------------------------------------------------------ Diagnosis Classifier


def diagnose_gate85_polymer_l3(agg: Mapping[str, Any]) -> dict[str, Any]:
    """Classify Gate 85 Level-3 outcome (pure GPU 4-bit vs epilogue residual offload vs kill)."""
    pmv = agg.get("paired_median_verdict") or {}
    summaries = pmv.get("arm_summaries") or {}

    def _status(arm_name: str) -> bool | None:
        entry = summaries.get(arm_name)
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("cells_total", 0)) == 0 or int(entry.get("cells_present", 0)) < int(entry.get("cells_total", 0)):
            return None
        return bool(entry.get("passes_all_cells", False))

    gpu_only = _status("polymer_4b_gpu_only_w16")
    epilogue_i4 = _status("polymer_4b_epilogue_w16")
    epilogue_i8_tmrc = _status("polymer_4b_epilogue_i8_z16_tmrc")
    epilogue_i8_tmw0 = _status("polymer_4b_epilogue_i8_z16_tmw0")
    epilogue_i8 = _status("polymer_4b_epilogue_i8_w16")
    arm_pass = {
        "polymer_4b_gpu_only_w16": gpu_only,
        "polymer_4b_epilogue_w16": epilogue_i4,
        "polymer_4b_epilogue_i8_z16_tmrc": epilogue_i8_tmrc,
        "polymer_4b_epilogue_i8_z16_tmw0": epilogue_i8_tmw0,
        "polymer_4b_epilogue_i8_w16": epilogue_i8,
    }

    if gpu_only is True:
        diagnosis = "GO_PURE_GPU_4B_NO_OFFLOAD"
        go = True
        winner = "polymer_4b_gpu_only_w16"
        reason = "Pure GPU 4-bit L+B(W=16)+4/6 passes all cells with zero host residual offload"
    elif epilogue_i4 is True:
        diagnosis = "GO_POLYMER_4B_EPILOGUE_OFFLOAD"
        go = True
        winner = "polymer_4b_epilogue_w16"
        reason = (
            "Zero-H2D 4-bit GPU forward read + async 4-bit epilogue residual passes all cells"
            + (" while pure GPU-only 4-bit drifts over 2,640 sublayers" if gpu_only is False else "")
        )
    elif epilogue_i8_tmrc is True:
        diagnosis = "GO_POLYMER_4B_DECOUPLED_TMRC"
        go = True
        winner = "polymer_4b_epilogue_i8_z16_tmrc"
        reason = "Decoupled Z(W=16 + INT8 epilogue) + TriMul(L+4/6 W=-1) + TriAttn(FP8) passes all cells"
    elif epilogue_i8_tmw0 is True:
        diagnosis = "GO_POLYMER_4B_DECOUPLED_TMW0"
        go = True
        winner = "polymer_4b_epilogue_i8_z16_tmw0"
        reason = "Decoupled Z(W=16 + INT8 epilogue) + TriMul(W=0 diag + 4/6) + TriAttn(FP8) passes all cells"
    elif epilogue_i8 is True:
        diagnosis = "GO_POLYMER_4B_EPILOGUE_I8_OFFLOAD"
        go = True
        winner = "polymer_4b_epilogue_i8_w16"
        reason = "Zero-H2D 4-bit GPU forward read + async 8-bit CPU epilogue residual (12b accum) passes all cells"
    elif any(v is False for v in arm_pass.values()):
        diagnosis = "KILL_POLYMER_4B_L3"
        go = False
        winner = None
        reason = f"Polymer 4-bit failed at least one strict L3 cell: {arm_pass}"
    else:
        diagnosis = "INCOMPLETE"
        go = False
        winner = None
        reason = f"Missing L3 evaluation cells: {arm_pass}"

    return {
        "gate": "gate85_polymer_4bit_l3",
        "diagnosis": diagnosis,
        "go": go,
        "winner": winner,
        "arm_pass": arm_pass,
        "reason": reason,
    }


# ------------------------------------------------------------------ Stage: fold (Worker + Driver)


def _verify_triton_parity_on_cuda(device: torch.device) -> None:
    """Fast (<5 ms) fail-fast check proving Triton 4/6 polymer pack matches exact PyTorch on GPU."""
    gen = torch.Generator(device="cpu").manual_seed(8509)
    for n, n_valid in ((37, 31), (64, 64)):
        x = (torch.randn((2, n, n), generator=gen) * 5.0).to(device=device, dtype=torch.bfloat16)
        m1d = torch.zeros((n,), device=device, dtype=torch.bool)
        m1d[:n_valid] = True
        for bw in (-1, 0, 8):
            r, c, far_amax = _compute_rc_and_far_amax(x, m1d, band_w=bw)
            combos = ((0, True),) if bw < 8 else ((0, False), (4, False), (8, False), (0, True))
            for epi_bits, strip in combos:
                f_ref, c_ref = polymer_46_pack(
                    x, r, c, far_amax, m1d, band_w=bw, epilogue_bits=epi_bits, strip_rc=strip, use_triton=False
                )
                f_tri, c_tri = polymer_46_pack(
                    x, r, c, far_amax, m1d, band_w=bw, epilogue_bits=epi_bits, strip_rc=strip, use_triton=True
                )
                err_f = float((f_ref.float() - f_tri.float()).abs().max().item())
                if err_f > 0.05:
                    raise RuntimeError(
                        f"Triton polymer_46_pack fwd mismatch on n={n} bw={bw} epi={epi_bits} strip={strip}: max={err_f}"
                    )
                if epi_bits > 0 and c_ref is not None and c_tri is not None:
                    err_c = float((c_ref.float() - c_tri.float()).abs().max().item())
                    if err_c > 0.02:
                        raise RuntimeError(
                            f"Triton polymer_46_pack comp mismatch on n={n} bw={bw} epi={epi_bits}: max={err_c}"
                        )


def run_worker_fold(args: argparse.Namespace) -> int:
    arm_obj = GATE85_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    gate80.validate_models((model_name,))
    dir_arm = _dir_arm_label(arm_obj.name)
    args.model = model_name
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    sig: dict[str, Any] = {
        "gate": "gate85_polymer_4bit_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "band_w": arm_obj.band_w,
        "epilogue_residual": arm_obj.epilogue_residual,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
    }
    if arm_obj.epilogue_bits > 0:
        sig["epilogue_bits"] = int(arm_obj.epilogue_bits)
        sig["comp_dtype"] = "fp32"
    if arm_obj.trimul_band_w is not None:
        sig["trimul_band_w"] = int(arm_obj.effective_trimul_band_w)
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate85-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate85_arm": arm_obj.name,
        "gate85_band_w": arm_obj.band_w,
        "gate85_trimul_band_w": arm_obj.effective_trimul_band_w,
        "gate85_epilogue_residual": arm_obj.epilogue_residual,
        "gate85_epilogue_bits": arm_obj.epilogue_bits,
        "emulated_precision_only": True,
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": gpu_name,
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
        if device.type == "cuda" and _HAS_TRITON and not arm_obj.is_ctrl:
            _verify_triton_parity_on_cuda(device)

        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        counts: dict[str, int] = {}
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate85_trunk(arm_obj, counts=counts, c_chunk=int(args.c_chunk)):
            out = gate79._run_fold_forward(
                model_name,
                params,
                config,
                batch,
                args,
                recycles=int(args.recycles),
                steps=int(args.steps),
                samples=int(args.samples),
                tracker=tracker,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 85 L3 forward")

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
        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate85_call_counts": counts,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "config_signature": sig, "record_path": str(record_path)},
        )
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(
            record_path,
            {**base_record, "status": status, "failure_class": fclass, "first_error_line": fline, "coords_finite": False},
        )
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": status, "failure_class": fclass, "first_error_line": fline, "config_signature": sig},
        )
        print(f"GATE85_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage fold")
    folds_dir = args.out / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ran: list[dict[str, Any]] = []
    skipped: list[str] = []

    for seed in seeds:
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for case in cases:
                bpath = case.batch_for(model_name)
                if bpath is None or not bpath.is_file():
                    skipped.append(f"{model_name}/{case.name}")
                    continue
                for arm_name in arms:
                    dir_arm = _dir_arm_label(arm_name)
                    cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(seed)}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--worker-model", model_name,
                        "--worker-arm", arm_name,
                        "--seed", str(int(seed)),
                        "--worker-case", case.name,
                        "--worker-pdb-id", case.pdb_id or "",
                        "--worker-tokens", str(case.tokens),
                        "--worker-batch", str(bpath),
                        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                        "--worker-cell-dir", str(cell_dir),
                        "--recycles", str(wl["recycles"]),
                        "--steps", str(wl["steps"]),
                        "--samples", str(wl["samples"]),
                        "--band-rows", str(args.band_rows),
                        "--trimul-band", str(args.trimul_band),
                        "--c-chunk", str(args.c_chunk),
                        "--device", str(args.device),
                        "--backend", str(args.backend),
                        "--out", str(args.out),
                    ]
                    if args.weights is not None:
                        cmd.extend(["--weights", str(args.weights)])
                    if args.resume:
                        cmd.append("--resume")
                    timeout_s = None if int(args.cell_timeout_s) <= 0 else float(args.cell_timeout_s)
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
                        rc = int(proc.returncode)
                        out_txt, err_txt = proc.stdout or "", proc.stderr or ""
                    except subprocess.TimeoutExpired as exc:
                        rc = 124
                        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                        fclass, fline = bench_driver.classify_failure(exc, timed_out=True)
                        cell_dir.mkdir(parents=True, exist_ok=True)
                        bench_driver._write_json_atomic(
                            cell_dir / "status.json",
                            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "timeout", "failure_class": fclass, "first_error_line": fline},
                        )
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
                    (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
                    print(f"[gate85-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
                    ran.append(
                        {"model": model_name, "arm": arm_name, "dir_arm": dir_arm, "case": case.name, "seed": int(seed), "returncode": rc, "cell_dir": str(cell_dir)}
                    )

    manifest = {
        "gate": "gate85",
        "stage": "fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out / "gate85_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage score")
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (args.out / "l3_folds")
    ctrl_folds_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else None
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")

    args.out.mkdir(parents=True, exist_ok=True)
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(_dir_arm_label(a) for a in score_arms))
    stage_root = args.out / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_folds_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )

    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=list(models),
        arms=dir_arms,
        cases=cases,
        seeds=tuple(int(s) for s in seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate85_arm", rec.get("gate79_arm", row.get("arm")))
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    diag = diagnose_gate85_polymer_l3(agg)
    doc = {
        **agg,
        "gate85_diagnosis": diag,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_folds_dir": None if ctrl_folds_dir is None else str(ctrl_folds_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out / "gate85_polymer_l3_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    report += (
        f"\n## Gate 85 Polymer 4-Bit L3 Diagnosis\n\n"
        f"- Verdict: **{diag['diagnosis']}** (`go={diag['go']}`, winner=`{diag['winner']}`)\n"
        f"- Arm pass map: `{diag['arm_pass']}`\n"
        f"- Reason: {diag['reason']}\n"
    )
    (args.out / "gate85_polymer_l3_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check


def run_stage_check(device_str: str = "cpu") -> dict[str, Any]:
    """Verify fast 1-BMM polymer TriMul parity vs Gate 84, epilogue residual accuracy, and diagnosis."""
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(8501)
    n, n_valid, c = 24, 19, 128
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32).to(device)
    m1d_d = m1d.to(device)

    # 1. Verify epilogue residual strictly reduces 20-step small-delta accumulation error vs GPU-only 4b.
    idx = torch.arange(n, device=device)
    dist = (idx[:, None] - idx[None, :]).abs()
    z0 = (torch.randn((n, n, c), generator=gen) * 0.5 + torch.randn((1, 1, c), generator=gen) * 5.0).to(device)
    z0 = torch.where((dist <= 2).unsqueeze(-1), z0 + 25.0, z0)
    z0 = (z0 * pm.unsqueeze(-1)).to(torch.bfloat16)

    use_tri = bool(device.type == "cuda" and _HAS_TRITON)
    mgr_gpu = _PolymerPairStateManager(z0, pm, band_w=4, epilogue_bits=0, use_triton=use_tri, c_chunk=32)
    mgr_i4 = _PolymerPairStateManager(z0, pm, band_w=4, epilogue_bits=4, use_triton=use_tri, c_chunk=32)
    mgr_i8 = _PolymerPairStateManager(z0, pm, band_w=4, epilogue_bits=8, use_triton=use_tri, c_chunk=32)
    z_ref = z0.to(torch.float32).clone()
    for _ in range(12):
        # Small directional delta triggers swamping in 4-bit GPU-only while INT4/INT8 epilogues track it.
        d = (torch.full((n, n, c), 0.015, device=device) * pm.unsqueeze(-1)).to(torch.bfloat16)
        z_ref = z_ref + d.to(torch.float32)
        mgr_gpu.integrate_delta(d)
        mgr_i4.integrate_delta(d)
        mgr_i8.integrate_delta(d)

    out_gpu = torch.empty((n, n, c), device=device, dtype=torch.float32)
    out_i4 = torch.empty((n, n, c), device=device, dtype=torch.float32)
    out_i8 = torch.empty((n, n, c), device=device, dtype=torch.float32)
    mgr_gpu.reconstruct_comp_into(out_gpu)
    mgr_i4.reconstruct_comp_into(out_i4)
    mgr_i8.reconstruct_comp_into(out_i8)
    valid2d = m1d_d[:, None] & m1d_d[None, :]
    z_ref_norm = z_ref[valid2d].norm().item()
    err_gpu = float((out_gpu[valid2d].float() - z_ref[valid2d]).norm().item() / z_ref_norm)
    err_i4 = float((out_i4[valid2d].float() - z_ref[valid2d]).norm().item() / z_ref_norm)
    err_i8 = float((out_i8[valid2d].float() - z_ref[valid2d]).norm().item() / z_ref_norm)
    mgr_gpu.close()
    mgr_i4.close()
    mgr_i8.close()

    # 2. Verify fast 1-BMM polymer_nvfp4_trimul_delta matches Gate 84 4-BMM contraction closely.
    block = gate80._make_synthetic_pf_block(c_pair=c, c_single=64, heads=4, seed=8503)
    w = block.pair.triangle_multiplication_outgoing
    if device.type == "cuda":
        w = type(w)(**{k: v.to(device) for k, v in w.__dict__.items()})
    delta_fast = polymer_nvfp4_trimul_delta(
        z0, pm, w, outgoing=True, fast_variance=True, band_w=4, use_triton=use_tri, c_chunk=32, row_chunk=16
    )
    a_cnn, b_cnn = gate84.project_trimul_operands(z0, pm, w, outgoing=True, fast_variance=True, row_chunk=16)
    oc_g84, _ = gate84.polymer_bilinear_contract_chunk(
        a_cnn, b_cnn, m1d_d, use_rc=True, band_w=4, quantize_far=True, per_channel=True,
        a_global_amax=1.0, b_global_amax=1.0, four_over_six=True, rht16=None,
    )
    x_ln = layer_norm(z0, w.ln_scale, w.ln_offset, fast_variance=True)
    cn_g84 = layer_norm(oc_g84.movedim(0, -1).to(torch.bfloat16), w.center_scale, w.center_offset, fast_variance=True)
    delta_g84 = (linear(cn_g84, w.w_output) * torch.sigmoid(linear(x_ln, w.w_gating))).to(z0.dtype)
    trimul_rel = float(
        (delta_fast[valid2d].float() - delta_g84[valid2d].float()).norm().item()
        / max(float(delta_g84[valid2d].float().norm().item()), 1e-6)
    )

    # 3. Verify Triton parity if CUDA.
    triton_parity_ok = True
    if use_tri:
        _verify_triton_parity_on_cuda(device)

    # 4. Diagnosis branches.
    def _mock(pmap: dict[str, bool]) -> dict[str, Any]:
        return {
            "paired_median_verdict": {
                "arm_summaries": {k: {"cells_present": 2, "cells_total": 2, "passes_all_cells": v} for k, v in pmap.items()}
            }
        }

    diag_ok = {
        "pure_gpu": diagnose_gate85_polymer_l3({"paired_median_verdict": {"arm_summaries": {"polymer_4b_gpu_only_w16": {"cells_present": 2, "cells_total": 2, "passes_all_cells": True}}}})["diagnosis"] == "GO_PURE_GPU_4B_NO_OFFLOAD",
        "epilogue": diagnose_gate85_polymer_l3(_mock({"polymer_4b_gpu_only_w16": False, "polymer_4b_epilogue_w16": True}))["diagnosis"] == "GO_POLYMER_4B_EPILOGUE_OFFLOAD",
        "epilogue_i8": diagnose_gate85_polymer_l3(_mock({"polymer_4b_gpu_only_w16": False, "polymer_4b_epilogue_w16": False, "polymer_4b_epilogue_i8_w16": True}))["diagnosis"] == "GO_POLYMER_4B_EPILOGUE_I8_OFFLOAD",
        "kill": diagnose_gate85_polymer_l3(_mock({"polymer_4b_gpu_only_w16": False, "polymer_4b_epilogue_w16": False, "polymer_4b_epilogue_i8_w16": False}))["diagnosis"] == "KILL_POLYMER_4B_L3",
    }

    passed = bool(err_i8 < err_i4 < err_gpu and trimul_rel < 0.02 and triton_parity_ok and all(diag_ok.values()))
    return {
        "gate": "gate85_check",
        "passed": passed,
        "drift_12step_gpu_i4_i8": [round(err_gpu, 6), round(err_i4, 6), round(err_i8, 6)],
        "trimul_1bmm_vs_gate84_rel": round(trimul_rel, 6),
        "triton_parity_checked": use_tri,
        "diagnosis_checks": diag_ok,
    }


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-arm", default="polymer_4b_gpu_only_w16")
    p.add_argument("--worker-case", default="4k_10fd")
    p.add_argument("--worker-pdb-id", default="10FD")
    p.add_argument("--worker-tokens", type=int, default=3802)
    p.add_argument("--worker-batch", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-cell-dir", default="")
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--arms", default="polymer_4b_gpu_only_w16,polymer_4b_epilogue_w16")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="cute")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=None)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker_fold(args)
    if args.stage == "check":
        res = run_stage_check(device_str=args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    arms = validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    if args.stage == "fold":
        manifest = run_stage_fold(args, models, case_specs, arms, seeds)
        n_fail = sum(1 for r in manifest["ran"] if r["returncode"] != 0)
        print(
            f"[gate85-fold] complete -> {args.out / 'gate85_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={n_fail}, skipped={len(manifest['skipped_missing_batch'])})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, case_specs, arms, seeds)
    diag = doc["gate85_diagnosis"]
    print(
        f"[gate85-score] complete -> {args.out / 'gate85_polymer_l3_summary.json'} "
        f"(diagnosis={diag['diagnosis']}, go={diag['go']}, winner={diag['winner']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
