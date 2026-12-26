"""Gate 106: Covalent-Graph Epilogue + Bias-LSE Attention Probe, L3 Stacked Gate, and SM120 NCU Bench.

Standalone verification harness outside ``src/`` covering AF3 and Boltz-2 across ``2k_30gd``, ``4k_10fd``,
and ``8k_8vb4`` on H100 (SM90, emulated NVFP4 + FP8) and RTX 5090 (SM120 gb202 for ``--stage ncu_bench``):
  1. ``EpilogueCaptureFeedbackManager`` captures clean BF16 post-update ``Z`` before 4-bit packing so
     ``TriAttn`` projects ``B`` and ``LSE_B`` from epilogue ``Z`` while preserving 100% INT8 D2H conservation.
  2. ``fp8_multipole_triangle_attention`` combines clean-epilogue ``B``/``LSE_B``, ``min_fine_blocks`` clamping,
     ``gate78`` FP8 QKV prequantization, and FP8-E4M3 ``P``-rounding multipole flash attention.
  3. ``UniformInt4LseCache`` quantizes all diffusion ``L`` heads to symmetric INT4 (1x32), stores ``LSE_L``
     at ``b_c=32`` in ``bf16`` or ``fp32``, and routes static top-20% (with optional low-noise 12 A 3D union).
  4. ``solve_knapsack_dp`` solves exact offline per-layer budget allocation against flat 20%/15% baselines.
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
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

try:
    import triton  # noqa: E402
    import triton.language as tl  # noqa: E402
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate85_polymer_4bit_l3_gate as gate85  # noqa: E402
from benchmarks.accuracy import gate88_async_cpu_feedback_l3_gate as gate88  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy import gate94_multipole_attention_l3_gate as gate94  # noqa: E402
from benchmarks.accuracy import gate95_fast_multipole_gate as gate95  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.triangle import TriangleAttentionBands, _align_bias_last_dim, _pad_mask_16  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
SUPPORTED_CASES: tuple[str, ...] = ("2k_30gd", "4k_10fd", "8k_8vb4")
VALID_STAGES: tuple[str, ...] = ("check", "l2_probe", "l3_fold", "score", "ncu_bench")
NCU_KERNELS: tuple[str, ...] = ("bf16_cute", "fp8_cute", "nvfp4_gate91", "biaslse_20")
DEFAULT_CTRL_DIR: Path = Path("/mnt/fuse4_data/tae/measure/runs/gate79_4k_generalization/l3_folds")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
CHECK_A1_BLOCKS: dict[str, tuple[int, ...]] = {"af3": (0, 15, 31, 45), "boltz2": (0, 15, 31, 60)}
CHECK_B_FRACS: tuple[float, ...] = (0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.35, 1.00)
DIFF_PROBE_STEPS: tuple[int, ...] = (10, 160)
EIGHT_K_MIN_FRAC: float = 768.0 / 8256.0
ARM_NAME: str = "g106_stacked"
_USE_CACHED_INT4_BIAS = object()


# ------------------------------------------------------------------ Epilogue Capture Feedback Manager


class EpilogueCaptureFeedbackManager(gate88._AsyncCPUFeedbackStateManager):
    """Extends Gate 88 feedback manager to capture clean pre-pack BF16 ``Z`` before 4-bit packing."""

    def integrate_delta(
        self,
        delta_nnc: torch.Tensor,
        capture_clean_out: torch.Tensor | None = None,
    ) -> None:
        if self.lag == 0:
            pre_rms = self._compute_tile_rms(self.e_cpu_nnc)
            ref_rms = float(pre_rms[self.valid_tile_mask].mean().item()) if self.n_valid_tiles > 0 else 0.0
            sel_mask = gate88._select_tile_mask(
                pre_rms, self.valid_tile_mask,
                select_mode=self.select_mode, select_param=self.select_param, step_rem_rms_mean=ref_rms,
            )
            arrived_pkt = self._extract_packet_and_clear_cpu(sel_mask)
            self.tile_accum_delta = torch.where(sel_mask, torch.zeros_like(self.tile_accum_delta), self.tile_accum_delta)
            h2d_sel_mask: torch.Tensor | None = sel_mask
        else:
            arrived_pkt = self.inflight_queue.popleft()
            h2d_sel_mask = None

        d2h_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        e_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        d_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)

        corr_full: torch.Tensor | None = None
        if arrived_pkt is not None:
            corr_full = torch.zeros((self.n, self.n, self.c), device=self.device, dtype=self.host_dtype)
            self._apply_packet_to_nnc(corr_full, arrived_pkt)

        d2h_sel_mask: torch.Tensor | None = None
        d2h_pixel_mask: torch.Tensor | None = None
        if self.d2h_mode == "top_p":
            p_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
            for c0 in range(0, self.c, self.c_chunk):
                c1 = min(c0 + self.c_chunk, self.c)
                pc = torch.where(self.valid2d.unsqueeze(-1), delta_nnc[:, :, c0:c1].to(torch.float32), 0.0)
                if corr_full is not None:
                    pc = pc + torch.where(self.valid2d.unsqueeze(-1), corr_full[:, :, c0:c1].to(torch.float32), 0.0)
                if self.pad > 0:
                    pc = F.pad(pc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
                p_sq.add_(pc.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))
            p_rms = torch.where(
                self.valid_tile_mask, torch.sqrt(p_sq / (self.tile_valid_counts * float(self.c)).clamp(min=1.0)), 0.0
            )
            d2h_sel_mask = gate88._select_tile_mask(
                p_rms, self.valid_tile_mask, select_mode="top_p", select_param=self.d2h_param, step_rem_rms_mean=0.0
            )
            d2h_pixel_mask = self._tile_mask_to_pixel_mask(d2h_sel_mask)

        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            d_c = torch.where(self.valid2d.unsqueeze(-1), delta_nnc[:, :, c0:c1].to(torch.float32), 0.0)
            z_upd_c = self.z_fwd_nnc[:, :, c0:c1].to(torch.float32) + d_c
            if corr_full is not None:
                z_upd_c.add_(corr_full[:, :, c0:c1].to(torch.float32))
            if capture_clean_out is not None:
                capture_clean_out[:, :, c0:c1].copy_(z_upd_c.to(capture_clean_out.dtype))

            xc = z_upd_c.permute(2, 0, 1).contiguous()
            r, col, far_amax = gate85._compute_rc_and_far_amax(
                xc, self.m1d, band_w=self.band_w, valid2d=self.valid2d, far_mask=self.far_mask
            )
            fwd_c, _ = gate85.polymer_46_pack(
                xc, r, col, far_amax, self.m1d,
                band_w=self.band_w, epilogue_bits=0, strip_rc=False, use_triton=self.use_triton,
            )
            rem_c = torch.where(self.valid2d, xc - fwd_c.to(torch.float32), 0.0)
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_c.permute(1, 2, 0))

            rem_d2h = torch.where(d2h_pixel_mask, rem_c, 0.0) if d2h_pixel_mask is not None else rem_c
            if self.d2h_bits != 0:
                rem_d2h = torch.where(self.valid2d, gate88._quantize_host_residual(rem_d2h, host_bits=self.d2h_bits), 0.0)

            e_prev = self.e_cpu_nnc[:, :, c0:c1].permute(2, 0, 1).to(torch.float32)
            e_new = torch.where(self.valid2d, gate88._quantize_host_residual(e_prev + rem_d2h, host_bits=self.host_bits), 0.0)
            self.e_cpu_nnc[:, :, c0:c1].copy_(e_new.permute(1, 2, 0).to(self.host_dtype))

            rem_nnc, en_nnc = rem_c.permute(1, 2, 0), e_new.permute(1, 2, 0)
            if self.pad > 0:
                d_c = F.pad(d_c, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
                rem_nnc = F.pad(rem_nnc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
                en_nnc = F.pad(en_nnc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
            d_sq.add_(d_c.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))
            d2h_sq.add_(rem_nnc.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))
            e_sq.add_(en_nnc.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))

        del corr_full
        denom = (self.tile_valid_counts * float(self.c)).clamp(min=1.0)
        d_rms = torch.where(self.valid_tile_mask, torch.sqrt(d_sq / denom), 0.0)
        r_rms = torch.where(self.valid_tile_mask, torch.sqrt(d2h_sq / denom), 0.0)
        e_rms = torch.where(self.valid_tile_mask, torch.sqrt(e_sq / denom), 0.0)
        self.tile_accum_delta.add_(d_rms)

        if self.lag >= 1:
            factor = 1.0 if self.select_mode == "drift_ratio" else 2.0
            drift = (factor * e_rms * self.tile_accum_delta) / (e_rms + self.tile_accum_delta + 1e-7)
            mean_r = float(r_rms[self.valid_tile_mask].mean().item()) if self.n_valid_tiles > 0 else 0.0
            sel_mask = gate88._select_tile_mask(
                drift, self.valid_tile_mask,
                select_mode=self.select_mode, select_param=self.select_param, step_rem_rms_mean=mean_r,
            )
            out_pkt = self._extract_packet_and_clear_cpu(sel_mask)
            self.tile_accum_delta = torch.where(sel_mask, torch.zeros_like(self.tile_accum_delta), self.tile_accum_delta)
            self.inflight_queue.append(out_pkt)
            h2d_sel_mask = sel_mask

        self.steps += 1
        if self.n_valid_tiles > 0 and h2d_sel_mask is not None:
            self.sum_h2d_tile_frac += float(h2d_sel_mask.sum().item()) / float(self.n_valid_tiles)
            sel_elems = float(torch.where(h2d_sel_mask, self.tile_valid_counts, 0.0).sum().item())
            self.sum_h2d_elem_frac += sel_elems / float(max(self.n_valid_elems, 1))
            d2h_act = int((self.valid_tile_mask & (r_rms > 1e-7)).sum().item())
            self.sum_d2h_tile_frac += float(d2h_act) / float(self.n_valid_tiles)
            self.sum_d2h_sent_tile_frac += (
                float(d2h_sel_mask.sum().item()) if d2h_sel_mask is not None else float(d2h_act)
            ) / float(self.n_valid_tiles)
            if self.n_cov_tiles > 0:
                self.sum_cov_refresh_frac += float((h2d_sel_mask & self.cov_tile_mask).sum().item()) / float(self.n_cov_tiles)
            if self.n_far_tiles > 0:
                self.sum_far_refresh_frac += float((h2d_sel_mask & self.far_tile_mask).sum().item()) / float(self.n_far_tiles)
            em, ex = float(e_rms[self.valid_tile_mask].mean().item()), float(e_rms[self.valid_tile_mask].max().item())
            self.sum_e_cpu_rms += em
            self.max_e_cpu_rms = max(self.max_e_cpu_rms, em)
            self.max_tile_drift_rms = max(self.max_tile_drift_rms, ex)


# ------------------------------------------------------------------ FP8-P Multipole Flash Attention & TriAttn


if triton is not None:
    _LOG2_E = tl.constexpr(kconst.LOG2_E)

    @triton.jit(do_not_specialize=["B", "G"])
    def _fp8p_multipole_flash_fwd(
        Q, K, V, B_FINE, K_BAR, V_BAR, LSE_B, FINE_IDX, FINE_CNT, COLD_MASK, KEY_MASK,
        ROW_ANCHOR_LO, ROW_ANCHOR_HI, OUT,
        sqb, sqh, sqt, sqd, skb, skh, skt, skd, svb, svh, svt, svd,
        sbb, sbh, sbq, sbk, skbb, skbh, skbm, skbd, svbb, svbh, svbm, svbd,
        slb, slh, slq, slm, sfib, sfih, sfiq, sfik, sfcb, sfch, sfcq,
        scmb, scmh, scmq, scmm, smb, smk, sob, soh, sot, sod,
        H, Q_LEN, K_LEN, M_Q, M_CNT, scale, B, G,
        D: tl.constexpr, D_PAD: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr, DROP_COLD: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
        HAS_ROW_ANCHOR: tl.constexpr, GROUPED: tl.constexpr, IEEE: tl.constexpr, FP8_P: tl.constexpr,
    ):
        if GROUPED:
            pid = tl.program_id(0)
            per_head = B * M_Q
            h = (pid // per_head).to(tl.int64)
            r = pid - (pid // per_head) * per_head
            per_group = G * M_Q
            gi = r // per_group
            g0 = gi * G
            gs = tl.minimum(B - g0, G)
            r = r - gi * per_group
            pid_q = r // gs
            b = (g0 + r % gs).to(tl.int64)
        else:
            pid_q = tl.program_id(0)
            pid_bh = tl.program_id(1)
            b = (pid_bh // H).to(tl.int64)
            h = (pid_bh % H).to(tl.int64)
        pid_q64 = pid_q.to(tl.int64)
        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, D_PAD).to(tl.int64)
        q_valid = offs_q < Q_LEN
        d_valid = (offs_d < D) | (D == D_PAD)
        q = tl.load(Q + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                    mask=q_valid[:, None] & d_valid[None, :], other=0.0)
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, D_PAD], tl.float32)
        qk_scale = scale * _LOG2_E
        n_fine = tl.load(FINE_CNT + b * sfcb + h * sfch + pid_q64 * sfcq)
        fi_base = b * sfib + h * sfih + pid_q64 * sfiq
        cm_base = b * scmb + h * scmh + pid_q64 * scmq
        a_lo = tl.load(ROW_ANCHOR_LO + b) if HAS_ROW_ANCHOR else 0
        a_hi = tl.load(ROW_ANCHOR_HI + b) if HAS_ROW_ANCHOR else -1
        n_anc = tl.maximum(a_hi - a_lo + 1, 0) if HAS_ROW_ANCHOR else 0

        for step in range(0, n_fine + n_anc):
            if step < n_fine:
                kb = tl.load(FINE_IDX + fi_base + step * sfik).to(tl.int64)
                do_blk = True
            else:
                m_a = a_lo + (step - n_fine)
                in_m = (m_a >= 0) & (m_a < M_CNT)
                kb = m_a.to(tl.int64)
                do_blk = tl.load(COLD_MASK + cm_base + kb * scmm, mask=in_m, other=0) != 0
            if do_blk:
                offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
                k_valid = offs_k < K_LEN
                k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                            mask=k_valid[:, None] & d_valid[None, :], other=0.0)
                s = (tl.dot(q, tl.trans(k), input_precision="ieee") if IEEE else tl.dot(q, tl.trans(k))) * qk_scale
                b_tile = tl.load(B_FINE + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                                 mask=q_valid[:, None] & k_valid[None, :], other=0.0).to(tl.float32)
                s = s + b_tile * _LOG2_E
                if HAS_KEY_MASK:
                    km = tl.load(KEY_MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
                    valid_col = k_valid & km
                else:
                    valid_col = k_valid
                s = tl.where(valid_col[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
                p = tl.where(valid_col[None, :], tl.exp2(s - m_safe[:, None]), 0.0)
                alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_safe), 0.0)
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                            mask=k_valid[:, None] & d_valid[None, :], other=0.0)
                p_use = (p * 256.0).to(tl.float8e4nv).to(tl.float32) * (1.0 / 256.0) if FP8_P else p
                pv = tl.dot(p_use.to(v.dtype), v, input_precision="ieee") if IEEE else tl.dot(p_use.to(v.dtype), v)
                acc = acc * alpha[:, None] + pv
                m_i = m_new

        if not DROP_COLD:
            for m0 in range(0, M_CNT, BLOCK_M):
                offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
                m_in = offs_m < M_CNT
                c_flag = tl.load(COLD_MASK + cm_base + offs_m * scmm, mask=m_in, other=0) != 0
                cold_valid = m_in & c_flag & ((offs_m < a_lo) | (offs_m > a_hi)) if HAS_ROW_ANCHOR else (m_in & c_flag)
                k_b = tl.load(K_BAR + b * skbb + h * skbh + offs_m[:, None] * skbm + offs_d[None, :] * skbd,
                              mask=cold_valid[:, None] & d_valid[None, :], other=0.0)
                sc = (tl.dot(q, tl.trans(k_b), input_precision="ieee") if IEEE else tl.dot(q, tl.trans(k_b))) * qk_scale
                lse_tile = tl.load(LSE_B + b * slb + h * slh + offs_q[:, None] * slq + offs_m[None, :] * slm,
                                   mask=q_valid[:, None] & cold_valid[None, :], other=float("-inf")).to(tl.float32)
                c_ok = cold_valid[None, :] & (lse_tile > float("-inf"))
                sc = tl.where(c_ok, sc + lse_tile * _LOG2_E, float("-inf"))
                m_nc = tl.maximum(m_i, tl.max(sc, 1))
                m_nc_s = tl.where(m_nc > float("-inf"), m_nc, 0.0)
                pc = tl.where(c_ok, tl.exp2(sc - m_nc_s[:, None]), 0.0)
                alpha_c = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_nc_s), 0.0)
                l_i = l_i * alpha_c + tl.sum(pc, 1)
                v_b = tl.load(V_BAR + b * svbb + h * svbh + offs_m[:, None] * svbm + offs_d[None, :] * svbd,
                              mask=cold_valid[:, None] & d_valid[None, :], other=0.0)
                pc_use = (pc * 256.0).to(tl.float8e4nv).to(tl.float32) * (1.0 / 256.0) if FP8_P else pc
                pvc = tl.dot(pc_use.to(v_b.dtype), v_b, input_precision="ieee") if IEEE else tl.dot(pc_use.to(v_b.dtype), v_b)
                acc = acc * alpha_c[:, None] + pvc
                m_i = m_nc

        out = tl.where((l_i > 0.0)[:, None], acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None], 0.0)
        tl.store(OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 out.to(OUT.dtype.element_ty), mask=q_valid[:, None] & d_valid[None, :])


@torch.no_grad()
def _prequant_qkv_fp8_dq(
    qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Q/K/V via ``gate78.prequant_qkv_fp8_triton`` on CUDA (or torch ref on CPU) and return dequantized tensors."""
    d = int(qh.shape[-1])
    tk = int(kh.shape[2])
    if qh.is_cuda:
        q_fp8, s_q, k_fp8, s_k, _, s_v = gate78.prequant_qkv_fp8_triton(qh, kh, vh)
    else:
        q_fp8, s_q, k_fp8, s_k, _, s_v = gate78.prequant_qkv_fp8_torch(qh, kh, vh)
    q_dq = (q_fp8[:, :, :, :d].float() * s_q.unsqueeze(-1)).to(qh.dtype)
    k_dq = (k_fp8[:, :, :tk, :d].float() * s_k[:, :, None, None]).to(kh.dtype)
    sv_d = s_v[:, :, None, :d].float()
    v_dq = (torch.div(vh.float(), sv_d).clamp(-gate78.FP8_E4M3_MAX, gate78.FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * sv_d).to(vh.dtype)
    return q_dq, k_dq, v_dq


@torch.no_grad()
def _fp8p_multipole_flash_attention_triton(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, b_fine: torch.Tensor,
    k_bar: torch.Tensor | None, v_bar: torch.Tensor | None, lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor, fine_counts: torch.Tensor, cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None, *, scale: float, q_block_size: int, k_block_size: int,
    drop_cold: bool = False, fp8_p: bool = True,
    row_anchor_lo: torch.Tensor | None = None, row_anchor_hi: torch.Tensor | None = None,
    batch_group: int | None = gate95.DEFAULT_BATCH_GROUP, allow_tf32: bool = True, out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not fp8_p:
        return gate95.fast_multipole_flash_attention_triton(
            q, k, v, b_fine, k_bar, v_bar, lse_b, fine_indices, fine_counts, cold_mask, key_mask,
            scale=scale, q_block_size=q_block_size, k_block_size=k_block_size, drop_cold=drop_cold,
            row_anchor_lo=row_anchor_lo, row_anchor_hi=row_anchor_hi, batch_group=batch_group, allow_tf32=allow_tf32, out=out,
        )
    if not q.is_cuda or triton is None:
        raise RuntimeError("_fp8p_multipole_flash_attention_triton requires CUDA and Triton")
    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    k_len = int(k.shape[2])
    qb, kb = int(q_block_size), int(k_block_size)
    m_q, m_cnt = math.ceil(q_len / qb), math.ceil(k_len / kb)
    block_q, block_k, block_m, d_pad, num_stages = gate95._fast_launch_config(qb, kb, q.dtype, dim)
    smem = gate95.estimate_fast_multipole_smem_bytes(q_block=qb, k_block=kb, head_dim=dim, dtype=q.dtype, bias_dtype=b_fine.dtype)
    if smem > gate95.RTX_4090_SMEM_BYTES:
        raise RuntimeError(f"estimated SMEM {smem} B > RTX 4090 limit {gate95.RTX_4090_SMEM_BYTES} B")
    b_ref, (sbb, sbh, sbq, sbk) = gate94._normalize_4d_bias_and_strides(b_fine, b_cnt, heads, q_len, k_len)
    fi = fine_indices if fine_indices.dtype == torch.int32 else fine_indices.to(torch.int32)
    fc = fine_counts if fine_counts.dtype == torch.int32 else fine_counts.to(torch.int32)
    k_max = int(fi.shape[-1])
    if k_max < 1:
        fi = torch.zeros((*fi.shape[:-1], 1), device=q.device, dtype=torch.int32)
        k_max = 1
    sfib, sfih, sfiq, sfik = gate94._normalize_broadcast_4d_strides(fi, b_cnt, heads, m_q, k_max, "fine_indices")
    sfcb, sfch, sfcq = gate94._normalize_broadcast_3d_strides(fc, b_cnt, heads, m_q, "fine_counts")
    has_anc = row_anchor_lo is not None and row_anchor_hi is not None
    alo_t = row_anchor_lo.to(device=q.device, dtype=torch.int32).contiguous() if has_anc else torch.empty((1,), device=q.device, dtype=torch.int32)
    ahi_t = row_anchor_hi.to(device=q.device, dtype=torch.int32).contiguous() if has_anc else torch.empty((1,), device=q.device, dtype=torch.int32)
    need_cm = (not drop_cold) or has_anc
    if need_cm:
        assert cold_mask is not None
        cm_t = cold_mask if cold_mask.dtype == torch.uint8 else cold_mask.to(torch.uint8)
        scmb, scmh, scmq, scmm = gate94._normalize_broadcast_4d_strides(cm_t, b_cnt, heads, m_q, m_cnt, "cold_mask")
    else:
        cm_t = torch.zeros((1, 1, 1, 1), device=q.device, dtype=torch.uint8)
        scmb = scmh = scmq = scmm = 0
    if drop_cold:
        k_bt = v_bt = k[:, :, :1, :]
        lse_t = torch.empty((1, 1, 1, 1), device=q.device, dtype=torch.float32)
        skbb = skbh = skbm = skbd = svbb = svbh = svbm = svbd = slb = slh = slq = slm = 0
    else:
        assert k_bar is not None and v_bar is not None and lse_b is not None
        k_bt = k_bar if k_bar.dtype == q.dtype else k_bar.to(q.dtype)
        v_bt = v_bar if v_bar.dtype == v.dtype else v_bar.to(v.dtype)
        lse_t = lse_b if lse_b.dtype == torch.float32 else lse_b.to(torch.float32)
        skbb, skbh, skbm, skbd = (int(k_bt.stride(i)) for i in range(4))
        svbb, svbh, svbm, svbd = (int(v_bt.stride(i)) for i in range(4))
        slb, slh, slq, slm = gate94._normalize_broadcast_4d_strides(lse_t, b_cnt, heads, q_len, m_cnt, "lse_b")
    if key_mask is None:
        has_km, km_t, smb, smk = False, torch.empty((1, 1), device=q.device, dtype=torch.uint8), 0, 0
    else:
        has_km = True
        km_t = key_mask if key_mask.dtype == torch.uint8 else (key_mask != 0).to(torch.uint8)
        smb = 0 if (km_t.ndim == 1 or km_t.shape[0] == 1) else int(km_t.stride(0))
        smk = int(km_t.stride(-1))
    out = torch.empty((b_cnt, heads, q_len, dim), device=q.device, dtype=q.dtype) if out is None else out
    use_grp = bool(batch_group is not None and int(batch_group) > 1 and b_cnt > 1)
    g_val = int(batch_group) if use_grp else 1
    grid = (heads * b_cnt * m_q,) if use_grp else (m_q, b_cnt * heads)
    _fp8p_multipole_flash_fwd[grid](
        q, k, v, b_ref, k_bt, v_bt, lse_t, fi, fc, cm_t, km_t, alo_t, ahi_t, out,
        int(q.stride(0)), int(q.stride(1)), int(q.stride(2)), int(q.stride(3)),
        int(k.stride(0)), int(k.stride(1)), int(k.stride(2)), int(k.stride(3)),
        int(v.stride(0)), int(v.stride(1)), int(v.stride(2)), int(v.stride(3)),
        sbb, sbh, sbq, sbk, skbb, skbh, skbm, skbd, svbb, svbh, svbm, svbd,
        slb, slh, slq, slm, sfib, sfih, sfiq, sfik, sfcb, sfch, sfcq,
        scmb, scmh, scmq, scmm, smb, smk, int(out.stride(0)), int(out.stride(1)), int(out.stride(2)), int(out.stride(3)),
        heads, q_len, k_len, m_q, m_cnt, float(scale), b_cnt, g_val,
        D=dim, D_PAD=d_pad, BLOCK_Q=block_q, BLOCK_K=block_k, BLOCK_M=block_m,
        DROP_COLD=bool(drop_cold), HAS_KEY_MASK=has_km, HAS_ROW_ANCHOR=has_anc,
        GROUPED=use_grp, IEEE=bool((q.dtype == torch.float32) and (not allow_tf32)), FP8_P=True,
        num_warps=4, num_stages=num_stages,
    )
    return out


@torch.no_grad()
def _fp8p_multipole_flash_attention_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, b_fine: torch.Tensor,
    k_bar: torch.Tensor | None, v_bar: torch.Tensor | None, lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor, fine_counts: torch.Tensor, cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None, *, scale: float, q_block_size: int, k_block_size: int,
    drop_cold: bool = False, fp8_p: bool = True,
    row_anchor_lo: torch.Tensor | None = None, row_anchor_hi: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """PyTorch FP32 reference for FP8-P multipole attention (CPU/``--stage check`` only)."""
    if not fp8_p:
        return gate95.fast_multipole_flash_attention_ref(
            q, k, v, b_fine, k_bar, v_bar, lse_b, fine_indices, fine_counts, cold_mask, key_mask,
            scale=scale, q_block_size=q_block_size, k_block_size=k_block_size, drop_cold=drop_cold,
            row_anchor_lo=row_anchor_lo, row_anchor_hi=row_anchor_hi, out=out,
        )
    b_cnt, heads, q_len, _ = (int(s) for s in q.shape)
    k_len = int(k.shape[2])
    qb, kb = int(q_block_size), int(k_block_size)
    m_q, m_cnt = math.ceil(q_len / qb), math.ceil(k_len / kb)
    dev = q.device
    qf, kf, vf = q.float(), k.float(), v.float()
    bf = (b_fine.unsqueeze(0) if b_fine.ndim == 3 else b_fine).float().expand(b_cnt, heads, q_len, k_len)
    if key_mask is None:
        vm = torch.ones((b_cnt, k_len), device=dev, dtype=torch.bool)
    else:
        km = key_mask.to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        vm = km_b.unsqueeze(0).expand(b_cnt, k_len) if km_b.ndim == 1 else km_b.expand(b_cnt, k_len)
    fi_exp = fine_indices.to(device=dev, dtype=torch.long).expand(b_cnt, heads, m_q, -1)
    fc_exp = fine_counts.to(device=dev, dtype=torch.long).expand(b_cnt, heads, m_q)
    fine_cnt_blk = torch.zeros((b_cnt, heads, m_q, m_cnt), device=dev, dtype=torch.int32)
    if int(fi_exp.shape[-1]) > 0:
        valid_slot = torch.arange(int(fi_exp.shape[-1]), device=dev) < fc_exp.unsqueeze(-1)
        safe_idx = torch.where(valid_slot, fi_exp.clamp(0, max(0, m_cnt - 1)), torch.zeros_like(fi_exp))
        fine_cnt_blk.scatter_add_(-1, safe_idx, valid_slot.to(torch.int32))
    fine_blk = fine_cnt_blk > 0
    cm_b = None if cold_mask is None else (cold_mask.to(device=dev) != 0).expand(b_cnt, heads, m_q, m_cnt)
    anc_blk = None
    if row_anchor_lo is not None and row_anchor_hi is not None:
        ma = torch.arange(m_cnt, device=dev)
        anc_blk = ((ma[None, :] >= row_anchor_lo.to(dev, torch.long)[:, None]) & (ma[None, :] <= row_anchor_hi.to(dev, torch.long)[:, None]))[:, None, None, :]
        assert cm_b is not None
        fine_blk = fine_blk | (anc_blk & cm_b)

    fine_tok = fine_blk.repeat_interleave(qb, dim=2)[:, :, :q_len, :].repeat_interleave(kb, dim=3)[:, :, :, :k_len] & vm[:, None, None, :]
    s_f = (torch.einsum("bhqd,bhkd->bhqk", qf, kf) * float(scale) + bf).masked_fill(~fine_tok, float("-inf"))
    has_f = fine_tok.any(dim=-1)
    m_f = torch.where(has_f, s_f.amax(dim=-1), torch.full((b_cnt, heads, q_len), float("-inf"), device=dev))
    m_fs = torch.where(has_f, m_f, torch.zeros_like(m_f))
    w_f = torch.where(fine_tok, torch.exp(s_f - m_fs.unsqueeze(-1)), torch.zeros_like(s_f))
    l_f = w_f.sum(dim=-1)
    w_fq = (w_f * 256.0).clamp(0.0, gate78.FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * (1.0 / 256.0)
    acc_f = torch.einsum("bhqk,bhkd->bhqd", w_fq, vf)

    if drop_cold:
        res = torch.where((l_f > 0.0).unsqueeze(-1), acc_f / l_f.clamp_min(1e-38).unsqueeze(-1), torch.zeros_like(acc_f))
    else:
        assert k_bar is not None and v_bar is not None and lse_b is not None and cm_b is not None
        eff_c = cm_b & (~anc_blk) if anc_blk is not None else cm_b
        lse_exp = (lse_b.unsqueeze(0) if lse_b.ndim == 3 else lse_b).float().expand(b_cnt, heads, q_len, m_cnt)
        c_ok = eff_c.repeat_interleave(qb, dim=2)[:, :, :q_len, :] & torch.isfinite(lse_exp)
        s_c = (torch.einsum("bhqd,bhmd->bhqm", qf, k_bar.float()) * float(scale) + lse_exp).masked_fill(~c_ok, float("-inf"))
        has_c = c_ok.any(dim=-1)
        m_c = torch.where(has_c, s_c.amax(dim=-1), torch.full_like(m_f, float("-inf")))
        m_cs = torch.where(has_c, m_c, torch.zeros_like(m_c))
        w_c = torch.where(c_ok, torch.exp(s_c - m_cs.unsqueeze(-1)), torch.zeros_like(s_c))
        l_c = w_c.sum(dim=-1)
        w_cq = (w_c * 256.0).clamp(0.0, gate78.FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * (1.0 / 256.0)
        acc_c = torch.einsum("bhqm,bhmd->bhqd", w_cq, v_bar.float())
        res = gate93.online_softmax_merge(m_f, l_f, acc_f, m_c, l_c, acc_c)
    if out is not None:
        out.copy_(res.to(out.dtype))
        return out
    return res.to(q.dtype)


def clamp_min_fine_frac(fine_frac: float, min_fine_blocks: int, n_blocks: int) -> float:
    """Return effective fine fraction honoring clamped ``min(min_fine_blocks, n_blocks)``."""
    m = max(1, int(n_blocks))
    eff_min = min(max(1, int(min_fine_blocks)), m)
    return min(1.0, max(float(fine_frac), float(eff_min) / float(m)))


@torch.no_grad()
def fp8_multipole_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    bias_act: torch.Tensor | None = None,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    fine_frac: float = 0.20,
    min_fine_blocks: int = 24,
    q_block_size: int = 64,
    k_block_size: int = 32,
    anchor_w: int = 16,
    drop_cold: bool = False,
    fp8_qkvp: bool = True,
    residual: bool = False,
    telemetry: dict[str, Any] | None = None,
) -> torch.Tensor:
    """FP8 QKVP + Bias-LSE Multipole ``TriAttn`` projecting ``B``/``LSE_B`` from clean epilogue ``bias_act``."""
    n = int(act.shape[0])
    dev, dtype = act.device, act.dtype
    eff_backend = backend if act.is_cuda else "torch"
    attn = TriangleAttentionBands(
        pair_mask, w, dtype=dtype, backend=eff_backend, fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped, bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, dev)
    bias_src = act if bias_act is None else bias_act
    attn.bias_rows(bias_src.to(dtype), bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    pm_bool = pair_mask.to(device=dev)
    pm_bool = pm_bool if pm_bool.dtype == torch.bool else (pm_bool > 0.5)
    km_full = pm_bool.transpose(0, 1).contiguous() if (key_mask_swapped or transpose) else pm_bool.contiguous()

    qb, kb = int(q_block_size), int(k_block_size)
    m_cnt = math.ceil(n / kb)
    row_has_any = km_full.any(dim=-1)
    out_grid = act if residual else torch.zeros_like(act)
    if not bool(row_has_any.any().item()):
        del bias, bias_eff, attn
        return out_grid

    first_valid = int(torch.nonzero(row_has_any, as_tuple=False)[0].item())
    km_ref = km_full[first_valid]
    valid_k = km_ref if bool((km_full[row_has_any] == km_ref[None, :]).all().item()) else km_full.any(dim=0)
    lse_b = gate95.compute_block_lse_fast(bias_eff, valid_k=valid_k, block_size=kb)
    lse_qblk = gate95.compute_qblk_lse_fast(lse_b, q_block_size=qb)
    pad_k = m_cnt * kb - n
    valid_m = (F.pad(valid_k, (0, pad_k), value=False) if pad_k else valid_k).reshape(m_cnt, kb).any(dim=-1)

    eff_frac = clamp_min_fine_frac(fine_frac, min_fine_blocks, m_cnt)
    fine_idx, fine_cnt, cold_mask, _, mean_ff = gate95.route_lse_only_shared(
        lse_qblk, valid_m, q_len=n, k_len=n, q_block_size=qb, k_block_size=kb,
        fine_frac=eff_frac, anchor_w=int(anchor_w),
    )
    heads, dim, hd = attn.heads, attn.dim, attn.hd
    scale = dim**-0.5
    km_u8 = km_full.to(torch.uint8)
    _by_head = lambda t: (t.unflatten(-1, (heads, dim)).permute(1, 2, 0, 3) if transpose else t.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3))  # noqa: E731

    for r0 in range(0, n, int(band_rows)):
        r1 = min(r0 + int(band_rows), n)
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        dest = out_grid[:, r0:r1] if transpose else out_grid[r0:r1]
        proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=eff_backend)
        q, k, v, gate = proj.split(hd, dim=-1)
        qh, kh, vh = _by_head(q), _by_head(k), _by_head(v)
        if fp8_qkvp:
            qh, kh, vh = _prequant_qkv_fp8_dq(qh, kh, vh)
        km_band = km_u8[r0:r1]
        k_bar, v_bar = (None, None) if drop_cold else gate95.compute_block_kv_means_fast(kh, vh, km_band, block_size=kb)[:2]
        if int(anchor_w) > 0:
            ri = torch.arange(r0, r1, device=dev, dtype=torch.int32)
            a_lo, a_hi = torch.clamp((ri - int(anchor_w)) // kb, min=0), torch.clamp((ri + int(anchor_w)) // kb, max=m_cnt - 1)
        else:
            a_lo = a_hi = None
        out = torch.empty((*rows.shape[:2], hd), device=dev, dtype=dtype)
        fn = _fp8p_multipole_flash_attention_triton if act.is_cuda else _fp8p_multipole_flash_attention_ref
        fn(
            qh, kh, vh, bias_eff, k_bar, v_bar, None if drop_cold else lse_b,
            fine_idx, fine_cnt, cold_mask, km_band, scale=scale, q_block_size=qb, k_block_size=kb,
            drop_cold=drop_cold, fp8_p=fp8_qkvp, row_anchor_lo=a_lo, row_anchor_hi=a_hi, out=_by_head(out),
        )
        gated_projection(out, gate, attn.w_out, residual=rows if residual else None, out=dest, backend=eff_backend)
        del proj, q, k, v, gate, qh, kh, vh, k_bar, v_bar, out

    if telemetry is not None:
        telemetry["triattn_calls"] = telemetry.get("triattn_calls", 0) + 1
        telemetry["_triattn_ff_sum"] = telemetry.get("_triattn_ff_sum", 0.0) + mean_ff
    del bias, bias_eff, lse_b, lse_qblk, fine_idx, fine_cnt, cold_mask, attn
    return out_grid


# ------------------------------------------------------------------ Uniform INT4 Diffusion LSE Cache


class UniformInt4LseCache:
    """Uniform symmetric INT4 (1x32) diffusion ``L`` cache with ``b_c=32`` ``LSE_L`` (``bf16``/``fp32``)."""

    def __init__(
        self,
        *,
        block_size: int = 32,
        static_frac: float = 0.20,
        min_fine_blocks: int = 24,
        lse_dtype: str = "bf16",
        use_3d_union: bool = False,
        r_cut: float = 12.0,
        noise_cutoff: float = 16.0,
    ) -> None:
        if lse_dtype not in ("bf16", "fp32"):
            raise ValueError(f"unsupported lse_dtype {lse_dtype!r}")
        self.block_size = int(block_size)
        self.static_frac = float(static_frac)
        self.min_fine_blocks = int(min_fine_blocks)
        self.lse_dtype_name = lse_dtype
        self.lse_torch_dtype = torch.bfloat16 if lse_dtype == "bf16" else torch.float32
        self.use_3d_union = bool(use_3d_union)
        self.r_cut = float(r_cut)
        self.noise_cutoff = float(noise_cutoff)
        self.lse_l: dict[int, torch.Tensor] = {}
        self.l_int4_packed: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        self.static_fine_mask: dict[int, torch.Tensor] = {}
        self.static_fine_idx: dict[int, torch.Tensor] = {}
        self.static_fine_cnt: dict[int, torch.Tensor] = {}
        self.static_cold_mask: dict[int, torch.Tensor] = {}
        self.static_fine_frac: dict[int, float] = {}
        self.valid_m: torch.Tensor | None = None
        self.precompute_s: float = 0.0

    def clear(self) -> None:
        for d in (self.lse_l, self.l_int4_packed, self.static_fine_mask, self.static_fine_idx,
                  self.static_fine_cnt, self.static_cold_mask, self.static_fine_frac):
            d.clear()
        self.valid_m = None
        self.precompute_s = 0.0

    @staticmethod
    @torch.no_grad()
    def _pack_sym_int4_1x32(
        bias_htt: torch.Tensor, valid_k: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Quantize & nibble-pack symmetric INT4 (1x32) matching ``gate95._quantize_sym_int4_1x32``."""
        heads, q_len, k_len = (int(s) for s in bias_htt.shape)
        grp = 32
        pad_k = (grp - (k_len % grp)) % grp
        xf = bias_htt.float()
        if pad_k:
            xf = F.pad(xf, (0, pad_k), value=0.0)
        if valid_k is not None:
            vk = valid_k.to(device=bias_htt.device, dtype=torch.bool).reshape(k_len)
            if pad_k:
                vk = F.pad(vk, (0, pad_k), value=False)
            xf = xf.masked_fill(~vk.view(1, 1, -1), 0.0)
        n_grp = (k_len + pad_k) // grp
        g = xf.reshape(heads, q_len, n_grp, grp)
        amax = g.abs().amax(dim=-1, keepdim=True)
        scale_f16 = (amax / 7.0).clamp_min(kconst.PACKED_BIAS_SCALE_FLOOR).to(torch.float16)
        scale_f32 = scale_f16.to(torch.float32)
        q = torch.clamp(torch.round(g / scale_f32), -7.0, 7.0)
        rec = (q * scale_f32).reshape(heads, q_len, k_len + pad_k)[:, :, :k_len]
        q_u8 = (q.to(torch.int8) + 8).to(torch.uint8).reshape(heads, q_len, k_len + pad_k)
        packed = ((q_u8[:, :, 0::2] & 0x0F) | ((q_u8[:, :, 1::2] & 0x0F) << 4)).contiguous()
        return rec, packed, scale_f16.squeeze(-1).contiguous(), k_len

    @torch.no_grad()
    def unpack_block_bias(self, block_idx: int) -> torch.Tensor:
        """Unpack stored INT4 (1x32) block ``block_idx`` to BF16 ``[H, Q, K]`` (bit-identical to ``_quantize_sym_int4_1x32``)."""
        packed, scale_f16, k_len = self.l_int4_packed[int(block_idx)]
        heads, q_len, half_k = (int(s) for s in packed.shape)
        k_pad = half_k * 2
        lo = (packed & 0x0F).to(torch.int16) - 8
        hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
        q_f = torch.stack((lo, hi), dim=-1).reshape(heads, q_len, k_pad // 32, 32).to(torch.float32)
        return (q_f * scale_f16.to(torch.float32).unsqueeze(-1)).reshape(heads, q_len, k_pad)[:, :, :k_len].to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def add_block(self, block_idx: int, bias_htt: torch.Tensor, valid_k: torch.Tensor | None) -> None:
        t0 = time.perf_counter()
        _, q_len, k_len = (int(s) for s in bias_htt.shape)
        bc = self.block_size
        m_cnt = math.ceil(k_len / bc)
        if valid_k is None:
            vm_m = torch.ones((m_cnt,), device=bias_htt.device, dtype=torch.bool)
        else:
            vk = valid_k.to(device=bias_htt.device, dtype=torch.bool).reshape(k_len)
            pad_k = m_cnt * bc - k_len
            vm_m = (F.pad(vk, (0, pad_k), value=False) if pad_k else vk).reshape(m_cnt, bc).any(dim=-1)
        self.valid_m = vm_m
        l_i4, packed, scale_f16, orig_k = self._pack_sym_int4_1x32(bias_htt, valid_k=valid_k)
        lse_stored = gate95.compute_block_lse_fast(l_i4, valid_k=valid_k, block_size=bc).to(self.lse_torch_dtype)
        del l_i4
        lse_qblk = gate95.compute_qblk_lse_fast(lse_stored.float(), q_block_size=bc)
        eff_frac = clamp_min_fine_frac(self.static_frac, self.min_fine_blocks, m_cnt)
        s_fi, s_fc, s_cm, s_fm, s_ff = gate95.route_lse_only_shared(
            lse_qblk, vm_m, q_len=q_len, k_len=k_len, q_block_size=bc, k_block_size=bc, fine_frac=eff_frac, anchor_w=0,
        )
        diag = torch.eye(s_fm.shape[1], m_cnt, device=bias_htt.device, dtype=torch.bool) & vm_m[None, :]
        if not bool((s_fm | ~diag[None, :, :]).all().item()):
            s_fm = (s_fm | diag[None, :, :]) & vm_m[None, None, :]
            s_cm = ((~s_fm) & vm_m[None, None, :]).unsqueeze(0).to(torch.uint8).contiguous()
            s_fi, s_fc, _ = gate94.compact_fine_mask(s_fm.unsqueeze(0))
            s_ff = float(s_fc.float().mean().item() / max(1, int(vm_m.sum().item())))
        self.lse_l[int(block_idx)] = lse_stored
        self.l_int4_packed[int(block_idx)] = (packed, scale_f16, orig_k)
        self.static_fine_mask[int(block_idx)] = s_fm.contiguous()
        self.static_fine_idx[int(block_idx)] = s_fi
        self.static_fine_cnt[int(block_idx)] = s_fc
        self.static_cold_mask[int(block_idx)] = s_cm
        self.static_fine_frac[int(block_idx)] = s_ff
        self.precompute_s += time.perf_counter() - t0

    @torch.no_grad()
    def routing_for_block(
        self, block_idx: int, *, step_3d_qmask: torch.Tensor | None = None, high_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if (not self.use_3d_union) or high_noise or step_3d_qmask is None:
            return (self.static_fine_idx[block_idx], self.static_fine_cnt[block_idx],
                    self.static_cold_mask[block_idx], self.static_fine_frac[block_idx])
        assert self.valid_m is not None
        union_fm = (self.static_fine_mask[block_idx][None] | step_3d_qmask[:, None]) & self.valid_m[None, None, None, :]
        cm = ((~union_fm) & self.valid_m[None, None, None, :]).to(torch.uint8).contiguous()
        fi, fc, _ = gate94.compact_fine_mask(union_fm)
        return fi, fc, cm, float(fc.float().mean().item() / max(1, int(self.valid_m.sum().item())))

    @torch.no_grad()
    def precompute_from_af3_static(
        self, static: Any, valid_k: torch.Tensor | None, *, release_dense: bool = True
    ) -> None:
        if static is None or getattr(static, "token_pair_logits", None) is None:
            return
        self.clear()
        blk_idx = 0
        dev: torch.device | None = None
        for sb_idx in range(len(static.token_pair_logits)):
            sb = static.token_pair_logits[sb_idx]
            if not isinstance(sb, torch.Tensor):
                continue
            dev = sb.device
            n_in = int(sb.shape[0])
            for b_in in range(n_in):
                self.add_block(blk_idx, sb[b_in], valid_k)
                blk_idx += 1
            if release_dense:
                # Replace dense BF16 super-block with lightweight placeholders so 8k stays well under 80 GiB.
                static.token_pair_logits[sb_idx] = [_USE_CACHED_INT4_BIAS] * n_in
            del sb
        if release_dense and dev is not None and dev.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def precompute_from_boltz2_cond(self, cond: Any, valid_k: torch.Tensor | None) -> None:
        if cond is None or getattr(cond, "token_logits_packed", None) is not None:
            return
        self.clear()
        for layer in range(int(cond.fold.num_layers)):
            b_nh = cond.layer_bias(layer)
            self.add_block(layer, b_nh[0].permute(2, 0, 1).contiguous(), valid_k)
            del b_nh


# ------------------------------------------------------------------ Offline Knapsack DP & Verdict Evaluators


def solve_knapsack_dp(
    block_errors: Sequence[Sequence[float]],
    frac_grid: Sequence[float],
    target_err_sq: float,
    *,
    min_frac: float = 0.0,
    latency_a: float = 0.613,
    latency_b: float = 7.25,
    n_bins: int = 1000,
) -> dict[str, Any]:
    """Exact 2D knapsack DP minimizing ``sum_l (a + b * f_l)`` s.t. ``sum_l err^2 <= target_err_sq`` and ``f_l >= min_frac``."""
    num_layers = len(block_errors)
    fracs = [float(f) for f in frac_grid]
    if num_layers == 0 or not fracs:
        raise ValueError("block_errors and frac_grid must be non-empty")
    bins = max(1, int(n_bins))
    target = float(target_err_sq)
    allowed = [g for g, f in enumerate(fracs) if f >= float(min_frac) - 1e-12]
    if not allowed:
        allowed = [max(range(len(fracs)), key=lambda g: fracs[g])]
    costs = [float(latency_a) + float(latency_b) * fracs[g] for g in range(len(fracs))]
    err_sq = [[float(block_errors[li][g]) ** 2 for g in range(len(fracs))] for li in range(num_layers)]

    inf = float("inf")
    step = (target / float(bins)) if target > 0.0 else 1.0
    dp_cost: list[float] = [inf] * (bins + 1)
    dp_err: list[float] = [inf] * (bins + 1)
    dp_cost[0] = 0.0
    dp_err[0] = 0.0
    back_prev: list[list[int]] = [[-1] * (bins + 1) for _ in range(num_layers)]
    back_choice: list[list[int]] = [[-1] * (bins + 1) for _ in range(num_layers)]

    for l_idx in range(num_layers):
        nxt_cost = [inf] * (bins + 1)
        nxt_err = [inf] * (bins + 1)
        bp = back_prev[l_idx]
        bc = back_choice[l_idx]
        active = [b for b, c in enumerate(dp_cost) if c < inf]
        for b in active:
            base_c, base_e = dp_cost[b], dp_err[b]
            for g in allowed:
                ne = base_e + err_sq[l_idx][g]
                if ne > target + 1e-12:
                    continue
                nb = 0 if target <= 0.0 else min(bins, int(math.floor(ne / step + 1e-12)))
                nc = base_c + costs[g]
                if (nc < nxt_cost[nb] - 1e-12) or (abs(nc - nxt_cost[nb]) <= 1e-12 and ne < nxt_err[nb]):
                    nxt_cost[nb] = nc
                    nxt_err[nb] = ne
                    bp[nb] = b
                    bc[nb] = g
        dp_cost, dp_err = nxt_cost, nxt_err

    best_b = min(range(bins + 1), key=lambda b: (dp_cost[b], dp_err[b]))
    if math.isinf(dp_cost[best_b]):
        feasible = False
        opt_idx = [min(allowed, key=lambda g: (err_sq[l_idx][g], fracs[g])) for l_idx in range(num_layers)]
    else:
        feasible = True
        opt_idx = [0] * num_layers
        cur_b = best_b
        for l_idx in range(num_layers - 1, -1, -1):
            opt_idx[l_idx] = back_choice[l_idx][cur_b]
            cur_b = back_prev[l_idx][cur_b]

    opt_fracs = [fracs[g] for g in opt_idx]
    total_err_sq = sum(err_sq[l_idx][opt_idx[l_idx]] for l_idx in range(num_layers))
    t_dp = sum(costs[g] for g in opt_idx)
    t_flat20 = float(num_layers) * (float(latency_a) + float(latency_b) * max(0.20, float(min_frac)))
    t_flat15 = float(num_layers) * (float(latency_a) + float(latency_b) * max(0.15, float(min_frac)))
    sp20 = t_flat20 / max(t_dp, 1e-12)
    sp15 = t_flat15 / max(t_dp, 1e-12)
    return {
        "feasible": feasible,
        "min_frac": float(min_frac),
        "optimal_indices": opt_idx,
        "optimal_fracs": [round(f, 6) for f in opt_fracs],
        "mean_frac": round(sum(opt_fracs) / float(num_layers), 6),
        "total_err_sq": round(total_err_sq, 9),
        "target_err_sq": round(target, 9),
        "t_dp_ms": round(t_dp, 6),
        "t_flat20_ms": round(t_flat20, 6),
        "t_flat15_ms": round(t_flat15, 6),
        "speedup_vs_flat20": round(sp20, 6),
        "speedup_vs_flat15": round(sp15, 6),
        "keep_dp": bool((sp20 >= 1.15) and (sp15 >= 1.05)),
    }


def _metric_float(m: Mapping[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in m and m[k] is not None:
            try:
                v = float(m[k])
            except (TypeError, ValueError):
                return None
            return v
    return None


def _is_finite(val: float | None) -> bool:
    return val is not None and math.isfinite(val)


def evaluate_fast_fail(s1_metrics: Mapping[str, Any], model: str) -> dict[str, Any]:
    """Gate 106 Check A2 seed-1 fast-fail evaluator."""
    reasons: list[str] = []
    if s1_metrics.get("coords_finite") is False:
        reasons.append("non_finite_coords")
    dtm = _metric_float(s1_metrics, "dTM", "delta_tm")
    if dtm is None:
        tm, ctm = _metric_float(s1_metrics, "tm", "tm_score"), _metric_float(s1_metrics, "ctrl_tm", "ctrl_tm_score")
        dtm = (tm - ctm) if (_is_finite(tm) and _is_finite(ctm)) else None
    dlddt = _metric_float(s1_metrics, "dlDDT", "delta_lddt")
    if dlddt is None:
        ld, cld = _metric_float(s1_metrics, "lddt"), _metric_float(s1_metrics, "ctrl_lddt")
        dlddt = (ld - cld) if (_is_finite(ld) and _is_finite(cld)) else None
    bonds = _metric_float(s1_metrics, "bonds", "bond_outliers")
    clashes = _metric_float(s1_metrics, "clashes", "clash_count")
    ctrl_clashes = _metric_float(s1_metrics, "ctrl_clashes", "ctrl_clash_count")

    if not _is_finite(dtm):
        reasons.append("non_finite_dTM")
    elif dtm < -0.030:
        reasons.append(f"dTM={dtm:.4f}<-0.030")
    if not _is_finite(dlddt):
        reasons.append("non_finite_dlDDT")
    elif dlddt < -0.025:
        reasons.append(f"dlDDT={dlddt:.4f}<-0.025")
    bond_cap = 2.0 if model == "af3" else 45.0
    if not _is_finite(bonds):
        reasons.append("non_finite_bonds")
    elif bonds > bond_cap:
        reasons.append(f"{model}_bonds={bonds:.1f}>{bond_cap:.0f}")
    if not _is_finite(clashes) or not _is_finite(ctrl_clashes):
        reasons.append("non_finite_clashes")
    elif clashes > 1.5 * ctrl_clashes + 20.0:
        reasons.append(f"clashes={clashes:.1f}>1.5*{ctrl_clashes:.1f}+20")
    return {"model": model, "fast_fail": bool(reasons), "reasons": reasons}


def evaluate_multiseed_verdict(
    per_model_medians: Mapping[str, Mapping[str, Any]],
    *,
    required_models: Sequence[str] = SUPPORTED_MODELS,
) -> dict[str, Any]:
    """Gate 106 Check A2 multi-seed Pass/Fail evaluator across AF3 and Boltz-2."""
    per_model_out: dict[str, Any] = {}
    all_reasons: list[str] = []
    for model in required_models:
        m = per_model_medians.get(model)
        m_reasons: list[str] = []
        if not isinstance(m, Mapping):
            m_reasons.append("missing_model")
        else:
            if m.get("coords_finite") is False:
                m_reasons.append("non_finite_coords")
            dtm = _metric_float(m, "dTM", "delta_tm")
            dlddt = _metric_float(m, "dlDDT", "delta_lddt")
            bonds = _metric_float(m, "bonds", "bond_outliers")
            angles = _metric_float(m, "angles", "angle_outliers")
            ctrl_angles = _metric_float(m, "ctrl_angles", "ctrl_angle_outliers")
            clashes = _metric_float(m, "clashes", "clash_count")
            ctrl_clashes = _metric_float(m, "ctrl_clashes", "ctrl_clash_count")
            if not _is_finite(dtm) or dtm < -0.015:
                m_reasons.append(f"dTM={dtm}")
            if not _is_finite(dlddt) or dlddt < -0.015:
                m_reasons.append(f"dlDDT={dlddt}")
            bond_cap = 1.0 if model == "af3" else 32.0
            if not _is_finite(bonds) or bonds > bond_cap:
                m_reasons.append(f"bonds={bonds}>{bond_cap:.0f}")
            if not _is_finite(angles) or not _is_finite(ctrl_angles) or angles > ctrl_angles + 10.0:
                m_reasons.append(f"angles={angles}>ctrl({ctrl_angles})+10")
            if not _is_finite(clashes) or not _is_finite(ctrl_clashes) or clashes > 1.25 * ctrl_clashes + 10.0:
                m_reasons.append(f"clashes={clashes}>1.25*ctrl({ctrl_clashes})+10")
        per_model_out[model] = {"pass": not m_reasons, "reasons": m_reasons}
        all_reasons.extend(f"{model}:{r}" for r in m_reasons)
    passed = not all_reasons
    return {"pass": passed, "verdict": "PASS" if passed else "FAIL", "per_model": per_model_out, "reasons": all_reasons}


def load_per_layer_k_schedule(
    path: Path | None, model_name: str, num_blocks: int, default_frac: float
) -> list[float]:
    """Load per-layer ``K_l`` fine fractions from JSON list or ``{model: [floats]}``."""
    if path is None:
        return [float(default_frac)] * num_blocks
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        if model_name in raw:
            seq = raw[model_name]
        elif isinstance(raw.get("schedules"), Mapping) and model_name in raw["schedules"]:
            seq = raw["schedules"][model_name]
        else:
            raise KeyError(f"model {model_name!r} missing from per-layer K JSON {path}")
    elif isinstance(raw, list):
        seq = raw
    else:
        raise ValueError(f"unsupported per-layer K JSON format in {path}")
    if len(seq) != num_blocks:
        raise ValueError(f"per-layer K JSON length {len(seq)} != num_blocks {num_blocks} for {model_name}")
    return [float(x) for x in seq]


# ------------------------------------------------------------------ Stage: l2_probe (Check A1 + Check B)


@torch.no_grad()
def _pack_z4_nnc(act: torch.Tensor, pair_mask: torch.Tensor, *, band_w: int = 16, c_chunk: int = 16) -> torch.Tensor:
    """Pack ``act [N, N, C]`` via Gate 85 4-bit polymer pack for Check A1 ``Z_hi`` ablation."""
    n, _, c = (int(s) for s in act.shape)
    dev = act.device
    m1d = gate85.gate84._valid_1d_mask(pair_mask.to(device=dev))
    valid2d = m1d[:, None] & m1d[None, :]
    _, far_mask = gate85.gate84._band_and_far_masks(n, m1d, int(band_w))
    use_tri = bool(act.is_cuda and gate85._HAS_TRITON)
    out = torch.empty_like(act)
    for c0 in range(0, c, int(c_chunk)):
        c1 = min(c0 + int(c_chunk), c)
        xc = act[:, :, c0:c1].permute(2, 0, 1).to(torch.float32).contiguous()
        r, col, fam = gate85._compute_rc_and_far_amax(xc, m1d, band_w=band_w, valid2d=valid2d, far_mask=far_mask)
        fwd_c, _ = gate85.polymer_46_pack(xc, r, col, fam, m1d, band_w=band_w, epilogue_bits=0, strip_rc=False, use_triton=use_tri)
        out[:, :, c0:c1].copy_(fwd_c.permute(1, 2, 0).to(act.dtype))
    return out


@torch.no_grad()
def _exact_fp32_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, km: torch.Tensor, *, scale: float
) -> torch.Tensor:
    qf, kf, vf = q.float(), k.float(), v.float()
    bf = (bias.unsqueeze(0) if bias.ndim == 3 else bias).float()
    vm = km.bool()[:, None, None, :]
    logits = (torch.einsum("bhqd,bhkd->bhqk", qf, kf) * float(scale) + bf).masked_fill(~vm, float("-inf"))
    has = vm.any(dim=-1, keepdim=True)
    probs = torch.where(vm, torch.softmax(torch.where(has, logits, torch.zeros_like(logits)), dim=-1), 0.0)
    return torch.einsum("bhqk,bhkd->bhqd", probs, vf)


@torch.no_grad()
def _route_qpos_lse(
    lse_qblk: torch.Tensor, valid_m: torch.Tensor, q_pos: torch.Tensor, n_valid: int,
    *, qb: int, kb: int, fine_frac: float, anchor_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """LSE-only routing boosting ``|k - j| <= anchor_w`` before ``topk`` (mirroring ``gate95.route_lse_only_shared``)."""
    del n_valid
    lq = lse_qblk.unsqueeze(0) if lse_qblk.ndim == 3 else lse_qblk
    _, heads, m_q, m_cnt = (int(s) for s in lq.shape)
    dev = lq.device
    vm = valid_m.to(device=dev, dtype=torch.bool).reshape(m_cnt)
    n_valid_m = int(vm.sum().item())
    if n_valid_m == 0:
        return (
            torch.zeros((1, heads, m_q, 1), device=dev, dtype=torch.int32),
            torch.zeros((1, heads, m_q), device=dev, dtype=torch.int32),
            torch.zeros((1, heads, m_q, m_cnt), device=dev, dtype=torch.uint8),
            torch.zeros((heads, m_q, m_cnt), device=dev, dtype=torch.bool),
            0.0,
        )
    k_target = max(1, min(n_valid_m, int(math.ceil(float(fine_frac) * m_cnt))))
    scores = lq[0].float().clamp(-1e8, 1e8).masked_fill(~vm[None, None, :], float("-inf"))
    w = max(0, int(anchor_w))
    loc = torch.zeros((m_q, m_cnt), device=dev, dtype=torch.bool)
    if w > 0:
        kb_idx = torch.arange(m_cnt, device=dev, dtype=torch.long)
        n_q = int(q_pos.numel())
        for qi in range(m_q):
            j_sl = q_pos[qi * qb : min(n_q, (qi + 1) * qb)]
            lo = max(0, (int(j_sl.min().item()) - w) // kb)
            hi = min(m_cnt - 1, (int(j_sl.max().item()) + w) // kb)
            loc[qi] = (kb_idx >= lo) & (kb_idx <= hi)
        scores_sel = torch.where(loc[None, :, :] & vm[None, None, :], torch.full_like(scores, 1e9), scores)
    else:
        scores_sel = scores
    topk_idx = torch.topk(scores_sel, k=k_target, dim=-1, largest=True, sorted=False).indices
    fm = torch.zeros((heads, m_q, m_cnt), device=dev, dtype=torch.bool)
    fm.scatter_(-1, topk_idx, True)
    if w > 0:
        fm |= loc[None, :, :]
    fm &= vm[None, None, :]
    cm = ((~fm) & vm[None, None, :]).unsqueeze(0).to(torch.uint8).contiguous()
    fi, fc, _ = gate94.compact_fine_mask(fm.unsqueeze(0))
    ff = float(fc.float().mean().item() / max(1, n_valid_m))
    return fi, fc, cm, fm, ff


@torch.no_grad()
def _eval_triattn_multipole_variant(
    q_s: torch.Tensor, k_s: torch.Tensor, v_s: torch.Tensor, b_fine: torch.Tensor, b_lse: torch.Tensor,
    km_s: torch.Tensor, r_pos: torch.Tensor, q_pos: torch.Tensor, o_ref: torch.Tensor,
    *, fine_frac: float, min_fine_blocks: int, qb: int = 64, kb: int = 32, anchor_w: int = 16,
    drop_cold: bool = False, fp8_qkvp: bool = True, ref_top20_mask: torch.Tensor | None = None,
) -> tuple[dict[str, float], torch.Tensor]:
    n_valid = int(k_s.shape[2])
    m_cnt = math.ceil(n_valid / kb)
    scale = float(q_s.shape[-1]) ** -0.5
    valid_k = km_s[0].bool()
    lse_b = gate95.compute_block_lse_fast(b_lse, valid_k=valid_k, block_size=kb)
    lse_qblk = gate95.compute_qblk_lse_fast(lse_b, q_block_size=qb)
    pad_k = m_cnt * kb - n_valid
    valid_m = (F.pad(valid_k, (0, pad_k), value=False) if pad_k else valid_k).reshape(m_cnt, kb).any(dim=-1)
    eff_frac = clamp_min_fine_frac(fine_frac, min_fine_blocks, m_cnt)
    fi, fc, cm, fm, mean_ff = _route_qpos_lse(
        lse_qblk, valid_m, q_pos, n_valid, qb=qb, kb=kb, fine_frac=eff_frac, anchor_w=anchor_w,
    )
    qh, kh, vh = q_s.to(torch.bfloat16), k_s.to(torch.bfloat16), v_s.to(torch.bfloat16)
    if fp8_qkvp:
        qh, kh, vh = _prequant_qkv_fp8_dq(qh, kh, vh)
    km_u8 = km_s.to(torch.uint8)
    k_bar, v_bar = (None, None) if drop_cold else gate95.compute_block_kv_means_fast(kh, vh, km_u8, block_size=kb)[:2]
    a_lo = torch.clamp((r_pos.to(torch.int32) - anchor_w) // kb, min=0) if anchor_w > 0 else None
    a_hi = torch.clamp((r_pos.to(torch.int32) + anchor_w) // kb, max=m_cnt - 1) if anchor_w > 0 else None
    fn = _fp8p_multipole_flash_attention_triton if q_s.is_cuda else _fp8p_multipole_flash_attention_ref
    o_c = fn(
        qh, kh, vh, b_fine.to(torch.bfloat16), k_bar, v_bar, None if drop_cold else lse_b,
        fi, fc, cm, km_u8, scale=scale, q_block_size=qb, k_block_size=kb,
        drop_cold=drop_cold, fp8_p=fp8_qkvp, row_anchor_lo=a_lo, row_anchor_hi=a_hi,
    ).float()
    rel_rmse = float((o_c - o_ref).norm().item() / max(float(o_ref.norm().item()), 1e-12))
    cos = float(F.cosine_similarity(o_c.reshape(-1), o_ref.reshape(-1), dim=0).item())
    overlap = 1.0 if ref_top20_mask is None else float((fm & ref_top20_mask).sum().item() / max(1, int(ref_top20_mask.sum().item())))
    return {"rel_rmse": round(rel_rmse, 6), "cos": round(cos, 6), "top20_lse_overlap": round(overlap, 6), "fine_frac": round(mean_ff, 6)}, fm


def run_stage_l2_probe(args: argparse.Namespace, models: Sequence[str], case_spec: bench_driver.CaseSpec) -> dict[str, Any]:
    """Run Check A1 (epilogue vs 4-bit bias ablation) and Check B (all-block sweep + DP + diff INT4 LSE)."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage l2_probe")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without CUDA GPU")

    summary: dict[str, Any] = {
        "gate": "gate106_l2_probe", "commit": _git_head(), "hostname": socket.gethostname(),
        "case": case_spec.name, "models": {},
    }
    dp_schedules: dict[str, Any] = {"gate": "gate106_dp_schedule", "case": case_spec.name, "schedules": {}}

    for model_name in models:
        bpath = case_spec.batch_for(model_name)
        if bpath is None or not bpath.is_file():
            raise FileNotFoundError(f"missing batch for {model_name}/{case_spec.name}")
        wl = bench_driver._effective_workload(args, model_name)
        recycles, steps = int(wl["recycles"]), int(wl["steps"])
        args.model, args.seed = model_name, 1
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

        a1_rows: list[dict[str, Any]] = []
        b_trunk_errs: dict[int, dict[str, list[float]]] = {}
        b_diff_rows: list[dict[str, Any]] = []
        a1_blocks = set(CHECK_A1_BLOCKS[model_name])
        last_pass = max(0, recycles)
        st: dict[str, Any] = {
            "pass_idx": -1, "in_pf": False, "blk": -1, "n_blks": 0,
            "diff_step": -1, "in_dt": False, "d_blk": 0, "prev_c": None, "cur_c": None,
        }
        orig_pf, orig_ta = trunk_gpu.pairformer_stack, trunk_gpu.triangle_attention

        @torch.no_grad()
        def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
            if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
                return orig_pf(blocks, pair, single, pair_mask, seq_mask, policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias)
            st["pass_idx"] += 1
            st["in_pf"], st["n_blks"] = True, len(blocks)
            pw = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            sw = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
            try:
                for bi, bw in enumerate(blocks):
                    st["blk"] = bi
                    pw, sw = trunk_gpu._pairformer_iteration(bw, pw, pair_mask, sw, seq_mask, policy, conventions, extra_logit_bias)
                return pw, sw
            finally:
                st["in_pf"], st["blk"] = False, -1

        @torch.no_grad()
        def w_ta(w, act, pair_mask, *, transpose: bool, policy, conventions):
            if st["in_pf"] and (st["pass_idx"] == last_pass or (st["pass_idx"] == 0 and st["blk"] in a1_blocks)):
                bi, pi = int(st["blk"]), int(st["pass_idx"])
                ext = gate93._extract_valid_triattn_qkvb(
                    act, pair_mask, w, transpose=transpose, conventions=conventions,
                    sample_rows=int(args.sample_rows), sample_queries=int(args.sample_queries), block_unit=64,
                )
                if ext is not None:
                    q_s, k_s, v_s, b_s, km_s, r_pos, q_pos, _ = ext
                    o_ref = _exact_fp32_attn(q_s, k_s, v_s, b_s, km_s, scale=float(q_s.shape[-1]) ** -0.5)
                    if bi in a1_blocks and pi in (0, last_pass):
                        z4 = _pack_z4_nnc(act, pair_mask, band_w=16, c_chunk=int(args.c_chunk))
                        ext4 = gate93._extract_valid_triattn_qkvb(
                            z4, pair_mask, w, transpose=transpose, conventions=conventions,
                            sample_rows=int(args.sample_rows), sample_queries=int(args.sample_queries), block_unit=64,
                        )
                        b_z4 = b_s if ext4 is None else ext4[3]
                        del z4, ext4
                        m_epi, ref_m = _eval_triattn_multipole_variant(
                            q_s, k_s, v_s, b_s, b_s, km_s, r_pos, q_pos, o_ref,
                            fine_frac=float(args.fine_frac), min_fine_blocks=int(args.min_fine_blocks),
                        )
                        m_lse_z4b, _ = _eval_triattn_multipole_variant(
                            q_s, k_s, v_s, b_z4, b_s, km_s, r_pos, q_pos, o_ref,
                            fine_frac=float(args.fine_frac), min_fine_blocks=int(args.min_fine_blocks), ref_top20_mask=ref_m,
                        )
                        m_z4, _ = _eval_triattn_multipole_variant(
                            q_s, k_s, v_s, b_z4, b_z4, km_s, r_pos, q_pos, o_ref,
                            fine_frac=float(args.fine_frac), min_fine_blocks=int(args.min_fine_blocks), ref_top20_mask=ref_m,
                        )
                        m_drop, _ = _eval_triattn_multipole_variant(
                            q_s, k_s, v_s, b_s, b_s, km_s, r_pos, q_pos, o_ref,
                            fine_frac=float(args.fine_frac), min_fine_blocks=int(args.min_fine_blocks), drop_cold=True, ref_top20_mask=ref_m,
                        )
                        a1_rows.append({
                            "pass_idx": pi, "block_idx": bi, "orientation": "end" if transpose else "start",
                            "epilogue_B_and_LSE": m_epi, "epilogue_LSE_z4_B": m_lse_z4b,
                            "z4_B_and_LSE": m_z4, "block_drop_20": m_drop,
                        })
                    if pi == last_pass:
                        f_errs = [
                            _eval_triattn_multipole_variant(
                                q_s, k_s, v_s, b_s, b_s, km_s, r_pos, q_pos, o_ref,
                                fine_frac=f, min_fine_blocks=1,
                            )[0]["rel_rmse"]
                            for f in CHECK_B_FRACS
                        ]
                        b_trunk_errs.setdefault(bi, {})["end" if transpose else "start"] = f_errs
            return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

        def _probe_diff_block(q_b, k_b, v_b, b_htt, km_bt, scale: float) -> None:
            if st["diff_step"] not in DIFF_PROBE_STEPS:
                return
            c_pair = st["cur_c"]
            sl = gate93._slice_valid_diff_tensors(
                q_b, k_b, v_b, b_htt, km_bt,
                None if c_pair is None else c_pair[0], None if c_pair is None else c_pair[1], block_sizes=(32,),
            )
            if sl is None:
                return
            q_v, k_v, v_v, b_v, vm_v, _, c_masks, _ = sl
            o_ref = _exact_fp32_attn(q_v, k_v, v_v, b_v, vm_v, scale=scale)
            c3d = None if not c_masks else c_masks[32][None]
            rec: dict[str, Any] = {"step": int(st["diff_step"]), "block_idx": int(st["d_blk"]), "variants": {}}
            for dt in ("bf16", "fp32"):
                for u3d in (False, True):
                    cache = UniformInt4LseCache(block_size=32, static_frac=0.20, min_fine_blocks=int(args.min_fine_blocks), lse_dtype=dt, use_3d_union=u3d)
                    cache.add_block(0, b_v, valid_k=vm_v[0])
                    fi, fc, cm, ff = cache.routing_for_block(0, step_3d_qmask=c3d, high_noise=False)
                    k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(k_v, v_v, vm_v, block_size=32)
                    b_fine_blk = cache.unpack_block_bias(0)
                    o_c = gate95.fast_multipole_flash_attention(
                        q_v, k_v, v_v, b_fine_blk, k_bar, v_bar, cache.lse_l[0], fi, fc, cm, vm_v,
                        scale=scale, q_block_size=32, k_block_size=32, drop_cold=False, batch_group=None,
                    ).float()
                    del b_fine_blk
                    err = float((o_c - o_ref).norm().item() / max(float(o_ref.norm().item()), 1e-12))
                    cos = float(F.cosine_similarity(o_c.reshape(-1), o_ref.reshape(-1), dim=0).item())
                    rec["variants"][f"{dt}_{'3d_union' if u3d else 'static'}"] = {"rel_rmse": round(err, 6), "cos": round(cos, 6), "fine_frac": round(ff, 6)}
            b_diff_rows.append(rec)

        patches: list[tuple[Any, str, Any]] = [(trunk_gpu, "pairformer_stack", w_pf), (trunk_gpu, "triangle_attention", w_ta)]
        if model_name == "af3":
            o_dh, o_dt, o_fsa = af3_diff.diffusion_head, af3_diff.diffusion_transformer, attention_ops.flash_self_attention

            @torch.no_grad()
            def w_af3_dh(p, pos_n, nl, b, emb, *a, **kw):
                st["diff_step"] += 1
                st["cur_c"] = st["prev_c"] if st["prev_c"] is not None else af3_diff._token_centroids_3d(pos_n.detach(), b["pred_dense_atom_mask"], b["seq_mask"])
                den = o_dh(p, pos_n, nl, b, emb, *a, **kw)
                st["prev_c"] = af3_diff._token_centroids_3d(den.detach(), b["pred_dense_atom_mask"], b["seq_mask"])
                return den

            @torch.no_grad()
            def w_af3_dt(p, act, mask, sc, pc, *a, **kw):
                st["in_dt"], st["d_blk"] = True, 0
                try:
                    return o_dt(p, act, mask, sc, pc, *a, **kw)
                finally:
                    st["in_dt"] = False

            @torch.no_grad()
            def w_fsa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
                if st["in_dt"] and st["diff_step"] in DIFF_PROBE_STEPS:
                    toks, hds = int(q.shape[-3]), int(q.shape[-2])
                    to_bh = lambda t: t.reshape(-1, toks, hds, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
                    if isinstance(pair_logits, torch.Tensor):
                        b_htt = pair_logits
                    else:
                        b_htt = torch.empty((hds, toks, toks), device=q.device, dtype=torch.bfloat16)
                        qb_r = int(query_band_rows or 64)
                        for r0 in range(0, toks, qb_r):
                            b_htt[:, r0 : min(r0 + qb_r, toks), :].copy_(bias_rows(slice(r0, min(r0 + qb_r, toks))).to(torch.bfloat16))
                    _probe_diff_block(to_bh(q), to_bh(k), to_bh(v), b_htt, (mask != 0).reshape(-1, toks), scale=1.0)
                    st["d_blk"] += 1
                return o_fsa(q, k, v, mask, pair_logits, backend, mask_mode=mask_mode, bias_rows=bias_rows, query_band_rows=query_band_rows)

            patches.extend([(af3_diff, "diffusion_head", w_af3_dh), (af3_diff, "diffusion_transformer", w_af3_dt), (attention_ops, "flash_self_attention", w_fsa)])
        else:
            o_den, o_tt, o_apb = boltz2_dm.denoise, boltz2_dm.token_transformer, boltz2_atom.attention_pair_bias

            @torch.no_grad()
            def w_b2_den(p, noised, sigma, si, st_t, feats, cond, *a, **kw):
                st["diff_step"] += 1
                st["cur_c"] = st["prev_c"] if st["prev_c"] is not None else boltz2_dm.token_centroids_3d(noised.detach(), feats)
                den = o_den(p, noised, sigma, si, st_t, feats, cond, *a, **kw)
                st["prev_c"] = boltz2_dm.token_centroids_3d(den.detach(), feats)
                return den

            @torch.no_grad()
            def w_b2_tt(p, a_t, s_t, cond, mask, *, multiplicity: int, packed_logit_blocks=None):
                st["in_dt"], st["d_blk"] = True, 0
                try:
                    return o_tt(p, a_t, s_t, cond, mask, multiplicity=multiplicity, packed_logit_blocks=packed_logit_blocks)
                finally:
                    st["in_dt"] = False

            @torch.no_grad()
            def w_b2_apb(p, s_t, bias, km, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
                if st["in_dt"] and st["diff_step"] in DIFF_PROBE_STEPS and isinstance(bias, torch.Tensor):
                    bs, wd = int(s_t.shape[0]), int(s_t.shape[-1])
                    hd = wd // int(num_heads)
                    qh = boltz2_atom._linear(p, "proj_q", s_t, bias=True).view(bs, -1, num_heads, hd).permute(0, 2, 1, 3)
                    kh = boltz2_atom._linear(p, "proj_k", k_in).view(bs, -1, num_heads, hd).permute(0, 2, 1, 3)
                    vh = boltz2_atom._linear(p, "proj_v", k_in).view(bs, -1, num_heads, hd).permute(0, 2, 1, 3)
                    _probe_diff_block(qh, kh, vh, bias[0].permute(2, 0, 1).contiguous(), (km != 0).reshape(bs, -1), scale=hd**-0.5)
                    st["d_blk"] += 1
                return o_apb(p, s_t, bias, km, k_in, num_heads=num_heads, multiplicity=multiplicity, attention_backend=attention_backend)

            patches.extend([(boltz2_dm, "denoise", w_b2_den), (boltz2_dm, "token_transformer", w_b2_tt), (boltz2_atom, "attention_pair_bias", w_b2_apb)])

        with _patched_attrs(patches):
            gate79._run_fold_forward(model_name, params, config, batch, args, recycles=recycles, steps=steps, samples=1)
        del params, batch
        if device.type == "cuda":
            torch.cuda.empty_cache()

        block_err_mat = [
            [math.sqrt(sum(v[fi] ** 2 for v in b_trunk_errs[bi].values()) / max(1, len(b_trunk_errs[bi]))) for fi in range(len(CHECK_B_FRACS))]
            for bi in sorted(b_trunk_errs)
        ]
        idx20 = CHECK_B_FRACS.index(0.20)
        target_err_sq = sum(row[idx20] ** 2 for row in block_err_mat)
        dp_4k = solve_knapsack_dp(block_err_mat, CHECK_B_FRACS, target_err_sq, min_frac=0.0) if block_err_mat else {}
        dp_8k = solve_knapsack_dp(block_err_mat, CHECK_B_FRACS, target_err_sq, min_frac=EIGHT_K_MIN_FRAC) if block_err_mat else {}
        summary["models"][model_name] = {
            "tokens": int(tokens_actual), "check_a1": a1_rows,
            "check_b_trunk": {"frac_grid": list(CHECK_B_FRACS), "block_errors": block_err_mat, "dp_unfloored_4k": dp_4k, "dp_floored_8k": dp_8k},
            "check_b_diffusion": b_diff_rows,
        }
        dp_schedules["schedules"][model_name] = dp_4k.get("optimal_fracs", [])

    bench_driver._write_json_atomic(args.out_dir / "gate106_l2_summary.json", summary)
    bench_driver._write_json_atomic(args.out_dir / "gate106_dp_schedule.json", dp_schedules)
    return summary


# ------------------------------------------------------------------ Stage: l3_fold (Stacked Patcher, Worker & Driver)


@contextlib.contextmanager
def patch_gate106_stacked(
    *,
    model_name: str,
    fine_frac: float,
    min_fine_blocks: int,
    lse_dtype: str,
    diff_3d_union: bool,
    per_layer_k_json: Path | None,
    c_chunk: int = 16,
    samples_expected: int = 1,
    counts: dict[str, int],
    telemetry_list: list[dict[str, Any]],
    diff_telemetry: dict[str, Any],
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Patch trunk (EpilogueCapture + NVFP4 TriMul + FP8 Bias-LSE TriAttn) and diffusion (Uniform INT4 LSE)."""
    orig_pf = trunk_gpu.pairformer_stack
    diff_cache = UniformInt4LseCache(
        block_size=32, static_frac=fine_frac, min_fine_blocks=min_fine_blocks,
        lse_dtype=lse_dtype, use_3d_union=diff_3d_union,
    )
    d_st: dict[str, Any] = {
        "call_idx": 0, "in_dt": False, "blk": 0, "t_hat": 0.0, "prev_c": {}, "step_3d_qmask": None,
    }

    @torch.no_grad()
    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy: FastPolicy, conventions, inplace: bool = False, extra_logit_bias=None):
        if len(blocks) < int(min_blocks):
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf(blocks, pair, single, pair_mask, seq_mask, policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias)
        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"
        use_triton = bool(pair_buf.is_cuda and gate85._HAS_TRITON)
        fv = bool(conventions.triangle_multiplication_fast_variance)
        ta_conv = conventions.triangle_attention()
        k_sched = load_per_layer_k_schedule(per_layer_k_json, model_name, len(blocks), fine_frac)

        mgr = EpilogueCaptureFeedbackManager(
            pair_buf, pair_mask, band_w=16, lag=1, select_mode="top_p", select_param=0.20,
            host_bits=8, tile_size=16, use_triton=use_triton, c_chunk=int(c_chunk),
            d2h_mode="dense", d2h_param=1.0, d2h_bits=0,
        )
        clean_z = torch.empty_like(pair_buf)
        counts["state_init_packs"] = counts.get("state_init_packs", 0) + 1
        try:
            for l_idx, w in enumerate(blocks):
                k_l = float(k_sched[l_idx])
                mgr.reconstruct_fwd_into(pair_buf)
                delta = gate79.nvfp4_bulk_triangle_multiplication(
                    pair_buf, pair_mask, w.pair.triangle_multiplication_outgoing, outgoing=True,
                    band_rows=policy.trimul_band_rows, contraction=policy.trimul_contraction,
                    backend=eff_backend, fast_variance=fv, residual=False,
                )
                mgr.integrate_delta(delta)
                del delta

                mgr.reconstruct_fwd_into(pair_buf)
                delta = gate79.nvfp4_bulk_triangle_multiplication(
                    pair_buf, pair_mask, w.pair.triangle_multiplication_incoming, outgoing=False,
                    band_rows=policy.trimul_band_rows, contraction=policy.trimul_contraction,
                    backend=eff_backend, fast_variance=fv, residual=False,
                )
                mgr.integrate_delta(delta, capture_clean_out=clean_z)
                del delta

                mgr.reconstruct_fwd_into(pair_buf)
                delta = fp8_multipole_triangle_attention(
                    pair_buf, pair_mask, w.pair.triangle_attention_starting, bias_act=clean_z,
                    transpose=False, band_rows=policy.band_rows, backend=eff_backend,
                    fine_frac=k_l, min_fine_blocks=min_fine_blocks, residual=False, telemetry=counts, **ta_conv,
                )
                mgr.integrate_delta(delta, capture_clean_out=clean_z)
                del delta

                mgr.reconstruct_fwd_into(pair_buf)
                delta = fp8_multipole_triangle_attention(
                    pair_buf, pair_mask, w.pair.triangle_attention_ending, bias_act=clean_z,
                    transpose=True, band_rows=policy.band_rows, backend=eff_backend,
                    fine_frac=k_l, min_fine_blocks=min_fine_blocks, residual=False, telemetry=counts, **ta_conv,
                )
                mgr.integrate_delta(delta)
                del delta

                mgr.reconstruct_fwd_into(pair_buf)
                delta = gate79._pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                mgr.integrate_delta(delta)
                del delta

                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf)
                    single_buf = gate79._run_single_track_block(w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias)

            mgr.reconstruct_total_conserved_into(pair_buf)
            telemetry_list.append(mgr.telemetry_summary())
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf
        finally:
            del clean_z
            mgr.close()

    patches: list[tuple[Any, str, Any]] = [(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]
    if model_name == "af3":
        o_st, o_dh, o_dt, o_fsa = af3_diff.diffusion_static, af3_diff.diffusion_head, af3_diff.diffusion_transformer, attention_ops.flash_self_attention

        @torch.no_grad()
        def w_af3_st(p, batch, emb, *a, **kw):
            static = o_st(p, batch, emb, *a, **kw)
            diff_cache.precompute_from_af3_static(
                static,
                valid_k=batch["seq_mask"].to(device=batch["pred_dense_atom_mask"].device, dtype=torch.bool),
                release_dense=True,
            )
            diff_telemetry["diff_lse_precompute_s"] = round(diff_cache.precompute_s, 4)
            return static

        @torch.no_grad()
        def w_af3_dh(p, pos_n, nl, batch, emb, *a, **kw):
            ci = int(d_st["call_idx"])
            d_st["call_idx"] = ci + 1
            slot = 0 if pos_n.ndim == 4 else (ci % max(1, int(samples_expected)))
            t_hat = gate92.extract_noise_level(nl)
            d_st["t_hat"] = t_hat
            if (not diff_3d_union) or t_hat > diff_cache.noise_cutoff:
                d_st["step_3d_qmask"] = None
            else:
                c_cur, tv_cur = d_st["prev_c"].get(slot) or af3_diff._token_centroids_3d(pos_n.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"])
                d_st["step_3d_qmask"] = gate95.compute_3d_contact_qblk_mask(c_cur, tv_cur, q_block_size=32, k_block_size=32, r_cut=12.0)
            den = o_dh(p, pos_n, nl, batch, emb, *a, **kw)
            if diff_3d_union:
                d_st["prev_c"][slot] = af3_diff._token_centroids_3d(den.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"])
            return den

        @torch.no_grad()
        def w_af3_dt(p, act, mask, sc, pc, *a, **kw):
            prev = (d_st["in_dt"], d_st["blk"])
            d_st["in_dt"], d_st["blk"] = True, 0
            try:
                return o_dt(p, act, mask, sc, pc, *a, **kw)
            finally:
                d_st["in_dt"], d_st["blk"] = prev

        @torch.no_grad()
        def w_fsa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
            if not d_st["in_dt"]:
                return o_fsa(q, k, v, mask, pair_logits, backend, mask_mode=mask_mode, bias_rows=bias_rows, query_band_rows=query_band_rows)
            bi = int(d_st["blk"])
            d_st["blk"] = bi + 1
            lead, toks, hds = q.shape[:-3], int(q.shape[-3]), int(q.shape[-2])
            orig_dt = v.dtype
            to_bh = lambda t: t.reshape(-1, toks, hds, t.shape[-1]).permute(0, 2, 1, 3).contiguous()  # noqa: E731
            qh, kh, vh = to_bh(q), to_bh(k), to_bh(v)
            km_bt = (mask != 0).reshape(-1, toks).expand(int(qh.shape[0]), toks)
            if bi not in diff_cache.lse_l:
                if isinstance(pair_logits, torch.Tensor):
                    eb = pair_logits
                else:
                    eb = torch.empty((hds, toks, toks), device=q.device, dtype=torch.bfloat16)
                    qb_r = int(query_band_rows or 64)
                    for r0 in range(0, toks, qb_r):
                        eb[:, r0 : min(r0 + qb_r, toks), :].copy_(bias_rows(slice(r0, min(r0 + qb_r, toks))).to(torch.bfloat16))
                diff_cache.add_block(bi, eb, valid_k=km_bt[0])
            hi_n = float(d_st["t_hat"]) > diff_cache.noise_cutoff
            fi, fc, cm, ff = diff_cache.routing_for_block(bi, step_3d_qmask=d_st["step_3d_qmask"], high_noise=hi_n)
            k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(kh, vh, km_bt, block_size=32)
            b_fine_blk = diff_cache.unpack_block_bias(bi)
            out_bh = gate95.fast_multipole_flash_attention(
                qh, kh, vh, b_fine_blk, k_bar, v_bar, diff_cache.lse_l[bi], fi, fc, cm, km_bt,
                scale=1.0, q_block_size=32, k_block_size=32, drop_cold=False, batch_group=None,
                allow_tf32=attention_ops._tf32_allowed(),
            )
            del b_fine_blk
            diff_telemetry["diff_calls"] = diff_telemetry.get("diff_calls", 0) + 1
            diff_telemetry["_diff_ff_sum"] = diff_telemetry.get("_diff_ff_sum", 0.0) + ff
            return out_bh.permute(0, 2, 1, 3).reshape(*lead, toks, hds * vh.shape[-1]).to(orig_dt)

        patches.extend([(af3_diff, "diffusion_static", w_af3_st), (af3_diff, "diffusion_head", w_af3_dh), (af3_diff, "diffusion_transformer", w_af3_dt), (attention_ops, "flash_self_attention", w_fsa)])
    else:
        o_dc, o_den, o_tt, o_apb = boltz2_dm.diffusion_conditioning, boltz2_dm.denoise, boltz2_dm.token_transformer, boltz2_atom.attention_pair_bias

        @torch.no_grad()
        def w_b2_dc(p, st_t, zt, rpe, feats, *a, **kw):
            cond = o_dc(p, st_t, zt, rpe, feats, *a, **kw)
            diff_cache.precompute_from_boltz2_cond(cond, valid_k=feats["token_pad_mask"][0].to(device=cond.q.device, dtype=torch.bool))
            diff_telemetry["diff_lse_precompute_s"] = round(diff_cache.precompute_s, 4)
            return cond

        @torch.no_grad()
        def w_b2_den(p, noised, sigma, si, st_t, feats, cond, *a, **kw):
            t_hat = gate92.extract_noise_level(sigma)
            d_st["t_hat"] = t_hat
            if (not diff_3d_union) or t_hat > diff_cache.noise_cutoff:
                d_st["step_3d_qmask"] = None
            else:
                c_cur, tv_cur = d_st["prev_c"].get(0) or boltz2_dm.token_centroids_3d(noised.detach(), feats)
                d_st["step_3d_qmask"] = gate95.compute_3d_contact_qblk_mask(c_cur, tv_cur, q_block_size=32, k_block_size=32, r_cut=12.0)
            den = o_den(p, noised, sigma, si, st_t, feats, cond, *a, **kw)
            if diff_3d_union:
                d_st["prev_c"][0] = boltz2_dm.token_centroids_3d(den.detach(), feats)
            return den

        @torch.no_grad()
        def w_b2_tt(p, a_t, s_t, cond, mask, *, multiplicity: int, packed_logit_blocks=None):
            if packed_logit_blocks is not None:
                return o_tt(p, a_t, s_t, cond, mask, multiplicity=multiplicity, packed_logit_blocks=packed_logit_blocks)
            prev = (d_st["in_dt"], d_st["blk"])
            d_st["in_dt"] = True
            try:
                for layer in range(int(cond.fold.num_layers)):
                    d_st["blk"] = layer
                    b_in = _USE_CACHED_INT4_BIAS if (layer in diff_cache.l_int4_packed) else cond.layer_bias(layer)
                    a_t = boltz2_dm.diffusion_transformer_layer(
                        p.child(f"layers.{layer}"), a_t, s_t, b_in, mask,
                        num_heads=cond.num_heads, multiplicity=multiplicity, attention_backend=cond.backend,
                    )
                return a_t
            finally:
                d_st["in_dt"], d_st["blk"] = prev

        @torch.no_grad()
        def w_b2_apb(p, s_t, bias, km, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
            if not d_st["in_dt"]:
                return o_apb(p, s_t, bias, km, k_in, num_heads=num_heads, multiplicity=multiplicity, attention_backend=attention_backend)
            bi = int(d_st["blk"])
            bs, wd = int(s_t.shape[0]), int(s_t.shape[-1])
            hd = wd // int(num_heads)
            qh = boltz2_atom._linear(p, "proj_q", s_t, bias=True).view(bs, -1, num_heads, hd).permute(0, 2, 1, 3).contiguous()
            kh = boltz2_atom._linear(p, "proj_k", k_in).view(bs, -1, num_heads, hd).permute(0, 2, 1, 3).contiguous()
            v_raw = boltz2_atom._linear(p, "proj_v", k_in)
            vh = v_raw.view(bs, -1, num_heads, hd).permute(0, 2, 1, 3).contiguous()
            g = torch.sigmoid(boltz2_atom._linear(p, "proj_g", s_t))
            km_bt = (km != 0).reshape(bs, int(qh.shape[2]))
            if bi not in diff_cache.lse_l:
                assert isinstance(bias, torch.Tensor)
                diff_cache.add_block(bi, bias[0].permute(2, 0, 1).contiguous(), valid_k=km_bt[0])
            hi_n = float(d_st["t_hat"]) > diff_cache.noise_cutoff
            fi, fc, cm, ff = diff_cache.routing_for_block(bi, step_3d_qmask=d_st["step_3d_qmask"], high_noise=hi_n)
            k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(kh, vh, km_bt, block_size=32)
            b_fine_blk = diff_cache.unpack_block_bias(bi)
            out_bh = gate95.fast_multipole_flash_attention(
                qh, kh, vh, b_fine_blk, k_bar, v_bar, diff_cache.lse_l[bi], fi, fc, cm, km_bt,
                scale=hd**-0.5, q_block_size=32, k_block_size=32, drop_cold=False, batch_group=None,
                allow_tf32=attention_ops._tf32_allowed(),
            )
            del b_fine_blk
            diff_telemetry["diff_calls"] = diff_telemetry.get("diff_calls", 0) + 1
            diff_telemetry["_diff_ff_sum"] = diff_telemetry.get("_diff_ff_sum", 0.0) + ff
            out_s = (out_bh.permute(0, 2, 1, 3).reshape(bs, -1, wd).to(v_raw.dtype) * g)
            return boltz2_atom._linear(p, "proj_o", out_s)

        patches.extend([(boltz2_dm, "diffusion_conditioning", w_b2_dc), (boltz2_dm, "denoise", w_b2_den), (boltz2_dm, "token_transformer", w_b2_tt), (boltz2_atom, "attention_pair_bias", w_b2_apb)])

    try:
        with _patched_attrs(patches):
            yield
    finally:
        diff_cache.clear()


def run_worker_fold(args: argparse.Namespace) -> int:
    model_name = str(args.worker_model)
    gate80.validate_models((model_name,))
    seed = int(args.worker_seed)
    args.model, args.seed = model_name, seed
    cell_dir = (
        Path(args.worker_cell_dir)
        if args.worker_cell_dir
        else (Path(args.out_dir) / "l3_folds" / model_name / ARM_NAME / str(args.worker_case) / f"seed-{seed}")
    )
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path, status_path = cell_dir / "record.json", cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    wl = bench_driver._effective_workload(args, model_name)
    recycles, steps, samples = int(wl["recycles"]), int(wl["steps"]), int(wl["samples"])
    sig: dict[str, Any] = {
        "gate": "gate106_covgraph_biaslse", "model": model_name, "arm": ARM_NAME,
        "case": str(args.worker_case), "tokens": int(args.worker_tokens), "seed": seed,
        "lse_dtype": str(args.lse_dtype), "fine_frac": float(args.fine_frac),
        "min_fine_blocks": int(args.min_fine_blocks), "diff_3d_union": bool(args.diff_3d_union),
        "per_layer_k_json": None if args.per_layer_k_json is None else str(args.per_layer_k_json),
        "recycles": recycles, "steps": steps, "samples": samples, "backend": str(args.backend),
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_rec: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION, "program": f"resfold-gate106-{ARM_NAME}",
        "resfold_commit": e2e_driver._git_commit(), "model": model_name, "arm": ARM_NAME, "gate79_arm": ARM_NAME,
        "backend": str(args.backend), "case": str(args.worker_case), "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens), "seed": seed, "device": str(device), "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {"recycles": recycles, "trunk_passes": recycles + 1, "steps": steps,
                     "samples": samples, "warmup": 0, "repeats": 1,
                     "band_rows": int(args.band_rows), "trimul_band": int(args.trimul_band)},
        "config_signature": sig, "reference_cif": args.worker_ref_cif or None, "fold_input": args.worker_fold_input or None,
    }
    try:
        if device.type == "cuda" and gate85._HAS_TRITON:
            gate85._verify_triton_parity_on_cuda(device)
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_rec["tokens"] = int(tokens_actual)
        tracker = e2e_driver._PhaseTracker(device)
        counts: dict[str, int] = {}
        tel_list: list[dict[str, Any]] = []
        diff_tel: dict[str, Any] = {}
        t0 = time.perf_counter()
        tracker.start_run()
        with patch_gate106_stacked(
            model_name=model_name, fine_frac=float(args.fine_frac), min_fine_blocks=int(args.min_fine_blocks),
            lse_dtype=str(args.lse_dtype), diff_3d_union=bool(args.diff_3d_union),
            per_layer_k_json=args.per_layer_k_json, c_chunk=int(args.c_chunk),
            samples_expected=samples, counts=counts, telemetry_list=tel_list, diff_telemetry=diff_tel,
        ):
            out = gate79._run_fold_forward(
                model_name, params, config, batch, args,
                recycles=recycles, steps=steps, samples=samples, tracker=tracker,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 106 L3 forward")
        s_info = bench_driver.write_predicted_structures(
            model_name=model_name, case_name=str(args.worker_case), seed=seed, batch=batch, out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        n_ph = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        allocs = [float(v["peak_allocated_gib"]) for v in n_ph.values() if v.get("peak_allocated_gib") is not None]
        resvs = [float(v["peak_reserved_gib"]) for v in n_ph.values() if v.get("peak_reserved_gib") is not None]
        diff_calls = max(1, int(diff_tel.get("diff_calls", 0)))
        diff_tel["mean_diff_fine_frac"] = round(float(diff_tel.pop("_diff_ff_sum", 0.0)) / diff_calls, 6)
        ta_calls = max(1, int(counts.get("triattn_calls", 0)))
        counts["mean_triattn_fine_frac"] = round(float(counts.pop("_triattn_ff_sum", 0.0)) / ta_calls, 6)
        rec = {
            **base_rec, "status": "fit", "failure_class": None, "first_error_line": None,
            "atoms": s_info.get("real_atoms"), "timing": timing_summary([wall], warmup=False),
            "memory": {"peak_allocated_gib": round(max(allocs), 6) if allocs else None,
                       "peak_reserved_gib": round(max(resvs), 6) if resvs else None},
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate106_counts": counts, "gate106_feedback_telemetry": gate88._aggregate_telemetry(tel_list),
            "gate106_diff_telemetry": diff_tel, "coords_finite": True, "structures": s_info,
        }
        bench_driver._write_json_atomic(record_path, rec)
        bench_driver._write_json_atomic(status_path, {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "config_signature": sig, "record_path": str(record_path)})
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        st_lbl = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(record_path, {**base_rec, "status": st_lbl, "failure_class": fclass, "first_error_line": fline, "coords_finite": False})
        bench_driver._write_json_atomic(status_path, {"schema_version": bench_driver.SCHEMA_VERSION, "status": st_lbl, "failure_class": fclass, "first_error_line": fline, "config_signature": sig})
        print(f"GATE106_WORKER_FAILED [{st_lbl}] {model_name}/{ARM_NAME}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_l3_fold(args: argparse.Namespace, models: Sequence[str], case_spec: bench_driver.CaseSpec, seeds: Sequence[int]) -> dict[str, Any]:
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage l3_fold")
    folds_dir = args.out_dir / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ran: list[dict[str, Any]] = []
    for seed in seeds:
        for model_name in models:
            bpath = case_spec.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                raise FileNotFoundError(f"missing batch for {model_name}/{case_spec.name}")
            wl = bench_driver._effective_workload(args, model_name)
            cell_dir = folds_dir / model_name / ARM_NAME / case_spec.name / f"seed-{int(seed)}"
            cmd = [
                sys.executable, str(Path(__file__).resolve()), "--worker",
                "--worker-model", model_name, "--worker-case", case_spec.name, "--worker-seed", str(int(seed)),
                "--worker-pdb-id", case_spec.pdb_id or "", "--worker-tokens", str(case_spec.tokens),
                "--worker-batch", str(bpath),
                "--worker-fold-input", "" if case_spec.fold_input is None else str(case_spec.fold_input),
                "--worker-ref-cif", "" if case_spec.reference_cif is None else str(case_spec.reference_cif),
                "--worker-cell-dir", str(cell_dir), "--out-dir", str(args.out_dir),
                "--lse-dtype", str(args.lse_dtype), "--fine-frac", str(args.fine_frac),
                "--min-fine-blocks", str(args.min_fine_blocks),
                "--recycles", str(wl["recycles"]), "--steps", str(wl["steps"]), "--samples", str(wl["samples"]),
                "--band-rows", str(args.band_rows), "--trimul-band", str(args.trimul_band), "--c-chunk", str(args.c_chunk),
                "--device", str(args.device), "--backend", str(args.backend),
            ]
            if args.per_layer_k_json is not None:
                cmd.extend(["--per-layer-k-json", str(args.per_layer_k_json)])
            if args.diff_3d_union:
                cmd.append("--diff-3d-union")
            if args.weights is not None:
                cmd.extend(["--weights", str(args.weights)])
            if args.resume:
                cmd.append("--resume")
            timeout_s = None if int(args.cell_timeout_s) <= 0 else float(args.cell_timeout_s)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
                rc, out_txt, err_txt = int(proc.returncode), proc.stdout or "", proc.stderr or ""
            except subprocess.TimeoutExpired as exc:
                rc = 124
                out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                fclass, fline = bench_driver.classify_failure(exc, timed_out=True)
                cell_dir.mkdir(parents=True, exist_ok=True)
                bench_driver._write_json_atomic(cell_dir / "status.json", {"schema_version": bench_driver.SCHEMA_VERSION, "status": "timeout", "failure_class": fclass, "first_error_line": fline})
            cell_dir.mkdir(parents=True, exist_ok=True)
            (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
            (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
            print(f"[gate106-l3] {model_name}/{ARM_NAME}/{case_spec.name}/seed-{seed}: rc={rc}", flush=True)
            ran.append({"model": model_name, "arm": ARM_NAME, "case": case_spec.name, "seed": int(seed), "returncode": rc, "cell_dir": str(cell_dir)})
    manifest = {"gate": "gate106", "stage": "l3_fold", "commit": _git_head(), "hostname": socket.gethostname(),
                "models": list(models), "case": case_spec.name, "seeds": [int(s) for s in seeds], "ran": ran}
    bench_driver._write_json_atomic(args.out_dir / "gate106_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score & Stage: ncu_bench


def aggregate_model_seed_metrics(
    by_key: Mapping[tuple[str, str, int], Mapping[str, Any]],
    models: Sequence[str],
    seeds: Sequence[int],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Aggregate strict per-model seed medians; any missing or non-finite seed fails cleanly (never dropped)."""
    metric_keys = ("dTM", "dlDDT", "bonds", "angles", "ctrl_angles", "clashes", "ctrl_clashes")
    per_model_meds: dict[str, dict[str, Any]] = {}
    fast_fails: dict[str, Any] = {}
    seed_list = [int(s) for s in seeds]
    for m in models:
        s_rows: list[dict[str, Any]] = []
        missing_seeds: list[int] = []
        for s in seed_list:
            cand = by_key.get((m, ARM_NAME, s))
            ctrl = by_key.get((m, "control_bf16", s))
            if cand is None or ctrl is None:
                missing_seeds.append(s)
                continue
            tm, ctm = _metric_float(cand, "tm_score"), _metric_float(ctrl, "tm_score")
            ld, cld = _metric_float(cand, "lddt"), _metric_float(ctrl, "lddt")
            s_rows.append({
                "coords_finite": bool(cand.get("coords_finite", True)) and cand.get("status") == "fit",
                "dTM": (tm - ctm) if (_is_finite(tm) and _is_finite(ctm)) else None,
                "dlDDT": (ld - cld) if (_is_finite(ld) and _is_finite(cld)) else None,
                "bonds": _metric_float(cand, "bond_outliers_top"),
                "angles": _metric_float(cand, "angle_outliers_top"),
                "ctrl_angles": _metric_float(ctrl, "angle_outliers_top"),
                "clashes": _metric_float(cand, "clashes_top"),
                "ctrl_clashes": _metric_float(ctrl, "clashes_top"),
            })
        if len(s_rows) != len(seed_list) or not s_rows:
            per_model_meds[m] = {
                "coords_finite": False, "missing_seeds": missing_seeds,
                **{k: None for k in metric_keys},
            }
        else:
            per_model_meds[m] = {
                "coords_finite": all(r["coords_finite"] for r in s_rows),
                "missing_seeds": [],
                **{
                    k: (statistics.median([float(r[k]) for r in s_rows]) if all(_is_finite(r[k]) for r in s_rows) else None)
                    for k in metric_keys
                },
            }
        if seed_list == [1]:
            fast_fails[m] = evaluate_fast_fail(per_model_meds[m], m)
    return per_model_meds, fast_fails


def run_stage_score(args: argparse.Namespace, models: Sequence[str], case_spec: bench_driver.CaseSpec, seeds: Sequence[int]) -> dict[str, Any]:
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage score")
    folds_dir = args.out_dir / "l3_folds"
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"l3_folds does not exist under --out-dir: {folds_dir}")
    dir_arms = ["control_bf16", ARM_NAME]
    stage_root = args.out_dir / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir, ctrl_folds_dir=args.ctrl_dir, stage_root=stage_root,
        models=models, dir_arms=dir_arms, cases=[case_spec], seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root, models=list(models), arms=dir_arms, cases=[case_spec],
        seeds=tuple(int(s) for s in seeds), usalign_bin=str(args.usalign), monlib_dir=args.monlib,
        ceilings=None, score_workers=int(args.score_workers), use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"], dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin), dockq_n_cpu=args.dockq_n_cpu,
    )
    kept: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in enriched:
        k = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        od = src_map.get(k)
        if od is not None and (od / "record.json").is_file():
            row["record_path"] = str(od / "record.json")
            row["gate79_arm"] = "ctrl_bf16" if row["arm"] == "control_bf16" else ARM_NAME
            kept.append(row)
            by_key[(str(row["model"]), str(row["arm"]), int(row["seed"]))] = row
    agg = gate80.aggregate_multiseed_l3(kept, seeds=seeds)
    per_model_meds, fast_fails = aggregate_model_seed_metrics(by_key, models, seeds)
    verdict = evaluate_multiseed_verdict(per_model_meds, required_models=models)
    doc = {
        **agg, "gate": "gate106_score", "commit": _git_head(), "hostname": socket.gethostname(),
        "case": case_spec.name, "models": list(models), "seeds": [int(s) for s in seeds],
        "per_model_medians": per_model_meds, "fast_fail": fast_fails, "gate106_verdict": verdict, "rows": kept,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate106_score_summary.json", doc)
    return doc


def run_stage_ncu_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Run 2 untimed warm-up + 4 NVTX-bracketed CUDA TriAttn calls for Nsight Compute profiling."""
    if not torch.cuda.is_available():
        raise RuntimeError("--stage ncu_bench requires a CUDA GPU")
    dev = torch.device("cuda")
    n, h, dim, b = int(args.ncu_n), 4, 32, 4
    scale = dim**-0.5
    gen = torch.Generator(device="cpu").manual_seed(10600)
    q = torch.randn((b, h, n, dim), generator=gen, dtype=torch.bfloat16).to(dev)
    k = torch.randn((b, h, n, dim), generator=gen, dtype=torch.bfloat16).to(dev)
    v = torch.randn((b, h, n, dim), generator=gen, dtype=torch.bfloat16).to(dev)
    bias = (torch.randn((h, n, n), generator=gen, dtype=torch.bfloat16) * 0.5).to(dev)
    km_bool = torch.ones((b, n), device=dev, dtype=torch.bool)
    km_u8 = km_bool.to(torch.uint8)
    km_cute = _pad_mask_16(km_u8)
    out = torch.empty_like(q)
    kern = str(args.ncu_kernel)

    if kern == "bf16_cute":
        if not gate78.is_cute_dsl_available():
            raise RuntimeError("bf16_cute requires CuTe DSL backend on CUDA")
        bias_aligned = _align_bias_last_dim(bias)
        bias_exp = bias_aligned[None].expand(b, h, n, n)
        step_fn = lambda: flash_attention(q, k, v, bias=bias_exp, key_mask=km_cute, scale=scale, mask_mode="where", backend="cute", out=out)  # noqa: E731
    elif kern == "fp8_cute":
        if not gate78.is_cute_dsl_available() or triton is None:
            raise RuntimeError("fp8_cute requires CuTe DSL and Triton on CUDA")
        bias_log2 = _align_bias_last_dim((bias.float() * float(kconst.LOG2_E)).to(torch.bfloat16).contiguous())
        bias_exp = bias_log2[None].expand(b, h, n, n)

        def step_fn():
            qf, sq, kf, sk, vp, sv = gate78.prequant_qkv_fp8_triton(q, k, v)
            return gate78.launch_flash_fp8(
                qf, sq, kf, sk, vp, sv, tk=n, d=dim, bias=bias_exp, key_mask=km_cute,
                scale=scale, mask_mode="where", bias_prescaled_log2=True, out=out,
            )
    elif kern == "nvfp4_gate91":
        from benchmarks.kernels import gate91_sm120_triattn_breakout_trial as gate91

        ext, ext_meta = gate91.g91_cuda.compile_gate91_sm120a_extension()
        sf_layout = int(ext_meta.get("nvfp4_sf_layout", 0))
        runner = gate91.Gate91TriAttnRunner(ext, sf_layout=sf_layout, n_tok=n, band_rows=b, heads=h, dim=dim, device=dev, dtype=torch.bfloat16)
        step_fn = lambda: runner.run_band_attention(  # noqa: E731
            q, k, v, bias, km_u8, mode=gate91.g91_cuda.MODE_FP8QK_NVFP4PV,
            hp_mode=gate91.g91_cuda.HP_MODE_BULK, exp_mode=gate91.g91_cuda.EXP_MODE_MUFU, tau=0.0, skip_thresh=0.0, out=out,
        )
    elif kern == "biaslse_20":
        if triton is None:
            raise RuntimeError("biaslse_20 requires Triton on CUDA")
        qb, kb = 64, 32
        m_cnt = math.ceil(n / kb)
        lse_b = gate95.compute_block_lse_fast(bias, valid_k=km_bool[0], block_size=kb)
        lse_qblk = gate95.compute_qblk_lse_fast(lse_b, q_block_size=qb)
        valid_m = torch.ones((m_cnt,), device=dev, dtype=torch.bool)
        eff_frac = clamp_min_fine_frac(float(args.fine_frac), int(args.min_fine_blocks), m_cnt)
        fi, fc, cm, _, _ = gate95.route_lse_only_shared(lse_qblk, valid_m, q_len=n, k_len=n, q_block_size=qb, k_block_size=kb, fine_frac=eff_frac, anchor_w=16)
        k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(k, v, km_u8, block_size=kb)
        ri = torch.arange(b, device=dev, dtype=torch.int32)
        a_lo, a_hi = torch.clamp((ri - 16) // kb, min=0), torch.clamp((ri + 16) // kb, max=m_cnt - 1)
        step_fn = lambda: gate95.fast_multipole_flash_attention_triton(  # noqa: E731
            q, k, v, bias, k_bar, v_bar, lse_b, fi, fc, cm, km_u8,
            scale=scale, q_block_size=qb, k_block_size=kb, drop_cold=False, row_anchor_lo=a_lo, row_anchor_hi=a_hi, out=out,
        )
    else:
        raise ValueError(f"unsupported --ncu-kernel {kern!r}")

    for _ in range(2):
        step_fn()
    torch.cuda.synchronize(dev)
    torch.cuda.nvtx.range_push("gate106_triattn")
    for _ in range(4):
        step_fn()
    torch.cuda.synchronize(dev)
    torch.cuda.nvtx.range_pop()
    return {"stage": "ncu_bench", "kernel": kern, "n": n, "b": b, "h": h, "d": dim, "out_finite": bool(out.isfinite().all().item())}


# ------------------------------------------------------------------ Stage: check, CLI & Main


def run_stage_check(device_str: str = "cpu") -> dict[str, Any]:
    """Verify Gate 106 invariants on CPU (epilogue capture, conservation, FP8 attn, INT4 LSE, DP, verdicts)."""
    dev = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(10601)
    n, n_val, c = 37, 31, 64
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_val] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32).to(dev)
    valid2d = (m1d[:, None] & m1d[None, :]).to(dev)
    z0 = (torch.randn((n, n, c), generator=gen) * 0.5).to(dev) * pm.unsqueeze(-1)
    z0_bf = z0.to(torch.bfloat16)

    # 1. Epilogue pre-pack bit identity & 100% D2H exact conservation (host_bits=32).
    mgr = EpilogueCaptureFeedbackManager(
        z0_bf, pm, band_w=4, lag=1, select_mode="top_p", select_param=0.20,
        host_bits=32, tile_size=16, use_triton=False, c_chunk=16, d2h_mode="dense",
    )
    deltas = [(torch.randn((n, n, c), generator=gen) * 0.05).to(dev).to(torch.bfloat16) * pm.unsqueeze(-1).to(torch.bfloat16) for _ in range(5)]
    cap = torch.empty_like(z0_bf)
    z_ref = z0_bf.float().clone()
    epi_exact = True
    for d in deltas:
        prev_fwd = mgr.z_fwd_nnc.float().clone()
        arr = mgr.inflight_queue[0]
        exp_upd = prev_fwd + torch.where(valid2d.unsqueeze(-1), d.float(), 0.0)
        if arr is not None:
            corr = torch.zeros((n, n, c), device=dev, dtype=mgr.host_dtype)
            mgr._apply_packet_to_nnc(corr, arr)
            exp_upd = exp_upd + corr.float()
        mgr.integrate_delta(d, capture_clean_out=cap)
        epi_exact = epi_exact and bool(torch.equal(cap, exp_upd.to(torch.bfloat16)))
        z_ref = z_ref + torch.where(valid2d.unsqueeze(-1), d.float(), 0.0)
    rec = torch.empty((n, n, c), device=dev, dtype=torch.float32)
    mgr.reconstruct_total_conserved_into(rec)
    cons_err = float((rec[valid2d] - z_ref[valid2d]).norm().item() / max(float(z_ref[valid2d].norm().item()), 1e-12))
    mgr.close()

    # 2. 100%-fine FP8 multipole attention parity vs exact FP32 ref.
    b_t, h_t, t_t, d_t = 2, 4, 48, 32
    q_t = torch.randn((b_t, h_t, t_t, d_t), generator=gen, dtype=torch.bfloat16).to(dev)
    k_t = torch.randn((b_t, h_t, t_t, d_t), generator=gen, dtype=torch.bfloat16).to(dev)
    v_t = torch.randn((b_t, h_t, t_t, d_t), generator=gen, dtype=torch.bfloat16).to(dev)
    bias_t = (torch.randn((h_t, t_t, t_t), generator=gen, dtype=torch.bfloat16) * 0.5).to(dev)
    km_t = torch.ones((b_t, t_t), device=dev, dtype=torch.bool)
    o_ref = _exact_fp32_attn(q_t, k_t, v_t, bias_t, km_t, scale=d_t**-0.5)
    o_fp8_m, _ = _eval_triattn_multipole_variant(
        q_t, k_t, v_t, bias_t, bias_t, km_t, torch.arange(b_t, device=dev), torch.arange(t_t, device=dev),
        o_ref, fine_frac=1.0, min_fine_blocks=24, qb=32, kb=32, anchor_w=0,
    )

    # 3. UniformInt4LseCache b_c=32 bf16 vs fp32 LSE parity.
    c_bf = UniformInt4LseCache(block_size=32, static_frac=0.20, min_fine_blocks=24, lse_dtype="bf16")
    c_fp = UniformInt4LseCache(block_size=32, static_frac=0.20, min_fine_blocks=24, lse_dtype="fp32")
    c_bf.add_block(0, bias_t, valid_k=km_t[0])
    c_fp.add_block(0, bias_t, valid_k=km_t[0])
    lse_rel = float((c_bf.lse_l[0].float() - c_fp.lse_l[0].float()).norm().item() / max(float(c_fp.lse_l[0].float().norm().item()), 1e-12))

    # 4. Exact Knapsack DP optimality check + 8k floor clamping.
    grid = (0.06, 0.10, 0.15, 0.20, 0.35)
    errs = [[0.09, 0.06, 0.04, 0.03, 0.01], [0.02, 0.015, 0.01, 0.008, 0.004], [0.08, 0.05, 0.03, 0.02, 0.01],
            [0.015, 0.01, 0.008, 0.006, 0.003], [0.07, 0.045, 0.03, 0.02, 0.008]]
    tgt = sum(r[3] ** 2 for r in errs)
    dp_u = solve_knapsack_dp(errs, grid, tgt, min_frac=0.0)
    dp_8k = solve_knapsack_dp(errs, grid, tgt, min_frac=EIGHT_K_MIN_FRAC)

    # 5. Fast-fail & verdict smoke check.
    ff_bad = evaluate_fast_fail({"dTM": -0.04, "dlDDT": 0.0, "bonds": 0, "clashes": 10, "ctrl_clashes": 10}, "af3")
    v_ok = evaluate_multiseed_verdict({
        "af3": {"dTM": -0.005, "dlDDT": -0.004, "bonds": 1, "angles": 5, "ctrl_angles": 2, "clashes": 15, "ctrl_clashes": 10},
        "boltz2": {"dTM": -0.010, "dlDDT": -0.012, "bonds": 30, "angles": 12, "ctrl_angles": 8, "clashes": 20, "ctrl_clashes": 12},
    })
    passed = bool(
        epi_exact and cons_err < 1e-6 and o_fp8_m["rel_rmse"] < 0.08 and o_fp8_m["cos"] > 0.995
        and lse_rel < 1e-2 and dp_u["feasible"] and all(f >= EIGHT_K_MIN_FRAC - 1e-9 for f in dp_8k["optimal_fracs"])
        and ff_bad["fast_fail"] and v_ok["pass"]
    )
    return {
        "gate": "gate106_check", "passed": passed, "epilogue_bit_identical": epi_exact,
        "conservation_rel_err": round(cons_err, 9), "fp8_100pct_parity": o_fp8_m,
        "int4_lse_bf16_vs_fp32_rel": round(lse_rel, 6), "dp_unfloored": dp_u, "dp_8k_floored": dp_8k,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--case", default="4k_10fd", choices=SUPPORTED_CASES)
    p.add_argument("--seeds", default="1")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ctrl-dir", type=Path, default=DEFAULT_CTRL_DIR)
    p.add_argument("--lse-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--fine-frac", type=float, default=0.20)
    p.add_argument("--min-fine-blocks", type=int, default=24)
    p.add_argument("--per-layer-k-json", type=Path, default=None)
    p.add_argument("--diff-3d-union", action="store_true")
    p.add_argument("--ncu-kernel", choices=NCU_KERNELS, default="bf16_cute")
    p.add_argument("--ncu-n", type=int, default=3802)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-case", default="4k_10fd")
    p.add_argument("--worker-seed", type=int, default=1)
    p.add_argument("--worker-batch", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=3802)
    p.add_argument("--worker-cell-dir", default="")
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--sample-rows", type=int, default=16)
    p.add_argument("--sample-queries", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="cute")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker_fold(args)
    if args.stage == "check":
        dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1
    if args.stage == "ncu_bench":
        res = run_stage_ncu_bench(args)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["out_finite"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs else []
    )
    case_spec = gate79.discover_cases_multi_root(args.prepared_dir, [args.case], extra_prepared_dirs=extra_dirs)[0]

    if args.stage == "l2_probe":
        run_stage_l2_probe(args, models, case_spec)
        print(f"[gate106-l2] complete -> {args.out_dir / 'gate106_l2_summary.json'}", flush=True)
        return 0
    if args.stage == "l3_fold":
        mf = run_stage_l3_fold(args, models, case_spec, seeds)
        n_fail = sum(1 for r in mf["ran"] if r["returncode"] != 0)
        print(f"[gate106-l3] complete -> {args.out_dir / 'gate106_fold_manifest.json'} (failed={n_fail})", flush=True)
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, case_spec, seeds)
    v = doc["gate106_verdict"]
    print(f"[gate106-score] complete -> {args.out_dir / 'gate106_score_summary.json'} (verdict={v['verdict']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
