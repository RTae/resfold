"""Gate 94: Level-3 Full-Fold Head-to-Head Gate — Block Drop vs. Bias-LSE Multipole Attention.

Standalone Level-3 full-fold accuracy gate strictly outside ``src/`` comparing SparseFold-style
Block Drop against Bias-LSE Multipole Attention (pure ``BF16``/native compute — zero ``NVFP4``)
on real ``4k_10fd`` full folds (AlphaFold 3 and Boltz-2, ``seed=1``), scored via USalign,
CCP4 MonLib, and DockQ v2 against cached ``ctrl_bf16``.

Default four paired L3 arms:
  1. ``drop_triattn_bc32_20``: Trunk ``TriAttn`` (``start`` + ``end``, all main Pairformer blocks
     and recycles) uses SparseFold-style Block Drop (``b_c=32``, ``20%`` fine blocks via realistic
     ``O(N^2)`` ``realistic_lse`` router; cold ``80%`` blocks dropped to ``0``); Diffusion exact.
  2. ``multipole_triattn_bc32_20``: Trunk ``TriAttn`` uses Anchor-Excised Bias-LSE Multipole
     (``b_c=32``, ``20%`` fine blocks via ``realistic_lse``, pinning every block intersecting
     ``|k - j| <= 16`` OR ``|k - i| <= 16`` in the fine set so cold super-tokens contain zero
     anchor keys and zero double-counting occurs); Diffusion exact.
  3. ``multipole_diff_3d_u2``: Trunk exact; Diffusion ``TokenAttn`` uses Step-1 coupled
     Multi-Resolution ``LSE_L`` + ``<= 12 Å`` 3D contacts (``b_c=16``, exact ``<= 12 Å`` 3D contact
     blocks from causal prior-step denoised centroids + self-diagonal ``jb == kb`` in fine
     attention; remaining far-away blocks collapsed into super-tokens using static ``LSE_L(i, m)``
     precomputed once before step 0 from peak-anchored ``UINT2`` ``L_hi``; fine tiles read
     ``UINT2 L_hi`` when ``t_hat > 16 Å`` and exact ``L`` when ``t_hat <= 16 Å``).
  4. ``multipole_e2e_both``: Combines ``multipole_triattn_bc32_20`` + ``multipole_diff_3d_u2``.

Optional refinement arm (selectable via ``--arms``):
  - ``multipole_triattn_bc16_20``: Same as ``multipole_triattn_bc32_20`` with finer ``b_c=16``.

Stages:
  - ``--stage check``: CPU math, hook, telemetry, and report self-check; on CUDA also runs a
    Triton vs. FP32 PyTorch exact parity suite across ``D in {32, 48, 64}``, ``N in {77, 512}``,
    ``b_c in {16, 32}``, ``drop_cold in {False, True}``, masked rows, and transposed bias.
  - ``--stage fold`` / ``--stage worker``: Runs each ``(model, case, seed, arm)`` fold in an
    isolated subprocess with clean VRAM, recording peak allocated/reserved GiB, wall time, and
    verified hook telemetry.
  - ``--stage score``: Scores finished folds against cached ``ctrl_bf16`` via BioIR / USalign /
    CCP4 MonLib / DockQ v2 and writes ``gate94_l3_summary.json`` and ``gate94_l3_report.md``.

Level-3 full-fold accuracy gate only (no Level-4 speedup claims from prototype Triton hooks).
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
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

try:
    import triton  # noqa: E402
    import triton.language as tl  # noqa: E402
except ImportError:  # macOS / CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate88_async_cpu_feedback_l3_gate as gate88  # noqa: E402
from benchmarks.accuracy import gate90_bf16_dynamics_and_sr_probe as gate90  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import LOG2_E as LOG2_E_PY  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants & Arms

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "fold", "worker", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CTRL_FOLDS_DIR: Path = gate92.DEFAULT_CTRL_FOLDS_DIR

RTX_4090_SMEM_BYTES: int = 101_376
DEFAULT_TRIATTN_ANCHOR_W: int = 16
DEFAULT_DIFF_CONTACT_RADIUS: float = 12.0
DEFAULT_DIFF_NOISE_CUTOFF: float = 16.0
_CDIST_ROW_STRIP: int = 1024
_USE_CACHED_U2_BIAS = object()


@dataclass(frozen=True)
class Gate94Arm:
    """Configuration of one Gate 94 Level-3 full-fold attention arm (pure BF16/native, zero NVFP4)."""

    name: str
    triattn_mode: str = "exact"  # "exact" | "drop" | "multipole"
    triattn_bc: int = 32
    triattn_fine_frac: float = 0.20
    triattn_anchor_w: int = 0
    diff_mode: str = "exact"  # "exact" | "multipole_3d_u2"
    diff_bc: int = 16
    diff_r_cut: float = DEFAULT_DIFF_CONTACT_RADIUS
    diff_noise_cutoff: float = DEFAULT_DIFF_NOISE_CUTOFF

    def __post_init__(self) -> None:
        if self.triattn_mode not in ("exact", "drop", "multipole"):
            raise ValueError(f"unsupported triattn_mode {self.triattn_mode!r}")
        if self.triattn_bc not in (16, 32):
            raise ValueError(f"triattn_bc must be 16 or 32, got {self.triattn_bc}")
        if not (0.0 < self.triattn_fine_frac <= 1.0):
            raise ValueError(f"triattn_fine_frac must lie in (0, 1], got {self.triattn_fine_frac}")
        if self.triattn_anchor_w < 0:
            raise ValueError(f"triattn_anchor_w must be >= 0, got {self.triattn_anchor_w}")
        if self.diff_mode not in ("exact", "multipole_3d_u2"):
            raise ValueError(f"unsupported diff_mode {self.diff_mode!r}")
        if self.diff_bc not in (16, 32):
            raise ValueError(f"diff_bc must be 16 or 32, got {self.diff_bc}")
        if self.diff_r_cut <= 0.0 or self.diff_noise_cutoff < 0.0:
            raise ValueError(f"invalid diffusion thresholds r_cut={self.diff_r_cut}, noise_cutoff={self.diff_noise_cutoff}")

    @property
    def is_ctrl(self) -> bool:
        return self.triattn_mode == "exact" and self.diff_mode == "exact"


GATE94_ARMS: tuple[Gate94Arm, ...] = (
    Gate94Arm("ctrl_bf16", triattn_mode="exact", diff_mode="exact"),
    Gate94Arm(
        "drop_triattn_bc32_20",
        triattn_mode="drop",
        triattn_bc=32,
        triattn_fine_frac=0.20,
        triattn_anchor_w=0,
        diff_mode="exact",
    ),
    Gate94Arm(
        "multipole_triattn_bc32_20",
        triattn_mode="multipole",
        triattn_bc=32,
        triattn_fine_frac=0.20,
        triattn_anchor_w=DEFAULT_TRIATTN_ANCHOR_W,
        diff_mode="exact",
    ),
    Gate94Arm(
        "multipole_diff_3d_u2",
        triattn_mode="exact",
        diff_mode="multipole_3d_u2",
        diff_bc=16,
        diff_r_cut=DEFAULT_DIFF_CONTACT_RADIUS,
        diff_noise_cutoff=DEFAULT_DIFF_NOISE_CUTOFF,
    ),
    Gate94Arm(
        "multipole_e2e_both",
        triattn_mode="multipole",
        triattn_bc=32,
        triattn_fine_frac=0.20,
        triattn_anchor_w=DEFAULT_TRIATTN_ANCHOR_W,
        diff_mode="multipole_3d_u2",
        diff_bc=16,
        diff_r_cut=DEFAULT_DIFF_CONTACT_RADIUS,
        diff_noise_cutoff=DEFAULT_DIFF_NOISE_CUTOFF,
    ),
    Gate94Arm(
        "multipole_triattn_bc16_20",
        triattn_mode="multipole",
        triattn_bc=16,
        triattn_fine_frac=0.20,
        triattn_anchor_w=DEFAULT_TRIATTN_ANCHOR_W,
        diff_mode="exact",
    ),
)
GATE94_ARM_MAP: dict[str, Gate94Arm] = {a.name: a for a in GATE94_ARMS}
DEFAULT_ARMS: tuple[str, ...] = (
    "drop_triattn_bc32_20",
    "multipole_triattn_bc32_20",
    "multipole_diff_3d_u2",
    "multipole_e2e_both",
)


def _dir_arm_label(arm_name: str) -> str:
    return gate88._dir_arm_label(arm_name)


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = "ctrl_bf16" if raw in ("ctrl_bf16", "control_bf16") else str(raw)
        if a not in GATE94_ARM_MAP:
            raise ValueError(f"unsupported arm {raw!r}; expected subset of {tuple(GATE94_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


def resolve_ctrl_dir(ctrl_dir: Path | None) -> Path | None:
    if ctrl_dir is None:
        return None
    return ctrl_dir if ctrl_dir.is_dir() else None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _next_pow2_ge16(d: int) -> int:
    if d <= 16:
        return 16
    return 1 << (int(d) - 1).bit_length()


def _kernel_launch_config(block_size: int, dtype: torch.dtype, head_dim: int) -> tuple[int, int, int, int, int]:
    """Return ``(BLOCK_Q, BLOCK_K, BLOCK_M, D_PAD, num_stages)`` guaranteed within RTX 4090 SMEM."""
    if block_size not in (16, 32):
        raise ValueError(f"block_size must be 16 or 32, got {block_size}")
    d_pad = _next_pow2_ge16(head_dim)
    if d_pad > 128:
        raise ValueError(f"unsupported head_dim {head_dim} (D_PAD={d_pad} > 128)")
    is_f32 = dtype == torch.float32
    block_q = int(block_size)
    block_k = int(block_size)
    if is_f32:
        block_m = 32 if (block_q >= 32 or d_pad >= 64) else 64
        num_stages = 1
    else:
        block_m = 64
        num_stages = 2
    return block_q, block_k, block_m, d_pad, num_stages


def estimate_multipole_smem_bytes(
    *,
    block_size: int,
    head_dim: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
) -> int:
    """Conservative upper bound on per-CTA shared memory bytes for ``_multipole_flash_fwd``."""
    block_q, block_k, block_m, d_pad, num_stages = _kernel_launch_config(block_size, dtype, head_dim)
    elem_b = 4 if dtype == torch.float32 else 2
    b_dtype = dtype if bias_dtype is None else bias_dtype
    bias_b = 4 if b_dtype == torch.float32 else 2
    q_bytes = block_q * d_pad * elem_b
    loop1_stage = 2 * block_k * d_pad * elem_b + block_q * block_k * bias_b
    loop2_stage = 2 * block_m * d_pad * elem_b + block_q * block_m * 4
    return int(q_bytes + num_stages * max(loop1_stage, loop2_stage))


# ------------------------------------------------------------------ Self-Contained Multipole Triton Kernel


if triton is not None:
    _LOG2_E = tl.constexpr(LOG2_E_PY)

    @triton.jit(do_not_specialize=["B"])
    def _multipole_flash_fwd(
        Q,
        K,
        V,
        B_FINE,
        K_BAR,
        V_BAR,
        LSE_B,
        FINE_IDX,
        FINE_CNT,
        COLD_MASK,
        KEY_MASK,
        OUT,
        sqb,
        sqh,
        sqt,
        sqd,
        skb,
        skh,
        skt,
        skd,
        svb,
        svh,
        svt,
        svd,
        sbb,
        sbh,
        sbq,
        sbk,
        skbb,
        skbh,
        skbm,
        skbd,
        svbb,
        svbh,
        svbm,
        svbd,
        slb,
        slh,
        slq,
        slm,
        sfib,
        sfih,
        sfiq,
        sfik,
        sfcb,
        sfch,
        sfcq,
        scmb,
        scmh,
        scmq,
        scmm,
        smb,
        smk,
        sob,
        soh,
        sot,
        sod,
        H,
        Q_LEN,
        K_LEN,
        M_CNT,
        scale,
        B,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DROP_COLD: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr,
        IEEE: tl.constexpr,
    ):
        """Two-loop online-softmax Multipole FlashAttention kernel.

        Loop 1 iterates ONLY over the ``n_fine`` compacted fine key blocks in ``FINE_IDX[b, h, pid_q, :]``.
        Loop 2 (compiled out when ``DROP_COLD=True``) iterates over the ``M_CNT`` super-tokens in chunks of
        ``BLOCK_M``, masking out every fine or empty block via ``COLD_MASK`` and adding exact ``LSE_B`` (FP32)
        into the SAME online-softmax ``(m_i, l_i, acc)`` state.
        """
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)
        pid_q64 = pid_q.to(tl.int64)

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, D_PAD).to(tl.int64)
        q_valid = offs_q < Q_LEN
        d_valid = (offs_d < D) | (D == D_PAD)

        q = tl.load(
            Q + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
            mask=q_valid[:, None] & d_valid[None, :],
            other=0.0,
        )

        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, D_PAD], tl.float32)
        qk_scale = scale * _LOG2_E

        # Loop 1: Exact token-resolution attention over the compacted active fine blocks.
        n_fine = tl.load(FINE_CNT + b * sfcb + h * sfch + pid_q64 * sfcq)
        fi_base = b * sfib + h * sfih + pid_q64 * sfiq
        for fi in range(0, n_fine):
            kb = tl.load(FINE_IDX + fi_base + fi * sfik).to(tl.int64)
            offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            k_valid = offs_k < K_LEN
            k = tl.load(
                K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if IEEE:
                s = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                s = tl.dot(q, tl.trans(k))
            s = s * qk_scale
            b_tile = tl.load(
                B_FINE + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                mask=q_valid[:, None] & k_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            s = s + b_tile * _LOG2_E
            if HAS_KEY_MASK:
                km = tl.load(KEY_MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
                valid_col = k_valid & km
            else:
                valid_col = k_valid
            s = tl.where(valid_col[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            p = tl.where(valid_col[None, :], tl.exp2(s - m_new_safe[:, None]), 0.0)
            alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_new_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(
                V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if IEEE:
                pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                pv = tl.dot(p.to(v.dtype), v)
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        # Loop 2: Cold super-tokens weighted by exact FP32 LSE_B (skipped for Block Drop).
        if not DROP_COLD:
            cm_base = b * scmb + h * scmh + pid_q64 * scmq
            for m0 in range(0, M_CNT, BLOCK_M):
                offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
                m_in = offs_m < M_CNT
                cold_flag = tl.load(COLD_MASK + cm_base + offs_m * scmm, mask=m_in, other=0) != 0
                cold_valid = m_in & cold_flag
                k_b = tl.load(
                    K_BAR + b * skbb + h * skbh + offs_m[:, None] * skbm + offs_d[None, :] * skbd,
                    mask=cold_valid[:, None] & d_valid[None, :],
                    other=0.0,
                )
                if IEEE:
                    sc = tl.dot(q, tl.trans(k_b), input_precision="ieee")
                else:
                    sc = tl.dot(q, tl.trans(k_b))
                sc = sc * qk_scale
                lse_tile = tl.load(
                    LSE_B + b * slb + h * slh + offs_q[:, None] * slq + offs_m[None, :] * slm,
                    mask=q_valid[:, None] & cold_valid[None, :],
                    other=float("-inf"),
                ).to(tl.float32)
                c_valid_2d = cold_valid[None, :] & (lse_tile > float("-inf"))
                sc = tl.where(c_valid_2d, sc + lse_tile * _LOG2_E, float("-inf"))
                m_new_c = tl.maximum(m_i, tl.max(sc, 1))
                m_new_c_safe = tl.where(m_new_c > float("-inf"), m_new_c, 0.0)
                pc = tl.where(c_valid_2d, tl.exp2(sc - m_new_c_safe[:, None]), 0.0)
                alpha_c = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_new_c_safe), 0.0)
                l_i = l_i * alpha_c + tl.sum(pc, 1)
                v_b = tl.load(
                    V_BAR + b * svbb + h * svbh + offs_m[:, None] * svbm + offs_d[None, :] * svbd,
                    mask=cold_valid[:, None] & d_valid[None, :],
                    other=0.0,
                )
                if IEEE:
                    pvc = tl.dot(pc.to(v_b.dtype), v_b, input_precision="ieee")
                else:
                    pvc = tl.dot(pc.to(v_b.dtype), v_b)
                acc = acc * alpha_c[:, None] + pvc
                m_i = m_new_c

        has_mass = l_i > 0.0
        denom = tl.where(has_mass, l_i, 1.0)
        out = tl.where(has_mass[:, None], acc / denom[:, None], 0.0)
        tl.store(
            OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
            out.to(OUT.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )


def _normalize_4d_bias_and_strides(
    b_fine: torch.Tensor,
    b_cnt: int,
    heads: int,
    q_len: int,
    k_len: int,
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Normalize ``b_fine`` of shape ``[H, Q, K]`` or ``[1|B, H, Q, K]`` to ``(tensor, (sbb, sbh, sbq, sbk))``."""
    if b_fine.ndim == 3:
        if tuple(b_fine.shape) != (heads, q_len, k_len):
            raise ValueError(f"b_fine must be {(heads, q_len, k_len)}, got {tuple(b_fine.shape)}")
        return b_fine, (0, int(b_fine.stride(0)), int(b_fine.stride(1)), int(b_fine.stride(2)))
    if b_fine.ndim == 4:
        if b_fine.shape[0] not in (1, b_cnt) or tuple(b_fine.shape[1:]) != (heads, q_len, k_len):
            raise ValueError(f"b_fine must be [1|{b_cnt}, {heads}, {q_len}, {k_len}], got {tuple(b_fine.shape)}")
        sbb = 0 if b_fine.shape[0] == 1 else int(b_fine.stride(0))
        return b_fine, (sbb, int(b_fine.stride(1)), int(b_fine.stride(2)), int(b_fine.stride(3)))
    raise ValueError(f"b_fine must be 3D or 4D, got {tuple(b_fine.shape)}")


def _normalize_broadcast_4d_strides(
    t: torch.Tensor,
    b_cnt: int,
    heads: int,
    d2: int,
    d3: int,
    name: str,
) -> tuple[int, int, int, int]:
    """Return ``(sb, sh, s2, s3)`` supporting ``[1|B, 1|H, d2, d3]`` or ``[H, d2, d3]``."""
    if t.ndim == 3:
        if tuple(t.shape) != (heads, d2, d3):
            raise ValueError(f"{name} must be {(heads, d2, d3)}, got {tuple(t.shape)}")
        return 0, int(t.stride(0)), int(t.stride(1)), int(t.stride(2))
    if t.ndim == 4:
        if t.shape[0] not in (1, b_cnt) or t.shape[1] not in (1, heads) or tuple(t.shape[2:]) != (d2, d3):
            raise ValueError(f"{name} must be [1|{b_cnt}, 1|{heads}, {d2}, {d3}], got {tuple(t.shape)}")
        sb = 0 if t.shape[0] == 1 else int(t.stride(0))
        sh = 0 if t.shape[1] == 1 else int(t.stride(1))
        return sb, sh, int(t.stride(2)), int(t.stride(3))
    raise ValueError(f"{name} must be 3D or 4D, got {tuple(t.shape)}")


def _normalize_broadcast_3d_strides(
    t: torch.Tensor,
    b_cnt: int,
    heads: int,
    d2: int,
    name: str,
) -> tuple[int, int, int]:
    """Return ``(sb, sh, s2)`` supporting ``[1|B, 1|H, d2]``."""
    if t.ndim != 3 or t.shape[0] not in (1, b_cnt) or t.shape[1] not in (1, heads) or t.shape[2] != d2:
        raise ValueError(f"{name} must be [1|{b_cnt}, 1|{heads}, {d2}], got {tuple(t.shape)}")
    sb = 0 if t.shape[0] == 1 else int(t.stride(0))
    sh = 0 if t.shape[1] == 1 else int(t.stride(1))
    return sb, sh, int(t.stride(2))


@torch.no_grad()
def multipole_flash_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_fine: torch.Tensor,
    k_bar: torch.Tensor | None,
    v_bar: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    block_size: int,
    drop_cold: bool = False,
    allow_tf32: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch self-contained ``_multipole_flash_fwd`` Triton kernel on CUDA.

    Fails loudly if called without CUDA or without Triton (never falls back to Python on GPU).
    """
    if not q.is_cuda:
        raise ValueError("multipole_flash_attention_triton requires CUDA tensors")
    if triton is None:
        raise RuntimeError("Triton is required for Gate 94 multipole attention on CUDA; refusing slow Python fallback")

    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    k_len = int(k.shape[2])
    bc = int(block_size)
    m_q = math.ceil(q_len / bc)
    m_cnt = math.ceil(k_len / bc)
    if k.shape != (b_cnt, heads, k_len, dim) or v.shape != (b_cnt, heads, k_len, dim):
        raise ValueError(f"q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)} shape mismatch")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"q/k/v dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}")

    block_q, block_k, block_m, d_pad, num_stages = _kernel_launch_config(bc, q.dtype, dim)
    smem_est = estimate_multipole_smem_bytes(
        block_size=bc, head_dim=dim, dtype=q.dtype, bias_dtype=b_fine.dtype
    )
    if smem_est > RTX_4090_SMEM_BYTES:
        raise RuntimeError(f"estimated SMEM {smem_est} B exceeds RTX 4090 limit {RTX_4090_SMEM_BYTES} B")

    b_ref, (sbb, sbh, sbq, sbk) = _normalize_4d_bias_and_strides(b_fine, b_cnt, heads, q_len, k_len)

    if fine_indices.dtype != torch.int32:
        fine_indices = fine_indices.to(torch.int32)
    if fine_counts.dtype != torch.int32:
        fine_counts = fine_counts.to(torch.int32)
    k_max = int(fine_indices.shape[-1])
    if k_max < 1:
        fine_indices = torch.zeros((*fine_indices.shape[:-1], 1), device=q.device, dtype=torch.int32)
        k_max = 1
    sfib, sfih, sfiq, sfik = _normalize_broadcast_4d_strides(
        fine_indices, b_cnt, heads, m_q, k_max, "fine_indices"
    )
    sfcb, sfch, sfcq = _normalize_broadcast_3d_strides(fine_counts, b_cnt, heads, m_q, "fine_counts")

    if drop_cold:
        dummy_kv = k[:, :, :1, :]
        dummy_lse = torch.empty((1, 1, 1, 1), device=q.device, dtype=torch.float32)
        dummy_cm = torch.zeros((1, 1, 1, 1), device=q.device, dtype=torch.uint8)
        k_bar_t, v_bar_t, lse_t, cm_t = dummy_kv, dummy_kv, dummy_lse, dummy_cm
        skbb = skbh = skbm = skbd = 0
        svbb = svbh = svbm = svbd = 0
        slb = slh = slq = slm = 0
        scmb = scmh = scmq = scmm = 0
    else:
        if k_bar is None or v_bar is None or lse_b is None or cold_mask is None:
            raise ValueError("k_bar, v_bar, lse_b, and cold_mask are required when drop_cold=False")
        k_bar_t = k_bar if k_bar.dtype == q.dtype else k_bar.to(q.dtype)
        v_bar_t = v_bar if v_bar.dtype == v.dtype else v_bar.to(v.dtype)
        lse_t = lse_b if lse_b.dtype == torch.float32 else lse_b.to(torch.float32)
        cm_t = cold_mask if cold_mask.dtype == torch.uint8 else cold_mask.to(torch.uint8)
        if tuple(k_bar_t.shape) != (b_cnt, heads, m_cnt, dim) or tuple(v_bar_t.shape) != (b_cnt, heads, m_cnt, dim):
            raise ValueError(f"k_bar/v_bar must be {(b_cnt, heads, m_cnt, dim)}, got {tuple(k_bar_t.shape)}")
        skbb, skbh, skbm, skbd = (int(k_bar_t.stride(i)) for i in range(4))
        svbb, svbh, svbm, svbd = (int(v_bar_t.stride(i)) for i in range(4))
        slb, slh, slq, slm = _normalize_broadcast_4d_strides(lse_t, b_cnt, heads, q_len, m_cnt, "lse_b")
        scmb, scmh, scmq, scmm = _normalize_broadcast_4d_strides(cm_t, b_cnt, heads, m_q, m_cnt, "cold_mask")

    if key_mask is None:
        has_km = False
        km_t = torch.empty((1, 1), device=q.device, dtype=torch.uint8)
        smb = smk = 0
    else:
        has_km = True
        km_t = key_mask if key_mask.dtype == torch.uint8 else (key_mask != 0).to(torch.uint8)
        if km_t.ndim == 1:
            if km_t.shape[0] != k_len:
                raise ValueError(f"key_mask len {km_t.shape[0]} != K_len={k_len}")
            smb, smk = 0, int(km_t.stride(0))
        elif km_t.ndim == 2:
            if km_t.shape[0] not in (1, b_cnt) or km_t.shape[1] != k_len:
                raise ValueError(f"key_mask shape {tuple(km_t.shape)} incompatible with ({b_cnt}, {k_len})")
            smb = 0 if km_t.shape[0] == 1 else int(km_t.stride(0))
            smk = int(km_t.stride(1))
        else:
            raise ValueError(f"key_mask must be 1D or 2D, got {tuple(km_t.shape)}")

    if out is None:
        out = torch.empty((b_cnt, heads, q_len, dim), device=q.device, dtype=q.dtype)
    elif tuple(out.shape) != (b_cnt, heads, q_len, dim):
        raise ValueError(f"out shape {tuple(out.shape)} != {(b_cnt, heads, q_len, dim)}")

    ieee = bool((q.dtype == torch.float32) and (not allow_tf32))
    grid = (m_q, b_cnt * heads)
    _multipole_flash_fwd[grid](
        q,
        k,
        v,
        b_ref,
        k_bar_t,
        v_bar_t,
        lse_t,
        fine_indices,
        fine_counts,
        cm_t,
        km_t,
        out,
        int(q.stride(0)),
        int(q.stride(1)),
        int(q.stride(2)),
        int(q.stride(3)),
        int(k.stride(0)),
        int(k.stride(1)),
        int(k.stride(2)),
        int(k.stride(3)),
        int(v.stride(0)),
        int(v.stride(1)),
        int(v.stride(2)),
        int(v.stride(3)),
        sbb,
        sbh,
        sbq,
        sbk,
        skbb,
        skbh,
        skbm,
        skbd,
        svbb,
        svbh,
        svbm,
        svbd,
        slb,
        slh,
        slq,
        slm,
        sfib,
        sfih,
        sfiq,
        sfik,
        sfcb,
        sfch,
        sfcq,
        scmb,
        scmh,
        scmq,
        scmm,
        smb,
        smk,
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(2)),
        int(out.stride(3)),
        heads,
        q_len,
        k_len,
        m_cnt,
        float(scale),
        b_cnt,
        D=dim,
        D_PAD=d_pad,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        BLOCK_M=block_m,
        DROP_COLD=bool(drop_cold),
        HAS_KEY_MASK=has_km,
        IEEE=ieee,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


@torch.no_grad()
def multipole_flash_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_fine: torch.Tensor,
    k_bar: torch.Tensor | None,
    v_bar: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    block_size: int,
    drop_cold: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference matching ``multipole_flash_attention_triton`` bit-for-bit in math.

    Used ONLY on CPU (``--stage check`` and macOS unit tests) and as the FP32 oracle during CUDA parity checks.
    """
    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    k_len = int(k.shape[2])
    bc = int(block_size)
    m_q = math.ceil(q_len / bc)
    m_cnt = math.ceil(k_len / bc)
    dev = q.device

    qf, kf, vf = q.float(), k.float(), v.float()
    if b_fine.ndim == 3:
        bf = b_fine.float().unsqueeze(0).expand(b_cnt, heads, q_len, k_len)
    elif b_fine.ndim == 4:
        bf = b_fine.float().expand(b_cnt, heads, q_len, k_len)
    else:
        raise ValueError(f"b_fine must be 3D or 4D, got {tuple(b_fine.shape)}")

    if key_mask is None:
        vm = torch.ones((b_cnt, k_len), device=dev, dtype=torch.bool)
    else:
        km = key_mask.to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        vm = km_b.unsqueeze(0).expand(b_cnt, k_len) if km_b.ndim == 1 else km_b.expand(b_cnt, k_len)

    # Reconstruct exact [B, H, M_q, M] fine block mask from compacted (fine_indices, fine_counts).
    # Use scatter_add_ so inactive slots (>= fine_counts) with safe_idx=0 add 0 instead of clobbering block 0.
    fi_exp = fine_indices.to(device=dev, dtype=torch.long).expand(b_cnt, heads, m_q, -1)
    fc_exp = fine_counts.to(device=dev, dtype=torch.long).expand(b_cnt, heads, m_q)
    k_max = int(fi_exp.shape[-1])
    fine_cnt_blk = torch.zeros((b_cnt, heads, m_q, m_cnt), device=dev, dtype=torch.int32)
    if k_max > 0:
        slot = torch.arange(k_max, device=dev, dtype=torch.long)
        valid_slot = slot < fc_exp.unsqueeze(-1)
        safe_idx = torch.where(valid_slot, fi_exp.clamp(0, max(0, m_cnt - 1)), torch.zeros_like(fi_exp))
        fine_cnt_blk.scatter_add_(-1, safe_idx, valid_slot.to(torch.int32))
    fine_blk = fine_cnt_blk > 0

    fine_q_blk = fine_blk.repeat_interleave(bc, dim=2)[:, :, :q_len, :]  # [B, H, Q, M]
    fine_tok = fine_q_blk.repeat_interleave(bc, dim=3)[:, :, :, :k_len] & vm[:, None, None, :]

    # Loop 1 stats (fine tokens).
    s_f = (torch.einsum("bhqd,bhkd->bhqk", qf, kf) * float(scale) + bf).masked_fill(~fine_tok, float("-inf"))
    has_f = fine_tok.any(dim=-1)
    m_f = s_f.amax(dim=-1)
    m_f_safe = torch.where(has_f, m_f, torch.zeros_like(m_f))
    w_f = torch.where(fine_tok, torch.exp(s_f - m_f_safe.unsqueeze(-1)), torch.zeros_like(s_f))
    l_f = w_f.sum(dim=-1)
    acc_f = torch.einsum("bhqk,bhkd->bhqd", w_f, vf)
    m_f_eff = torch.where(has_f, m_f, torch.full_like(m_f, float("-inf")))

    if drop_cold:
        res_f32 = torch.where(
            (l_f > 0.0).unsqueeze(-1),
            acc_f / l_f.clamp_min(1e-38).unsqueeze(-1),
            torch.zeros_like(acc_f),
        )
    else:
        if k_bar is None or v_bar is None or lse_b is None or cold_mask is None:
            raise ValueError("k_bar, v_bar, lse_b, and cold_mask are required when drop_cold=False")
        cm_b = (cold_mask.to(device=dev) != 0) if cold_mask.dtype != torch.bool else cold_mask.to(device=dev)
        cm_exp = cm_b.expand(b_cnt, heads, m_q, m_cnt)
        cold_q_blk = cm_exp.repeat_interleave(bc, dim=2)[:, :, :q_len, :]  # [B, H, Q, M]
        lse_exp = (lse_b.unsqueeze(0) if lse_b.ndim == 3 else lse_b).float().expand(b_cnt, heads, q_len, m_cnt)
        cold_valid = cold_q_blk & torch.isfinite(lse_exp)

        s_c = (torch.einsum("bhqd,bhmd->bhqm", qf, k_bar.float()) * float(scale) + lse_exp).masked_fill(
            ~cold_valid, float("-inf")
        )
        has_c = cold_valid.any(dim=-1)
        m_c = s_c.amax(dim=-1)
        m_c_safe = torch.where(has_c, m_c, torch.zeros_like(m_c))
        w_c = torch.where(cold_valid, torch.exp(s_c - m_c_safe.unsqueeze(-1)), torch.zeros_like(s_c))
        l_c = w_c.sum(dim=-1)
        acc_c = torch.einsum("bhqm,bhmd->bhqd", w_c, v_bar.float())
        m_c_eff = torch.where(has_c, m_c, torch.full_like(m_c, float("-inf")))

        res_f32 = gate93.online_softmax_merge(m_f_eff, l_f, acc_f, m_c_eff, l_c, acc_c)

    if out is not None:
        out.copy_(res_f32.to(out.dtype))
        return out
    return res_f32.to(q.dtype)


@torch.no_grad()
def multipole_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_fine: torch.Tensor,
    k_bar: torch.Tensor | None,
    v_bar: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    block_size: int,
    drop_cold: bool = False,
    allow_tf32: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch Multipole Attention: Triton on CUDA (required, no fallback), FP32 reference on CPU."""
    if q.is_cuda:
        return multipole_flash_attention_triton(
            q,
            k,
            v,
            b_fine,
            k_bar,
            v_bar,
            lse_b,
            fine_indices,
            fine_counts,
            cold_mask,
            key_mask,
            scale=scale,
            block_size=block_size,
            drop_cold=drop_cold,
            allow_tf32=allow_tf32,
            out=out,
        )
    return multipole_flash_attention_ref(
        q,
        k,
        v,
        b_fine,
        k_bar,
        v_bar,
        lse_b,
        fine_indices,
        fine_counts,
        cold_mask,
        key_mask,
        scale=scale,
        block_size=block_size,
        drop_cold=drop_cold,
        out=out,
    )


# ------------------------------------------------------------------ Block Summaries, Compaction & Routing


@torch.no_grad()
def compute_block_kv_means(
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor | None,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute valid-masked block means ``(k_bar, v_bar, blk_cnt)`` of shape ``[B, H, M, D]`` and ``[B, M]``."""
    b_cnt, heads, k_len, dim = (int(s) for s in k.shape)
    bc = int(block_size)
    m_cnt = math.ceil(k_len / bc)
    pad_k = m_cnt * bc - k_len
    dev = k.device

    if key_mask is None:
        vm = torch.ones((b_cnt, k_len), device=dev, dtype=torch.bool)
    else:
        km = key_mask.to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        vm = km_b.unsqueeze(0).expand(b_cnt, k_len) if km_b.ndim == 1 else km_b.expand(b_cnt, k_len)

    vm_pad = F.pad(vm, (0, pad_k), value=False) if pad_k else vm
    vm_blk = vm_pad.reshape(b_cnt, m_cnt, bc)
    blk_cnt = vm_blk.sum(dim=-1, dtype=torch.int32)
    vm_f = vm_blk[:, None, :, :, None].to(torch.float32)
    denom = blk_cnt[:, None, :, None].clamp_min(1).to(torch.float32)

    kf = F.pad(k.float(), (0, 0, 0, pad_k), value=0.0) if pad_k else k.float()
    vf = F.pad(v.float(), (0, 0, 0, pad_k), value=0.0) if pad_k else v.float()
    k_bar = (kf.reshape(b_cnt, heads, m_cnt, bc, dim) * vm_f).sum(dim=3) / denom
    v_bar = (vf.reshape(b_cnt, heads, m_cnt, bc, dim) * vm_f).sum(dim=3) / denom
    return k_bar.to(k.dtype).contiguous(), v_bar.to(v.dtype).contiguous(), blk_cnt.contiguous()


@torch.no_grad()
def compute_block_q_means(q: torch.Tensor, *, block_size: int) -> torch.Tensor:
    """Compute query-block means ``q_bar [B, H, M_q, D]`` in FP32 for ``realistic_lse`` routing."""
    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    bc = int(block_size)
    m_q = math.ceil(q_len / bc)
    pad_q = m_q * bc - q_len
    qf = F.pad(q.float(), (0, 0, 0, pad_q), value=0.0) if pad_q else q.float()
    q_lens = torch.full((m_q,), float(bc), device=q.device, dtype=torch.float32)
    if pad_q:
        q_lens[-1] = float(q_len - (m_q - 1) * bc)
    return (qf.reshape(b_cnt, heads, m_q, bc, dim).sum(dim=3) / q_lens.view(1, 1, m_q, 1)).contiguous()


@torch.no_grad()
def compute_block_lse_fp32(
    bias: torch.Tensor,
    valid_k: torch.Tensor | None,
    *,
    block_size: int,
    q_chunk: int = 512,
) -> torch.Tensor:
    """Compute exact masked ``LSE_B`` in FP32 of shape ``[B_b, H, Q, M]`` from ``bias [H, Q, K]`` or ``[B_b, H, Q, K]``."""
    if bias.ndim == 3:
        b_4d = bias.unsqueeze(0)
    elif bias.ndim == 4:
        b_4d = bias
    else:
        raise ValueError(f"bias must be 3D or 4D, got {tuple(bias.shape)}")
    b_b, heads, q_len, k_len = (int(s) for s in b_4d.shape)
    bc = int(block_size)
    m_cnt = math.ceil(k_len / bc)
    pad_k = m_cnt * bc - k_len
    dev = bias.device

    if valid_k is None:
        vm = torch.ones((b_b, k_len), device=dev, dtype=torch.bool)
    else:
        km = valid_k.to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        if km_b.ndim == 1:
            vm = km_b.unsqueeze(0).expand(b_b, k_len)
        elif km_b.ndim == 2:
            if b_b == 1 and km_b.shape[0] > 1:
                b_b = int(km_b.shape[0])
                b_4d = b_4d.expand(b_b, heads, q_len, k_len)
            vm = km_b.expand(b_b, k_len)
        else:
            raise ValueError(f"valid_k must be 1D or 2D, got {tuple(km_b.shape)}")

    vm_pad = F.pad(vm, (0, pad_k), value=False) if pad_k else vm
    vm_blk = vm_pad.reshape(b_b, 1, 1, m_cnt, bc)

    out = torch.empty((b_b, heads, q_len, m_cnt), device=dev, dtype=torch.float32)
    step_q = max(1, int(q_chunk))
    for q0 in range(0, q_len, step_q):
        q1 = min(q0 + step_q, q_len)
        sub = b_4d[:, :, q0:q1, :].float()
        if pad_k:
            sub = F.pad(sub, (0, pad_k), value=0.0)
        sub_blk = sub.reshape(b_b, heads, q1 - q0, m_cnt, bc)
        out[:, :, q0:q1, :] = gate93._safe_logsumexp(sub_blk, vm_blk.expand_as(sub_blk), dim=-1)
    return out


@torch.no_grad()
def compute_qblk_lse_fp32(lse_b: torch.Tensor, *, block_size: int) -> torch.Tensor:
    """Aggregate ``lse_b [B_b, H, Q, M]`` over query blocks into ``lse_b_qblk [B_b, H, M_q, M]`` (exact 2D tile LSE)."""
    b_b, heads, q_len, m_cnt = (int(s) for s in lse_b.shape)
    bc = int(block_size)
    m_q = math.ceil(q_len / bc)
    pad_q = m_q * bc - q_len
    lp = F.pad(lse_b, (0, 0, 0, pad_q), value=float("-inf")) if pad_q else lse_b
    lv = lp.reshape(b_b, heads, m_q, bc, m_cnt)
    q_ok = torch.ones((m_q, bc), device=lse_b.device, dtype=torch.bool)
    if pad_q:
        q_ok[-1, bc - pad_q :] = False
    mask = q_ok.view(1, 1, m_q, bc, 1) & torch.isfinite(lv)
    return gate93._safe_logsumexp(lv, mask, dim=3).contiguous()


@torch.no_grad()
def compact_fine_mask(fine_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compact boolean ``fine_mask [..., M]`` into ascending ``(fine_indices [..., max(1, K_max)], fine_counts [...], K_max)``."""
    m_cnt = int(fine_mask.shape[-1])
    dev = fine_mask.device
    counts = fine_mask.sum(dim=-1, dtype=torch.int32)
    k_max = int(counts.max().item()) if counts.numel() > 0 else 0
    if k_max == 0:
        idx = torch.zeros((*fine_mask.shape[:-1], 1), device=dev, dtype=torch.int32)
        return idx, counts.contiguous(), 0
    m_idx = torch.arange(m_cnt, device=dev, dtype=torch.int32)
    keys = torch.where(fine_mask, m_idx, torch.full((m_cnt,), m_cnt, device=dev, dtype=torch.int32))
    vals = torch.topk(keys, k=k_max, dim=-1, largest=False, sorted=True).values
    vals = torch.where(vals < m_cnt, vals, torch.zeros_like(vals))
    return vals.contiguous(), counts.contiguous(), k_max


@torch.no_grad()
def build_triattn_anchor_block_mask(
    *,
    row_indices: torch.Tensor,
    q_len: int,
    k_len: int,
    block_size: int,
    anchor_w: int,
) -> torch.Tensor:
    """Build ``[B, M_q, M]`` bool mask covering EVERY key block intersecting ``|k - i| <= w`` OR ``|k - j| <= w``.

    When all blocks in this mask are placed in ``fine_mask`` (and excluded from ``cold_mask``),
    every ``|k - i| <= w`` and ``|k - j| <= w`` key runs at exact token resolution while zero
    anchor keys leak into any cold super-token (zero double-counting, zero per-key excision math).
    """
    dev = row_indices.device
    bc = int(block_size)
    w = int(anchor_w)
    m_q = math.ceil(q_len / bc)
    m_cnt = math.ceil(k_len / bc)
    b_cnt = int(row_indices.shape[0])
    if w < 0:
        return torch.zeros((b_cnt, m_q, m_cnt), device=dev, dtype=torch.bool)

    kb = torch.arange(m_cnt, device=dev, dtype=torch.long)  # [M]
    # 1. Every key block intersecting |k - i| <= w for outer index i = row_indices[b].
    ri = row_indices.to(dtype=torch.long)
    kb_i_lo = torch.clamp((ri - w) // bc, min=0)
    kb_i_hi = torch.clamp((ri + w) // bc, max=m_cnt - 1)
    mask_i = (kb[None, :] >= kb_i_lo[:, None]) & (kb[None, :] <= kb_i_hi[:, None])  # [B, M]

    # 2. Every key block intersecting |k - j| <= w for any j in query block qb.
    qb = torch.arange(m_q, device=dev, dtype=torch.long)
    j_lo = qb * bc
    j_hi = torch.clamp((qb + 1) * bc - 1, max=q_len - 1)
    kb_j_lo = torch.clamp((j_lo - w) // bc, min=0)
    kb_j_hi = torch.clamp((j_hi + w) // bc, max=m_cnt - 1)
    mask_j = (kb[None, :] >= kb_j_lo[:, None]) & (kb[None, :] <= kb_j_hi[:, None])  # [M_q, M]

    return (mask_i[:, None, :] | mask_j[None, :, :]).contiguous()


@torch.no_grad()
def route_triattn_realistic_lse(
    q_bar: torch.Tensor,
    k_bar: torch.Tensor,
    lse_b_qblk: torch.Tensor,
    blk_cnt: torch.Tensor,
    *,
    scale: float,
    q_len: int,
    k_len: int,
    block_size: int,
    fine_frac: float,
    row_indices: torch.Tensor | None = None,
    anchor_w: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Select fine blocks via realistic ``O(N^2)`` ``realistic_lse`` router (with optional anchor pinning).

    Returns ``(fine_indices [B, H, M_q, K_max], fine_counts [B, H, M_q], cold_mask [B, H, M_q, M] uint8, mean_fine_frac)``.
    """
    b_cnt, heads, m_q, _ = (int(s) for s in q_bar.shape)
    m_cnt = int(k_bar.shape[2])
    dev = q_bar.device

    nonempty_m = blk_cnt > 0  # [B, M]
    nonempty_4d = nonempty_m[:, None, None, :]  # [B, 1, 1, M]
    k_target = max(1, min(m_cnt, int(math.ceil(float(fine_frac) * m_cnt))))

    # Realistic O(N^2) block score: (q_bar . k_bar) * scale + LSE_B_qblk.
    s_qk = torch.matmul(q_bar.float(), k_bar.float().transpose(-1, -2)) * float(scale)
    lse_exp = lse_b_qblk.expand(b_cnt, heads, m_q, m_cnt)
    scores = (s_qk + lse_exp).clamp(-1e8, 1e8).masked_fill(~nonempty_4d, float("-inf"))

    anchor_blk: torch.Tensor | None = None
    max_pinned_upper = 0
    if row_indices is not None and anchor_w > 0:
        anchor_blk = build_triattn_anchor_block_mask(
            row_indices=row_indices,
            q_len=q_len,
            k_len=k_len,
            block_size=block_size,
            anchor_w=anchor_w,
        )  # [B, M_q, M]
        scores_sel = torch.where(
            anchor_blk[:, None, :, :] & nonempty_4d,
            torch.full_like(scores, 1e9),
            scores,
        )
        max_pinned_upper = (1 + 2 * math.ceil(anchor_w / block_size)) + (math.ceil((2 * anchor_w + 1) / block_size) + 1)
    else:
        scores_sel = scores

    topk_idx = torch.topk(scores_sel, k=k_target, dim=-1, largest=True, sorted=False).indices
    fine_mask = torch.zeros((b_cnt, heads, m_q, m_cnt), device=dev, dtype=torch.bool)
    fine_mask.scatter_(-1, topk_idx, True)
    if anchor_blk is not None:
        fine_mask |= anchor_blk[:, None, :, :]
    fine_mask &= nonempty_4d

    cold_mask = ((~fine_mask) & nonempty_4d).to(torch.uint8).contiguous()

    # Fast compaction path when every non-empty row has >= k_target valid blocks and all pinned blocks fit inside k_target.
    n_valid_blks = nonempty_m.sum(dim=-1)  # [B]
    fast_ok = bool(((n_valid_blks >= k_target) | (n_valid_blks == 0)).all().item()) and (
        anchor_blk is None or max_pinned_upper <= k_target
    )
    if fast_ok:
        fine_indices = torch.sort(topk_idx.to(torch.int32), dim=-1).values.contiguous()
        row_cnt = torch.where(
            n_valid_blks > 0,
            torch.full_like(n_valid_blks, k_target, dtype=torch.int32),
            torch.zeros_like(n_valid_blks, dtype=torch.int32),
        )
        fine_counts = row_cnt[:, None, None].expand(b_cnt, heads, m_q).contiguous()
    else:
        fine_indices, fine_counts, _ = compact_fine_mask(fine_mask)

    # Mean fine fraction over valid non-empty rows and valid key blocks.
    valid_rows = n_valid_blks > 0
    if bool(valid_rows.any().item()):
        row_fine = fine_counts[valid_rows].float().mean(dim=(1, 2))  # [B_valid]
        row_den = n_valid_blks[valid_rows].float().clamp_min(1.0)
        mean_fine_frac = float((row_fine / row_den).mean().item())
    else:
        mean_fine_frac = 0.0

    return fine_indices, fine_counts, cold_mask, mean_fine_frac


@torch.no_grad()
def compute_3d_contact_block_mask(
    centroids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    block_size: int = 16,
    r_cut: float = DEFAULT_DIFF_CONTACT_RADIUS,
    include_self_diag: bool = True,
) -> torch.Tensor:
    """Compute per-sample on-device ``[B, M, M]`` boolean 3D-contact block mask (``< r_cut`` Å).

    Strip-chunked to match ``src.runtime.packed_logits.compute_3d_contact_tiles`` identically without
    any GPU->CPU sync. When ``include_self_diag=True``, every valid diagonal block ``jb == kb`` is pinned.
    """
    if centroids.ndim == 2 and centroids.shape[1] == 3:
        batched = centroids.unsqueeze(0)
    elif centroids.ndim == 3 and centroids.shape[2] == 3:
        batched = centroids
    else:
        raise ValueError(f"centroids must be (N, 3) or (B, N, 3), got {tuple(centroids.shape)}")
    b_cnt, n, _ = (int(s) for s in batched.shape)
    bc = int(block_size)
    if valid_mask.ndim != 1 or valid_mask.shape[0] != n:
        raise ValueError(f"valid_mask must have shape ({n},), got {tuple(valid_mask.shape)}")
    if bc <= 0 or r_cut <= 0.0:
        raise ValueError(f"block_size and r_cut must be positive, got block_size={bc}, r_cut={r_cut}")

    dev = batched.device
    tv = valid_mask.to(device=dev, dtype=torch.bool)
    nt = math.ceil(n / bc)
    pad_k = nt * bc - n
    active_grid = torch.zeros((b_cnt, nt, nt), device=dev, dtype=torch.bool)
    if not bool(tv.any().item()):
        return active_grid

    strip = max(bc, (_CDIST_ROW_STRIP // bc) * bc)
    r_cut_f = float(r_cut)
    zeros3 = torch.zeros((1, 3), device=dev, dtype=torch.float32)

    for s in range(b_cnt):
        c_s = torch.where(tv[:, None], batched[s].float(), zeros3)
        for r0 in range(0, n, strip):
            r1 = min(n, r0 + strip)
            n_rt = math.ceil((r1 - r0) / bc)
            pad_r = n_rt * bc - (r1 - r0)
            dist = torch.cdist(c_s[r0:r1], c_s)
            v_strip = tv[r0:r1, None] & tv[None, :]
            dist = dist.masked_fill(~v_strip, float("inf"))
            if pad_k or pad_r:
                dist = F.pad(dist, (0, pad_k, 0, pad_r), value=float("inf"))
            tile_min = dist.reshape(n_rt, bc, nt, bc).amin(dim=(1, 3))
            ti0 = r0 // bc
            active_grid[s, ti0 : ti0 + n_rt] |= tile_min < r_cut_f

    if include_self_diag:
        tv_pad = F.pad(tv, (0, pad_k), value=False) if pad_k else tv
        blk_valid = tv_pad.reshape(nt, bc).any(dim=-1)
        diag_idx = torch.arange(nt, device=dev, dtype=torch.long)
        active_grid[:, diag_idx, diag_idx] |= blk_valid[None, :]
    return active_grid.contiguous()


# ------------------------------------------------------------------ Static Diffusion UINT2 LSE_L Cache


class DiffusionStaticU2LseCache:
    """Precomputed static diffusion cache: peak-anchored ``UINT2 L_hi`` + exact FP32 ``LSE_L(i, m)``.

    Built ONCE before step 0 from all 24 diffusion blocks so denoising steps incur zero per-step
    ``LSE_L`` recomputation and zero ``UINT2`` re-quantization.
    """

    def __init__(self, *, block_size: int) -> None:
        self.block_size: int = int(block_size)
        self.lse_l: dict[int, torch.Tensor] = {}  # block_idx -> [1, H, N, M] float32
        self.l_u2: dict[int, torch.Tensor] = {}  # block_idx -> [H, N, N] bfloat16
        self.precompute_s: float = 0.0

    def clear(self) -> None:
        self.lse_l.clear()
        self.l_u2.clear()
        self.precompute_s = 0.0

    @torch.no_grad()
    def add_block(self, block_idx: int, bias_htt: torch.Tensor, valid_k: torch.Tensor | None) -> None:
        t0 = time.perf_counter()
        u2_f32 = gate93.quantize_u2max_1x32(bias_htt, valid_k=valid_k)
        lse_blk = compute_block_lse_fp32(u2_f32, valid_k=valid_k, block_size=self.block_size)
        self.lse_l[int(block_idx)] = lse_blk
        self.l_u2[int(block_idx)] = u2_f32.to(torch.bfloat16).contiguous()
        del u2_f32
        self.precompute_s += time.perf_counter() - t0

    @torch.no_grad()
    def precompute_from_af3_static(self, static: Any, valid_k: torch.Tensor | None) -> None:
        """Populate all blocks once from ``DiffusionStatic.token_pair_logits``."""
        if static is None or getattr(static, "token_pair_logits", None) is None:
            return
        self.clear()
        dev = static.token_pair_logits[0].device
        _sync(dev)
        t0 = time.perf_counter()
        blk_idx = 0
        for sb_tensor in static.token_pair_logits:
            for b_in in range(int(sb_tensor.shape[0])):
                bias_htt = sb_tensor[b_in]
                u2_f32 = gate93.quantize_u2max_1x32(bias_htt, valid_k=valid_k)
                lse_blk = compute_block_lse_fp32(u2_f32, valid_k=valid_k, block_size=self.block_size)
                self.lse_l[blk_idx] = lse_blk
                self.l_u2[blk_idx] = u2_f32.to(torch.bfloat16).contiguous()
                del u2_f32
                blk_idx += 1
        _sync(dev)
        self.precompute_s = time.perf_counter() - t0

    @torch.no_grad()
    def precompute_from_boltz2_cond(self, cond: Any, valid_k: torch.Tensor | None) -> None:
        """Populate all layers once from ``DiffusionConditioning.layer_bias(layer)``."""
        if cond is None or getattr(cond, "token_logits_packed", None) is not None:
            return
        self.clear()
        num_layers = int(cond.fold.num_layers)
        dev = cond.q.device
        _sync(dev)
        t0 = time.perf_counter()
        for layer in range(num_layers):
            b_nh = cond.layer_bias(layer)  # [1, N, N, H]
            bias_htt = b_nh[0].permute(2, 0, 1).contiguous()
            u2_f32 = gate93.quantize_u2max_1x32(bias_htt, valid_k=valid_k)
            lse_blk = compute_block_lse_fp32(u2_f32, valid_k=valid_k, block_size=self.block_size)
            self.lse_l[layer] = lse_blk
            self.l_u2[layer] = u2_f32.to(torch.bfloat16).contiguous()
            del b_nh, bias_htt, u2_f32
        _sync(dev)
        self.precompute_s = time.perf_counter() - t0


# ------------------------------------------------------------------ Telemetry


def new_gate94_telemetry() -> dict[str, Any]:
    return {
        "triattn_multipole_calls": 0,
        "triattn_drop_calls": 0,
        "triattn_exact_calls": 0,
        "diff_multipole_calls": 0,
        "diff_high_noise_calls": 0,
        "diff_low_noise_calls": 0,
        "triattn_mean_fine_frac": 0.0,
        "diff_mean_fine_frac": 0.0,
        "diff_lse_precompute_s": 0.0,
        "_triattn_fine_frac_sum": 0.0,
        "_triattn_fine_frac_count": 0,
        "_diff_fine_frac_sum": 0.0,
        "_diff_fine_frac_count": 0,
    }


def finalize_gate94_telemetry(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Compute final mean fine fractions and return a clean JSON-serializable telemetry dict."""
    t_cnt = int(telemetry.get("_triattn_fine_frac_count", 0))
    d_cnt = int(telemetry.get("_diff_fine_frac_count", 0))
    t_mean = (float(telemetry.get("_triattn_fine_frac_sum", 0.0)) / t_cnt) if t_cnt > 0 else 0.0
    d_mean = (float(telemetry.get("_diff_fine_frac_sum", 0.0)) / d_cnt) if d_cnt > 0 else 0.0
    telemetry["triattn_mean_fine_frac"] = round(t_mean, 6)
    telemetry["diff_mean_fine_frac"] = round(d_mean, 6)
    telemetry["diff_lse_precompute_s"] = round(float(telemetry.get("diff_lse_precompute_s", 0.0)), 4)
    return {k: v for k, v in telemetry.items() if not str(k).startswith("_")}


def verify_gate94_telemetry(
    arm: Gate94Arm | str,
    telemetry: Mapping[str, Any],
    *,
    require_both_noise_regimes: bool = False,
) -> None:
    """Assert that every expected Gate 94 attention hook fired and no unrequested hook fired."""
    arm_obj = GATE94_ARM_MAP[arm] if isinstance(arm, str) else arm
    t_mp = int(telemetry.get("triattn_multipole_calls", 0))
    t_dr = int(telemetry.get("triattn_drop_calls", 0))
    d_mp = int(telemetry.get("diff_multipole_calls", 0))
    t_ff = float(telemetry.get("triattn_mean_fine_frac", 0.0))
    d_ff = float(telemetry.get("diff_mean_fine_frac", 0.0))

    if arm_obj.triattn_mode == "exact":
        if t_mp != 0 or t_dr != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} unexpectedly fired TriAttn hooks: {dict(telemetry)}")
    elif arm_obj.triattn_mode == "drop":
        if t_dr <= 0 or t_mp != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected triattn_drop_calls>0 and multipole==0: {dict(telemetry)}")
        if not (0.0 < t_ff <= 1.0):
            raise RuntimeError(f"arm {arm_obj.name!r} invalid triattn_mean_fine_frac={t_ff}: {dict(telemetry)}")
    elif arm_obj.triattn_mode == "multipole":
        if t_mp <= 0 or t_dr != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected triattn_multipole_calls>0 and drop==0: {dict(telemetry)}")
        if not (0.0 < t_ff <= 1.0):
            raise RuntimeError(f"arm {arm_obj.name!r} invalid triattn_mean_fine_frac={t_ff}: {dict(telemetry)}")

    if arm_obj.diff_mode == "exact":
        if d_mp != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} unexpectedly fired diff_multipole_calls: {dict(telemetry)}")
    elif arm_obj.diff_mode == "multipole_3d_u2":
        if d_mp <= 0:
            raise RuntimeError(f"arm {arm_obj.name!r} fired 0 diff_multipole_calls: {dict(telemetry)}")
        if not (0.0 < d_ff <= 1.0):
            raise RuntimeError(f"arm {arm_obj.name!r} invalid diff_mean_fine_frac={d_ff}: {dict(telemetry)}")
        if require_both_noise_regimes:
            if int(telemetry.get("diff_high_noise_calls", 0)) <= 0:
                raise RuntimeError(f"arm {arm_obj.name!r} fired 0 diff_high_noise_calls: {dict(telemetry)}")
            if int(telemetry.get("diff_low_noise_calls", 0)) <= 0:
                raise RuntimeError(f"arm {arm_obj.name!r} fired 0 diff_low_noise_calls: {dict(telemetry)}")


# ------------------------------------------------------------------ Trunk TriAttn Drop / Multipole Operator


@torch.no_grad()
def multipole_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    arm: Gate94Arm,
    telemetry: dict[str, Any],
) -> torch.Tensor:
    """In-place ``act += TriAttn(act)`` using Block Drop or Anchor-Excised Bias-LSE Multipole (pure BF16)."""
    n = int(act.shape[0])
    dev = act.device
    dtype = act.dtype
    eff_backend = backend if act.is_cuda else "torch"

    # Build shared pair bias [H, N, N] via exact shipping TriangleAttentionBands conventions.
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=dtype,
        backend=eff_backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, dev)
    attn.bias_rows(act, bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    pm_bool = pair_mask.to(device=dev)
    pm_bool = pm_bool if pm_bool.dtype == torch.bool else (pm_bool > 0.5)
    if key_mask_swapped:
        km_full = pm_bool.transpose(0, 1).contiguous()
    else:
        km_full = (pm_bool.transpose(0, 1) if transpose else pm_bool).contiguous()

    bc = int(arm.triattn_bc)
    drop_cold = arm.triattn_mode == "drop"
    anchor_w = 0 if drop_cold else int(arm.triattn_anchor_w)

    # Precompute shared LSE_B ONCE per TriAttn call whenever all non-empty rows share one valid-key mask (AF3 & Boltz-2).
    row_has_any = km_full.any(dim=-1)
    lse_b_shared: torch.Tensor | None = None
    lse_qblk_shared: torch.Tensor | None = None
    if bool(row_has_any.any().item()):
        first_valid = int(torch.nonzero(row_has_any, as_tuple=False)[0].item())
        km_ref = km_full[first_valid]
        if bool((km_full[row_has_any] == km_ref[None, :]).all().item()):
            lse_b_shared = compute_block_lse_fp32(bias_eff, valid_k=km_ref, block_size=bc)
            lse_qblk_shared = compute_qblk_lse_fp32(lse_b_shared, block_size=bc)

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    scale = dim**-0.5

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    fine_frac_band_sum = 0.0
    fine_frac_band_cnt = 0

    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        r1 = r0 + band
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        proj = layer_norm_linear(
            rows,
            w.norm_scale,
            w.norm_offset,
            attn.w_qkvg,
            fast_variance=fast_variance,
            backend=eff_backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        qh, kh, vh = _by_head(q), _by_head(k), _by_head(v)
        km_band = km_full[r0:r1]

        k_bar, v_bar, blk_cnt = compute_block_kv_means(kh, vh, km_band, block_size=bc)
        q_bar = compute_block_q_means(qh, block_size=bc)

        if lse_b_shared is not None and lse_qblk_shared is not None:
            lse_band = lse_b_shared
            lse_qblk_band = lse_qblk_shared
        else:
            lse_band = compute_block_lse_fp32(bias_eff, valid_k=km_band, block_size=bc)
            lse_qblk_band = compute_qblk_lse_fp32(lse_band, block_size=bc)

        row_idx = torch.arange(r0, r1, device=dev, dtype=torch.long) if anchor_w > 0 else None
        fine_idx, fine_cnt, cold_mask, band_ff = route_triattn_realistic_lse(
            q_bar,
            k_bar,
            lse_qblk_band,
            blk_cnt,
            scale=scale,
            q_len=n,
            k_len=n,
            block_size=bc,
            fine_frac=arm.triattn_fine_frac,
            row_indices=row_idx,
            anchor_w=anchor_w,
        )
        if band_ff > 0.0:
            fine_frac_band_sum += band_ff
            fine_frac_band_cnt += 1

        out = torch.empty((*rows.shape[:2], hd), device=dev, dtype=dtype)
        multipole_flash_attention(
            qh,
            kh,
            vh,
            bias_eff,
            None if drop_cold else k_bar,
            None if drop_cold else v_bar,
            None if drop_cold else lse_band,
            fine_idx,
            fine_cnt,
            None if drop_cold else cold_mask,
            km_band,
            scale=scale,
            block_size=bc,
            drop_cold=drop_cold,
            out=_by_head(out),
        )
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=eff_backend)
        del proj, q, k, v, gate, qh, kh, vh, k_bar, v_bar, q_bar, blk_cnt, fine_idx, fine_cnt, cold_mask, out

    del bias, bias_eff, lse_b_shared, lse_qblk_shared, attn
    if drop_cold:
        telemetry["triattn_drop_calls"] += 1
    else:
        telemetry["triattn_multipole_calls"] += 1
    if fine_frac_band_cnt > 0:
        telemetry["_triattn_fine_frac_sum"] += fine_frac_band_sum / fine_frac_band_cnt
        telemetry["_triattn_fine_frac_count"] += 1
    return act


# ------------------------------------------------------------------ Unified Trunk + Diffusion L3 Patcher


@contextlib.contextmanager
def patch_gate94_multipole(
    arm: Gate94Arm | str,
    *,
    model_name: str,
    telemetry: dict[str, Any],
    samples_expected: int = 1,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Install Gate 94 Trunk ``TriAttn`` and/or Diffusion ``TokenAttn`` hooks for AF3 or Boltz-2."""
    arm_obj = GATE94_ARM_MAP[arm] if isinstance(arm, str) else arm
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODELS}")

    patches: list[tuple[Any, str, Any]] = []
    diff_cache = DiffusionStaticU2LseCache(block_size=arm_obj.diff_bc)

    state: dict[str, Any] = {
        "in_main_pf": False,
        "diff_call_idx": 0,
        "in_diff_transformer": False,
        "cur_diff_block": 0,
        "cur_diff_t_hat": 0.0,
        "prev_centroids_by_slot": {},  # slot -> (centroids, tok_valid)
        "step_fine_idx": None,  # [B, 1, M_q, K_max] int32
        "step_fine_cnt": None,  # [B, 1, M_q] int32
        "step_cold_mask": None,  # [B, 1, M_q, M] uint8
        "step_fine_frac": 0.0,
    }

    # ---- 1. Trunk TriAttn Hooks (Main Pairformer only, start + end, all blocks & recycles) ----
    if arm_obj.triattn_mode != "exact":
        orig_pf_stack = trunk_gpu.pairformer_stack
        orig_triattn = trunk_gpu.triangle_attention

        @torch.no_grad()
        def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
            if len(blocks) < int(min_blocks):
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
            prev_in = state["in_main_pf"]
            state["in_main_pf"] = True
            try:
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
            finally:
                state["in_main_pf"] = prev_in

        @torch.no_grad()
        def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
            if not state["in_main_pf"]:
                telemetry["triattn_exact_calls"] += 1
                return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)
            ta_conv = conventions.triangle_attention()
            return multipole_triangle_attention(
                act,
                pair_mask,
                w,
                transpose=transpose,
                band_rows=int(policy.band_rows),
                backend=str(policy.backend),
                arm=arm_obj,
                telemetry=telemetry,
                **ta_conv,
            )

        patches.extend(
            [
                (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
                (trunk_gpu, "triangle_attention", wrapped_triattn),
            ]
        )

    # ---- 2. Diffusion TokenAttn Hooks (Step-1 Coupled UINT2 LSE_L + <= 12 A 3D Contacts) ----
    def _prepare_step_contact_tables(centroids: torch.Tensor, tok_valid: torch.Tensor) -> None:
        bc = int(arm_obj.diff_bc)
        n_tok = int(tok_valid.shape[0])
        m_cnt = math.ceil(n_tok / bc)
        pad_k = m_cnt * bc - n_tok
        tv_pad = F.pad(tok_valid.to(dtype=torch.bool), (0, pad_k), value=False) if pad_k else tok_valid.to(dtype=torch.bool)
        nonempty_m = tv_pad.reshape(m_cnt, bc).any(dim=-1)  # [M]

        c_mask = compute_3d_contact_block_mask(
            centroids,
            tok_valid,
            block_size=bc,
            r_cut=arm_obj.diff_r_cut,
            include_self_diag=True,
        )  # [B, M, M]
        c_mask = c_mask & nonempty_m[None, None, :]
        fine_idx, fine_cnt, _ = compact_fine_mask(c_mask)  # [B, M, K_max], [B, M]
        cold_mask = ((~c_mask) & nonempty_m[None, None, :]).to(torch.uint8).contiguous()

        n_valid_blks = int(nonempty_m.sum().item())
        if n_valid_blks > 0:
            # Mean fine fraction over valid query blocks and valid key blocks.
            q_fine = fine_cnt[:, nonempty_m].float().mean().item()
            fine_frac = float(q_fine / n_valid_blks)
        else:
            fine_frac = 0.0

        state["step_fine_idx"] = fine_idx.unsqueeze(1)  # [B, 1, M, K_max]
        state["step_fine_cnt"] = fine_cnt.unsqueeze(1)  # [B, 1, M]
        state["step_cold_mask"] = cold_mask.unsqueeze(1)  # [B, 1, M, M]
        state["step_fine_frac"] = fine_frac

    if arm_obj.diff_mode == "multipole_3d_u2":
        if model_name == "af3":
            orig_af3_static = af3_diff.diffusion_static
            orig_af3_dh = af3_diff.diffusion_head
            orig_af3_dt = af3_diff.diffusion_transformer
            orig_flash_sa = attention_ops.flash_self_attention

            @torch.no_grad()
            def w_af3_static(p, batch, embeddings, *args, **kwargs):
                static = orig_af3_static(p, batch, embeddings, *args, **kwargs)
                valid_k = batch["seq_mask"].to(device=batch["pred_dense_atom_mask"].device, dtype=torch.bool)
                diff_cache.precompute_from_af3_static(static, valid_k=valid_k)
                telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s
                return static

            @torch.no_grad()
            def w_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
                call_i = int(state["diff_call_idx"])
                state["diff_call_idx"] = call_i + 1
                batched = positions_noisy.ndim == 4
                slot = 0 if batched else (call_i % max(1, int(samples_expected)))
                t_hat = gate92.extract_noise_level(noise_level)
                state["cur_diff_t_hat"] = t_hat

                prev_c = state["prev_centroids_by_slot"].get(slot)
                if prev_c is not None:
                    c_cur, tv_cur = prev_c
                else:
                    c_cur, tv_cur = af3_diff._token_centroids_3d(
                        positions_noisy.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                    )
                _prepare_step_contact_tables(c_cur, tv_cur)

                denoised = orig_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)

                c_next, tv_next = af3_diff._token_centroids_3d(
                    denoised.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                )
                state["prev_centroids_by_slot"][slot] = (c_next, tv_next)
                return denoised

            @torch.no_grad()
            def w_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
                prev_in = state["in_diff_transformer"]
                prev_blk = state["cur_diff_block"]
                state["in_diff_transformer"] = True
                state["cur_diff_block"] = 0
                try:
                    return orig_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs)
                finally:
                    state["in_diff_transformer"] = prev_in
                    state["cur_diff_block"] = prev_blk

            @torch.no_grad()
            def w_flash_sa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
                if not state["in_diff_transformer"]:
                    return orig_flash_sa(
                        q,
                        k,
                        v,
                        mask,
                        pair_logits,
                        backend,
                        mask_mode=mask_mode,
                        bias_rows=bias_rows,
                        query_band_rows=query_band_rows,
                    )
                blk_idx = int(state["cur_diff_block"])
                state["cur_diff_block"] = blk_idx + 1

                lead, tokens, heads = q.shape[:-3], int(q.shape[-3]), int(q.shape[-2])
                orig_dtype = v.dtype
                to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
                qh = to_bhtd(q.float()).contiguous()
                kh = to_bhtd(k.float()).contiguous()
                vh = to_bhtd(v.float()).contiguous()
                b_cnt = int(qh.shape[0])
                km_bt = (mask != 0).reshape(-1, tokens).expand(b_cnt, tokens)

                # Materialize exact bias if only bias_rows was passed (synthetic / recompute path).
                exact_bias: torch.Tensor | None = None
                if isinstance(pair_logits, torch.Tensor):
                    exact_bias = pair_logits
                elif bias_rows is not None:
                    q_band = int(query_band_rows or 64)
                    exact_bias = torch.empty((heads, tokens, tokens), device=q.device, dtype=torch.bfloat16)
                    for r0 in range(0, tokens, q_band):
                        r1 = min(r0 + q_band, tokens)
                        exact_bias[:, r0:r1, :].copy_(bias_rows(slice(r0, r1)).to(torch.bfloat16))
                else:
                    raise RuntimeError("Gate 94 AF3 diffusion hook requires pair_logits or bias_rows")

                # Lazy fallback if diffusion_static was bypassed (e.g. unit test calling diffusion_transformer directly).
                if blk_idx not in diff_cache.lse_l:
                    diff_cache.add_block(blk_idx, exact_bias, valid_k=km_bt[0])
                    telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s

                t_hat = float(state["cur_diff_t_hat"])
                high_noise = t_hat > float(arm_obj.diff_noise_cutoff)
                b_fine = diff_cache.l_u2[blk_idx] if high_noise else exact_bias
                lse_l = diff_cache.lse_l[blk_idx]

                # Fallback step mask if diffusion_head was bypassed in a direct unit test: self-diagonal block.
                if state["step_fine_idx"] is None:
                    bc = int(arm_obj.diff_bc)
                    m_cnt = math.ceil(tokens / bc)
                    diag = torch.eye(m_cnt, device=q.device, dtype=torch.bool).unsqueeze(0).expand(b_cnt, m_cnt, m_cnt)
                    fi, fc, _ = compact_fine_mask(diag)
                    cm = (~diag).to(torch.uint8)
                    step_fi, step_fc, step_cm = fi.unsqueeze(1), fc.unsqueeze(1), cm.unsqueeze(1)
                    step_ff = float(1.0 / max(1, m_cnt))
                else:
                    step_fi = state["step_fine_idx"]
                    step_fc = state["step_fine_cnt"]
                    step_cm = state["step_cold_mask"]
                    step_ff = float(state["step_fine_frac"])

                k_bar, v_bar, _ = compute_block_kv_means(kh, vh, km_bt, block_size=arm_obj.diff_bc)
                # CRITICAL: af3_blocks.self_attention pre-scales q by head_dim**-0.5 before flash_self_attention (scale=1.0).
                out_bh = multipole_flash_attention(
                    qh,
                    kh,
                    vh,
                    b_fine,
                    k_bar,
                    v_bar,
                    lse_l,
                    step_fi,
                    step_fc,
                    step_cm,
                    km_bt,
                    scale=1.0,
                    block_size=arm_obj.diff_bc,
                    drop_cold=False,
                    allow_tf32=attention_ops._tf32_allowed(),
                )
                telemetry["diff_multipole_calls"] += 1
                if high_noise:
                    telemetry["diff_high_noise_calls"] += 1
                else:
                    telemetry["diff_low_noise_calls"] += 1
                telemetry["_diff_fine_frac_sum"] += step_ff
                telemetry["_diff_fine_frac_count"] += 1
                return out_bh.permute(0, 2, 1, 3).reshape(*lead, tokens, heads * vh.shape[-1]).to(orig_dtype)

            patches.extend(
                [
                    (af3_diff, "diffusion_static", w_af3_static),
                    (af3_diff, "diffusion_head", w_af3_dh),
                    (af3_diff, "diffusion_transformer", w_af3_dt),
                    (attention_ops, "flash_self_attention", w_flash_sa),
                ]
            )
        else:
            orig_b2_dcond = boltz2_dm.diffusion_conditioning
            orig_b2_denoise = boltz2_dm.denoise
            orig_b2_tt = boltz2_dm.token_transformer
            orig_b2_apb = boltz2_atom.attention_pair_bias

            @torch.no_grad()
            def w_b2_dcond(params, s_trunk, z_trunk, relative_position_encoding, feats, *args, **kwargs):
                cond = orig_b2_dcond(params, s_trunk, z_trunk, relative_position_encoding, feats, *args, **kwargs)
                valid_k = feats["token_pad_mask"][0].to(device=cond.q.device, dtype=torch.bool)
                diff_cache.precompute_from_boltz2_cond(cond, valid_k=valid_k)
                telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s
                return cond

            @torch.no_grad()
            def w_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs):
                step_idx = int(state["diff_call_idx"])
                state["diff_call_idx"] = step_idx + 1
                t_hat = gate92.extract_noise_level(sigma)
                state["cur_diff_t_hat"] = t_hat

                prev_c = state["prev_centroids_by_slot"].get(0)
                if prev_c is not None:
                    c_cur, tv_cur = prev_c
                else:
                    c_cur, tv_cur = boltz2_dm.token_centroids_3d(noised.detach(), feats)
                _prepare_step_contact_tables(c_cur, tv_cur)

                denoised = orig_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs)

                c_next, tv_next = boltz2_dm.token_centroids_3d(denoised.detach(), feats)
                state["prev_centroids_by_slot"][0] = (c_next, tv_next)
                return denoised

            @torch.no_grad()
            def w_b2_tt(p, a, s, cond, mask, *, multiplicity: int, packed_logit_blocks=None):
                if packed_logit_blocks is not None:
                    return orig_b2_tt(
                        p, a, s, cond, mask, multiplicity=multiplicity, packed_logit_blocks=packed_logit_blocks
                    )
                prev_in = state["in_diff_transformer"]
                prev_blk = state["cur_diff_block"]
                state["in_diff_transformer"] = True
                high_noise = float(state["cur_diff_t_hat"]) > float(arm_obj.diff_noise_cutoff)
                try:
                    for layer in range(int(cond.fold.num_layers)):
                        state["cur_diff_block"] = layer
                        if high_noise and layer in diff_cache.l_u2:
                            bias = _USE_CACHED_U2_BIAS
                        else:
                            bias = cond.layer_bias(layer)
                        a = boltz2_dm.diffusion_transformer_layer(
                            p.child(f"layers.{layer}"),
                            a,
                            s,
                            bias,
                            mask,
                            num_heads=cond.num_heads,
                            multiplicity=multiplicity,
                            attention_backend=cond.backend,
                        )
                    return a
                finally:
                    state["in_diff_transformer"] = prev_in
                    state["cur_diff_block"] = prev_blk

            @torch.no_grad()
            def w_b2_apb(p, s, bias, key_mask, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
                if not state["in_diff_transformer"]:
                    return orig_b2_apb(
                        p,
                        s,
                        bias,
                        key_mask,
                        k_in,
                        num_heads=num_heads,
                        multiplicity=multiplicity,
                        attention_backend=attention_backend,
                    )
                blk_idx = int(state["cur_diff_block"])
                batch_sz, width = int(s.shape[0]), int(s.shape[-1])
                head_dim = width // int(num_heads)
                q_bhtd = (
                    boltz2_atom._linear(p, "proj_q", s, bias=True)
                    .view(batch_sz, -1, num_heads, head_dim)
                    .permute(0, 2, 1, 3)
                    .float()
                    .contiguous()
                )
                k_bhtd = (
                    boltz2_atom._linear(p, "proj_k", k_in)
                    .view(batch_sz, -1, num_heads, head_dim)
                    .permute(0, 2, 1, 3)
                    .float()
                    .contiguous()
                )
                v_raw = boltz2_atom._linear(p, "proj_v", k_in)
                v_dtype = v_raw.dtype
                v_bhtd = v_raw.view(batch_sz, -1, num_heads, head_dim).permute(0, 2, 1, 3).float().contiguous()
                g = torch.sigmoid(boltz2_atom._linear(p, "proj_g", s))

                tokens = int(q_bhtd.shape[2])
                km_bt = (key_mask != 0).reshape(batch_sz, tokens)

                if blk_idx not in diff_cache.lse_l:
                    if not isinstance(bias, torch.Tensor):
                        raise RuntimeError(f"Boltz-2 layer {blk_idx} missing precomputed UINT2 LSE_L cache")
                    b_htt = bias[0].permute(2, 0, 1).contiguous()
                    diff_cache.add_block(blk_idx, b_htt, valid_k=km_bt[0])
                    telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s

                t_hat = float(state["cur_diff_t_hat"])
                high_noise = t_hat > float(arm_obj.diff_noise_cutoff)
                if high_noise or bias is _USE_CACHED_U2_BIAS:
                    b_fine = diff_cache.l_u2[blk_idx]
                else:
                    # Zero-copy strided [H, Q, K] (or [B, H, Q, K]) view over [1|B, Q, K, H] (reads only ~6% active fine tiles).
                    b_fine = bias[0].permute(2, 0, 1) if bias.shape[0] == 1 else bias.permute(0, 3, 1, 2)
                lse_l = diff_cache.lse_l[blk_idx]

                if state["step_fine_idx"] is None:
                    bc = int(arm_obj.diff_bc)
                    m_cnt = math.ceil(tokens / bc)
                    diag = torch.eye(m_cnt, device=s.device, dtype=torch.bool).unsqueeze(0).expand(batch_sz, m_cnt, m_cnt)
                    fi, fc, _ = compact_fine_mask(diag)
                    cm = (~diag).to(torch.uint8)
                    step_fi, step_fc, step_cm = fi.unsqueeze(1), fc.unsqueeze(1), cm.unsqueeze(1)
                    step_ff = float(1.0 / max(1, m_cnt))
                else:
                    step_fi = state["step_fine_idx"]
                    step_fc = state["step_fine_cnt"]
                    step_cm = state["step_cold_mask"]
                    step_ff = float(state["step_fine_frac"])

                k_bar, v_bar, _ = compute_block_kv_means(k_bhtd, v_bhtd, km_bt, block_size=arm_obj.diff_bc)
                out_bh = multipole_flash_attention(
                    q_bhtd,
                    k_bhtd,
                    v_bhtd,
                    b_fine,
                    k_bar,
                    v_bar,
                    lse_l,
                    step_fi,
                    step_fc,
                    step_cm,
                    km_bt,
                    scale=head_dim**-0.5,
                    block_size=arm_obj.diff_bc,
                    drop_cold=False,
                    allow_tf32=boltz2_atom._tf32_allowed(),
                )
                o = out_bh.permute(0, 2, 1, 3).to(v_dtype).reshape(batch_sz, tokens, width)
                telemetry["diff_multipole_calls"] += 1
                if high_noise:
                    telemetry["diff_high_noise_calls"] += 1
                else:
                    telemetry["diff_low_noise_calls"] += 1
                telemetry["_diff_fine_frac_sum"] += step_ff
                telemetry["_diff_fine_frac_count"] += 1
                return boltz2_atom._linear(p, "proj_o", g * o)

            patches.extend(
                [
                    (boltz2_dm, "diffusion_conditioning", w_b2_dcond),
                    (boltz2_dm, "denoise", w_b2_denoise),
                    (boltz2_dm, "token_transformer", w_b2_tt),
                    (boltz2_atom, "attention_pair_bias", w_b2_apb),
                ]
            )

    try:
        with _patched_attrs(patches):
            yield
    finally:
        diff_cache.clear()
        state["prev_centroids_by_slot"].clear()
        finalize_gate94_telemetry(telemetry)


# ------------------------------------------------------------------ Stage: worker & fold


def run_worker_fold(args: argparse.Namespace) -> int:
    arm_obj = GATE94_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    gate80.validate_models((model_name,))
    dir_arm = _dir_arm_label(arm_obj.name)
    args.model = model_name
    args.release = getattr(args, "release", "preview2")
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    sig: dict[str, Any] = {
        "gate": "gate94_multipole_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "triattn_mode": arm_obj.triattn_mode,
        "triattn_bc": arm_obj.triattn_bc,
        "triattn_fine_frac": arm_obj.triattn_fine_frac,
        "triattn_anchor_w": arm_obj.triattn_anchor_w,
        "diff_mode": arm_obj.diff_mode,
        "diff_bc": arm_obj.diff_bc,
        "diff_r_cut": arm_obj.diff_r_cut,
        "diff_noise_cutoff": arm_obj.diff_noise_cutoff,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate94-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate94_arm": arm_obj.name,
        "gate94_config": {
            "triattn_mode": arm_obj.triattn_mode,
            "triattn_bc": arm_obj.triattn_bc,
            "triattn_fine_frac": arm_obj.triattn_fine_frac,
            "triattn_anchor_w": arm_obj.triattn_anchor_w,
            "diff_mode": arm_obj.diff_mode,
            "diff_bc": arm_obj.diff_bc,
            "diff_r_cut": arm_obj.diff_r_cut,
            "diff_noise_cutoff": arm_obj.diff_noise_cutoff,
        },
        "pure_bf16_compute": True,
        "nvfp4_enabled": False,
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
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        telemetry = new_gate94_telemetry()
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate94_multipole(
            arm_obj,
            model_name=model_name,
            telemetry=telemetry,
            samples_expected=int(args.samples),
        ):
            out = gate92._run_fold_forward(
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

        _sync(device)
        clean_tel = finalize_gate94_telemetry(telemetry)
        verify_gate94_telemetry(
            arm_obj,
            clean_tel,
            require_both_noise_regimes=(int(args.steps) >= 20),
        )

        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 94 Multipole L3 forward")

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
            "phases": norm_phases,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate94_telemetry": clean_tel,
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
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "config_signature": sig,
            },
        )
        print(f"GATE94_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Run each ``(model, case, seed, arm)`` full fold in an isolated subprocess."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage fold")
    folds_dir = args.out_dir / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir = resolve_ctrl_dir(args.ctrl_dir)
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

                # Auto-fold ctrl_bf16 only if missing from both local folds_dir and cached ctrl_dir.
                cell_arms = list(arms)
                if "ctrl_bf16" not in cell_arms:
                    rel_ctrl = Path(model_name) / "control_bf16" / case.name / f"seed-{int(seed)}" / "record.json"
                    has_local_ctrl = (folds_dir / rel_ctrl).is_file()
                    has_cached_ctrl = ctrl_dir is not None and (ctrl_dir / rel_ctrl).is_file()
                    if not (has_local_ctrl or has_cached_ctrl):
                        cell_arms = ["ctrl_bf16", *cell_arms]

                for arm_name in cell_arms:
                    dir_arm = _dir_arm_label(arm_name)
                    cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(seed)}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--stage",
                        "worker",
                        "--worker-model",
                        model_name,
                        "--worker-arm",
                        arm_name,
                        "--seed",
                        str(int(seed)),
                        "--worker-case",
                        case.name,
                        "--worker-pdb-id",
                        case.pdb_id or "",
                        "--worker-tokens",
                        str(case.tokens),
                        "--worker-batch",
                        str(bpath),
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
                        "--device",
                        str(args.device),
                        "--backend",
                        str(args.backend),
                        "--out-dir",
                        str(args.out_dir),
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
                    print(f"[gate94-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
                    ran.append(
                        {
                            "model": model_name,
                            "arm": arm_name,
                            "dir_arm": dir_arm,
                            "case": case.name,
                            "seed": int(seed),
                            "returncode": rc,
                            "cell_dir": str(cell_dir),
                        }
                    )

    manifest = {
        "gate": "gate94",
        "stage": "fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "ctrl_dir": None if ctrl_dir is None else str(ctrl_dir),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate94_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Diagnosis, Report & Score


def _arm_metric_median(agg: Mapping[str, Any], arm_name: str, metric_key: str) -> float | None:
    entry = (agg.get("arm_summaries") or {}).get(arm_name)
    if not isinstance(entry, Mapping):
        return None
    deltas = entry.get("overall_paired_deltas") or entry.get("deltas") or {}
    val = (deltas.get(metric_key) or {}).get("median")
    return None if val is None else float(val)


def diagnose_gate94_l3(agg: Mapping[str, Any]) -> dict[str, Any]:
    """Compare Block Drop vs. Bias-LSE Multipole L3 outcomes and emit GO / REFINE / NO_GO verdict."""
    pmv = agg.get("paired_median_verdict") or {}
    summaries = pmv.get("arm_summaries") or {}

    def _status(arm_name: str) -> bool | None:
        entry = summaries.get(arm_name)
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("cells_total", 0)) == 0 or int(entry.get("cells_present", 0)) < int(entry.get("cells_total", 0)):
            return None
        return bool(entry.get("passes_all_cells", False))

    arm_pass = {a.name: _status(a.name) for a in GATE94_ARMS if not a.is_ctrl}
    drop_pass = arm_pass["drop_triattn_bc32_20"]
    trunk32_pass = arm_pass["multipole_triattn_bc32_20"]
    trunk16_pass = arm_pass["multipole_triattn_bc16_20"]
    diff_pass = arm_pass["multipole_diff_3d_u2"]
    e2e_pass = arm_pass["multipole_e2e_both"]

    # Head-to-head Block Drop vs. Bias-LSE Multipole (b_c=32, 20%) summary.
    drop_tm = _arm_metric_median(agg, "drop_triattn_bc32_20", "tm_score")
    mp32_tm = _arm_metric_median(agg, "multipole_triattn_bc32_20", "tm_score")
    drop_lddt = _arm_metric_median(agg, "drop_triattn_bc32_20", "lddt")
    mp32_lddt = _arm_metric_median(agg, "multipole_triattn_bc32_20", "lddt")
    drop_bonds = _arm_metric_median(agg, "drop_triattn_bc32_20", "bond_outliers_top")
    mp32_bonds = _arm_metric_median(agg, "multipole_triattn_bc32_20", "bond_outliers_top")

    mp_beats_drop = False
    if trunk32_pass is True and drop_pass is False:
        mp_beats_drop = True
    elif drop_tm is not None and mp32_tm is not None and (mp32_tm > drop_tm + 1e-4):
        mp_beats_drop = True
    elif drop_bonds is not None and mp32_bonds is not None and (mp32_bonds < drop_bonds - 0.5):
        mp_beats_drop = True

    trunk_pass_any = trunk32_pass is True or trunk16_pass is True
    multipole_statuses = (trunk32_pass, trunk16_pass, diff_pass, e2e_pass)

    if e2e_pass is True:
        code, go, winner = "GO_L4_MULTIPOLE_KERNEL", True, "multipole_e2e_both"
        reason = (
            "Combined Trunk+Diffusion Bias-LSE Multipole (multipole_e2e_both) passes all strict L3 cells "
            f"(drop_triattn_bc32_20 pass={drop_pass})."
        )
    elif trunk_pass_any and diff_pass is True:
        best_t = "multipole_triattn_bc32_20" if trunk32_pass is True else "multipole_triattn_bc16_20"
        code, go, winner = "GO_L4_MULTIPOLE_KERNEL", True, f"{best_t}+multipole_diff_3d_u2"
        reason = (
            f"Both Trunk Multipole ({best_t}) and Diffusion Multipole (multipole_diff_3d_u2) pass all strict L3 cells "
            f"(drop_triattn_bc32_20 pass={drop_pass})."
        )
    elif trunk16_pass is True or (trunk32_pass is True and diff_pass is not False) or (diff_pass is True and trunk32_pass is None):
        winner = (
            "multipole_triattn_bc32_20"
            if trunk32_pass is True
            else ("multipole_triattn_bc16_20" if trunk16_pass is True else "multipole_diff_3d_u2")
        )
        code, go = "GO_L4_MULTIPOLE_KERNEL", True
        reason = f"Multipole arm {winner} passes all strict L3 cells (drop_triattn_bc32_20 pass={drop_pass})."
    elif trunk32_pass is False and trunk16_pass is None and (diff_pass is True or mp_beats_drop):
        code, go, winner = "REFINE_BC16", False, None
        reason = (
            "Trunk Multipole at b_c=32 showed L3 drift while remaining promising "
            f"(diff_pass={diff_pass}, multipole_beats_drop={mp_beats_drop}); run refinement arm multipole_triattn_bc16_20."
        )
    elif any(v is False for v in multipole_statuses):
        code, go, winner = "NO_GO_MULTIPOLE_L3", False, None
        reason = (
            "Evaluated Bias-LSE Multipole arms failed strict L3 accuracy/geometry criteria: "
            f"{ {k: v for k, v in arm_pass.items() if v is not None} }."
        )
    else:
        code, go, winner = "INCOMPLETE", False, None
        reason = "No complete Gate 94 Bias-LSE Multipole L3 arms evaluated yet."

    return {
        "gate": "gate94_multipole_attention_l3",
        "diagnosis": code,
        "go": go,
        "winner": winner,
        "arm_pass": arm_pass,
        "head_to_head_drop_vs_multipole_bc32": {
            "drop_pass": drop_pass,
            "multipole_bc32_pass": trunk32_pass,
            "multipole_beats_drop": mp_beats_drop,
            "drop_delta_tm_median": drop_tm,
            "multipole_bc32_delta_tm_median": mp32_tm,
            "drop_delta_lddt_median": drop_lddt,
            "multipole_bc32_delta_lddt_median": mp32_lddt,
            "drop_delta_bonds_median": drop_bonds,
            "multipole_bc32_delta_bonds_median": mp32_bonds,
        },
        "reason": reason,
    }


def _fmt_opt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return "—"
    return f"{fv:.{digits}f}"


def render_gate94_report(doc: Mapping[str, Any]) -> str:
    """Render Gate 94 L3 Markdown report: paired summary, Drop vs. Multipole table, telemetry, and diagnosis."""
    report = gate80.render_multiseed_report(doc)
    diag = doc.get("gate94_diagnosis") or diagnose_gate94_l3(doc)
    h2h = diag.get("head_to_head_drop_vs_multipole_bc32") or {}

    report += "\n## Gate 94 Head-to-Head: Block Drop vs. Bias-LSE Multipole (`TriAttn`, `b_c=32`, `20%`)\n\n"
    report += "| Metric | `drop_triattn_bc32_20` | `multipole_triattn_bc32_20` |\n"
    report += "| --- | ---: | ---: |\n"
    report += f"| Passes all strict L3 cells | `{h2h.get('drop_pass')}` | `{h2h.get('multipole_bc32_pass')}` |\n"
    report += (
        f"| Median `delta_TM` vs `ctrl_bf16` | {_fmt_opt(h2h.get('drop_delta_tm_median'), 4)} | "
        f"{_fmt_opt(h2h.get('multipole_bc32_delta_tm_median'), 4)} |\n"
    )
    report += (
        f"| Median `delta_lDDT` vs `ctrl_bf16` | {_fmt_opt(h2h.get('drop_delta_lddt_median'), 4)} | "
        f"{_fmt_opt(h2h.get('multipole_bc32_delta_lddt_median'), 4)} |\n"
    )
    report += (
        f"| Median `delta_Bonds` vs `ctrl_bf16` | {_fmt_opt(h2h.get('drop_delta_bonds_median'), 2)} | "
        f"{_fmt_opt(h2h.get('multipole_bc32_delta_bonds_median'), 2)} |\n"
    )

    telemetry_rows = doc.get("gate94_telemetry") or []
    if telemetry_rows:
        report += "\n## Gate 94 Attention Hook Telemetry & Mean Fine-Block Fractions\n\n"
        report += (
            "| Cell | Seed | Arm | TriAttn Drop | TriAttn Multipole | TriAttn Fine Frac | "
            "Diff Multipole | Diff High/Low Noise | Diff Fine Frac | Diff LSE Precompute (s) |\n"
        )
        report += "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |\n"
        for t in telemetry_rows:
            report += (
                f"| `{t['model']}/{t['case']}` | {t['seed']} | `{t['arm']}` | "
                f"{t.get('triattn_drop_calls', 0)} | {t.get('triattn_multipole_calls', 0)} | "
                f"{_fmt_opt(t.get('triattn_mean_fine_frac'), 4)} | "
                f"{t.get('diff_multipole_calls', 0)} | "
                f"{t.get('diff_high_noise_calls', 0)} / {t.get('diff_low_noise_calls', 0)} | "
                f"{_fmt_opt(t.get('diff_mean_fine_frac'), 4)} | "
                f"{_fmt_opt(t.get('diff_lse_precompute_s'), 2)} |\n"
            )

    report += (
        "\n## Gate 94 Automatic L3 Diagnosis\n\n"
        f"- Verdict: **{diag['diagnosis']}** (`go={diag['go']}`, winner=`{diag['winner']}`)\n"
        f"- Arm pass map: `{diag['arm_pass']}`\n"
        f"- Reason: {diag['reason']}\n"
    )
    return report


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Score Gate 94 L3 folds paired against cached ``ctrl_bf16`` via BioIR / USalign / MonLib / DockQ."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage score")
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (args.out_dir / "l3_folds")
    ctrl_dir = resolve_ctrl_dir(args.ctrl_dir)
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(_dir_arm_label(a) for a in score_arms))
    stage_root = args.out_dir / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_dir,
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
    telemetry_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = rec.get(
                "gate94_arm",
                rec.get("gate92_arm", rec.get("gate90_arm", rec.get("gate88_arm", rec.get("gate79_arm", row.get("arm"))))),
            )
            row["gate79_arm"] = arm_label
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            tel = rec.get("gate94_telemetry")
            if isinstance(tel, Mapping) and tel:
                row["gate94_telemetry"] = dict(tel)
                telemetry_rows.append(
                    {"model": row["model"], "case": row["case"], "seed": row["seed"], "arm": arm_label, **tel}
                )
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    diag = diagnose_gate94_l3(agg)
    doc = {
        **agg,
        "gate94_diagnosis": diag,
        "gate94_telemetry": telemetry_rows,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_dir": None if ctrl_dir is None else str(ctrl_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate94_l3_summary.json", doc)
    (args.out_dir / "gate94_l3_report.md").write_text(render_gate94_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (CPU Self-Check + CUDA Triton Parity)


@torch.no_grad()
def _run_cuda_triton_parity_suite(device: torch.device) -> dict[str, Any]:
    """Verify Triton kernel vs. exact FP32 reference across D, N, b_c, drop_cold, masks, and transposed bias.

    Calls every prepared kernel at least twice (including all-masked rows and partial tail blocks)
    to mirror real timed execution paths.
    """
    gen = torch.Generator(device="cpu").manual_seed(9499)
    cases_out: list[dict[str, Any]] = []
    all_ok = True

    configs = [
        # (N, H, D, b_c, dtype, drop_cold, transpose_bias)
        (77, 4, 32, 16, torch.bfloat16, False, False),
        (77, 4, 32, 32, torch.bfloat16, False, True),
        (77, 4, 32, 32, torch.bfloat16, True, False),
        (512, 4, 32, 32, torch.bfloat16, False, True),
        (77, 4, 48, 16, torch.bfloat16, False, False),
        (77, 4, 64, 16, torch.bfloat16, False, False),
        (77, 4, 48, 16, torch.float32, False, False),
        (512, 4, 48, 16, torch.float32, False, False),
        (512, 4, 64, 32, torch.float32, True, False),
    ]

    for n_len, heads, dim, bc, dtype, drop_cold, trans_b in configs:
        b_cnt = 3  # includes batch slot 2 completely masked (all False key_mask)
        q = (torch.randn((b_cnt, heads, n_len, dim), generator=gen) * 0.4).to(device=device, dtype=dtype)
        k = (torch.randn((b_cnt, heads, n_len, dim), generator=gen) * 0.4).to(device=device, dtype=dtype)
        v = (torch.randn((b_cnt, heads, n_len, dim), generator=gen) * 0.8).to(device=device, dtype=dtype)
        b_raw = (torch.randn((heads, n_len, n_len), generator=gen) * 1.5).to(device=device, dtype=dtype)
        b_fine = b_raw.transpose(-1, -2) if trans_b else b_raw

        km = torch.ones((b_cnt, n_len), device=device, dtype=torch.bool)
        km[:, max(1, n_len - 5) :] = False
        km[2, :] = False  # fully masked row!

        k_bar, v_bar, blk_cnt = compute_block_kv_means(k, v, km, block_size=bc)
        q_bar = compute_block_q_means(q, block_size=bc)
        lse_b = compute_block_lse_fp32(b_fine, valid_k=km[0], block_size=bc)
        lse_qblk = compute_qblk_lse_fp32(lse_b, block_size=bc)
        row_idx = torch.tensor([0, min(n_len - 1, 35), max(0, n_len - 1)], device=device, dtype=torch.long)
        fine_idx, fine_cnt, cold_mask, _ = route_triattn_realistic_lse(
            q_bar,
            k_bar,
            lse_qblk,
            blk_cnt,
            scale=dim**-0.5,
            q_len=n_len,
            k_len=n_len,
            block_size=bc,
            fine_frac=0.25,
            row_indices=None if drop_cold else row_idx,
            anchor_w=0 if drop_cold else 8,
        )

        # Call twice to exercise both first-compile and cached-launch paths.
        allow_tf32 = dtype != torch.float32
        o_tri_1 = multipole_flash_attention_triton(
            q,
            k,
            v,
            b_fine,
            None if drop_cold else k_bar,
            None if drop_cold else v_bar,
            None if drop_cold else lse_b,
            fine_idx,
            fine_cnt,
            None if drop_cold else cold_mask,
            km,
            scale=dim**-0.5,
            block_size=bc,
            drop_cold=drop_cold,
            allow_tf32=allow_tf32,
        )
        o_tri = multipole_flash_attention_triton(
            q,
            k,
            v,
            b_fine,
            None if drop_cold else k_bar,
            None if drop_cold else v_bar,
            None if drop_cold else lse_b,
            fine_idx,
            fine_cnt,
            None if drop_cold else cold_mask,
            km,
            scale=dim**-0.5,
            block_size=bc,
            drop_cold=drop_cold,
            allow_tf32=allow_tf32,
        )
        o_ref = multipole_flash_attention_ref(
            q,
            k,
            v,
            b_fine,
            None if drop_cold else k_bar,
            None if drop_cold else v_bar,
            None if drop_cold else lse_b,
            fine_idx,
            fine_cnt,
            None if drop_cold else cold_mask,
            km,
            scale=dim**-0.5,
            block_size=bc,
            drop_cold=drop_cold,
        )
        _sync(device)

        repeat_exact = bool(torch.equal(o_tri_1, o_tri))
        masked_row_zero = bool(torch.all(o_tri[2] == 0.0).item())
        finite_ok = bool(o_tri.isfinite().all().item())
        rel_rmse = float(
            (o_tri.float() - o_ref.float()).norm().item() / max(float(o_ref.float().norm().item()), 1e-12)
        )
        tol = 2e-3 if dtype == torch.bfloat16 else 1e-4
        ok = bool(finite_ok and repeat_exact and masked_row_zero and rel_rmse < tol)
        all_ok = all_ok and ok
        cases_out.append(
            {
                "n": n_len,
                "h": heads,
                "d": dim,
                "bc": bc,
                "dtype": str(dtype).replace("torch.", ""),
                "drop_cold": drop_cold,
                "transpose_bias": trans_b,
                "rel_rmse": round(rel_rmse, 7),
                "tol": tol,
                "repeat_exact": repeat_exact,
                "masked_row_zero": masked_row_zero,
                "passed": ok,
            }
        )
    return {"passed": all_ok, "num_cases": len(cases_out), "cases": cases_out}


@torch.no_grad()
def run_stage_check(device_str: str = "cpu", out_dir: Path | None = None) -> dict[str, Any]:
    """Run deterministic Gate 94 math, SMEM budget, hook, report, and (on CUDA) Triton parity checks."""
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(9401)

    # 1. Shared-memory budget check across all real AF3 / Boltz-2 configs.
    smem_checks: dict[str, int] = {}
    smem_ok = True
    for bc in (16, 32):
        for dim in (32, 48, 64):
            for dt in (torch.bfloat16, torch.float32):
                est = estimate_multipole_smem_bytes(block_size=bc, head_dim=dim, dtype=dt)
                key = f"bc{bc}_d{dim}_{str(dt).replace('torch.', '')}"
                smem_checks[key] = est
                if est > RTX_4090_SMEM_BYTES:
                    smem_ok = False

    # 2. Piecewise-constant exactness (< 1e-5) & drop_cold vs multipole separation.
    b_c, h_c, n_c, d_c, bc_c = 2, 3, 128, 32, 32
    m_c = n_c // bc_c
    q_pc = torch.randn((b_c, h_c, n_c, d_c), generator=gen) * 0.4
    k_pc = (torch.randn((b_c, h_c, m_c, d_c), generator=gen) * 0.4).repeat_interleave(bc_c, dim=2)
    v_pc = (torch.randn((b_c, h_c, m_c, d_c), generator=gen) * 0.8).repeat_interleave(bc_c, dim=2)
    b_pc = torch.randn((h_c, n_c, n_c), generator=gen) * 2.5
    km_pc = torch.ones((b_c, n_c), dtype=torch.bool)
    k_bar, v_bar, blk_cnt = compute_block_kv_means(k_pc, v_pc, km_pc, block_size=bc_c)
    q_bar = compute_block_q_means(q_pc, block_size=bc_c)
    lse_pc = compute_block_lse_fp32(b_pc, valid_k=km_pc[0], block_size=bc_c)
    lse_qblk_pc = compute_qblk_lse_fp32(lse_pc, block_size=bc_c)
    fi_pc, fc_pc, cm_pc, _ = route_triattn_realistic_lse(
        q_bar, k_bar, lse_qblk_pc, blk_cnt, scale=d_c**-0.5, q_len=n_c, k_len=n_c, block_size=bc_c, fine_frac=0.25
    )
    o_mp = multipole_flash_attention_ref(
        q_pc, k_pc, v_pc, b_pc, k_bar, v_bar, lse_pc, fi_pc, fc_pc, cm_pc, km_pc, scale=d_c**-0.5, block_size=bc_c, drop_cold=False
    )
    o_dr = multipole_flash_attention_ref(
        q_pc, k_pc, v_pc, b_pc, None, None, None, fi_pc, fc_pc, None, km_pc, scale=d_c**-0.5, block_size=bc_c, drop_cold=True
    )
    s_ex = torch.einsum("bhqd,bhkd->bhqk", q_pc, k_pc) * (d_c**-0.5) + b_pc[None]
    o_ex = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s_ex, dim=-1), v_pc)
    pc_mp_rmse = float((o_mp - o_ex).norm().item() / max(float(o_ex.norm().item()), 1e-12))
    pc_dr_rmse = float((o_dr - o_ex).norm().item() / max(float(o_ex.norm().item()), 1e-12))
    pc_ok = bool(pc_mp_rmse < 1e-5 and pc_dr_rmse > 0.05)

    # 3. Anchor pinning + zero double-counting on |k - i| <= 16 and |k - j| <= 16 with massive spikes.
    k_sp = k_pc.clone()
    v_sp = v_pc.clone()
    ri_sp = torch.tensor([15, 79], dtype=torch.long)
    for bi, iv in enumerate(ri_sp.tolist()):
        lo_k, hi_k = max(0, iv - 16), min(n_c, iv + 17)
        k_sp[bi, :, lo_k:hi_k, :] = torch.randn((h_c, hi_k - lo_k, d_c), generator=gen) * 7.0
        v_sp[bi, :, lo_k:hi_k, :] = torch.randn((h_c, hi_k - lo_k, d_c), generator=gen) * 14.0
    kb_sp, vb_sp, cnt_sp = compute_block_kv_means(k_sp, v_sp, km_pc, block_size=bc_c)
    fi_sp, fc_sp, cm_sp, _ = route_triattn_realistic_lse(
        q_bar,
        kb_sp,
        lse_qblk_pc,
        cnt_sp,
        scale=d_c**-0.5,
        q_len=n_c,
        k_len=n_c,
        block_size=bc_c,
        fine_frac=0.25,
        row_indices=ri_sp,
        anchor_w=16,
    )
    o_sp = multipole_flash_attention_ref(
        q_pc, k_sp, v_sp, b_pc, kb_sp, vb_sp, lse_pc, fi_sp, fc_sp, cm_sp, km_pc, scale=d_c**-0.5, block_size=bc_c
    )
    s_sp_ex = torch.einsum("bhqd,bhkd->bhqk", q_pc, k_sp) * (d_c**-0.5) + b_pc[None]
    o_sp_ex = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s_sp_ex, dim=-1), v_sp)
    anc_rmse = float((o_sp - o_sp_ex).norm().item() / max(float(o_sp_ex.norm().item()), 1e-12))
    anc_ok = bool(anc_rmse < 1e-5)

    # 4. Synthetic Trunk hook wiring (AF3 & Boltz-2, drop vs multipole vs ctrl_bf16).
    n_pf, c_p, c_s = 32, 32, 32
    pair0 = (torch.randn((n_pf, n_pf, c_p), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    single0 = (torch.randn((n_pf, c_s), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    m1d_pf = torch.zeros(n_pf, dtype=torch.float32, device=device)
    m1d_pf[:28] = 1.0
    pm_pf = m1d_pf[:, None] * m1d_pf[None, :]
    pair0 = pair0 * pm_pf.unsqueeze(-1).to(torch.bfloat16)
    blocks_pf = [gate80._make_synthetic_pf_block(c_pair=c_p, c_single=c_s, heads=4, seed=9410 + i) for i in range(4)]
    if device.type == "cuda":
        blocks_pf = [gate90._move_tree_to_device(b, device) for b in blocks_pf]  # pragma: no cover
    policy = FastPolicy(
        dtype=torch.bfloat16, backend="triton" if device.type == "cuda" else "torch", band_rows=16, trimul_band_rows=16
    )

    trunk_hooks: dict[str, bool] = {}
    for m_tag, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)):
        for arm_name in ("ctrl_bf16", "drop_triattn_bc32_20", "multipole_triattn_bc32_20"):
            tel = new_gate94_telemetry()
            with patch_gate94_multipole(arm_name, model_name=m_tag, telemetry=tel, min_blocks=4):
                gp, gs = trunk_gpu.pairformer_stack(
                    blocks_pf, pair0.clone(), single0.clone(), pm_pf, m1d_pf, policy=policy, conventions=conv, inplace=False
                )
            clean_t = finalize_gate94_telemetry(tel)
            verify_gate94_telemetry(arm_name, clean_t)
            trunk_hooks[f"{m_tag}/{arm_name}"] = bool(gp.isfinite().all().item() and gs.isfinite().all().item())

    triton_parity: dict[str, Any] | None = None
    triton_ok = True
    if device.type == "cuda":
        triton_parity = _run_cuda_triton_parity_suite(device)  # pragma: no cover
        triton_ok = bool(triton_parity["passed"])

    passed = bool(smem_ok and pc_ok and anc_ok and all(trunk_hooks.values()) and triton_ok)
    res: dict[str, Any] = {
        "gate": "gate94_check",
        "device": str(device),
        "passed": passed,
        "smem_budget": {"limit_bytes": RTX_4090_SMEM_BYTES, "configs": smem_checks, "passed": smem_ok},
        "piecewise_constant": {
            "multipole_rel_rmse": round(pc_mp_rmse, 8),
            "drop_rel_rmse": round(pc_dr_rmse, 6),
            "passed": pc_ok,
        },
        "anchor_excision": {"rel_rmse": round(anc_rmse, 8), "passed": anc_ok},
        "trunk_hooks": trunk_hooks,
        "cuda_triton_parity": triton_parity,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate94_check_summary.json", res)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--seeds", default="1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backend", default="cute")
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-dir", type=Path, default=DEFAULT_CTRL_FOLDS_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--out-dir", "--out", dest="out_dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")

    # Internal isolated worker flags (used by --stage fold -> --stage worker).
    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-cell-dir", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        dev_str = args.device if (not str(args.device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev_str, out_dir=args.out_dir)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    if args.stage == "worker":
        return run_worker_fold(args)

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
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested without available CUDA GPU")
        manifest = run_stage_fold(args, models, case_specs, arms, seeds)
        bad = [r for r in manifest["ran"] if int(r["returncode"]) != 0]
        print(
            f"[gate94-fold] complete -> {args.out_dir / 'gate94_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={len(bad)})",
            flush=True,
        )
        return 0 if not bad else 1

    doc = run_stage_score(args, models, case_specs, arms, seeds)
    diag = doc.get("gate94_diagnosis") or {}
    print(
        f"[gate94-score] complete -> {args.out_dir / 'gate94_l3_summary.json'} "
        f"(verdict={diag.get('diagnosis')}, go={diag.get('go')})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
