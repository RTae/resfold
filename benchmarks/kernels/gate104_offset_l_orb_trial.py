"""Gate 104 Stage 1A: Standalone Offset-Indexed ``L_orb`` FlashAttention Kernel and Operation Trial.

Standalone CuTe DSL (SM90+/SM120) + Triton kernels and exact PyTorch reference strictly outside
``src/`` for symmetry-factored diffusion token attention on unmodified AlphaFold 3 and Boltz-2:

  - ``offset_l_orb_attention_ref``: exact FP32-softmax PyTorch reference on ``Q, K, V [B, H, M, L, D]``,
    ``L_orb [H, K_orb, L, L_stride]``, ``orbit_lut [M, M]``, and optional ``key_mask [B, M, L]``.
    Automatically chunks over ``(b, u)`` on long shapes so the check harness never OOMs at 8k ``B = 5``.
  - ``_OffsetLOrbFlashFwd32Kernel`` (``benchmarks/kernels/_gate104_offset_l_orb_cute.py``) and
    ``_offset_l_orb_flash_fwd`` (Triton), dispatched by ``offset_l_orb_flash_attention``: schedule
    head ``h`` slowest so ``L_orb[h]`` (``11.36 MB`` BF16 / ``22.72 MB`` FP32 on ``8k_8vb4``) stays
    L2-resident across all ``M`` copies and ``B`` samples. Each CTA owns one query tile strictly inside
    one copy ``u`` (``0 <= offs_i < L``), loads ``orb_idx = ORBIT_LUT[u, v]`` once per key copy ``v``,
    and keeps RTX 4090 shared memory ``<= 101,376 B``.
  - CLI ``--stage check|trial`` (``--l-orb-backend cute|triton``, default ``cute``):
      * Pre-check mirrors timed calls (>= 2 calls including tail/masked cases) to exercise cached
        direct launch paths before timing.
      * 10x GPU bit-determinism test runs BEFORE any error ratio or timing is read.
      * Verifies FP32 ``L_orb`` exactness (``max_abs < 1e-4``, ``rel_rmse < 1e-5``) and BF16 ``L_orb``
        error vs exact FP32 reference, plus L2 cache residency telemetry.
      * Runs steady-stretch A/B timings (warm-up + median + spread across forward/reversed rounds)
        against dense AF3 ``flash_self_attention`` and dense Boltz-2 ``attention_pair_bias`` on real
        seed-1 inputs (or explicitly labelled ``--synthetic`` smoke mode).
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
import functools  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.kernels.cute_profile_ab import _query_gpu_telemetry  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels._cute_common import (  # noqa: E402
    CUTE_MIN_CAPABILITY,
    check_cute_device,
    is_cute_dsl_available,
)
from src.kernels._triton_common import launch_kernel  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = ("check", "trial")
VALID_MODELS: tuple[str, ...] = ("af3", "boltz2")
DEFAULT_BLOCK_Q: int = 64
DEFAULT_BLOCK_K: int = 64
DEFAULT_NUM_STAGES: int = 1
DEFAULT_NUM_WARPS: int = 4
GIB: float = float(2**30)
AF3_MASK_VALUE: float = constants.ADDITIVE_MASK_VALUE  # 1e9
BOLTZ2_MASK_VALUE: float = 1e6
# Vectorized reference threshold (~16 MB FP32 score tensor); above this, exact row-chunked ref runs.
_REF_VECTORIZED_MAX_ELEMS: int = 4_000_000

if _TRITON_AVAILABLE:
    _LOG2_E = tl.constexpr(constants.LOG2_E)
    _FLOAT32_MIN = tl.constexpr(constants.FLOAT32_MIN)
else:
    _LOG2_E = constants.LOG2_E
    _FLOAT32_MIN = constants.FLOAT32_MIN


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def estimate_offset_l_orb_smem_bytes(
    d: int,
    q_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    *,
    block_q: int = DEFAULT_BLOCK_Q,
    block_k: int = DEFAULT_BLOCK_K,
    num_stages: int = DEFAULT_NUM_STAGES,
) -> int:
    """Estimate Triton shared memory bytes per CTA matching ``_flash_triton.launch`` (RTX 4090 limit: 101,376 B)."""
    if d < 1 or block_q < 1 or block_k < 1 or num_stages < 1:
        raise ValueError(f"invalid tile/stage parameters: d={d}, block_q={block_q}, block_k={block_k}, num_stages={num_stages}")
    block_d = max(constants.DOT_MIN_SIZE, _next_power_of_2(int(d)))
    elem = torch.empty((), dtype=q_dtype).element_size()
    bias_elem = torch.empty((), dtype=bias_dtype).element_size()
    q_bytes = int(block_q) * block_d * elem
    stage_bytes = 2 * int(block_k) * block_d * elem + int(block_q) * int(block_k) * bias_elem
    return q_bytes + int(num_stages) * stage_bytes


def estimate_cute_offset_l_orb_smem_bytes(d: int, *, allow_tf32: bool = False) -> int:
    """Estimate CuTe DSL FP32 offset-L_orb shared memory bytes per CTA (matches ``_FlashFwd32Kernel``)."""
    if int(d) < 1:
        raise ValueError(f"head dimension d must be >= 1, got {d}")
    d_tiles = (int(d) + 15) // 16
    d_pad = d_tiles * 16
    d_stride = d_pad + 4
    v_stride_tf32 = 36
    v_stride_ieee = d_pad + 4
    sq_words = 64 * d_stride
    sk_words = 32 * d_stride
    sv_words = (d_pad * v_stride_tf32) if allow_tf32 else (32 * v_stride_ieee)
    skv_words = sk_words if sk_words >= sv_words else sv_words
    sp_words = (64 * 36) if allow_tf32 else 0
    words = sq_words + skv_words + sp_words + 64
    return words * 4


def pad_l_orb_stride(l_orb: torch.Tensor, align: int = 8) -> torch.Tensor:
    """Optionally pad ``L_orb [H, K_orb, L, L]`` on the last dim to a multiple of ``align`` for coalesced loads."""
    if l_orb.ndim != 4:
        raise ValueError(f"l_orb must be 4D [H, K_orb, L, L_stride], got {tuple(l_orb.shape)}")
    if align <= 1:
        return l_orb.contiguous()
    last = int(l_orb.shape[-1])
    rem = last % int(align)
    if rem == 0:
        return l_orb.contiguous()
    pad = int(align) - rem
    out = torch.zeros((*l_orb.shape[:-1], last + pad), device=l_orb.device, dtype=l_orb.dtype)
    out[..., :last].copy_(l_orb)
    return out


# ------------------------------------------------------------------ Exact PyTorch Reference


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    l_orb: torch.Tensor,
    orbit_lut: torch.Tensor,
    key_mask: torch.Tensor | None,
    mask_mode: str,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 5 or k.ndim != 5 or v.ndim != 5:
        raise ValueError(f"q, k, v must be 5D [B, H, M, L, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q, k, v shapes must match: {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q, k, v dtypes must match: {q.dtype}, {k.dtype}, {v.dtype}")
    b, h, m, unit_len, d = (int(x) for x in q.shape)
    if b <= 0 or h <= 0 or m <= 0 or unit_len <= 0 or d <= 0:
        raise ValueError(f"q dimensions must all be positive, got {(b, h, m, unit_len, d)}")
    if l_orb.ndim != 4:
        raise ValueError(f"l_orb must be 4D [H, K_orb, L, L_stride], got {tuple(l_orb.shape)}")
    if int(l_orb.shape[0]) != h or int(l_orb.shape[2]) != unit_len or int(l_orb.shape[3]) < unit_len:
        raise ValueError(
            f"l_orb shape {tuple(l_orb.shape)} incompatible with H={h}, L={unit_len}"
        )
    k_orb = int(l_orb.shape[1])
    if tuple(orbit_lut.shape) != (m, m):
        raise ValueError(f"orbit_lut must have shape {(m, m)}, got {tuple(orbit_lut.shape)}")
    if key_mask is not None and tuple(key_mask.shape) != (b, m, unit_len):
        raise ValueError(f"key_mask must have shape {(b, m, unit_len)}, got {tuple(key_mask.shape)}")
    if mask_mode not in ("additive", "where"):
        raise ValueError(f"mask_mode must be 'additive' or 'where', got {mask_mode!r}")
    return b, h, m, unit_len, d, k_orb


@torch.no_grad()
def offset_l_orb_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    l_orb: torch.Tensor,
    orbit_lut: torch.Tensor,
    key_mask: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    mask_value: float = AF3_MASK_VALUE,
    mask_mode: str = "additive",
    force_chunked: bool = False,
) -> torch.Tensor:
    """Exact FP32-softmax reference for offset-indexed ``L_orb`` attention on ``[B, H, M, L, D]``.

    Semantics for every query ``(b, h, u, i)`` and key ``(b, h, v, j)``:
      ``score = (q[b,h,u,i] . k[b,h,v,j]) * scale + L_orb[h, orbit_lut[u, v], i, j]``
    plus the key mask (``-mask_value`` when ``key_mask[b, v, j] == 0`` in ``"additive"`` mode, or
    ``FLOAT32_MIN`` in ``"where"`` mode). Uses exact copy-chunked evaluation when the dense score grid
    would exceed ``_REF_VECTORIZED_MAX_ELEMS`` so long-sequence checks never OOM.
    """
    b, h, m, unit_len, d, k_orb = _validate_inputs(q, k, v, l_orb, orbit_lut, key_mask, mask_mode)
    lut_long = orbit_lut.to(device=q.device, dtype=torch.long)
    if lut_long.numel() > 0:
        lut_min = int(lut_long.min().item())
        lut_max = int(lut_long.max().item())
        if lut_min < 0 or lut_max >= k_orb:
            raise ValueError(f"orbit_lut entries [{lut_min}, {lut_max}] out of range [0, {k_orb})")

    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)
    n_tok = m * unit_len
    l_trim = l_orb[:, :, :, :unit_len]  # [H, K_orb, L, L]
    km_flat = None if key_mask is None else (key_mask.to(device=q.device) != 0).reshape(b, n_tok)

    if not force_chunked and (b * h * n_tok * n_tok) <= _REF_VECTORIZED_MAX_ELEMS:
        # bias_dense[h, u*L+i, v*L+j] = l_trim[h, lut[u, v], i, j]
        bias_dense = l_trim[:, lut_long].permute(0, 1, 3, 2, 4).reshape(h, n_tok, n_tok).float()
        qf = q.reshape(b, h, n_tok, d).float()
        kf = k.reshape(b, h, n_tok, d).float()
        vf = v.reshape(b, h, n_tok, d).float()
        scores = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * eff_scale + bias_dense.unsqueeze(0)
        if km_flat is not None:
            if mask_mode == "additive":
                scores = scores - (1.0 - km_flat.float())[:, None, None, :] * float(mask_value)
            else:
                scores = torch.where(km_flat[:, None, None, :], scores, torch.full_like(scores, constants.FLOAT32_MIN))
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhqk,bhkd->bhqd", probs, vf).to(dtype=v.dtype)
        return out.reshape(b, h, m, unit_len, d)

    # Exact row-chunked reference: one (b, u) copy at a time -> [H, L, M * L] (<= ~360 MB at 8k H=16).
    out = torch.empty((b, h, m, unit_len, d), device=q.device, dtype=v.dtype)
    for bi in range(b):
        kf = k[bi].reshape(h, n_tok, d).float()  # [H, N, D]
        vf = v[bi].reshape(h, n_tok, d).float()  # [H, N, D]
        km_b = None if km_flat is None else km_flat[bi]  # [N]
        for u in range(m):
            qu = q[bi, :, u].float()  # [H, L, D]
            # l_trim[:, lut_long[u]] -> [H, M, L, L] -> permute(0, 2, 1, 3) -> [H, L, M*L]
            bias_u = l_trim[:, lut_long[u]].permute(0, 2, 1, 3).reshape(h, unit_len, n_tok).float()
            scores_u = torch.bmm(qu, kf.transpose(1, 2)) * eff_scale + bias_u
            del bias_u
            if km_b is not None:
                if mask_mode == "additive":
                    scores_u = scores_u - (1.0 - km_b.float())[None, None, :] * float(mask_value)
                else:
                    scores_u = torch.where(
                        km_b[None, None, :], scores_u, torch.full_like(scores_u, constants.FLOAT32_MIN)
                    )
            probs_u = torch.softmax(scores_u, dim=-1)
            del scores_u
            out[bi, :, u] = torch.bmm(probs_u, vf).to(dtype=v.dtype)
            del probs_u
    return out


# ------------------------------------------------------------------ Standalone Triton Kernel

if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["B"])
    def _offset_l_orb_flash_fwd(
        Q, K, V, L_ORB, ORBIT_LUT, MASK, OUT,
        sqb, sqh, squ, sqi, sqd,
        skb, skh, sku, skj, skd,
        svb, svh, svu, svj, svd,
        sbh, sbk, sbi, sbj,
        sl_u, sl_v,
        smb, smv, smj,
        sob, soh, sou, soi, sod,
        B, H, M, L, scale, mask_value,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        ADDITIVE: tl.constexpr,
        IEEE: tl.constexpr,
        EVEN_L: tl.constexpr,
    ):
        # Grid order (slowest -> fastest): head h -> query tile pid_iq -> copy u -> sample b.
        # Keeps L_orb[h] L2-resident across all M copies and B samples, with zero copy-boundary straddling.
        pid = tl.program_id(0)
        nq = tl.cdiv(L, BLOCK_Q)
        per_iq = M * B
        per_head = nq * per_iq
        h_i32 = pid // per_head
        rem = pid - h_i32 * per_head
        pid_iq = rem // per_iq
        rem2 = rem - pid_iq * per_iq
        u_i32 = rem2 // B
        b_i32 = rem2 - u_i32 * B

        h = h_i32.to(tl.int64)
        u = u_i32.to(tl.int64)
        b = b_i32.to(tl.int64)

        offs_i = (pid_iq * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        i_valid = offs_i < L
        d_valid = (offs_d < D) | (D == BLOCK_D)
        qd_mask = i_valid[:, None] & d_valid[None, :]

        q = tl.load(
            Q + b * sqb + h * sqh + u * squ + offs_i[:, None] * sqi + offs_d[None, :] * sqd,
            mask=qd_mask,
            other=0.0,
        )
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        qk_scale = scale * _LOG2_E
        add_mask = mask_value * _LOG2_E

        for v in range(0, M):
            v64 = v.to(tl.int64)
            orb_idx = tl.load(ORBIT_LUT + u * sl_u + v64 * sl_v).to(tl.int64)
            bias_base = L_ORB + h * sbh + orb_idx * sbk
            k_base = K + b * skb + h * skh + v64 * sku
            v_base = V + b * svb + h * svh + v64 * svu
            mask_base = MASK + b * smb + v64 * smv

            for j0 in range(0, L, BLOCK_K):
                offs_j = (j0 + tl.arange(0, BLOCK_K)).to(tl.int64)
                j_valid = (offs_j < L) | EVEN_L
                kd_mask = j_valid[:, None] & d_valid[None, :]

                k = tl.load(k_base + offs_j[:, None] * skj + offs_d[None, :] * skd, mask=kd_mask, other=0.0)
                # Compute QK^T BEFORE loading L_orb so the 2D bias tile is never live across tl.dot.
                if IEEE:
                    s = tl.dot(q, tl.trans(k), input_precision="ieee")
                else:
                    s = tl.dot(q, tl.trans(k))
                s = s * qk_scale

                bias_tile = tl.load(
                    bias_base + offs_i[:, None] * sbi + offs_j[None, :] * sbj,
                    mask=i_valid[:, None] & j_valid[None, :],
                    other=0.0,
                )
                s = s + bias_tile.to(tl.float32) * _LOG2_E

                if HAS_MASK:
                    keep = tl.load(mask_base + offs_j * smj, mask=j_valid, other=0) != 0
                    if ADDITIVE:
                        s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
                    else:
                        s = tl.where(keep[None, :], s, _FLOAT32_MIN)
                if not EVEN_L:
                    s = tl.where(j_valid[None, :], s, float("-inf"))

                m_new = tl.maximum(m_i, tl.max(s, 1))
                p = tl.exp2(s - m_new[:, None])
                alpha = tl.exp2(m_i - m_new)
                l_i = l_i * alpha + tl.sum(p, 1)

                val = tl.load(v_base + offs_j[:, None] * svj + offs_d[None, :] * svd, mask=kd_mask, other=0.0)
                if IEEE:
                    pv = tl.dot(p.to(val.dtype), val, input_precision="ieee")
                else:
                    pv = tl.dot(p.to(val.dtype), val)
                acc = acc * alpha[:, None] + pv
                m_i = m_new

        out = acc / l_i[:, None]
        tl.store(
            OUT + b * sob + h * soh + u * sou + offs_i[:, None] * soi + offs_d[None, :] * sod,
            out.to(OUT.dtype.element_ty),
            mask=qd_mask,
        )

else:
    _offset_l_orb_flash_fwd = None


@torch.no_grad()
def offset_l_orb_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    l_orb: torch.Tensor,
    orbit_lut: torch.Tensor,
    *,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = AF3_MASK_VALUE,
    mask_mode: str = "additive",
    allow_tf32: bool = False,
    backend: str = "triton",
    block_q: int = DEFAULT_BLOCK_Q,
    block_k: int = DEFAULT_BLOCK_K,
    num_stages: int = DEFAULT_NUM_STAGES,
    num_warps: int = DEFAULT_NUM_WARPS,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run offset-indexed ``L_orb`` FlashAttention via CuTe DSL (``'cute'``), Triton (``'triton'``), or PyTorch ref (``'torch'``).

    Never silently falls back to PyTorch when ``backend='cute'`` or ``backend='triton'`` is requested.
    """
    if backend not in ("cute", "triton", "torch"):
        raise ValueError(f"backend must be 'cute', 'triton', or 'torch', got {backend!r}")
    b, h, m, unit_len, d, _k_orb = _validate_inputs(q, k, v, l_orb, orbit_lut, key_mask, mask_mode)
    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)

    if backend == "torch":
        ref = offset_l_orb_attention_ref(
            q, k, v, l_orb, orbit_lut, key_mask=key_mask,
            scale=eff_scale, mask_value=mask_value, mask_mode=mask_mode,
        )
        if out is not None:
            out.copy_(ref)
            return out
        return ref

    if backend == "cute":
        check_cute_device(q.device)
        if q.dtype != torch.float32:
            raise NotImplementedError(
                f"offset_l_orb_flash_attention(backend='cute') requires FP32 Q/K/V, got {q.dtype}; no fallback"
            )
        if l_orb.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"l_orb dtype must be float32, bfloat16, or float16, got {l_orb.dtype}")
        cute_smem_bytes = estimate_cute_offset_l_orb_smem_bytes(d, allow_tf32=allow_tf32)
        if cute_smem_bytes > constants.RTX_4090_SHARED_MEMORY:
            raise ValueError(
                f"offset_l_orb_flash_attention(backend='cute') shared memory {cute_smem_bytes} B exceeds "
                f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B (d={d}, allow_tf32={allow_tf32})"
            )
        if out is not None and (tuple(out.shape) != tuple(v.shape) or out.device != v.device):
            raise ValueError(f"out shape/device {tuple(out.shape)}/{out.device} mismatches v {tuple(v.shape)}/{v.device}")
        try:
            from benchmarks.kernels import _gate104_offset_l_orb_cute as cute_mod
        except ImportError as exc:
            raise RuntimeError(
                "offset_l_orb_flash_attention(backend='cute') requires nvidia-cutlass-dsl and cuda-python; no fallback"
            ) from exc
        return cute_mod.launch(
            q, k, v, l_orb, orbit_lut,
            key_mask=key_mask,
            scale=eff_scale,
            additive=(mask_mode == "additive"),
            mask_value=mask_value,
            allow_tf32=allow_tf32,
            out=out,
        )

    # Explicit Triton request: fail clearly if Triton or CUDA is unavailable (no silent fallback).
    if not _TRITON_AVAILABLE or _offset_l_orb_flash_fwd is None:
        raise RuntimeError(
            "offset_l_orb_flash_attention(backend='triton') requires a working Triton installation; no fallback"
        )
    if q.device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"offset_l_orb_flash_attention(backend='triton') requires CUDA tensors (or TRITON_INTERPRET=1), "
            f"got device={q.device}; no fallback"
        )
    if l_orb.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"l_orb dtype must be float32, bfloat16, or float16, got {l_orb.dtype}")

    block_d = max(constants.DOT_MIN_SIZE, _next_power_of_2(d))
    eff_stages = int(num_stages)
    smem_bytes = estimate_offset_l_orb_smem_bytes(
        d, q.dtype, l_orb.dtype, block_q=block_q, block_k=block_k, num_stages=eff_stages,
    )
    if smem_bytes > constants.RTX_4090_SHARED_MEMORY:
        if q.dtype == torch.float32:
            eff_stages = min(eff_stages, constants.FP32_NUM_STAGES)
            smem_bytes = estimate_offset_l_orb_smem_bytes(
                d, q.dtype, l_orb.dtype, block_q=block_q, block_k=block_k, num_stages=eff_stages,
            )
        if smem_bytes > constants.RTX_4090_SHARED_MEMORY:
            raise ValueError(
                f"offset_l_orb_flash_attention shared memory {smem_bytes} B exceeds "
                f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B "
                f"(block_q={block_q}, block_k={block_k}, block_d={block_d}, num_stages={eff_stages})"
            )

    if out is None:
        out = torch.empty_like(v)
    elif tuple(out.shape) != tuple(v.shape) or out.device != v.device:
        raise ValueError(f"out shape/device {tuple(out.shape)}/{out.device} mismatches v {tuple(v.shape)}/{v.device}")

    lut_i32 = orbit_lut.to(device=q.device, dtype=torch.int32).contiguous()
    if key_mask is not None:
        mask_u8 = (key_mask.to(device=q.device) != 0).to(torch.uint8).contiguous()
        mask_strides = mask_u8.stride()
    else:
        mask_u8 = q
        mask_strides = (0, 0, 0)

    nq = (unit_len + int(block_q) - 1) // int(block_q)
    grid = (h * nq * m * b,)
    launch_kernel(
        _offset_l_orb_flash_fwd,
        grid,
        q.device,
        q, k, v, l_orb, lut_i32, mask_u8, out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *l_orb.stride(),
        *lut_i32.stride(),
        *mask_strides,
        *out.stride(),
        b, h, m, unit_len, float(eff_scale), float(mask_value),
        D=d,
        BLOCK_D=block_d,
        BLOCK_Q=int(block_q),
        BLOCK_K=int(block_k),
        HAS_MASK=key_mask is not None,
        ADDITIVE=(mask_mode == "additive"),
        IEEE=(q.dtype == torch.float32 and not allow_tf32),
        EVEN_L=(unit_len % int(block_k) == 0),
        num_warps=int(num_warps),
        num_stages=eff_stages,
    )
    return out


# ------------------------------------------------------------------ Stage: check (Self-Checks + Mutant Guards)


def _error_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    diff = got.float() - ref.float()
    max_abs = float(diff.abs().max().item())
    ref_norm = max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))
    rel_rmse = float(torch.linalg.vector_norm(diff).item()) / ref_norm
    return {"max_abs": round(max_abs, 8), "rel_rmse": round(rel_rmse, 8)}


def _build_cyclic_lut(m: int, device: torch.device) -> torch.Tensor:
    u = torch.arange(m, device=device, dtype=torch.int32)[:, None]
    v = torch.arange(m, device=device, dtype=torch.int32)[None, :]
    return ((v - u) % m).to(torch.int32).contiguous()


def _build_m2_exact_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor([[0, 1], [2, 0]], device=device, dtype=torch.int32)


def _build_d2_lut(device: torch.device) -> torch.Tensor:
    u = torch.arange(4, device=device, dtype=torch.int32)[:, None]
    v = torch.arange(4, device=device, dtype=torch.int32)[None, :]
    return torch.bitwise_xor(u, v).to(torch.int32).contiguous()


def run_stage_check(*, device_str: str = "auto") -> dict[str, Any]:
    """Run exactness, mutant, SMEM, and (when CUDA + Triton/CuTe present) GPU 10x determinism checks."""
    torch.manual_seed(1041)
    # 1. Verify RTX 4090 SMEM budgets for FP32 D=48 on both Triton (BLOCK_D=64) and CuTe DSL
    smem_fp32 = estimate_offset_l_orb_smem_bytes(48, torch.float32, torch.float32, block_q=64, block_k=64, num_stages=1)
    smem_bf16 = estimate_offset_l_orb_smem_bytes(48, torch.float32, torch.bfloat16, block_q=64, block_k=64, num_stages=1)
    cute_smem_ieee = estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=False)
    cute_smem_tf32 = estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=True)
    assert smem_fp32 == 65536 <= constants.RTX_4090_SHARED_MEMORY
    assert smem_bf16 == 57344 <= constants.RTX_4090_SHARED_MEMORY
    assert cute_smem_ieee == 20224 <= constants.RTX_4090_SHARED_MEMORY
    assert cute_smem_tf32 == 29696 <= constants.RTX_4090_SHARED_MEMORY

    # 2. CPU exactness across M=2 (K=2, K=3), M=5 (odd), D_2 (K=4), B=1 and B=5, tail L, and masked keys
    cpu = torch.device("cpu")
    cpu_cases: dict[str, dict[str, float]] = {}
    configs = [
        ("m2_cyclic_B1", 1, 4, 2, 2, 13, 48, _build_cyclic_lut(2, cpu), AF3_MASK_VALUE),
        ("m2_exact_B5", 5, 4, 2, 3, 19, 48, _build_m2_exact_lut(cpu), BOLTZ2_MASK_VALUE),
        ("m5_odd_B1", 1, 4, 5, 5, 11, 48, _build_cyclic_lut(5, cpu), AF3_MASK_VALUE),
        ("d2_k4_B5", 5, 4, 4, 4, 9, 48, _build_d2_lut(cpu), BOLTZ2_MASK_VALUE),
    ]
    for tag, b, h, m, k_orb, unit_len, d, lut, mv in configs:
        q = torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.4
        k = torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.4
        v = torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.4
        l_orb = pad_l_orb_stride(torch.randn((h, k_orb, unit_len, unit_len), dtype=torch.float32) * 0.5, align=8)
        km = torch.ones((b, m, unit_len), dtype=torch.bool)
        km[:, -1, -2:] = False
        ref_vec = offset_l_orb_attention_ref(q, k, v, l_orb, lut, key_mask=km, mask_value=mv, force_chunked=False)
        ref_chk = offset_l_orb_attention_ref(q, k, v, l_orb, lut, key_mask=km, mask_value=mv, force_chunked=True)
        m_chk = _error_metrics(ref_chk, ref_vec)
        assert m_chk["max_abs"] < 1e-5, f"{tag} chunked vs vectorized mismatch: {m_chk}"
        cpu_cases[tag] = m_chk

    # 3. Mutant check: swapped LUT entry & swapped head MUST produce large error
    q_m = torch.randn((2, 4, 2, 11, 48), dtype=torch.float32) * 0.5
    k_m = torch.randn((2, 4, 2, 11, 48), dtype=torch.float32) * 0.5
    v_m = torch.randn((2, 4, 2, 11, 48), dtype=torch.float32) * 0.5
    l_m = torch.randn((4, 3, 11, 11), dtype=torch.float32) * 1.2
    lut_ok = _build_m2_exact_lut(cpu)
    ref_ok = offset_l_orb_attention_ref(q_m, k_m, v_m, l_m, lut_ok)
    lut_bad = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    err_lut = _error_metrics(offset_l_orb_attention_ref(q_m, k_m, v_m, l_m, lut_bad), ref_ok)
    err_head = _error_metrics(offset_l_orb_attention_ref(q_m, k_m, v_m, l_m.flip(0), lut_ok), ref_ok)
    assert err_lut["max_abs"] > 1e-2, f"mutant LUT check failed to diverge: {err_lut}"
    assert err_head["max_abs"] > 1e-2, f"mutant head check failed to diverge: {err_head}"

    # 4. Optional GPU kernel checks for Triton and/or CuTe DSL (SM90+) when available
    gpu_results: dict[str, Any] = {"ran": False}
    use_gpu = (device_str != "cpu") and torch.cuda.is_available()
    if use_gpu:
        dev = torch.device("cuda:0" if device_str == "auto" else device_str)
        avail_backends: list[str] = []
        if _TRITON_AVAILABLE:
            avail_backends.append("triton")
        dev_idx = dev.index if dev.index is not None else int(torch.cuda.current_device())
        if is_cute_dsl_available() and torch.cuda.get_device_capability(dev_idx) >= CUTE_MIN_CAPABILITY:
            avail_backends.append("cute")
        if avail_backends:
            backends_out: dict[str, Any] = {}
            for k_backend in avail_backends:
                gpu_cases: dict[str, Any] = {}
                for tag, b, h, m, k_orb, unit_len, d, lut_cpu, mv in configs:
                    q = (torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.4).to(dev)
                    k = (torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.4).to(dev)
                    v = (torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.4).to(dev)
                    l_f32 = pad_l_orb_stride(
                        (torch.randn((h, k_orb, unit_len, unit_len), dtype=torch.float32) * 0.5).to(dev), align=8,
                    )
                    l_b16 = l_f32.to(torch.bfloat16)
                    lut = lut_cpu.to(dev)
                    km = torch.ones((b, m, unit_len), dtype=torch.bool, device=dev)
                    km[:, -1, -2:] = False

                    # Pre-check >= 2 calls to hit cached direct launch path
                    _ = offset_l_orb_flash_attention(
                        q, k, v, l_f32, lut, key_mask=km, mask_value=mv, allow_tf32=False, backend=k_backend,
                    )
                    o0 = offset_l_orb_flash_attention(
                        q, k, v, l_f32, lut, key_mask=km, mask_value=mv, allow_tf32=False, backend=k_backend,
                    )
                    # 10x bit-determinism test BEFORE reading error ratios
                    det_ok = True
                    for _ in range(9):
                        oi = offset_l_orb_flash_attention(
                            q, k, v, l_f32, lut, key_mask=km, mask_value=mv, allow_tf32=False, backend=k_backend,
                        )
                        if not torch.equal(o0, oi):
                            det_ok = False
                            break
                    assert det_ok, f"{k_backend} kernel nondeterministic on {tag}"

                    ref_f32 = offset_l_orb_attention_ref(q, k, v, l_f32, lut, key_mask=km, mask_value=mv)
                    m_f32 = _error_metrics(o0, ref_f32)
                    assert m_f32["max_abs"] < 1e-4, f"{k_backend}/{tag} FP32 max_abs too large: {m_f32}"
                    assert m_f32["rel_rmse"] < 1e-5, f"{k_backend}/{tag} FP32 rel_rmse too large: {m_f32}"

                    o_b16 = offset_l_orb_flash_attention(
                        q, k, v, l_b16, lut, key_mask=km, mask_value=mv, allow_tf32=False, backend=k_backend,
                    )
                    ref_b16 = offset_l_orb_attention_ref(q, k, v, l_b16, lut, key_mask=km, mask_value=mv)
                    m_b16_vs_ref = _error_metrics(o_b16, ref_f32)
                    m_b16_vs_b16ref = _error_metrics(o_b16, ref_b16)
                    assert m_b16_vs_b16ref["max_abs"] < 1e-4, (
                        f"{k_backend}/{tag} BF16 L_orb vs BF16-bias ref mismatch: {m_b16_vs_b16ref}"
                    )
                    case_entry: dict[str, Any] = {
                        "deterministic_10x": True,
                        "fp32_vs_ref": m_f32,
                        "bf16_l_orb_vs_fp32_ref": m_b16_vs_ref,
                        "bf16_l_orb_vs_bf16_ref": m_b16_vs_b16ref,
                    }
                    if k_backend == "cute":
                        o_tf32_0 = offset_l_orb_flash_attention(
                            q, k, v, l_f32, lut, key_mask=km, mask_value=mv, allow_tf32=True, backend=k_backend,
                        )
                        o_tf32_1 = offset_l_orb_flash_attention(
                            q, k, v, l_f32, lut, key_mask=km, mask_value=mv, allow_tf32=True, backend=k_backend,
                        )
                        assert torch.equal(o_tf32_0, o_tf32_1), f"cute TF32 nondeterministic on {tag}"
                        m_tf32 = _error_metrics(o_tf32_0, ref_f32)
                        assert m_tf32["max_abs"] < 5e-3, f"cute/{tag} TF32 max_abs too large: {m_tf32}"
                        case_entry["tf32_vs_ref"] = m_tf32
                    gpu_cases[tag] = case_entry
                backends_out[k_backend] = gpu_cases
            gpu_results = {
                "ran": True,
                "device": torch.cuda.get_device_name(dev),
                "backends": backends_out,
            }

    res = {
        "status": "PASS",
        "smem_bytes_fp32_64x64_s1": smem_fp32,
        "smem_bytes_bf16_64x64_s1": smem_bf16,
        "cute_smem_bytes_ieee": cute_smem_ieee,
        "cute_smem_bytes_tf32": cute_smem_tf32,
        "rtx4090_smem_limit_bytes": constants.RTX_4090_SHARED_MEMORY,
        "cpu_cases": cpu_cases,
        "mutant_lut_max_abs": err_lut["max_abs"],
        "mutant_head_max_abs": err_head["max_abs"],
        "gpu_check": gpu_results,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


# ------------------------------------------------------------------ Stage: trial (Steady-Stretch GPU A/B Benchmark)

_SYNTHETIC_CASE_SHAPES: dict[str, dict[str, int]] = {
    "4k_10fd": {"m": 2, "k_orb_af3": 3, "k_orb_b2": 3, "unit_len": 1901, "n_pad": 3840},
    "8k_8vb4": {"m": 12, "k_orb_af3": 12, "k_orb_b2": 12, "unit_len": 688, "n_pad": 8256},
}


def _steady_stretch_time(
    fn,
    device: torch.device,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Run one kernel in an isolated steady stretch (untimed warm-up + CUDA-event repeats + peak VRAM + GPU telemetry)."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(max(1, int(warmup))):
        fn()
    torch.cuda.synchronize(device)
    times_ms: list[float] = []
    for _ in range(max(1, int(repeats))):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        times_ms.append(float(start.elapsed_time(end)))
    telemetry = _query_gpu_telemetry()
    peak_alloc = float(torch.cuda.max_memory_allocated(device)) / GIB
    peak_res = float(torch.cuda.max_memory_reserved(device)) / GIB
    med = float(statistics.median(times_ms))
    t_min = float(min(times_ms))
    t_max = float(max(times_ms))
    return {
        "status": "ok",
        "times_ms": [round(t, 4) for t in times_ms],
        "median_ms": round(med, 4),
        "min_ms": round(t_min, 4),
        "max_ms": round(t_max, 4),
        "spread_ms": round(t_max - t_min, 4),
        "repeats": len(times_ms),
        "warmup": int(warmup),
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "gpu_telemetry": telemetry,
    }


def _combine_paired_rounds(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> dict[str, Any]:
    """Combine forward (round 1) and reversed (round 2) steady stretches into one summary record."""
    if r1.get("status") != "ok" or r2.get("status") != "ok":
        return dict(r1 if r1.get("status") != "ok" else r2)
    all_times = list(r1.get("times_ms") or []) + list(r2.get("times_ms") or [])
    med = float(statistics.median(all_times))
    t_min = float(min(all_times))
    t_max = float(max(all_times))
    return {
        "status": "ok",
        "median_ms": round(med, 4),
        "min_ms": round(t_min, 4),
        "max_ms": round(t_max, 4),
        "spread_ms": round(t_max - t_min, 4),
        "repeats": len(all_times),
        "warmup": int(r1.get("warmup", 0)),
        "round1_median_ms": r1.get("median_ms"),
        "round2_median_ms": r2.get("median_ms"),
        "peak_allocated_gib": round(max(float(r1["peak_allocated_gib"]), float(r2["peak_allocated_gib"])), 4),
        "peak_reserved_gib": round(max(float(r1["peak_reserved_gib"]), float(r2["peak_reserved_gib"])), 4),
        "gpu_telemetry_r1": r1.get("gpu_telemetry") or {},
        "gpu_telemetry_r2": r2.get("gpu_telemetry") or {},
    }


def _build_trial_tensors(
    case_name: str,
    model_name: str,
    *,
    batch_size: int,
    prepared_dir: Path,
    weights_override: str | None,
    device: torch.device,
    seed: int,
    synthetic: bool,
) -> dict[str, Any]:
    """Build real seed-1 (or explicitly labelled synthetic) Q, K, V, L_orb, ORBIT_LUT, and key_mask."""
    num_heads, head_dim = 16, 48
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if synthetic:
        spec = _SYNTHETIC_CASE_SHAPES.get(case_name)
        if spec is None:
            raise ValueError(f"unknown synthetic case {case_name!r}; expected one of {sorted(_SYNTHETIC_CASE_SHAPES)}")
        m = int(spec["m"])
        k_orb = int(spec["k_orb_af3"] if model_name == "af3" else spec["k_orb_b2"])
        unit_len = int(spec["unit_len"])
        n_pad = int(spec["n_pad"])
        lut = _build_m2_exact_lut(device) if (m == 2 and k_orb == 3) else _build_cyclic_lut(m, device)
        q = (torch.randn((batch_size, num_heads, m, unit_len, head_dim), generator=gen) * 0.4).to(device)
        k = (torch.randn((batch_size, num_heads, m, unit_len, head_dim), generator=gen) * 0.4).to(device)
        v = (torch.randn((batch_size, num_heads, m, unit_len, head_dim), generator=gen) * 0.4).to(device)
        l_orb_f32 = pad_l_orb_stride(
            (torch.randn((num_heads, k_orb, unit_len, unit_len), generator=gen) * 0.5).to(device), align=8,
        )
        key_mask = torch.ones((batch_size, m, unit_len), dtype=torch.bool, device=device)
        return {
            "input_source": "synthetic",
            "m": m,
            "k_orb": k_orb,
            "unit_len": unit_len,
            "n_pad": n_pad,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "q": q,
            "k": k,
            "v": v,
            "l_orb_f32": l_orb_f32,
            "orbit_lut": lut,
            "key_mask": key_mask,
        }

    # Real seed-1 batch + real pretrained diffusion weights (lightweight: zero full dense [N, N, 128] build!).
    from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
    from benchmarks.accuracy import gate104_symfold_whole_bench as gate104
    from benchmarks.run import resfold_e2e as e2e_driver

    cases = gate79.discover_cases_multi_root(prepared_dir, [case_name])
    case_spec = cases[0]
    bpath = case_spec.batch_for(model_name)
    assert bpath is not None
    wpath = e2e_driver._resolve_weights_path(model_name, Path(weights_override) if weights_override else None)
    assert wpath is not None
    ns = argparse.Namespace(model=model_name, weights=weights_override, backend="triton", seed=seed, band_rows=64, trimul_band=256)
    params, _config = e2e_driver._load_model_params(ns, device, wpath)
    batch, _tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
    # Use cyclic K_orb=M for M >= 3 rings (e.g. 8k_8vb4) and exact unwrapped K_orb=3 for M=2 dimers (4k_10fd).
    probe_layout = gate104.build_orbit_layout_from_batch(model_name, batch, device=device, use_cyclic_relsym=True)
    if probe_layout is None:
        raise ValueError(f"case {case_name} ({model_name}) has no M>=2 symmetry layout")
    use_cyclic = probe_layout.m >= 3
    layout = probe_layout if use_cyclic else gate104.build_orbit_layout_from_batch(
        model_name, batch, device=device, use_cyclic_relsym=False,
    )
    assert layout is not None

    m, k_orb, unit_len, n_pad = layout.m, layout.k_orb, layout.unit_len, layout.n_pad
    if model_name == "af3":
        from src.models.af3 import blocks as af3_blocks
        from src.models.af3 import diffusion as af3_dm
        from src.models.af3.atom_attention import create_target_feat_embedding
        from src.models.af3.weights import ParamScope

        p_head = ParamScope(params, af3_dm.HEAD_SCOPE)
        p_tr = p_head.child("transformer")
        target_feat = create_target_feat_embedding(ParamScope(params, "diffuser"), batch, dtype=torch.float32)
        z_orb_zero = torch.zeros((k_orb, unit_len, unit_len, 128), device=device, dtype=torch.float32)
        rel_orb = gate104.af3_relative_encoding_orb(batch, layout, use_cyclic_relsym=use_cyclic)
        pc_orb = torch.empty((k_orb, unit_len, unit_len, 128), device=device, dtype=torch.float32)
        for sl in range(k_orb):
            f2d = torch.cat([z_orb_zero[sl], rel_orb[sl].float()], dim=-1)
            pc = af3_dm._linear(p_head, "pair_cond_initial_projection", af3_dm._ln(p_head, "pair_cond_initial_norm", f2d), highest=True)
            for idx in range(2):
                pc = pc + af3_blocks.transition_block(p_head, pc, 2, name=f"pair_transition_{idx}")
            pc_orb[sl] = pc
            del f2d, pc
        del z_orb_zero, rel_orb
        pa_orb = af3_dm.transformer_pair_act(p_tr, pc_orb.view(k_orb * unit_len, unit_len, 128)).view(k_orb, unit_len, unit_len, 128)
        del pc_orb
        sb0 = af3_dm.super_block_projection(p_tr, pa_orb.view(k_orb * unit_len, unit_len, 128), 0, token_bias_projection="triton", backend="triton")
        # Extract block 0 -> [H, K_orb, L, L]
        l_orb_f32 = pad_l_orb_stride(sb0.view(k_orb, unit_len, unit_len, 4, num_heads)[:, :, :, 0, :].permute(3, 0, 1, 2).contiguous(), align=8)
        del pa_orb, sb0

        # Real block-0 Q, K, V from target_feat + noise-perturbed token act
        u_flat = layout.unit_idx.reshape(-1)
        sc = af3_dm.single_conditioning(p_head, torch.zeros((n_pad, 384), device=device), target_feat, 16.0).index_select(0, u_flat)
        act = torch.randn((batch_size, m * unit_len, 768), generator=gen).to(device) * 0.5 + af3_dm._linear(
            p_head, "single_cond_embedding_projection", af3_dm._ln(p_head, "single_cond_embedding_norm", sc), highest=True
        )[None]
        layer0 = p_tr.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(0, 0))
        x_norm = af3_blocks.adaptive_layernorm(layer0, act, sc, name="transformer")
        q = af3_dm.linear(x_norm, layer0.get("transformerq_projection", "weights"), layer0.get("transformerq_projection", "bias")).float()
        k = af3_dm.linear(x_norm, layer0.get("transformerk_projection", "weights")).float()
        v = af3_dm.linear(x_norm, layer0.get("transformerv_projection", "weights")).float()
        q = q.view(batch_size, m, unit_len, num_heads, head_dim).permute(0, 3, 1, 2, 4).contiguous()
        k = k.view(batch_size, m, unit_len, num_heads, head_dim).permute(0, 3, 1, 2, 4).contiguous()
        v = v.view(batch_size, m, unit_len, num_heads, head_dim).permute(0, 3, 1, 2, 4).contiguous()
        del target_feat, sc, act, x_norm
    else:
        from src.models.boltz2 import atom_attention as b2_aa
        from src.models.boltz2 import bind as b2_bind
        from src.models.boltz2 import diffusion as b2_dm
        from src.models.boltz2 import embedders as b2_emb

        s_inputs = b2_emb.input_embedding(params, batch)
        p_cond = params.scope(b2_dm.CONDITIONING).child("pairwise_conditioner")
        fold = b2_bind.token_bias_fold(params.scope(""))
        z_orb_zero = torch.zeros((k_orb, unit_len, unit_len, 128), device=device, dtype=torch.float32)
        rel_orb = gate104.boltz2_relative_encoding_orb(params.scope("rel_pos"), batch, layout, use_cyclic_relsym=use_cyclic)
        pc_orb = torch.empty((k_orb, unit_len, unit_len, 128), device=device, dtype=torch.float32)
        for sl in range(k_orb):
            zk = b2_dm.pairwise_input_rows(p_cond, z_orb_zero[sl], rel_orb[sl])
            pc_orb[sl] = b2_dm._transitions(p_cond, zk, 2, "triton")
            del zk
        del z_orb_zero, rel_orb
        norm_orb = torch.nn.functional.layer_norm(pc_orb, (128,)).float().contiguous()
        del pc_orb
        l_raw = torch.empty((num_heads, k_orb, unit_len, unit_len), device=device, dtype=torch.float32)
        w0 = fold.projection[:, :num_heads]
        for sl in range(k_orb):
            l_raw[:, sl] = attention_ops.project_pair_bias(norm_orb[sl], w0, backend="triton")
        l_orb_f32 = pad_l_orb_stride(l_raw, align=8)
        del norm_orb, l_raw

        u_flat = layout.unit_idx.reshape(-1)
        p_sm = params.scope(b2_dm.SCORE_MODEL)
        s_tr = torch.zeros((batch_size, n_pad, 384), device=device, dtype=torch.float32)
        s_in_b = s_inputs.repeat_interleave(batch_size, 0).float()
        s_c, _ = b2_dm.single_conditioning(p_sm.child("single_conditioner"), torch.zeros((batch_size,), device=device), s_tr, s_in_b, backend="triton")
        s_u = s_c.index_select(1, u_flat)
        a_u = torch.randn((batch_size, m * unit_len, 768), generator=gen).to(device) * 0.5 + b2_aa._linear(
            p_sm, "s_to_a_linear.1", b2_aa._ln(p_sm, "s_to_a_linear.0", s_u)
        )
        lp = p_sm.child("token_transformer.layers.0")
        b_in = b2_aa.adaln(lp.child("adaln"), a_u, s_u)
        ap = lp.child("pair_bias_attn")
        q = b2_aa._linear(ap, "proj_q", b_in, bias=True).view(batch_size, m, unit_len, num_heads, head_dim).permute(0, 3, 1, 2, 4).contiguous()
        k = b2_aa._linear(ap, "proj_k", b_in).view(batch_size, m, unit_len, num_heads, head_dim).permute(0, 3, 1, 2, 4).contiguous()
        v = b2_aa._linear(ap, "proj_v", b_in).view(batch_size, m, unit_len, num_heads, head_dim).permute(0, 3, 1, 2, 4).contiguous()
        del s_inputs, s_tr, s_in_b, s_c, s_u, a_u, b_in

    key_mask = torch.ones((batch_size, m, unit_len), dtype=torch.bool, device=device)
    del params, batch
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "input_source": "real_seed1_weights",
        "m": m,
        "k_orb": k_orb,
        "unit_len": unit_len,
        "n_pad": n_pad,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "q": q,
        "k": k,
        "v": v,
        "l_orb_f32": l_orb_f32,
        "orbit_lut": layout.orbit_lut.to(device=device, dtype=torch.int32).contiguous(),
        "key_mask": key_mask,
    }


def _expand_l_orb_to_dense_bias(l_orb: torch.Tensor, lut: torch.Tensor, unit_len: int) -> torch.Tensor:
    """Materialize dense ``[H, M*L, M*L]`` bias from ``L_orb [H, K_orb, L, L_stride]`` for baseline A/B timing."""
    h = int(l_orb.shape[0])
    m = int(lut.shape[0])
    return l_orb[:, lut.long(), :, :unit_len].permute(0, 1, 3, 2, 4).reshape(h, m * unit_len, m * unit_len).contiguous()


def _dense_boltz2_attention_core(
    q_bnhd: torch.Tensor,
    k_bnhd: torch.Tensor,
    v_bnhd: torch.Tensor,
    bias_1nnh: torch.Tensor,
    key_mask_bn: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Unmodified Boltz-2 dense ``attention_pair_bias`` core (``src/models/boltz2/atom_attention.py:225-231``)."""
    multiplicity = int(q_bnhd.shape[0])
    attn = torch.einsum("bihd,bjhd->bhij", q_bnhd.float(), k_bnhd.float())
    attn.div_(head_dim**0.5)
    attn.unflatten(0, (1, multiplicity)).add_(bias_1nnh.permute(0, 3, 1, 2).unsqueeze(1).float())
    attn.add_((1.0 - key_mask_bn[:, None, None].float()) * -BOLTZ2_MASK_VALUE)
    attn = attn.softmax(dim=-1)
    return torch.einsum("bhij,bjhd->bihd", attn, v_bnhd.float())


def _run_dense_stretch_round(
    *,
    model_name: str,
    q_bnhd: torch.Tensor,
    k_bnhd: torch.Tensor,
    v_bnhd: torch.Tensor,
    km_bn: torch.Tensor,
    l_f32: torch.Tensor,
    l_b16: torch.Tensor,
    lut: torch.Tensor,
    unit_len: int,
    head_dim: int,
    scale: float,
    dense_backend: str,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run one isolated dense baseline steady stretch, freeing bias buffers afterward."""
    torch.cuda.empty_cache()
    dense_flash_res: dict[str, Any] | None = None
    try:
        if model_name == "af3":
            dense_bias = _expand_l_orb_to_dense_bias(l_b16, lut, unit_len)
            q_scaled = q_bnhd * scale
            km_f32 = km_bn.float()
            base_res = _steady_stretch_time(
                functools.partial(
                    attention_ops.flash_self_attention,
                    q_scaled, k_bnhd, v_bnhd, km_f32, dense_bias, dense_backend, mask_mode="additive",
                ),
                device, warmup=warmup, repeats=repeats,
            )
            del dense_bias, q_scaled, km_f32
        else:
            dense_bias_f32 = _expand_l_orb_to_dense_bias(l_f32, lut, unit_len)
            bias_1nnh = dense_bias_f32.permute(1, 2, 0).unsqueeze(0).contiguous()
            try:
                base_res = _steady_stretch_time(
                    functools.partial(_dense_boltz2_attention_core, q_bnhd, k_bnhd, v_bnhd, bias_1nnh, km_bn, head_dim),
                    device, warmup=min(2, warmup), repeats=min(5, repeats),
                )
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                base_res = {"status": "oom", "baseline": "boltz2_dense_einsum_softmax"}
            del bias_1nnh
            torch.cuda.empty_cache()
            q_scaled = q_bnhd * scale
            km_f32 = km_bn.float()
            dense_flash_res = _steady_stretch_time(
                functools.partial(
                    attention_ops.flash_self_attention,
                    q_scaled, k_bnhd, v_bnhd, km_f32, dense_bias_f32, dense_backend, mask_mode="additive",
                ),
                device, warmup=warmup, repeats=repeats,
            )
            del dense_bias_f32, q_scaled, km_f32
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        base_res = {"status": "oom"}
    torch.cuda.empty_cache()
    return base_res, dense_flash_res


def _render_trial_markdown(doc: Mapping[str, Any]) -> str:
    l_orb_backend = str(doc.get("l_orb_backend") or "triton")
    lines = [
        "# Gate 104 Stage 1A — Offset-Indexed `L_orb` FlashAttention Kernel Trial",
        "",
        f"- **Host / GPU / L2:** `{doc.get('hostname')}` / `{doc.get('gpu_name')}` / `{doc.get('l2_cache_mb')} MB`",
        f"- **Allocator:** `{doc.get('allocator')}`",
        f"- **Input Source:** `{doc.get('input_source')}`",
        f"- **L_orb Backend / Dense Backend:** `{l_orb_backend}` / `{doc.get('dense_backend')}`",
    ]
    if l_orb_backend == "cute":
        lines.append(
            f"- **CuTe SMEM (IEEE / TF32, D=48):** `{doc.get('cute_smem_bytes_ieee')} B` / "
            f"`{doc.get('cute_smem_bytes_tf32')} B` (RTX 4090 limit `{constants.RTX_4090_SHARED_MEMORY} B`)"
        )
    else:
        lines.append(
            f"- **Triton Tile / Stages / Warps:** `BLOCK_Q={doc.get('block_q')}, BLOCK_K={doc.get('block_k')}, "
            f"stages={doc.get('num_stages')}, warps={doc.get('num_warps')}`"
        )
        lines.append(
            f"- **Triton SMEM (FP32 / BF16 bias):** `{doc.get('smem_bytes_fp32')} B` / "
            f"`{doc.get('smem_bytes_bf16')} B` (RTX 4090 limit `{constants.RTX_4090_SHARED_MEMORY} B`)"
        )
    lines.extend([
        "",
        "| Case | Model | B | M / K_orb / L | Det 10x | FP32 MaxAbs / RelRMSE | BF16 L_orb vs FP32 | L_orb Head (MB) / L2 Ratio | Dense Head (MB) / L2 Ratio | Dense Base (ms) | L_orb FP32 (ms) | Speedup FP32 | L_orb BF16 (ms) | Speedup BF16 |",
        "| :--- | :--- | ---: | :--- | :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in doc.get("rows") or []:
        det = "PASS" if r.get("deterministic_10x") else "FAIL"
        f32_e = r.get("fp32_accuracy") or {}
        b16_e = r.get("bf16_l_orb_vs_fp32_ref") or {}
        l2 = r.get("l2_telemetry") or {}
        t_base = r.get("baseline_timing") or {}
        t_f32 = r.get("l_orb_fp32_timing") or {}
        t_b16 = r.get("l_orb_bf16_timing") or {}
        base_str = "OOM" if t_base.get("status") == "oom" else f"{t_base.get('median_ms', '—')} (±{t_base.get('spread_ms', '—')})"
        f32_str = f"{t_f32.get('median_ms', '—')} (±{t_f32.get('spread_ms', '—')})"
        b16_str = f"{t_b16.get('median_ms', '—')} (±{t_b16.get('spread_ms', '—')})"
        sp_f32 = f"{r['speedup_fp32']:.2f}x" if r.get("speedup_fp32") is not None else "—"
        sp_b16 = f"{r['speedup_bf16']:.2f}x" if r.get("speedup_bf16") is not None else "—"
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | {r['batch_size']} | `{r['m']}/{r['k_orb']}/{r['unit_len']}` | {det} | "
            f"`{f32_e.get('max_abs')}` / `{f32_e.get('rel_rmse')}` | "
            f"`{b16_e.get('max_abs')}` / `{b16_e.get('rel_rmse')}` | "
            f"`{l2.get('l_orb_head_bf16_mb')}` (`{l2.get('l_orb_head_bf16_l2_ratio')}x`) | "
            f"`{l2.get('dense_head_bf16_mb')}` (`{l2.get('dense_head_bf16_l2_ratio')}x`) | "
            f"{base_str} | {f32_str} | {sp_f32} | {b16_str} | {sp_b16} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_trial(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 1A GPU operation trial with pre-check, 10x determinism, L2 telemetry, and steady-stretch A/B."""
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1A --stage trial requires CUDA")
    device = torch.device(args.device)
    l_orb_backend = str(args.l_orb_backend)
    if l_orb_backend == "cute":
        check_cute_device(device)
        if not is_cute_dsl_available():
            raise RuntimeError("Stage 1A --stage trial --l-orb-backend cute requires nvidia-cutlass-dsl; no fallback")
    elif l_orb_backend == "triton":
        if not _TRITON_AVAILABLE:
            raise RuntimeError("Stage 1A --stage trial --l-orb-backend triton requires Triton; no fallback")
    else:
        raise ValueError(f"unsupported --l-orb-backend {l_orb_backend!r}")

    props = torch.cuda.get_device_properties(device)
    l2_bytes = int(getattr(props, "L2_cache_size", 50 * 1024 * 1024) or (50 * 1024 * 1024))
    cases = _split_items(args.cases)
    models = _split_items(args.models)
    for m_name in models:
        if m_name not in VALID_MODELS:
            raise ValueError(f"unsupported model {m_name!r}; expected subset of {VALID_MODELS}")

    smem_f32 = estimate_offset_l_orb_smem_bytes(
        48, torch.float32, torch.float32, block_q=args.block_q, block_k=args.block_k, num_stages=args.num_stages,
    )
    smem_b16 = estimate_offset_l_orb_smem_bytes(
        48, torch.float32, torch.bfloat16, block_q=args.block_q, block_k=args.block_k, num_stages=args.num_stages,
    )
    cute_smem_ieee = estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=False)
    cute_smem_tf32 = estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=True)
    rows: list[dict[str, Any]] = []
    input_sources: set[str] = set()

    for case_name in cases:
        for model_name in models:
            batch_size = 1 if model_name == "af3" else 5
            mask_value = AF3_MASK_VALUE if model_name == "af3" else BOLTZ2_MASK_VALUE
            pack = _build_trial_tensors(
                case_name,
                model_name,
                batch_size=batch_size,
                prepared_dir=Path(args.prepared_dir),
                weights_override=args.weights,
                device=device,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
            )
            input_sources.add(str(pack["input_source"]))
            q, k, v = pack["q"], pack["k"], pack["v"]
            l_f32, lut, km = pack["l_orb_f32"], pack["orbit_lut"], pack["key_mask"]
            l_b16 = l_f32.to(torch.bfloat16).contiguous()
            m, k_orb, unit_len = int(pack["m"]), int(pack["k_orb"]), int(pack["unit_len"])
            h, d = int(pack["num_heads"]), int(pack["head_dim"])
            n_val = m * unit_len
            scale = float(d) ** -0.5

            allow_tf32 = attention_ops._tf32_allowed()
            out_buf = torch.empty_like(v)

            # 1. Pre-check mirroring exact timed calls (allow_tf32, out=out_buf, tail mask, all-masked row, >= 2 calls)
            km_tail = km.clone()
            km_tail[:, -1, -min(7, unit_len):] = False
            km_zero_row = km.clone()
            km_zero_row[0, :, :] = False
            for bias_t in (l_f32, l_b16):
                for pre_km in (km_tail, km_zero_row, km, km):
                    offset_l_orb_flash_attention(
                        q, k, v, bias_t, lut, key_mask=pre_km, scale=scale, mask_value=mask_value,
                        allow_tf32=allow_tf32, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                        num_stages=args.num_stages, num_warps=args.num_warps, out=out_buf,
                    )
                    if not bool(out_buf.isfinite().all().item()):
                        raise RuntimeError(f"nonfinite output during pre-check on {case_name}/{model_name}")
            del km_tail, km_zero_row
            torch.cuda.synchronize(device)

            # 2. 10x GPU bit-determinism test on exact timed call configuration BEFORE reading error ratios
            det_ok = True
            for bias_t in (l_f32, l_b16):
                offset_l_orb_flash_attention(
                    q, k, v, bias_t, lut, key_mask=km, scale=scale, mask_value=mask_value,
                    allow_tf32=allow_tf32, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                    num_stages=args.num_stages, num_warps=args.num_warps, out=out_buf,
                )
                o0 = out_buf.clone()
                for _ in range(9):
                    offset_l_orb_flash_attention(
                        q, k, v, bias_t, lut, key_mask=km, scale=scale, mask_value=mask_value,
                        allow_tf32=allow_tf32, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                        num_stages=args.num_stages, num_warps=args.num_warps, out=out_buf,
                    )
                    if not torch.equal(o0, out_buf):
                        det_ok = False
                        break
                del o0
                if not det_ok:
                    break
            if not det_ok:
                del out_buf
                rows.append({
                    "case": case_name, "model": model_name, "l_orb_backend": l_orb_backend,
                    "batch_size": batch_size, "m": m, "k_orb": k_orb, "unit_len": unit_len,
                    "deterministic_10x": False, "allow_tf32": allow_tf32, "status": "nondeterministic",
                })
                continue

            # 3. Accuracy vs exact FP32 chunked reference (both IEEE allow_tf32=False and timed allow_tf32)
            ref_f32 = offset_l_orb_attention_ref(q, k, v, l_f32, lut, key_mask=km, scale=scale, mask_value=mask_value)
            o_ieee_f32 = offset_l_orb_flash_attention(
                q, k, v, l_f32, lut, key_mask=km, scale=scale, mask_value=mask_value,
                allow_tf32=False, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                num_stages=args.num_stages, num_warps=args.num_warps,
            )
            fp32_acc = _error_metrics(o_ieee_f32, ref_f32)
            offset_l_orb_flash_attention(
                q, k, v, l_f32, lut, key_mask=km, scale=scale, mask_value=mask_value,
                allow_tf32=allow_tf32, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                num_stages=args.num_stages, num_warps=args.num_warps, out=out_buf,
            )
            fp32_timed_acc = _error_metrics(out_buf, ref_f32)
            o_ieee_b16 = offset_l_orb_flash_attention(
                q, k, v, l_b16, lut, key_mask=km, scale=scale, mask_value=mask_value,
                allow_tf32=False, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                num_stages=args.num_stages, num_warps=args.num_warps,
            )
            bf16_vs_fp32 = _error_metrics(o_ieee_b16, ref_f32)
            del o_ieee_f32, o_ieee_b16, ref_f32
            torch.cuda.empty_cache()

            # 4. L2 cache residency telemetry
            l_stride = int(l_f32.shape[-1])
            l_orb_head_b16_bytes = k_orb * unit_len * l_stride * 2
            l_orb_head_f32_bytes = k_orb * unit_len * l_stride * 4
            dense_head_b16_bytes = n_val * n_val * 2
            dense_head_f32_bytes = n_val * n_val * 4
            l2_telemetry = {
                "l2_cache_mb": round(l2_bytes / 1e6, 2),
                "l_orb_head_bf16_mb": round(l_orb_head_b16_bytes / 1e6, 2),
                "l_orb_head_fp32_mb": round(l_orb_head_f32_bytes / 1e6, 2),
                "dense_head_bf16_mb": round(dense_head_b16_bytes / 1e6, 2),
                "dense_head_fp32_mb": round(dense_head_f32_bytes / 1e6, 2),
                "l_orb_head_bf16_l2_ratio": round(l_orb_head_b16_bytes / l2_bytes, 4),
                "l_orb_head_fp32_l2_ratio": round(l_orb_head_f32_bytes / l2_bytes, 4),
                "dense_head_bf16_l2_ratio": round(dense_head_b16_bytes / l2_bytes, 4),
                "dense_head_fp32_l2_ratio": round(dense_head_f32_bytes / l2_bytes, 4),
                "l_orb_24layers_bf16_gib": round(24 * h * l_orb_head_b16_bytes / GIB, 3),
                "l_orb_24layers_fp32_gib": round(24 * h * l_orb_head_f32_bytes / GIB, 3),
                "dense_24layers_bf16_gib": round(24 * h * dense_head_b16_bytes / GIB, 3),
                "dense_24layers_fp32_gib": round(24 * h * dense_head_f32_bytes / GIB, 3),
            }

            # 5. Paired forward + reversed steady-stretch A/B timing (clearing dense bias between stretches)
            q_bnhd = q.permute(0, 2, 3, 1, 4).reshape(batch_size, n_val, h, d).contiguous()
            k_bnhd = k.permute(0, 2, 3, 1, 4).reshape(batch_size, n_val, h, d).contiguous()
            v_bnhd = v.permute(0, 2, 3, 1, 4).reshape(batch_size, n_val, h, d).contiguous()
            km_bn = km.reshape(batch_size, n_val).contiguous()
            fn_orb_f32 = functools.partial(
                offset_l_orb_flash_attention,
                q, k, v, l_f32, lut, key_mask=km, scale=scale, mask_value=mask_value,
                allow_tf32=allow_tf32, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                num_stages=args.num_stages, num_warps=args.num_warps, out=out_buf,
            )
            fn_orb_b16 = functools.partial(
                offset_l_orb_flash_attention,
                q, k, v, l_b16, lut, key_mask=km, scale=scale, mask_value=mask_value,
                allow_tf32=allow_tf32, backend=l_orb_backend, block_q=args.block_q, block_k=args.block_k,
                num_stages=args.num_stages, num_warps=args.num_warps, out=out_buf,
            )

            dense_kw = dict(
                model_name=model_name,
                q_bnhd=q_bnhd,
                k_bnhd=k_bnhd,
                v_bnhd=v_bnhd,
                km_bn=km_bn,
                l_f32=l_f32,
                l_b16=l_b16,
                lut=lut,
                unit_len=unit_len,
                head_dim=d,
                scale=scale,
                dense_backend=args.dense_backend,
                device=device,
                warmup=args.warmup,
                repeats=args.repeats,
            )

            # Forward round (l_orb_fp32 -> l_orb_bf16 -> dense)
            r1_orb_f32 = _steady_stretch_time(fn_orb_f32, device, warmup=args.warmup, repeats=args.repeats)
            r1_orb_b16 = _steady_stretch_time(fn_orb_b16, device, warmup=args.warmup, repeats=args.repeats)
            r1_base, r1_dense_flash = _run_dense_stretch_round(**dense_kw)

            # Reversed round (dense -> l_orb_bf16 -> l_orb_fp32)
            r2_base, r2_dense_flash = _run_dense_stretch_round(**dense_kw)
            r2_orb_b16 = _steady_stretch_time(fn_orb_b16, device, warmup=args.warmup, repeats=args.repeats)
            r2_orb_f32 = _steady_stretch_time(fn_orb_f32, device, warmup=args.warmup, repeats=args.repeats)
            del dense_kw, fn_orb_f32, fn_orb_b16

            t_orb_f32 = _combine_paired_rounds(r1_orb_f32, r2_orb_f32)
            t_orb_b16 = _combine_paired_rounds(r1_orb_b16, r2_orb_b16)
            t_base = _combine_paired_rounds(r1_base, r2_base)
            t_dense_flash = (
                _combine_paired_rounds(r1_dense_flash, r2_dense_flash)
                if (r1_dense_flash is not None and r2_dense_flash is not None)
                else r1_dense_flash
            )
            del out_buf
            torch.cuda.empty_cache()

            base_ms = t_base.get("median_ms")
            sp_f32 = round(float(base_ms) / float(t_orb_f32["median_ms"]), 4) if (base_ms and t_orb_f32["median_ms"] > 0) else None
            sp_b16 = round(float(base_ms) / float(t_orb_b16["median_ms"]), 4) if (base_ms and t_orb_b16["median_ms"] > 0) else None
            row = {
                "case": case_name,
                "model": model_name,
                "l_orb_backend": l_orb_backend,
                "input_source": pack["input_source"],
                "batch_size": batch_size,
                "m": m,
                "k_orb": k_orb,
                "unit_len": unit_len,
                "n_val": n_val,
                "allow_tf32": allow_tf32,
                "deterministic_10x": True,
                "fp32_accuracy": fp32_acc,
                "fp32_timed_accuracy": fp32_timed_acc,
                "bf16_l_orb_vs_fp32_ref": bf16_vs_fp32,
                "l2_telemetry": l2_telemetry,
                "baseline_timing": t_base,
                "dense_flash_timing": t_dense_flash,
                "l_orb_fp32_timing": t_orb_f32,
                "l_orb_bf16_timing": t_orb_b16,
                "speedup_fp32": sp_f32,
                "speedup_bf16": sp_b16,
            }
            rows.append(row)
            print(
                f"[Gate104-1A/{l_orb_backend}] {case_name}/{model_name} B={batch_size} M={m} K={k_orb} L={unit_len}: "
                f"det10x=PASS fp32_max={fp32_acc['max_abs']} base={base_ms}ms "
                f"l_orb_fp32={t_orb_f32['median_ms']}ms ({sp_f32}x) "
                f"l_orb_bf16={t_orb_b16['median_ms']}ms ({sp_b16}x)",
                flush=True,
            )
            del q, k, v, l_f32, l_b16, lut, km, q_bnhd, k_bnhd, v_bnhd, km_bn
            gc.collect()
            torch.cuda.empty_cache()

    doc = {
        "gate": "gate104_stage1a_offset_l_orb_trial",
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "l2_cache_mb": round(l2_bytes / 1e6, 2),
        "allocator": allocator_in_effect(),
        "input_source": ",".join(sorted(input_sources)),
        "l_orb_backend": l_orb_backend,
        "dense_backend": args.dense_backend,
        "block_q": int(args.block_q),
        "block_k": int(args.block_k),
        "num_stages": int(args.num_stages),
        "num_warps": int(args.num_warps),
        "smem_bytes_fp32": smem_f32,
        "smem_bytes_bf16": smem_b16,
        "cute_smem_bytes_ieee": cute_smem_ieee,
        "cute_smem_bytes_tf32": cute_smem_tf32,
        "rows": rows,
    }
    if args.out is not None:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gate104_stage1a_trial.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        (out_dir / "gate104_stage1a_trial.md").write_text(_render_trial_markdown(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 104 Stage 1A: Standalone Offset-Indexed L_orb FlashAttention Kernel and Operation Trial",
    )
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--cases", default="4k_10fd,8k_8vb4")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--weights", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--l-orb-backend", default="cute", choices=("cute", "triton"))
    p.add_argument("--dense-backend", default="cute", choices=("cute", "triton", "torch"))
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--block-q", type=int, default=DEFAULT_BLOCK_Q)
    p.add_argument("--block-k", type=int, default=DEFAULT_BLOCK_K)
    p.add_argument("--num-stages", type=int, default=DEFAULT_NUM_STAGES)
    p.add_argument("--num-warps", type=int, default=DEFAULT_NUM_WARPS)
    p.add_argument("--synthetic", action="store_true", help="Run explicitly labelled synthetic-input smoke trial.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check(device_str="cpu" if args.device == "cpu" else "auto")
        return 0
    run_stage_trial(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
