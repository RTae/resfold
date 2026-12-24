"""Gate 103: Level-4 Paired E2E Speed, Peak Memory, and Accuracy Benchmark for ResFold Pillar 2.

Standalone Level-4 benchmark strictly outside ``src/`` evaluating fast BF16 Tensor-Core
Symmetry-Factored Pairformer execution (Pillar 2, ``Z_orb [M, L, L, C]``, ``S_orb [L, C_s]``)
on unmodified pretrained AlphaFold 3 and Boltz-2 weights with ZERO retraining:

  - ``--stage check`` (Level-1 / Level-2 verification):
      Verifies ``orbit_trimul_fft_fast`` + ``orbit_pairformer_stack_fast`` across both ``af3`` and
      ``boltz2`` conventions for ``M = 2`` (even) and ``M = 5`` (odd) with trailing padding:
        1. ``bmm_dtype=torch.float32`` matches dense FP32 ``pairformer_stack`` to ``< 1e-4`` max abs diff;
        2. ``bmm_dtype=torch.bfloat16`` ``orbit_trimul_fft_fast`` (outgoing & incoming, Tensor-Core
           frequency GEMMs with FP32 cuFFT ``rfft``/``irfft``) matches dense BF16
           ``triangle_multiplication`` to ``< 5e-2`` max abs diff and ``< 5e-3`` rel RMSE;
        3. Full 2-block BF16 ``orbit_pairformer_stack_fast`` stays within ``1.25x`` of dense BF16's
           own FP32 rounding floor (calibrated against dense BF16 vs dense FP32).

  - ``--stage bench_l4`` / ``worker_l4`` (isolated subprocess Level-4 E2E execution):
      Runs paired E2E folds in fresh subprocesses for clean GPU allocator peaks using ``_PhaseTracker``
      to capture whole-E2E peak allocated/reserved VRAM (``tracker.max_peak(...)`` across all phases)
      alongside per-phase wall times (``trunk``, ``pairformer``, ``project_expand``, ``diffusion``,
      ``confidence``/``heads``):
        - ``ctrl_bf16``: unmodified GPU-resident BF16 baseline (for ``4k_10fd``);
        - ``ctrl_bf16_offload``: unmodified plain-BF16 host offload baseline (for ``8k_8vb4``);
        - ``pillar2_orbit_bf16`` / ``pillar2_orbit_bf16_cyclic``: pure Pillar 2 BF16 Tensor-Core
          Orbit Pairformer (ZERO quantization; GPU-resident on AF3 at all lengths and Boltz-2 ``< 6k``;
          plain-BF16 ``PairStream`` pre/post-Pairformer offload on Boltz-2 ``>= 6k`` so FP32 ``z_init``
          fits while Pairformer runs 100% in GPU BF16 ``Z_orb``);
        - ``unified_p1_p2`` / ``unified_p1_p2_cyclic`` (optional): Pillar 1 ``ResFoldConfig``
          (``ResidualPairStream`` + packed diffusion cache) + Pillar 2 Orbit Pairformer.

  - ``--stage score_l3`` / ``bench_and_score``:
      Scores predicted mmCIFs via ``USalign`` + ``CCP4 MonLib``, pairs Level-4 speed and VRAM ratios
      strictly against same-job baselines in ``--out``, and writes ``gate103_summary.json`` and
      ``gate103_report.md`` (Table 1 Level-4 Speed & Peak VRAM + Table 2 Level-3 Accuracy & Geometry).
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
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate97_compute_on_split_probe as gate97  # noqa: E402
from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationStages  # noqa: E402
from src.models.af3 import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3 import evoformer as af3_evo  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import resfold_fold as af3_resfold_fold  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.runtime.resfold import ResFoldConfig  # noqa: E402
from src.runtime.residual_pair_stream import ResidualPairStream  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks import host as trunk_host  # noqa: E402
from src.stacks.conventions import TrunkConventions  # noqa: E402
from src.stacks.weights import PairformerBlockWeights, TriangleMultiplicationWeights  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = ("check", "bench_l4", "worker_l4", "score_l3", "bench_and_score")
BASELINE_ARMS: tuple[str, ...] = ("ctrl_bf16", "ctrl_bf16_offload")
ORBIT_ARMS: tuple[str, ...] = (
    "pillar2_orbit_bf16",
    "pillar2_orbit_bf16_cyclic",
    "unified_p1_p2",
    "unified_p1_p2_cyclic",
)
VALID_ARMS: tuple[str, ...] = (*BASELINE_ARMS, *ORBIT_ARMS)
DEFAULT_ARMS: tuple[str, ...] = ("ctrl_bf16", "pillar2_orbit_bf16")
P1_ARMS: frozenset[str] = frozenset({"unified_p1_p2", "unified_p1_p2_cyclic"})
CYCLIC_ARMS: frozenset[str] = frozenset({"pillar2_orbit_bf16_cyclic", "unified_p1_p2_cyclic"})
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
FAST_TRIMUL_CHANNEL_CHUNK: int = 32
DEFAULT_CTRL_FOLDS_DIR = gate102.DEFAULT_CTRL_FOLDS_DIR
DEFAULT_USALIGN_BIN = gate102.DEFAULT_USALIGN_BIN
DEFAULT_MONLIB_DIR = gate102.DEFAULT_MONLIB_DIR

# Re-export Gate 102 canonical layout & orbit primitives for callers and tests.
CyclicUnitLayout = gate102.CyclicUnitLayout
build_cyclic_unit_layout = gate102.build_cyclic_unit_layout
project_pair_to_orbit = gate102.project_pair_to_orbit
expand_orbit_to_pair = gate102.expand_orbit_to_pair
project_single_to_orbit = gate102.project_single_to_orbit
expand_orbit_to_single = gate102.expand_orbit_to_single
orbit_triattn = gate102.orbit_triattn
orbit_single_attention_and_transition = gate102.orbit_single_attention_and_transition
_wrap_cyclic_rel_sym = gate102._wrap_cyclic_rel_sym

_P1_TRUNK_ALIASES: dict[str, str] = {
    "mxfp8": "mxfp8_i4lo",
    "mxfp8_i4lo": "mxfp8_i4lo",
    "int4": "int4_i8lo",
    "int4_i8lo": "int4_i8lo",
}
_P1_DIFF_ALIASES: dict[str, str] = {
    "int4": "int4",
    "u2_max": "u2max-3d-tiered",
    "u2max": "u2max-3d-tiered",
    "u2max-3d": "u2max-3d",
    "u2max-3d-res": "u2max-3d-res",
    "u2max-3d-tiered": "u2max-3d-tiered",
}


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def resolve_p1_formats(
    arm_name: str,
    tokens: int,
    *,
    trunk_fmt_override: str | None = None,
    diff_cache_override: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve verified ``ResFoldConfig`` trunk/diffusion formats for optional Pillar 1 + Pillar 2 arms."""
    if arm_name not in P1_ARMS:
        return None, None
    raw_trunk = (trunk_fmt_override or "").strip() or ("mxfp8_i4lo" if int(tokens) < 6000 else "int4_i8lo")
    raw_diff = (diff_cache_override or "").strip() or ("int4" if int(tokens) < 6000 else "u2max-3d-tiered")
    if raw_trunk not in _P1_TRUNK_ALIASES:
        raise ValueError(f"unsupported --p1-trunk-fmt {raw_trunk!r}; expected one of {sorted(_P1_TRUNK_ALIASES)}")
    if raw_diff not in _P1_DIFF_ALIASES:
        raise ValueError(f"unsupported --p1-diff-cache {raw_diff!r}; expected one of {sorted(_P1_DIFF_ALIASES)}")
    return _P1_TRUNK_ALIASES[raw_trunk], _P1_DIFF_ALIASES[raw_diff]


def _parse_bmm_dtype(name: str) -> torch.dtype | None:
    key = str(name).strip().lower()
    if key == "auto":
        return None
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"unsupported --bmm-dtype {name!r}; expected 'bf16', 'fp32', or 'auto'")


def _dtype_label(dt: torch.dtype | None) -> str:
    if dt is None:
        return "auto"
    return str(dt).removeprefix("torch.")


# ------------------------------------------------------------------ Fast BF16 Tensor-Core Orbit Operators

_REAL_DFT_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_INV_SQRT2: float = math.sqrt(0.5)


def _real_cyclic_dft_matrices(m: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached pure-real orthonormal forward ``Q [M, M]`` and inverse ``S_inv [M, M]`` (FP32).

    Replaces strided dim-0 ``cuFFT`` + ``complex64`` buffers with contiguous real cuBLAS GEMMs:
      - Row ``0`` (DC): ``Q[0, u] = 1/sqrt(M)``, ``S_inv[u, 0] = 1``
      - Interior frequencies ``f = 1 .. (M-1)//2``:
          ``Q[2f-1, u] = sqrt(2/M) cos(2pi f u / M)``, ``S_inv[u, 2f-1] = cos(2pi f u / M)``
          ``Q[2f, u]   = -sqrt(2/M) sin(2pi f u / M)``, ``S_inv[u, 2f]   = -sin(2pi f u / M)``
      - Even Nyquist row ``M-1``: ``Q[M-1, u] = (-1)^u / sqrt(M)``, ``S_inv[u, M-1] = (-1)^u``
    """
    key = (int(m), str(device))
    cached = _REAL_DFT_CACHE.get(key)
    if cached is not None:
        return cached
    u = torch.arange(m, dtype=torch.float64)
    q = torch.empty((m, m), dtype=torch.float64)
    s_inv = torch.empty((m, m), dtype=torch.float64)

    inv_sqrt_m = 1.0 / math.sqrt(float(m))
    q[0] = inv_sqrt_m
    s_inv[:, 0] = 1.0

    n_pairs = (m - 1) // 2
    scale_pair = math.sqrt(2.0 / float(m))
    for f in range(1, n_pairs + 1):
        theta = (2.0 * math.pi * float(f) / float(m)) * u
        cos_t = torch.cos(theta)
        neg_sin_t = -torch.sin(theta)
        r_idx = 2 * f - 1
        i_idx = 2 * f
        q[r_idx] = scale_pair * cos_t
        q[i_idx] = scale_pair * neg_sin_t
        s_inv[:, r_idx] = cos_t
        s_inv[:, i_idx] = neg_sin_t

    if m % 2 == 0:
        alt = torch.where((u.long() % 2) == 0, torch.ones_like(u), -torch.ones_like(u))
        q[m - 1] = inv_sqrt_m * alt
        s_inv[:, m - 1] = alt

    pair = (
        q.to(device=device, dtype=torch.float32).contiguous(),
        s_inv.to(device=device, dtype=torch.float32).contiguous(),
    )
    _REAL_DFT_CACHE[key] = pair
    return pair


@torch.no_grad()
def _contract_orbit_chunk_real(
    ac: torch.Tensor,  # [cc, M, L, L]
    bc: torch.Tensor,  # [cc, M, L, L]
    *,
    outgoing: bool,
    gemm_dt: torch.dtype,
    out_dt: torch.dtype,
) -> torch.Tensor:
    """Pure-real cyclic-orbit contraction on one channel chunk ``[cc, M, L, L]`` -> ``[cc, M, L, L]``."""
    cc, m, unit_len, _ = ac.shape
    dev = ac.device

    if m == 2:
        # C_2 Hadamard fast path: zero cuFFT, zero complex buffers, minimal scratch (3 x [cc, L, L]).
        ap = (ac[:, 0] + ac[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        bp = (bc[:, 0] + bc[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        op = torch.bmm(ap, bp.transpose(1, 2)) if outgoing else torch.bmm(bp.transpose(1, 2), ap)
        del ap, bp

        am = (ac[:, 0] - ac[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        bm = (bc[:, 0] - bc[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        om = torch.bmm(am, bm.transpose(1, 2)) if outgoing else torch.bmm(bm.transpose(1, 2), am)
        del am, bm

        op_f, om_f = op.float(), om.float()
        del op, om
        out = torch.empty((cc, 2, unit_len, unit_len), device=dev, dtype=out_dt)
        out[:, 0] = (op_f + om_f).to(dtype=out_dt)
        out[:, 1] = (op_f - om_f).to(dtype=out_dt)
        del op_f, om_f
        return out

    q_f32, s_inv_f32 = _real_cyclic_dft_matrices(m, dev)
    q_g = q_f32.to(dtype=gemm_dt)
    a_hat = torch.matmul(q_g, ac.to(dtype=gemm_dt).reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)
    b_hat = torch.matmul(q_g, bc.to(dtype=gemm_dt).reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)

    o_hat = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=torch.float32)

    # DC frequency (f = 0, purely real)
    a0, b0 = a_hat[:, 0], b_hat[:, 0]
    o_hat[:, 0] = (torch.bmm(a0, b0.transpose(1, 2)) if outgoing else torch.bmm(b0.transpose(1, 2), a0)).float()

    # Interior conjugate frequency pairs (real + imag stored in adjacent real rows)
    n_pairs = (m - 1) // 2
    for f in range(1, n_pairs + 1):
        r_idx = 2 * f - 1
        i_idx = 2 * f
        ar, ai = a_hat[:, r_idx], a_hat[:, i_idx]
        br, bi = b_hat[:, r_idx], b_hat[:, i_idx]
        if outgoing:
            # (ar + i ai) @ (br - i bi)^T = (ar br^T + ai bi^T) + i (ai br^T - ar bi^T)
            o_hat[:, r_idx] = torch.bmm(ar, br.transpose(1, 2)).float() + torch.bmm(ai, bi.transpose(1, 2)).float()
            o_hat[:, i_idx] = torch.bmm(ai, br.transpose(1, 2)).float() - torch.bmm(ar, bi.transpose(1, 2)).float()
        else:
            # (br - i bi)^T @ (ar + i ai) = (br^T ar + bi^T ai) + i (br^T ai - bi^T ar)
            o_hat[:, r_idx] = torch.bmm(br.transpose(1, 2), ar).float() + torch.bmm(bi.transpose(1, 2), ai).float()
            o_hat[:, i_idx] = torch.bmm(br.transpose(1, 2), ai).float() - torch.bmm(bi.transpose(1, 2), ar).float()

    # Even Nyquist frequency (f = M/2, purely real)
    if m % 2 == 0:
        an, bn = a_hat[:, m - 1], b_hat[:, m - 1]
        o_hat[:, m - 1] = (torch.bmm(an, bn.transpose(1, 2)) if outgoing else torch.bmm(bn.transpose(1, 2), an)).float()

    del a_hat, b_hat
    out_f32 = torch.matmul(s_inv_f32, o_hat.reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)
    del o_hat
    return out_f32 if out_dt == torch.float32 else out_f32.to(dtype=out_dt)


@torch.no_grad()
def orbit_trimul_fft_fast(
    w: TriangleMultiplicationWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    outgoing: bool,
    fast_variance: bool,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = FAST_TRIMUL_CHANNEL_CHUNK,
    backend: str = "torch",
) -> torch.Tensor:
    """Fast pure-real Group-DFT cyclic-orbit Triangle Multiplication with fused CuTe/Triton Stage-1/Stage-3.

    Replaces strided dim-0 ``cuFFT`` + ``complex64`` buffers with chunked pure-real orthonormal
    ``M x M`` transform GEMMs (and an exact ``C_2`` Hadamard fast path for ``M = 2``). On GPU
    backends (``cute`` / ``triton``), reuses ``TriangleMultiplicationStages`` fused Stage-1 projection
    and Stage-3 epilogue (writing the contracted chunks back into ``a`` in place) to avoid storing
    full FP32 ``x`` or ``raw_out`` grids.
    """
    m, unit_len, _, c = z_orb.shape
    dev = z_orb.device
    dt = z_orb.dtype
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    chunk = max(1, int(channel_chunk))

    if backend in ("triton", "cute") and dt in (torch.bfloat16, torch.float16):
        stages = TriangleMultiplicationStages(
            w, z_orb, contraction="cublas", fast_variance=fast_variance, backend=backend,
        )
        z_flat = z_orb.reshape(m * unit_len, unit_len, c)
        mask_ones = torch.ones((m * unit_len, unit_len), device=dev, dtype=dt)
        a = stages.operand_a(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        b = stages.operand(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        del mask_ones

        for c0 in range(0, c, chunk):
            c1 = min(c0 + chunk, c)
            out_c = _contract_orbit_chunk_real(
                a[c0:c1], b[c0:c1], outgoing=outgoing, gemm_dt=gemm_dt, out_dt=dt,
            )
            a[c0:c1].copy_(out_c)
            del out_c
        del b

        stages._epilogue(a.view(c, m * unit_len, unit_len), z_flat, z_flat, residual=True)
        del a
        return z_orb

    # Pure PyTorch reference / CPU / FP32 path using the exact same pure-real DFT contraction.
    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    x = layer_norm(z_orb, ln_s, ln_o, fast_variance=fast_variance)  # [M, L, L, C], dt

    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()

    raw_out = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        a = (torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float())
        b = (torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float())
        ac = a.permute(3, 0, 1, 2).contiguous()  # [cc, M, L, L]
        bc = b.permute(3, 0, 1, 2).contiguous()
        del a, b

        out_c = _contract_orbit_chunk_real(
            ac, bc, outgoing=outgoing, gemm_dt=gemm_dt, out_dt=torch.float32,
        )
        del ac, bc
        raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
        del out_c

    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    normed = layer_norm(raw_out, cs, co, fast_variance=fast_variance).to(dtype=dt)
    del raw_out
    out_proj = linear(normed, w.w_output.to(device=dev, dtype=dt))
    del normed
    out_gate = torch.sigmoid(linear(x, w.w_gating.to(device=dev, dtype=dt)))
    del x
    z_orb.add_(out_proj * out_gate)
    del out_proj, out_gate
    return z_orb


@torch.no_grad()
def orbit_pairformer_stack_fast(
    blocks: Sequence[PairformerBlockWeights],
    z_orb: torch.Tensor,  # [M, L, L, C]
    s_orb: torch.Tensor | None,  # [L, C_s]
    *,
    policy: Any,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = FAST_TRIMUL_CHANNEL_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run all Pairformer blocks in cyclic-orbit representation with fast Tensor-Core ``orbit_trimul_fft_fast``."""
    m, unit_len, _, c = z_orb.shape
    z_orb = z_orb.to(dtype=policy.dtype).contiguous()
    if s_orb is not None:
        s_orb = s_orb.to(dtype=policy.single_track_dtype).contiguous().clone()

    for w in blocks:
        orbit_trimul_fft_fast(
            w.pair.triangle_multiplication_outgoing,
            z_orb,
            outgoing=True,
            fast_variance=conventions.triangle_multiplication_fast_variance,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            backend=policy.backend,
        )
        orbit_trimul_fft_fast(
            w.pair.triangle_multiplication_incoming,
            z_orb,
            outgoing=False,
            fast_variance=conventions.triangle_multiplication_fast_variance,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            backend=policy.backend,
        )
        orbit_triattn(
            w.pair.triangle_attention_starting,
            z_orb,
            transpose=False,
            policy=policy,
            conventions=conventions,
        )
        orbit_triattn(
            w.pair.triangle_attention_ending,
            z_orb,
            transpose=True,
            policy=policy,
            conventions=conventions,
        )
        trunk_gpu.transition(w.pair.pair_transition, z_orb.reshape(m * unit_len, unit_len, c), policy, conventions)
        if s_orb is not None:
            orbit_single_attention_and_transition(w, z_orb, s_orb, policy=policy, conventions=conventions)
    return z_orb, s_orb


# ------------------------------------------------------------------ Unified Stream & GPU Orbit Hook


@torch.no_grad()
def _project_stream_to_orbit_exact(
    stream: Any,
    layout: CyclicUnitLayout,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Project ``BandStream`` (``PairStream`` or ``ResidualPairStream``) to ``Z_orb [M, L, L, C]``.

    Forces ``stream.read(exact=True)`` on ``ResidualPairStream`` so exact ``Z_hi + Z_lo`` enters ``Z_orb``.
    """
    m, unit_len = layout.m, layout.unit_len
    c = int(stream.channels)
    n_tot = int(stream.n)
    u_cpu = layout.unit_idx.detach().cpu()
    row_to_u = torch.full((n_tot,), -1, dtype=torch.long)
    row_to_i = torch.full((n_tot,), -1, dtype=torch.long)
    for u in range(m):
        row_to_u[u_cpu[u]] = u
        row_to_i[u_cpu[u]] = torch.arange(unit_len, dtype=torch.long)

    z_orb = torch.zeros((m, unit_len, unit_len, c), device=device, dtype=torch.float32)
    u_dev = layout.unit_idx.to(device=device)
    band_iter = stream.read(exact=True) if isinstance(stream, ResidualPairStream) else stream.read()
    for start, stop, band in band_iter:
        ru = row_to_u[start:stop]
        ri = row_to_i[start:stop]
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel].to(device=device)
            b_sub = band.index_select(0, sel.to(device=band.device)).to(device=device, dtype=torch.float32)
            for h in range(m):
                v = (u + h) % m
                z_orb[h].index_add_(0, li, b_sub.index_select(1, u_dev[v]))
            del b_sub
    z_orb.div_(float(m))
    return z_orb.to(dtype=dtype).contiguous()


@torch.no_grad()
def _expand_orbit_to_stream(z_orb: torch.Tensor, stream: Any, layout: CyclicUnitLayout) -> None:
    """Write cyclic orbit ``Z_orb [M, L, L, C]`` back into ``PairStream`` or ``ResidualPairStream``."""
    m, unit_len = layout.m, layout.unit_len
    n_tot = int(stream.n)
    u_cpu = layout.unit_idx.detach().cpu()
    row_to_u = torch.full((n_tot,), -1, dtype=torch.long)
    row_to_i = torch.full((n_tot,), -1, dtype=torch.long)
    for u in range(m):
        row_to_u[u_cpu[u]] = u
        row_to_i[u_cpu[u]] = torch.arange(unit_len, dtype=torch.long)

    u_dev = layout.unit_idx.to(device=z_orb.device)
    for start, stop, band in stream.update("rows"):
        ru = row_to_u[start:stop]
        ri = row_to_i[start:stop]
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel].to(device=z_orb.device)
            sel_dev = sel.to(device=band.device)
            for h in range(m):
                v = (u + h) % m
                blk = z_orb[h].index_select(0, li).to(device=band.device, dtype=band.dtype)
                band[sel_dev[:, None], u_dev[v].to(device=band.device)[None, :]] = blk
                del blk


def _cyclic_relsym_patches(model_name: str, layout: CyclicUnitLayout) -> list[tuple[Any, str, Any]]:
    """Return cyclic signed-arc ``rel_sym`` patches when ``layout.m >= 3``."""
    if layout.m < 3:
        return []
    if model_name == "af3":
        @torch.no_grad()
        def w_af3_rel(batch, max_relative_idx=32, max_relative_chain=2, *, rows=None):
            rows_sl = slice(None) if rows is None else rows
            token_index, residue_index = batch["token_index"], batch["residue_index"]
            asym_id, entity_id, sym_id = batch["asym_id"], batch["entity_id"], batch["sym_id"]
            asym_same = asym_id[rows_sl, None] == asym_id[None, :]
            far = 2 * max_relative_idx + 1
            offset = residue_index[rows_sl, None] - residue_index[None, :]
            clipped = torch.clamp(offset + max_relative_idx, 0, 2 * max_relative_idx)
            rel_pos = af3_features.one_hot(
                torch.where(asym_same, clipped, torch.full_like(clipped, far)),
                2 * max_relative_idx + 2,
            )
            token_offset = token_index[rows_sl, None] - token_index[None, :]
            clipped_token = torch.clamp(token_offset + max_relative_idx, 0, 2 * max_relative_idx)
            residue_same = asym_same & (residue_index[rows_sl, None] == residue_index[None, :])
            rel_token = af3_features.one_hot(
                torch.where(residue_same, clipped_token, torch.full_like(clipped_token, far)),
                2 * max_relative_idx + 2,
            )
            entity_same = entity_id[rows_sl, None] == entity_id[None, :]
            rel_sym = _wrap_cyclic_rel_sym(sym_id[rows_sl, None] - sym_id[None, :], layout.m)
            clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
            far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
            final_chain = torch.where(entity_same, clipped_chain, far_chain)
            rel_chain = af3_features.one_hot(final_chain, 2 * max_relative_chain + 2)
            return torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1)

        return [
            (af3_features, "create_relative_encoding", w_af3_rel),
            (af3_evo, "create_relative_encoding", w_af3_rel),
        ]

    import torch.nn.functional as F

    @torch.no_grad()
    def w_b2_rel(p, feats, *, fix_sym_check: bool = True, cyclic_pos_enc: bool = True, rows=None):
        rows_sl = slice(None) if rows is None else rows

        def query(key: str):
            return feats[key][:, rows_sl, None]

        r_max = boltz2_embedders.R_MAX
        s_max = boltz2_embedders.S_MAX
        same_chain = query("asym_id") == feats["asym_id"][:, None, :]
        same_residue = query("residue_index") == feats["residue_index"][:, None, :]
        same_entity = query("entity_id") == feats["entity_id"][:, None, :]
        d_residue = query("residue_index") - feats["residue_index"][:, None, :]
        if cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
            period = torch.where(
                feats["cyclic_period"] > 0,
                feats["cyclic_period"],
                torch.zeros_like(feats["cyclic_period"]) + boltz2_embedders.CYCLIC_PERIOD_UNSET,
            )
            d_residue = (d_residue - period * torch.round(d_residue / period)).long()
        d_residue = torch.clip(d_residue + r_max, 0, 2 * r_max)
        d_residue = torch.where(same_chain, d_residue, torch.zeros_like(d_residue) + 2 * r_max + 1)
        d_token = torch.clip(query("token_index") - feats["token_index"][:, None, :] + r_max, 0, 2 * r_max)
        d_token = torch.where(same_chain & same_residue, d_token, torch.zeros_like(d_token) + 2 * r_max + 1)
        d_sym = _wrap_cyclic_rel_sym(query("sym_id") - feats["sym_id"][:, None, :], layout.m)
        d_chain = torch.clip(d_sym + s_max, 0, 2 * s_max)
        d_chain = torch.where(
            (~same_entity) if fix_sym_check else same_chain,
            torch.zeros_like(d_chain) + 2 * s_max + 1,
            d_chain,
        )
        encoding = torch.cat(
            [
                F.one_hot(d_residue, 2 * r_max + 2).float(),
                F.one_hot(d_token, 2 * r_max + 2).float(),
                same_entity.unsqueeze(-1).float(),
                F.one_hot(d_chain, 2 * s_max + 2).float(),
            ],
            dim=-1,
        )
        return boltz2_embedders._linear(p, "linear_layer", encoding)

    return [(boltz2_embedders, "relative_position_encoding", w_b2_rel)]


@contextlib.contextmanager
def _timer_only_pairformer_runtime(*, min_blocks: int = MAIN_TRUNK_MIN_BLOCKS):
    """Time unmodified main-trunk ``pairformer_stack`` calls on baseline arms without changing behavior."""
    state: dict[str, Any] = {"passes_factored": 0, "pairformer_s": 0.0, "project_expand_s": 0.0}
    orig_gpu_pf = trunk_gpu.pairformer_stack
    orig_host_pf = trunk_host.pairformer_stack

    @torch.no_grad()
    def t_gpu_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < min_blocks:
            return orig_gpu_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        dev = pair.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = orig_gpu_pf(
            blocks, pair, single, pair_mask, seq_mask,
            policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        state["pairformer_s"] += time.perf_counter() - t0
        return out

    @torch.no_grad()
    def t_host_pf(blocks, stream, single, pair_mask, seq_mask, *, policy, conventions, chained=False, extra_logit_bias=None):
        if len(blocks) < min_blocks:
            return orig_host_pf(
                blocks, stream, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, chained=chained, extra_logit_bias=extra_logit_bias,
            )
        dev = stream.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = orig_host_pf(
            blocks, stream, single, pair_mask, seq_mask,
            policy=policy, conventions=conventions, chained=chained, extra_logit_bias=extra_logit_bias,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        state["pairformer_s"] += time.perf_counter() - t0
        return out

    with _patched_attrs([
        (trunk_gpu, "pairformer_stack", t_gpu_pf),
        (trunk_host, "pairformer_stack", t_host_pf),
    ]):
        yield state


@contextlib.contextmanager
def patch_gate103_orbit_runtime(
    model_name: str,
    *,
    layout: CyclicUnitLayout,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = FAST_TRIMUL_CHANNEL_CHUNK,
    use_cyclic_relsym: bool = False,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Patch BOTH ``trunk_gpu.pairformer_stack`` and ``trunk_host.pairformer_stack`` with BF16 Orbit Pairformer."""
    state: dict[str, Any] = {"passes_factored": 0, "pairformer_s": 0.0, "project_expand_s": 0.0}
    orig_gpu_pf = trunk_gpu.pairformer_stack
    orig_host_pf = trunk_host.pairformer_stack

    @torch.no_grad()
    def w_gpu_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < min_blocks:
            return orig_gpu_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        if extra_logit_bias is not None:
            raise NotImplementedError("Gate 103 orbit runtime does not support extra_logit_bias")
        dev = pair.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pe0 = time.perf_counter()
        if inplace:
            pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=True)
            z_orb = project_pair_to_orbit(pair_w, layout)
        else:
            pair_w = None
            z_orb = project_pair_to_orbit(pair, layout).to(dtype=policy.dtype)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        s_orb = project_single_to_orbit(single_w, layout) if single_w is not None else None
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pf0 = time.perf_counter()
        z_orb, s_orb = orbit_pairformer_stack_fast(
            blocks, z_orb, s_orb,
            policy=policy, conventions=conventions, bmm_dtype=bmm_dtype, channel_chunk=channel_chunk,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pf1 = time.perf_counter()
        if pair_w is None:
            pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=False)
        expand_orbit_to_pair(z_orb, pair_w, layout)
        if single_w is not None and s_orb is not None:
            expand_orbit_to_single(s_orb, single_w, layout)
        del z_orb, s_orb
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pe1 = time.perf_counter()
        state["passes_factored"] += 1
        state["pairformer_s"] += t_pf1 - t_pf0
        state["project_expand_s"] += (t_pf0 - t_pe0) + (t_pe1 - t_pf1)
        return pair_w, single_w

    @torch.no_grad()
    def w_host_pf(blocks, stream, single, pair_mask, seq_mask, *, policy, conventions, chained=False, extra_logit_bias=None):
        if len(blocks) < min_blocks:
            return orig_host_pf(
                blocks, stream, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, chained=chained, extra_logit_bias=extra_logit_bias,
            )
        if extra_logit_bias is not None:
            raise NotImplementedError("Gate 103 orbit runtime does not support extra_logit_bias")
        trunk_host._check(stream, policy, chained)
        dev = stream.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pe0 = time.perf_counter()
        z_orb = _project_stream_to_orbit_exact(stream, layout, dev, policy.dtype)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        s_orb = project_single_to_orbit(single_w, layout) if single_w is not None else None
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pf0 = time.perf_counter()
        z_orb, s_orb = orbit_pairformer_stack_fast(
            blocks, z_orb, s_orb,
            policy=policy, conventions=conventions, bmm_dtype=bmm_dtype, channel_chunk=channel_chunk,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pf1 = time.perf_counter()
        _expand_orbit_to_stream(z_orb, stream, layout)
        if single_w is not None and s_orb is not None:
            expand_orbit_to_single(s_orb, single_w, layout)
        del z_orb, s_orb
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_pe1 = time.perf_counter()
        state["passes_factored"] += 1
        state["pairformer_s"] += t_pf1 - t_pf0
        state["project_expand_s"] += (t_pf0 - t_pe0) + (t_pe1 - t_pf1)
        return stream, single_w

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", w_gpu_pf),
        (trunk_host, "pairformer_stack", w_host_pf),
    ]
    if use_cyclic_relsym and layout.m >= 3:
        patches.extend(_cyclic_relsym_patches(model_name, layout))

    with _patched_attrs(patches):
        yield state


# ------------------------------------------------------------------ E2E Arm Forward Execution


def _run_bf16_offload_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    ns: argparse.Namespace,
    *,
    recycles: int,
    steps: int,
    samples: int,
    tracker: e2e_driver._PhaseTracker,
) -> dict[str, Any]:
    """Run plain-BF16 host-offload fold (``pair:trunk+diffusion+confidence``), zero quantization."""
    if model_name == "af3":
        policy = FastPolicy(
            backend=ns.backend,
            dtype=torch.bfloat16,
            band_rows=int(ns.band_rows),
            trimul_band_rows=int(ns.trimul_band),
        )
        af3_model = AF3Model(
            params,
            config,
            AF3PrecisionPolicy("official"),
            fast_policy=policy,
            offload_whole_trunk=True,
            offload_whole_chained=True,
        )
        gen = torch.Generator(device="cpu").manual_seed(int(ns.seed))
        sampling: dict[str, Any] = {
            "num_steps": steps,
            "num_samples": samples,
            "attention_backend": ns.backend,
            "token_bias_projection": "triton" if ns.backend in ("triton", "cute") else "torch",
            "band_rows": int(ns.band_rows),
            "offload_whole": True,
            "cache_dtype": torch.bfloat16,
            "generator": gen,
        }
        return af3_model._forward(
            batch, num_recycles=recycles, generator=gen, sampling=sampling, on_phase=tracker.mark,
        )

    b2_prec = boltz2_model.Boltz2Precision(
        "native", backend=ns.backend, band_rows=int(ns.band_rows), trimul_band_rows=int(ns.trimul_band),
    )
    offload = parse_offload("pair:trunk+diffusion+confidence", gate70.BOLTZ2_RULES, mode="recompute")
    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(ns.seed) + 1))
    return boltz2_model.fold(
        params,
        batch,
        recycling_steps=recycles,
        sampling_steps=steps,
        samples=samples,
        msa_indices=None,
        draws=draws,
        mode="recompute",
        precision=b2_prec,
        config=config,
        offload=offload,
        phase_hook=tracker.mark,
    )


def _run_gate103_fold_forward(
    model_name: str,
    arm_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    ns: argparse.Namespace,
    *,
    tokens_actual: int,
    recycles: int,
    steps: int,
    samples: int,
    tracker: e2e_driver._PhaseTracker,
    p1_trunk_fmt: str | None = None,
    p1_diff_cache: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch one Level-4 E2E arm with paired RNG draws and ``_PhaseTracker`` hooks."""
    if arm_name == "ctrl_bf16":
        out = gate79._run_fold_forward(
            model_name, params, config, batch, ns,
            recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
        return out, {}

    if arm_name == "ctrl_bf16_offload":
        out = _run_bf16_offload_forward(
            model_name, params, config, batch, ns,
            recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
        return out, {}

    if arm_name in ("pillar2_orbit_bf16", "pillar2_orbit_bf16_cyclic"):
        # Pure Pillar 2 (zero quantization): AF3 runs directly on GPU at all lengths; Boltz-2 >= 6k uses
        # plain-BF16 PairStream pre/post-Pairformer so FP32 z_init fits while Pairformer runs in GPU BF16 Z_orb.
        if model_name == "boltz2" and int(tokens_actual) >= 6000:
            out = _run_bf16_offload_forward(
                model_name, params, config, batch, ns,
                recycles=recycles, steps=steps, samples=samples, tracker=tracker,
            )
            return out, {}
        out = gate79._run_fold_forward(
            model_name, params, config, batch, ns,
            recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
        return out, {}

    if arm_name in P1_ARMS:
        assert p1_trunk_fmt is not None and p1_diff_cache is not None
        cfg = ResFoldConfig(
            residual_pair_format=p1_trunk_fmt,
            packed_cache=p1_diff_cache,
            band_rows=int(ns.band_rows),
            trimul_band_rows=int(ns.trimul_band),
            backend=ns.backend,
        )
        telemetry: dict[str, Any] = {}
        if model_name == "af3":
            gen = torch.Generator(device="cpu").manual_seed(int(ns.seed))
            out = af3_resfold_fold(
                params, batch, cfg, config=config,
                num_recycles=recycles, num_samples=samples, steps=steps,
                generator=gen, on_phase=tracker.mark, packed_telemetry_out=telemetry,
            )
        else:
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(ns.seed) + 1))
            out = boltz2_model.resfold_fold(
                params, batch, cfg, config=config,
                recycling_steps=recycles, sampling_steps=steps, samples=samples,
                msa_indices=None, draws=draws, phase_hook=tracker.mark, packed_telemetry_out=telemetry,
            )
        return out, telemetry

    raise ValueError(f"unsupported Gate 103 arm {arm_name!r}; expected one of {VALID_ARMS}")


# ------------------------------------------------------------------ Telemetry Extraction & Worker


def _phase_metric(phases: Mapping[str, Mapping[str, Any]], names: Sequence[str], key: str) -> float | None:
    vals: list[float] = []
    for nm in names:
        row = phases.get(nm)
        if not isinstance(row, Mapping):
            continue
        v = row.get(key)
        if v is None or isinstance(v, bool):
            continue
        fv = float(v)
        if math.isfinite(fv):
            vals.append(fv)
    if not vals:
        return None
    if key == "seconds":
        return round(math.fsum(vals), 6)
    return round(max(vals), 6)


def _resume_matches(
    status_path: Path,
    record_path: Path,
    *,
    arm_name: str,
    seed: int,
    samples: int,
    steps: int,
    bmm_dtype_label: str | None,
    p1_trunk_fmt: str | None,
    p1_diff_cache: str | None,
) -> bool:
    if not (status_path.is_file() and record_path.is_file()):
        return False
    st = json.loads(status_path.read_text(encoding="utf-8"))
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    return (
        st.get("status") == "fit"
        and st.get("arm") == arm_name
        and rec.get("status") == "fit"
        and rec.get("gate103_arm") == arm_name
        and rec.get("seed") == int(seed)
        and rec.get("samples") == int(samples)
        and rec.get("steps") == int(steps)
        and rec.get("bmm_dtype") == bmm_dtype_label
        and rec.get("p1_trunk_fmt") == p1_trunk_fmt
        and rec.get("p1_diff_cache") == p1_diff_cache
        and bool((rec.get("structures") or {}).get("structure_root"))
    )


def _run_worker_l4(args: argparse.Namespace) -> int:
    model_name = args.worker_model
    arm_name = args.worker_arm
    if arm_name not in VALID_ARMS:
        raise ValueError(f"unknown Gate 103 arm {arm_name!r}; expected one of {VALID_ARMS}")
    dir_arm = gate83._dir_arm_label(arm_name)
    device = torch.device(args.device)
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"

    bmm_dt = _parse_bmm_dtype(args.bmm_dtype)
    bmm_dtype_label: str | None = None if arm_name in BASELINE_ARMS else _dtype_label(bmm_dt or torch.bfloat16)
    hint_tokens = int(args.worker_tokens) if int(args.worker_tokens) > 0 else 0
    if hint_tokens > 0 and args.resume:
        p1_t_hint, p1_d_hint = resolve_p1_formats(
            arm_name, hint_tokens, trunk_fmt_override=args.p1_trunk_fmt, diff_cache_override=args.p1_diff_cache,
        )
        if _resume_matches(
            status_path, record_path,
            arm_name=arm_name, seed=int(args.seed), samples=int(args.samples), steps=int(args.steps),
            bmm_dtype_label=bmm_dtype_label, p1_trunk_fmt=p1_t_hint, p1_diff_cache=p1_d_hint,
        ):
            print(f"[Gate103] RESUME hit {model_name}/{arm_name}/{args.worker_case}", flush=True)
            return 0

    wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
    assert wpath is not None
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=args.backend,
        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
    )
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
    p1_trunk_fmt, p1_diff_cache = resolve_p1_formats(
        arm_name, int(tokens_actual), trunk_fmt_override=args.p1_trunk_fmt, diff_cache_override=args.p1_diff_cache,
    )
    if args.resume and _resume_matches(
        status_path, record_path,
        arm_name=arm_name, seed=int(args.seed), samples=int(args.samples), steps=int(args.steps),
        bmm_dtype_label=bmm_dtype_label, p1_trunk_fmt=p1_trunk_fmt, p1_diff_cache=p1_diff_cache,
    ):
        print(f"[Gate103] RESUME hit {model_name}/{arm_name}/{args.worker_case}", flush=True)
        return 0

    if model_name == "af3":
        valid_idx = torch.nonzero(batch["seq_mask"].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
        asym_raw = batch["asym_id"][valid_idx]
        entity_raw = batch["entity_id"][valid_idx]
        sym_raw = batch["sym_id"][valid_idx]
    else:
        valid_idx = torch.nonzero(batch["token_pad_mask"][0].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
        asym_raw = batch["asym_id"][0][valid_idx]
        entity_raw = batch["entity_id"][0][valid_idx]
        sym_raw = batch["sym_id"][0][valid_idx]

    layout = build_cyclic_unit_layout(asym_raw, entity_raw, sym_raw, valid_idx, device=device)
    if arm_name in ORBIT_ARMS and layout is None:
        raise ValueError(f"case {args.worker_case} has no uniform cyclic multiplicity M>=2 for {arm_name}")

    tracker = e2e_driver._PhaseTracker(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tracker.start_run()

    if arm_name in ORBIT_ARMS:
        assert layout is not None
        ctx = patch_gate103_orbit_runtime(
            model_name,
            layout=layout,
            bmm_dtype=bmm_dt,
            channel_chunk=int(args.channel_chunk),
            use_cyclic_relsym=(arm_name in CYCLIC_ARMS),
        )
    else:
        ctx = _timer_only_pairformer_runtime()

    with ctx as pstate:
        out, packed_telemetry = _run_gate103_fold_forward(
            model_name, arm_name, params, config, batch, ns,
            tokens_actual=int(tokens_actual),
            recycles=int(args.recycles), steps=int(args.steps), samples=int(args.samples),
            tracker=tracker, p1_trunk_fmt=p1_trunk_fmt, p1_diff_cache=p1_diff_cache,
        )
    wall_s = float(tracker.wall_seconds())

    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 103 ({model_name}/{arm_name}/{args.worker_case})")

    pdb_id = args.worker_pdb_id or (args.worker_case.split("_")[-1].upper() if args.worker_case else None)
    case_spec = bench_driver.CaseSpec(
        name=args.worker_case,
        pdb_id=pdb_id,
        tokens=int(args.worker_tokens) if int(args.worker_tokens) > 0 else int(tokens_actual),
        case_dir=Path(args.worker_batch).parent,
        af3_batch=Path(args.worker_batch) if model_name == "af3" else None,
        boltz2_batch=Path(args.worker_batch) if model_name == "boltz2" else None,
        openfold3_batch=None,
        reference_cif=Path(args.worker_ref_cif) if args.worker_ref_cif else None,
        fold_input=Path(args.worker_fold_input) if args.worker_fold_input else None,
    )
    struct_info = bench_driver.write_predicted_structures(
        model_name=model_name,
        case_name=case_spec.name,
        seed=int(args.seed),
        batch=batch,
        out=out,
        structures_dir=cell_dir / "structures",
        fold_input_path=case_spec.fold_input,
        top_coords_path=cell_dir / "top_coords.npz",
    )

    phases = {k: dict(v) for k, v in tracker.phases.items()}
    whole_alloc = tracker.max_peak("peak_allocated_gib")
    whole_res = tracker.max_peak("peak_reserved_gib")
    trunk_s = _phase_metric(phases, ("trunk",), "seconds")
    diffusion_s = _phase_metric(phases, ("diffusion",), "seconds")
    confidence_s = _phase_metric(phases, ("confidence", "heads"), "seconds")
    trunk_peak_alloc = _phase_metric(phases, ("embedding", "trunk"), "peak_allocated_gib")
    diff_peak_alloc = _phase_metric(phases, ("diffusion",), "peak_allocated_gib")
    conf_peak_alloc = _phase_metric(phases, ("confidence", "heads"), "peak_allocated_gib")
    phase_sec = {k: v.get("seconds") for k, v in phases.items()}

    pairformer_s = round(float(pstate.get("pairformer_s", 0.0)), 6)
    project_expand_s = round(float(pstate.get("project_expand_s", 0.0)), 6)
    passes_factored = int(pstate.get("passes_factored", 0))
    m_copies = int(layout.m) if layout is not None else 1
    unit_len = int(layout.unit_len) if layout is not None else int(tokens_actual)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    commit = e2e_driver._git_commit()
    allocator = allocator_in_effect()

    record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate103-{arm_name}",
        "commit": commit,
        "resfold_commit": commit,
        "gate": "gate103_symfold_e2e",
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_name,
        "gate103_arm": arm_name,
        "status": "fit",
        "failure_class": None,
        "first_error_line": None,
        "coords_finite": True,
        "atoms": struct_info.get("real_atoms"),
        "backend": args.backend,
        "case": case_spec.name,
        "pdb_id": case_spec.pdb_id,
        "tokens": int(tokens_actual),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "device": str(device),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator,
        "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary) via _PhaseTracker.max_peak",
        "wall_s": round(wall_s, 6),
        "phases": phases,
        "phase_seconds": phase_sec,
        "whole_e2e_peak_allocated_gib": whole_alloc,
        "whole_e2e_peak_reserved_gib": whole_res,
        "trunk_s": trunk_s,
        "diffusion_s": diffusion_s,
        "confidence_s": confidence_s,
        "trunk_peak_alloc_gib": trunk_peak_alloc,
        "diffusion_peak_alloc_gib": diff_peak_alloc,
        "confidence_peak_alloc_gib": conf_peak_alloc,
        "pairformer_s": pairformer_s,
        "project_expand_s": project_expand_s,
        "passes_factored": passes_factored,
        "m_copies": m_copies,
        "unit_len": unit_len,
        "bmm_dtype": bmm_dtype_label,
        "p1_trunk_fmt": p1_trunk_fmt,
        "p1_diff_cache": p1_diff_cache,
        "packed_telemetry": packed_telemetry if packed_telemetry else None,
        "structures": struct_info,
        "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
        "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        "timing": timing_summary([wall_s], warmup=False),
    }
    bench_driver._write_json_atomic(record_path, record)
    bench_driver._write_json_atomic(status_path, {"status": "fit", "arm": arm_name})
    print(
        f"[Gate103] DONE {model_name}/{arm_name}/{case_spec.name}: wall={wall_s:.2f}s "
        f"trunk={trunk_s}s pf={pairformer_s:.2f}s pe={project_expand_s:.2f}s diff={diffusion_s}s "
        f"whole_alloc={whole_alloc}GiB whole_res={whole_res}GiB M={m_copies} passes={passes_factored}",
        flush=True,
    )
    del params, config, batch, out
    gc.collect()
    return 0


# ------------------------------------------------------------------ Stage: bench_l4 (Subprocess Orchestrator)


def run_stage_bench_l4(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l4_folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    models = gate83.validate_models(_split_items(args.models))
    arms = _split_items(args.arms)
    if not arms:
        raise ValueError("--arms must name at least one arm")
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 103 arm {a!r}; expected one of {VALID_ARMS}")
    case_names = _split_items(args.cases)
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names)

    runs: list[dict[str, Any]] = []
    for case in cases:
        for model_name in models:
            bpath = case.batch_for(model_name)
            assert bpath is not None
            recycles = 10 if model_name == "af3" else 3
            for arm_name in arms:
                dir_arm = gate83._dir_arm_label(arm_name)
                cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--stage", "worker_l4",
                    "--worker-model", model_name,
                    "--worker-arm", arm_name,
                    "--worker-case", case.name,
                    "--worker-pdb-id", str(case.pdb_id or ""),
                    "--worker-tokens", str(int(case.tokens)),
                    "--worker-batch", str(bpath),
                    "--worker-cell-dir", str(cell_dir),
                    "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                    "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                    "--seed", str(int(args.seed)),
                    "--recycles", str(recycles),
                    "--steps", str(int(args.steps)),
                    "--samples", str(int(args.samples)),
                    "--backend", args.backend,
                    "--device", args.device,
                    "--band-rows", str(int(args.band_rows)),
                    "--trimul-band", str(int(args.trimul_band)),
                    "--bmm-dtype", args.bmm_dtype,
                    "--channel-chunk", str(int(args.channel_chunk)),
                ]
                if args.p1_trunk_fmt:
                    cmd.extend(["--p1-trunk-fmt", args.p1_trunk_fmt])
                if args.p1_diff_cache:
                    cmd.extend(["--p1-diff-cache", args.p1_diff_cache])
                if args.resume:
                    cmd.append("--resume")
                if args.weights:
                    cmd.extend(["--weights", args.weights])
                p = subprocess.run(cmd, check=False)
                runs.append({
                    "case": case.name,
                    "model": model_name,
                    "arm": arm_name,
                    "rc": int(p.returncode),
                    "cell_dir": str(cell_dir),
                })
                if p.returncode != 0:
                    raise RuntimeError(f"worker_l4 failed for {case.name}/{model_name}/{arm_name} rc={p.returncode}")

    manifest = {"gate": "gate103_bench_l4", "commit": _git_head(), "runs": runs}
    bench_driver._write_json_atomic(out_dir / "gate103_bench_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score_l3 + Level-4/Level-3 Report


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    val = float(num) / float(den)
    return round(val, 4) if math.isfinite(val) else None


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_ratio(val: float | None, suffix: str = "x") -> str:
    if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.2f}{suffix}"


def _fmt_delta(val: float | None, digits: int = 4) -> str:
    if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):+.{digits}f}"


def _pick_baseline_record(
    records_by_arm: Mapping[str, dict[str, Any]],
    *,
    arm_name: str,
    same_job_only: bool,
) -> tuple[str | None, dict[str, Any] | None]:
    """Select the paired baseline arm (``ctrl_bf16`` preferred; else ``ctrl_bf16_offload``)."""
    candidates = ("ctrl_bf16_offload", "ctrl_bf16") if arm_name == "ctrl_bf16_offload" else ("ctrl_bf16", "ctrl_bf16_offload")
    for base_name in candidates:
        rec = records_by_arm.get(base_name)
        if rec is None or rec.get("status") != "fit":
            continue
        if same_job_only and not rec.get("_same_job"):
            continue
        return base_name, rec
    return None, None


def render_gate103_report(doc: Mapping[str, Any]) -> str:
    """Render Gate 103 Level-4 Speed/Peak-VRAM and Level-3 Accuracy/Geometry Markdown report."""
    lines: list[str] = [
        "# Gate 103 — Level-4 Paired E2E Speed, Peak VRAM, and Level-3 Structural Accuracy",
        "",
        "## Provenance",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host:** `{doc.get('hostname')}`",
        f"- **Models:** `{', '.join(doc.get('models') or [])}`",
        f"- **Cases:** `{', '.join(doc.get('cases') or [])}`",
        f"- **Arms:** `{', '.join(doc.get('arms') or [])}`",
        f"- **Seed / Samples / Steps:** `{doc.get('seed')}` / `{doc.get('samples')}` / `{doc.get('steps')}`",
        "- **VRAM counters:** `torch.cuda.max_memory_allocated` (primary) and `torch.cuda.max_memory_reserved` (secondary), reset per phase and aggregated via `_PhaseTracker.max_peak` across all phases.",
        "- **Speedup convention:** `baseline_time / candidate_time` (times as fast as the named same-job baseline).",
        "",
        "## Table 1 — Level-4 Paired E2E Speed & Peak VRAM",
        "",
        "| Case | Model | Arm | Baseline | M / L | E2E (s) | E2E Speedup (times as fast as) | Trunk (s) | Trunk Speedup | Pairformer (s) | Proj+Exp (s) | Diffusion (s) | Diff Speedup | Whole Peak Alloc (GiB) | Alloc Ratio (cand/base) | Trunk Peak Alloc (GiB) | Diff Peak Alloc (GiB) | Whole Peak Res (GiB) | GPU / Allocator |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in doc.get("l4_rows") or []:
        base_lbl = f"`{r['baseline_arm']}`" if r.get("baseline_arm") else "—"
        is_base = bool(r.get("is_baseline"))
        e2e_sp = "1.00x (baseline)" if is_base else _fmt_ratio(r.get("e2e_speedup"))
        tr_sp = "1.00x" if is_base else _fmt_ratio(r.get("trunk_speedup"))
        df_sp = "1.00x" if is_base else _fmt_ratio(r.get("diffusion_speedup"))
        vr_rat = "1.00x" if is_base else _fmt_ratio(r.get("peak_alloc_ratio"))
        ml_str = f"{r.get('m_copies')}/{r.get('unit_len')}" if r.get("m_copies") else "—"
        gpu_alloc = f"{r.get('gpu_name') or '—'} / {r.get('allocator') or '—'}"
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | `{r['arm']}` | {base_lbl} | `{ml_str}` | "
            f"{_fmt_num(r.get('wall_s'), 2)} | {e2e_sp} | "
            f"{_fmt_num(r.get('trunk_s'), 2)} | {tr_sp} | "
            f"{_fmt_num(r.get('pairformer_s'), 2)} | {_fmt_num(r.get('project_expand_s'), 2)} | "
            f"{_fmt_num(r.get('diffusion_s'), 2)} | {df_sp} | "
            f"{_fmt_num(r.get('whole_e2e_peak_allocated_gib'), 2)} | {vr_rat} | "
            f"{_fmt_num(r.get('trunk_peak_alloc_gib'), 2)} | {_fmt_num(r.get('diffusion_peak_alloc_gib'), 2)} | "
            f"{_fmt_num(r.get('whole_e2e_peak_reserved_gib'), 2)} | `{gpu_alloc}` |"
        )

    lines.extend([
        "",
        "## Table 2 — Level-3 Paired Structural Accuracy & Geometry",
        "",
        "| Case | Model | Arm | Baseline | TM-score | ΔTM | lDDT | ΔlDDT | Clashes | Bond Outliers | Angle Outliers | Geometry |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in doc.get("l3_rows") or []:
        base_lbl = f"`{r['baseline_arm']}`" if r.get("baseline_arm") else "—"
        is_base = bool(r.get("is_baseline"))
        dtm = "0.0000" if is_base else _fmt_delta(r.get("tm_delta"), 4)
        dld = "0.0000" if is_base else _fmt_delta(r.get("lddt_delta"), 4)
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | `{r['arm']}` | {base_lbl} | "
            f"{_fmt_num(r.get('tm_score'), 4)} | {dtm} | "
            f"{_fmt_num(r.get('lddt'), 4)} | {dld} | "
            f"{_fmt_num(r.get('clashes'), 1)} | {_fmt_num(r.get('bond_outliers'), 2)} | "
            f"{_fmt_num(r.get('angle_outliers'), 2)} | `{r.get('geometry_status') or '—'}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_score_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l4_folds")
    ctrl_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else Path(DEFAULT_CTRL_FOLDS_DIR)
    models = gate83.validate_models(_split_items(args.models))
    arms = _split_items(args.arms)
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 103 arm {a!r}; expected one of {VALID_ARMS}")
    case_names = _split_items(args.cases)
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names)
    seeds = [int(args.seed)]

    # Include any same-job baseline already present in folds_dir, and add ctrl_bf16 if no baseline arm was listed.
    score_arms = list(dict.fromkeys(arms))
    if not any(a in BASELINE_ARMS for a in score_arms):
        has_offload_ctrl = any(
            (folds_dir / m / "ctrl_bf16_offload" / c.name / f"seed-{seeds[0]}").is_dir()
            for m in models for c in cases
        )
        score_arms = (["ctrl_bf16_offload"] if has_offload_ctrl else ["ctrl_bf16"]) + score_arms
    dir_arms = list(dict.fromkeys(gate83._dir_arm_label(a) for a in score_arms))

    stage_root = out_dir / "_score_stage_103"
    src_map = gate97._stage_97b_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_dir if ctrl_dir.is_dir() else None,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=models,
        arms=dir_arms,
        cases=cases,
        seeds=tuple(seeds),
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
    # Group records by (case, model, seed) -> {arm_name: merged_record}
    by_group: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        same_job = bool(orig_dir is not None and _is_under(orig_dir, folds_dir))
        rec: dict[str, Any] = {}
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = str(rec.get("gate103_arm") or rec.get("gate79_arm") or row.get("arm"))
            if arm_label == "control_bf16":
                arm_label = "ctrl_bf16"
            row["gate79_arm"] = arm_label
            row["gate103_arm"] = arm_label
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            arm_label = "ctrl_bf16" if str(row.get("arm")) == "control_bf16" else str(row.get("arm"))
            row["gate79_arm"] = arm_label
            row["gate103_arm"] = arm_label
            kept_rows.append(row)
        else:
            continue

        gkey = (str(row["case"]), str(row["model"]), int(row["seed"]))
        merged = {
            **rec,
            "_same_job": same_job,
            "_score_row": row,
            "arm_label": arm_label,
            "case": str(row["case"]),
            "model": str(row["model"]),
            "seed": int(row["seed"]),
            "status": rec.get("status", row.get("status")),
        }
        by_group.setdefault(gkey, {})[arm_label] = merged

    l4_rows: list[dict[str, Any]] = []
    l3_rows: list[dict[str, Any]] = []
    for (case_name, model_name, seed_val) in sorted(by_group):
        grp = by_group[(case_name, model_name, seed_val)]
        arm_order = [a for a in score_arms if a in grp] + [a for a in sorted(grp) if a not in score_arms]
        for arm_label in arm_order:
            rec = grp[arm_label]
            srow = rec["_score_row"]
            # Level-4 speed/VRAM baseline MUST come from the same job on matching GPU & allocator.
            l4_base_name, l4_base = _pick_baseline_record(grp, arm_name=arm_label, same_job_only=True)
            is_l4_base = (l4_base_name == arm_label)
            can_pair_l4 = (
                l4_base is not None
                and not is_l4_base
                and rec.get("_same_job")
                and rec.get("gpu_name") == l4_base.get("gpu_name")
                and rec.get("allocator") == l4_base.get("allocator")
            )
            l4_rows.append({
                "case": case_name,
                "model": model_name,
                "seed": seed_val,
                "arm": arm_label,
                "baseline_arm": l4_base_name,
                "is_baseline": is_l4_base,
                "same_job": bool(rec.get("_same_job")),
                "m_copies": rec.get("m_copies"),
                "unit_len": rec.get("unit_len"),
                "passes_factored": rec.get("passes_factored"),
                "bmm_dtype": rec.get("bmm_dtype"),
                "p1_trunk_fmt": rec.get("p1_trunk_fmt"),
                "p1_diff_cache": rec.get("p1_diff_cache"),
                "gpu_name": rec.get("gpu_name"),
                "allocator": rec.get("allocator"),
                "wall_s": rec.get("wall_s"),
                "e2e_speedup": _safe_ratio(l4_base.get("wall_s"), rec.get("wall_s")) if can_pair_l4 else None,
                "trunk_s": rec.get("trunk_s"),
                "trunk_speedup": _safe_ratio(l4_base.get("trunk_s"), rec.get("trunk_s")) if can_pair_l4 else None,
                "pairformer_s": rec.get("pairformer_s"),
                "pairformer_speedup": (
                    _safe_ratio(l4_base.get("pairformer_s"), rec.get("pairformer_s")) if can_pair_l4 else None
                ),
                "project_expand_s": rec.get("project_expand_s"),
                "diffusion_s": rec.get("diffusion_s"),
                "diffusion_speedup": (
                    _safe_ratio(l4_base.get("diffusion_s"), rec.get("diffusion_s")) if can_pair_l4 else None
                ),
                "confidence_s": rec.get("confidence_s"),
                "whole_e2e_peak_allocated_gib": rec.get("whole_e2e_peak_allocated_gib"),
                "peak_alloc_ratio": (
                    _safe_ratio(rec.get("whole_e2e_peak_allocated_gib"), l4_base.get("whole_e2e_peak_allocated_gib"))
                    if can_pair_l4
                    else None
                ),
                "trunk_peak_alloc_gib": rec.get("trunk_peak_alloc_gib"),
                "diffusion_peak_alloc_gib": rec.get("diffusion_peak_alloc_gib"),
                "whole_e2e_peak_reserved_gib": rec.get("whole_e2e_peak_reserved_gib"),
            })

            # Level-3 accuracy baseline prefers same-job baseline, falling back to staged external control.
            l3_base_name, l3_base = _pick_baseline_record(grp, arm_name=arm_label, same_job_only=True)
            if l3_base is None:
                l3_base_name, l3_base = _pick_baseline_record(grp, arm_name=arm_label, same_job_only=False)
            is_l3_base = (l3_base_name == arm_label)
            tm_val = srow.get("tm_score")
            ld_val = srow.get("lddt")
            base_srow = None if l3_base is None else l3_base.get("_score_row")
            tm_delta = (
                round(float(tm_val) - float(base_srow["tm_score"]), 6)
                if (base_srow is not None and not is_l3_base and tm_val is not None and base_srow.get("tm_score") is not None)
                else None
            )
            ld_delta = (
                round(float(ld_val) - float(base_srow["lddt"]), 6)
                if (base_srow is not None and not is_l3_base and ld_val is not None and base_srow.get("lddt") is not None)
                else None
            )
            clashes = srow.get("clashes_top") if srow.get("clashes_top") is not None else srow.get("clashes")
            bonds = srow.get("bond_outliers_top") if srow.get("bond_outliers_top") is not None else srow.get("bond_outlier_pct")
            angles = srow.get("angle_outliers_top") if srow.get("angle_outliers_top") is not None else srow.get("angle_outlier_pct")
            l3_rows.append({
                "case": case_name,
                "model": model_name,
                "seed": seed_val,
                "arm": arm_label,
                "baseline_arm": l3_base_name,
                "is_baseline": is_l3_base,
                "tm_score": tm_val,
                "tm_delta": tm_delta,
                "lddt": ld_val,
                "lddt_delta": ld_delta,
                "clashes": clashes,
                "bond_outliers": bonds,
                "angle_outliers": angles,
                "geometry_status": srow.get("geometry_status"),
            })

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc: dict[str, Any] = {
        **agg,
        "gate": "gate103_score",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": models,
        "arms": score_arms,
        "cases": [c.name for c in cases],
        "seed": int(args.seed),
        "samples": int(args.samples),
        "steps": int(args.steps),
        "l4_rows": l4_rows,
        "l3_rows": l3_rows,
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate103_summary.json", doc)
    report = render_gate103_report(doc)
    (out_dir / "gate103_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (FP32 Exact + BF16 Tensor-Core)


def _make_block_circulant_problem(
    m_copies: int,
    unit_len: int,
    c_p: int,
    c_s: int,
    *,
    dtype: torch.dtype,
) -> tuple[CyclicUnitLayout, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    n_val = m_copies * unit_len
    n_pad = n_val + 3
    z_orb_init = torch.randn((m_copies, unit_len, unit_len, c_p), dtype=torch.float32) * 0.3
    s_orb_init = torch.randn((unit_len, c_s), dtype=torch.float32) * 0.3

    e1_len = unit_len // 2
    e2_len = unit_len - e1_len
    asym_list, ent_list, sym_list = [], [], []
    cid = 0
    for u in range(m_copies):
        asym_list.extend([cid] * e1_len)
        ent_list.extend([0] * e1_len)
        sym_list.extend([u] * e1_len)
        cid += 1
    for u in range(m_copies):
        asym_list.extend([cid] * e2_len)
        ent_list.extend([1] * e2_len)
        sym_list.extend([u] * e2_len)
        cid += 1
    valid_idx = torch.arange(n_val, dtype=torch.long)
    layout = build_cyclic_unit_layout(
        torch.tensor(asym_list), torch.tensor(ent_list), torch.tensor(sym_list),
        valid_idx, device=torch.device("cpu"),
    )
    assert layout is not None and layout.m == m_copies and layout.unit_len == unit_len

    pair_dense = torch.zeros((n_pad, n_pad, c_p), dtype=dtype)
    single_dense = torch.zeros((n_pad, c_s), dtype=dtype)
    expand_orbit_to_pair(z_orb_init.to(dtype), pair_dense, layout)
    expand_orbit_to_single(s_orb_init.to(dtype), single_dense, layout)
    seq_mask = torch.zeros((n_pad,), dtype=torch.float32)
    seq_mask[:n_val] = 1.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    return layout, pair_dense, single_dense, pair_mask, seq_mask, n_val


def run_stage_check() -> dict[str, Any]:
    """Verify FP32 exactness (< 1e-4), BF16 TriMul (< 5e-2 max, < 5e-3 rel RMSE), and 2-block BF16 stack calibration."""
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS

    torch.manual_seed(103)
    policy_fp32 = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    policy_bf16 = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8)
    fp32_metrics: dict[str, float] = {}
    bf16_trimul_metrics: dict[str, dict[str, float]] = {}
    bf16_stack_metrics: dict[str, dict[str, float]] = {}

    for label, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
        for m_copies, unit_len in ((2, 8), (5, 6)):
            c_p, c_s = 16, 24
            blocks = [gate102._make_random_pairformer_block(c_p, c_s), gate102._make_random_pairformer_block(c_p, c_s)]

            # 1. FP32 exactness check (bmm_dtype=torch.float32) across full 2-block Pairformer stack
            layout, pair_f32, single_f32, pair_mask, seq_mask, n_val = _make_block_circulant_problem(
                m_copies, unit_len, c_p, c_s, dtype=torch.float32,
            )
            ref_p, ref_s = trunk_gpu.pairformer_stack(
                blocks, pair_f32, single_f32, pair_mask, seq_mask, policy=policy_fp32, conventions=conv,
            )
            z_orb = project_pair_to_orbit(pair_f32, layout)
            s_orb = project_single_to_orbit(single_f32, layout)
            z_out, s_out = orbit_pairformer_stack_fast(
                blocks, z_orb, s_orb,
                policy=policy_fp32, conventions=conv, bmm_dtype=torch.float32, channel_chunk=FAST_TRIMUL_CHANNEL_CHUNK,
            )
            got_p = torch.zeros_like(pair_f32)
            got_s = torch.zeros_like(single_f32)
            expand_orbit_to_pair(z_out, got_p, layout)
            assert s_out is not None
            expand_orbit_to_single(s_out, got_s, layout)

            diff_p = float((got_p[:n_val, :n_val] - ref_p[:n_val, :n_val]).abs().max().item())
            diff_s = float((got_s[:n_val] - ref_s[:n_val]).abs().max().item())
            assert diff_p < 1e-4, f"FP32 {label} M={m_copies} pair diff too large: {diff_p}"
            assert diff_s < 1e-4, f"FP32 {label} M={m_copies} single diff too large: {diff_s}"
            fp32_metrics[f"{label}_M{m_copies}_pair_max_abs"] = round(diff_p, 8)
            fp32_metrics[f"{label}_M{m_copies}_single_max_abs"] = round(diff_s, 8)

            # 2. BF16 Tensor-Core TriMul op check (outgoing + incoming vs dense BF16 triangle_multiplication)
            pair_b16 = pair_f32.to(torch.bfloat16)
            single_b16 = single_f32.to(torch.bfloat16)
            for dir_tag, outgoing in (("out", True), ("in", False)):
                tm_w = (
                    blocks[0].pair.triangle_multiplication_outgoing
                    if outgoing
                    else blocks[0].pair.triangle_multiplication_incoming
                )
                ref_tm = pair_b16.clone()
                trunk_gpu.triangle_multiplication(
                    tm_w, ref_tm, pair_mask, outgoing=outgoing, policy=policy_bf16, conventions=conv,
                )
                z_tm = project_pair_to_orbit(pair_b16, layout)
                orbit_trimul_fft_fast(
                    tm_w, z_tm,
                    outgoing=outgoing,
                    fast_variance=conv.triangle_multiplication_fast_variance,
                    bmm_dtype=torch.bfloat16,
                    channel_chunk=FAST_TRIMUL_CHANNEL_CHUNK,
                )
                got_tm = torch.zeros_like(pair_b16)
                expand_orbit_to_pair(z_tm, got_tm, layout)
                d_tm = got_tm[:n_val, :n_val].float() - ref_tm[:n_val, :n_val].float()
                max_tm = float(d_tm.abs().max().item())
                rmse_tm = float(
                    torch.linalg.vector_norm(d_tm).item()
                    / max(1e-12, float(torch.linalg.vector_norm(ref_tm[:n_val, :n_val].float()).item()))
                )
                assert max_tm < 5e-2, f"BF16 TriMul {label} M={m_copies} {dir_tag} max_abs too large: {max_tm}"
                assert rmse_tm < 5e-3, f"BF16 TriMul {label} M={m_copies} {dir_tag} rel_rmse too large: {rmse_tm}"
                bf16_trimul_metrics[f"{label}_M{m_copies}_{dir_tag}"] = {
                    "max_abs": round(max_tm, 6),
                    "rel_rmse": round(rmse_tm, 6),
                }

            # 3. Full 2-block BF16 stack calibrated against dense BF16's own FP32 rounding floor
            # (Dense BF16 vs Dense FP32 itself carries ~1.2%-1.5% rel RMSE over 2 unscaled random blocks.)
            ref_pb, ref_sb = trunk_gpu.pairformer_stack(
                blocks, pair_b16, single_b16, pair_mask, seq_mask, policy=policy_bf16, conventions=conv,
            )
            z_orb_b = project_pair_to_orbit(pair_b16, layout)
            s_orb_b = project_single_to_orbit(single_b16, layout)
            z_out_b, s_out_b = orbit_pairformer_stack_fast(
                blocks, z_orb_b, s_orb_b,
                policy=policy_bf16, conventions=conv, bmm_dtype=None, channel_chunk=FAST_TRIMUL_CHANNEL_CHUNK,
            )
            got_pb = torch.zeros_like(pair_b16)
            got_sb = torch.zeros_like(single_b16)
            expand_orbit_to_pair(z_out_b, got_pb, layout)
            assert s_out_b is not None
            expand_orbit_to_single(s_out_b, got_sb, layout)

            ref_pf_norm = max(1e-12, float(torch.linalg.vector_norm(ref_p[:n_val, :n_val]).item()))
            ref_sf_norm = max(1e-12, float(torch.linalg.vector_norm(ref_s[:n_val]).item()))
            ctrl_p_rmse = float(torch.linalg.vector_norm(ref_pb[:n_val, :n_val].float() - ref_p[:n_val, :n_val]).item()) / ref_pf_norm
            orb_p_rmse = float(torch.linalg.vector_norm(got_pb[:n_val, :n_val].float() - ref_p[:n_val, :n_val]).item()) / ref_pf_norm
            ctrl_s_rmse = float(torch.linalg.vector_norm(ref_sb[:n_val].float() - ref_s[:n_val]).item()) / ref_sf_norm
            orb_s_rmse = float(torch.linalg.vector_norm(got_sb[:n_val].float() - ref_s[:n_val]).item()) / ref_sf_norm
            p_ratio = orb_p_rmse / max(1e-12, ctrl_p_rmse)
            s_ratio = orb_s_rmse / max(1e-12, ctrl_s_rmse)

            dp_b = got_pb[:n_val, :n_val].float() - ref_pb[:n_val, :n_val].float()
            ds_b = got_sb[:n_val].float() - ref_sb[:n_val].float()
            max_pb = float(dp_b.abs().max().item())
            max_sb = float(ds_b.abs().max().item())
            rmse_pb = float(torch.linalg.vector_norm(dp_b).item() / max(1e-12, float(torch.linalg.vector_norm(ref_pb[:n_val, :n_val].float()).item())))
            rmse_sb = float(torch.linalg.vector_norm(ds_b).item() / max(1e-12, float(torch.linalg.vector_norm(ref_sb[:n_val].float()).item())))

            assert ctrl_p_rmse > 0.0 and ctrl_s_rmse > 0.0
            assert p_ratio <= 1.25, f"BF16 stack {label} M={m_copies} pair error exceeds 1.25x dense BF16 floor: {p_ratio:.3f}x"
            assert s_ratio <= 1.25, f"BF16 stack {label} M={m_copies} single error exceeds 1.25x dense BF16 floor: {s_ratio:.3f}x"
            bf16_stack_metrics[f"{label}_M{m_copies}"] = {
                "pair_vs_fp32_rel_rmse": round(orb_p_rmse, 6),
                "dense_bf16_pair_vs_fp32_rel_rmse": round(ctrl_p_rmse, 6),
                "pair_bf16_floor_ratio": round(p_ratio, 4),
                "single_vs_fp32_rel_rmse": round(orb_s_rmse, 6),
                "dense_bf16_single_vs_fp32_rel_rmse": round(ctrl_s_rmse, 6),
                "single_bf16_floor_ratio": round(s_ratio, 4),
                "pair_vs_dense_bf16_max_abs": round(max_pb, 6),
                "pair_vs_dense_bf16_rel_rmse": round(rmse_pb, 6),
                "single_vs_dense_bf16_max_abs": round(max_sb, 6),
                "single_vs_dense_bf16_rel_rmse": round(rmse_sb, 6),
            }

    res = {
        "status": "PASS",
        "fp32_exact_max_abs_diff": fp32_metrics,
        "bf16_trimul_vs_dense_bf16": bf16_trimul_metrics,
        "bf16_stack_calibrated_vs_fp32_floor": bf16_stack_metrics,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 103: Level-4 Paired E2E Speed, Peak VRAM, and Accuracy Benchmark for Symmetry-Factored Pairformer",
    )
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=Path(DEFAULT_CTRL_FOLDS_DIR))
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--bmm-dtype", default="bf16", choices=("bf16", "fp32", "auto"))
    p.add_argument("--channel-chunk", type=int, default=FAST_TRIMUL_CHANNEL_CHUNK)
    p.add_argument("--p1-trunk-fmt", default=None)
    p.add_argument("--p1-diff-cache", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", default=DEFAULT_USALIGN_BIN)
    p.add_argument("--monlib", type=Path, default=Path(DEFAULT_MONLIB_DIR))
    p.add_argument("--dockq-bin", default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=4)
    p.add_argument("--score-workers", type=int, default=4)
    # Worker-only args
    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-cell-dir", default=None)
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--recycles", type=int, default=10)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.stage == "worker_l4":
        return _run_worker_l4(args)
    if args.out is None:
        raise ValueError("--out is required")
    if args.stage == "bench_l4":
        run_stage_bench_l4(args)
    elif args.stage == "score_l3":
        run_stage_score_l3(args)
    elif args.stage == "bench_and_score":
        run_stage_bench_l4(args)
        run_stage_score_l3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
