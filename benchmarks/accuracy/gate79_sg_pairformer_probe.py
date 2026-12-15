"""Gate 79 (Decision 14a): Pre-LN Spherical-Gauge Tangent-Space Pairformer (SG-Pairformer)
vs. Compensated-Integration Kahan Split-State Falsification Probe.

Standalone falsification harness strictly outside ``src/`` comparing four head-to-head arms on
AlphaFold 3 (48 blocks, 11 passes) and Boltz-2 (64 blocks, 4 passes) across ``2k_30gd`` and
``n2624_9h1g`` (``9H1G``):

  1. ``ctrl_bf16``: Exact BF16 persistent pair state and exact BF16 compute.
  2. ``c4_sg_pairformer_4b4b``: Causal lagged-axis Pre-LN spherical-gauge coordinates
     ``(zbar, r, cos_t)`` in FP16 on GPU + pair-local 4-bit tangent ``v_hi`` on GPU + 4-bit Host
     tangent carry ``e_v`` (ZERO ``diag_1d`` excision, ZERO ``16x16`` tile leakage), GPU-only
     direct forward read (ZERO ``e_v`` read before ``f_t``), pure-bulk ``NVFP4 TriMul`` +
     ``FP8 E4M3 QKVP TriAttn``.
  3. ``c1a_kahan_sublayer``: Causal lagged 256-byte channel mean ``mu_t`` peeling +
     ``de0_i4_t16_c1`` (4-bit GPU ``Z_hi`` + 4-bit Host carry ``e_t`` + exact BF16 ``diag_1d``),
     GPU-only direct forward read ``mu_stored + Z_hi``, epilogue Kahan integration, pure-bulk
     ``NVFP4 TriMul`` + ``FP8 E4M3 QKVP TriAttn``.
  4. ``c1b_kahan_block_cpu``: Same lagged-mean ``Z_hi`` direct GPU read + pure-bulk ``NVFP4`` /
     ``FP8`` compute; sublayers ``TriMulOut``, ``TriMulIn``, ``TriAttnStart`` accumulate 100% of
     quantized rounding residuals D2H-only into CPU ``C_host`` (ZERO H2D during those sublayers),
     flushing ``C_host`` H2D once per block right before ``TriAttnEnd``.

Stages:
  - ``--stage check``: Pure-CPU verification of polar identity, 4-bit SNR boost vs uncentered
    4-bit and MXFP8, 20-step conservation vs 4b+0b drift, and FP8 QKVP attention parity.
  - ``--stage dry``: ``check`` plus trunk hook call-count/restoration and verdict rule checks.
  - ``--stage telemetry``: 1-pass (or ``--recycles``) ``ctrl_bf16`` geometry profile recording
    per-block ``gamma``, ``eta_t``, ``delta_theta_t``, ``r_diag_to_off_ratio``, and 4-bit RMSEs.
  - ``--stage fold``: Isolated subprocess Level-3 E2E folds (``samples=5, steps=200, seed=1``).
  - ``--stage score``: 0-GPU BioIR/USalign/CCP4 MonLib + DockQ v2 scoring and GO/FALLBACK/KILL
    verdict.

Part of this harness emulates low-bit compute and split-state storage numerically on a resident
pair buffer to falsify Level-1/Level-3 accuracy and covalent geometry before touching ``src/``.
It makes no Level-4 GPU VRAM or wall-time claims.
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
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as gate71  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _patched_attrs,
    _query_gpu_stats,
    quant_mxfp8,
    quant_nvfp4,
)
from benchmarks.kernels import gate75_de0_pair_offload_trial as gate75  # noqa: E402
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels._cute_common import check_cute_device, is_cute_dsl_available  # noqa: E402
from src.kernels.flash_attention import reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.fused_transition import fused_transition  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.constants import INPLACE_TRANSITION_BLOCK_I, INPLACE_TRANSITION_BLOCK_M  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.ops.weights import TransitionWeights, TriangleAttentionWeights  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.host_grid import HostTensor  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants & Arms

GIB = gate70.GIB
MAIN_TRUNK_MIN_BLOCKS = 16
DEFAULT_CASES: tuple[str, ...] = ("2k_30gd", "n2624_9h1g")
DEFAULT_ARMS: tuple[str, ...] = (
    "ctrl_bf16",
    "c4_sg_pairformer_4b4b",
    "c1a_kahan_sublayer",
    "c1b_kahan_block_cpu",
)
VALID_STAGES: tuple[str, ...] = ("check", "dry", "telemetry", "fold", "score")

INT4_QMAX = 7.0
INT4_BIAS = 8
FP16_MAX = 65504.0
SCALE_FLOOR = 1e-7
SG_R_FLOOR = 1e-8
SG_SIN_FLOOR = 1e-6
SG_DEFAULT_GROUP_SIZE = 16
DEFAULT_BOLTZ2_9H1G_BOND_CAP = 80


class _StopAfterPairformer(Exception):
    """Raised cleanly after the requested main Pairformer pass finishes during telemetry."""


@dataclass(frozen=True)
class Gate79Arm:
    name: str
    family: str  # "control" | "sg_pairformer" | "kahan_sublayer" | "kahan_block_cpu"
    use_lowbit_compute: bool = False
    use_diag_1d: bool = False
    bits_v: int = 4
    v_group_size: int = SG_DEFAULT_GROUP_SIZE


GATE79_ARMS: tuple[Gate79Arm, ...] = (
    Gate79Arm("ctrl_bf16", family="control", use_lowbit_compute=False, use_diag_1d=False),
    Gate79Arm(
        "c4_sg_pairformer_4b4b",
        family="sg_pairformer",
        use_lowbit_compute=True,
        use_diag_1d=False,
        bits_v=4,
        v_group_size=SG_DEFAULT_GROUP_SIZE,
    ),
    Gate79Arm(
        "c1a_kahan_sublayer",
        family="kahan_sublayer",
        use_lowbit_compute=True,
        use_diag_1d=True,
    ),
    Gate79Arm(
        "c1b_kahan_block_cpu",
        family="kahan_block_cpu",
        use_lowbit_compute=True,
        use_diag_1d=True,
    ),
)
GATE79_ARM_MAP: dict[str, Gate79Arm] = {a.name: a for a in GATE79_ARMS}


def _validate_models(models: Sequence[str]) -> list[str]:
    out = [str(m) for m in models]
    if not out:
        raise ValueError(f"--models must specify at least one of {SUPPORTED_MODELS}")
    bad = [m for m in out if m not in SUPPORTED_MODELS]
    if bad:
        raise ValueError(f"unsupported model(s) {bad}; Gate 79 supports ONLY {SUPPORTED_MODELS}")
    return out


def _validate_arms(arms: Sequence[str]) -> list[str]:
    out = [str(a) for a in arms]
    if not out:
        raise ValueError(f"--arms must specify at least one of {tuple(GATE79_ARM_MAP)}")
    bad = [a for a in out if a not in GATE79_ARM_MAP]
    if bad:
        raise ValueError(f"unsupported arm(s) {bad}; expected subset of {tuple(GATE79_ARM_MAP)}")
    return out


def _dir_arm_label(arm_name: str) -> str:
    """Map ``ctrl_bf16`` to ``control_bf16`` on disk so ``resfold_benchmark`` pairs deltas cleanly."""
    return "control_bf16" if arm_name in ("ctrl_bf16", "control_bf16") else arm_name


def _mask_to_bool(mask: torch.Tensor | None, shape: tuple[int, ...], device: torch.device) -> torch.Tensor | None:
    if mask is None:
        return None
    m = mask.to(device=device)
    mb = m if m.dtype == torch.bool else (m > 0.5)
    if tuple(mb.shape) != tuple(shape):
        mb = mb.expand(shape)
    return mb


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ------------------------------------------------------------------ Spherical-Gauge Math & Polar Identity


def _effective_group_size(c: int, group_size: int) -> int:
    if c <= 0:
        raise ValueError(f"channels must be positive, got {c}")
    if group_size <= 0 or group_size >= c or (c % group_size) != 0:
        return c
    return int(group_size)


def _pack_pair_local_sym(
    x: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = SG_DEFAULT_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pair-local symmetric ``bits``-bit quantizer along the last axis with FP16 per-group scales.

    Operates strictly per pair (ZERO spatial tile coupling, ZERO ``diag_1d``). When ``bits == 4``
    and ``C % 2 == 0``, packs signed ``[-7, 7] + 8`` nibbles into ``uint8 [..., C // 2]``.
    Returns ``(q_packed, scale_fp16, rec_fp32)``.
    """
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    c = int(x.shape[-1])
    lead = x.shape[:-1]
    eff_g = _effective_group_size(c, group_size)
    qmax = float((1 << (bits - 1)) - 1)
    bias = 1 << (bits - 1)

    xf = x.float()
    grp = xf.unflatten(-1, (c // eff_g, eff_g))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    s_f16 = (amax / qmax).clamp(max=FP16_MAX).to(torch.float16)
    s = s_f16.float()
    active = s > SCALE_FLOOR
    safe_s = torch.where(active, s, torch.ones_like(s))
    q = torch.where(active, torch.round((grp / safe_s).clamp(-qmax, qmax)), torch.zeros_like(grp))
    rec = (q * s).flatten(-2)

    q_flat = q.flatten(-2).to(torch.int32)
    if bits == 4 and (c % 2) == 0:
        q_u4 = (q_flat + bias).view(*lead, c // 2, 2)
        q_packed = (q_u4[..., 0] | (q_u4[..., 1] << 4)).to(torch.uint8).contiguous()
    else:
        q_packed = q_flat.to(torch.int8).contiguous()
    return q_packed, s_f16.squeeze(-1).contiguous(), rec


def _unpack_pair_local_sym(
    q_packed: torch.Tensor,
    scale_fp16: torch.Tensor,
    *,
    channels: int,
    bits: int = 4,
    group_size: int = SG_DEFAULT_GROUP_SIZE,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Decode pair-local symmetric ``bits``-bit tensor back to float32 ``[..., channels]``."""
    target_dev = q_packed.device if device is None else device
    qp = q_packed.to(device=target_dev, non_blocking=(target_dev.type == "cuda"))
    sf = scale_fp16.to(device=target_dev, non_blocking=(target_dev.type == "cuda")).float()
    eff_g = _effective_group_size(channels, group_size)
    lead = qp.shape[:-1]
    if bits == 4 and (channels % 2) == 0 and qp.dtype == torch.uint8:
        bias = 1 << (bits - 1)
        pi = qp.to(torch.int32)
        q_f = torch.stack(((pi & 0x0F) - bias, ((pi >> 4) & 0x0F) - bias), dim=-1).view(*lead, channels).float()
    else:
        q_f = qp.float()
    return (q_f.unflatten(-1, (channels // eff_g, eff_g)) * sf.unsqueeze(-1)).flatten(-2)


@torch.no_grad()
def compute_cone_axis(
    z: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
    *,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Compute unit-RMS zero-mean global cone axis ``mu_hat [C]`` (FP32) over valid pairs.

    ``mu = mean_{valid (i, j)} (z_ij - zbar_ij * 1)`` followed by ``mu_hat = mu / max(rms(mu), 1e-8)``,
    satisfying ``mean(mu_hat) == 0`` and ``rms(mu_hat) == 1`` whenever ``rms(mu) >= 1e-8``.
    """
    if z.ndim < 2:
        raise ValueError(f"z must have at least 2 dims [..., C], got {tuple(z.shape)}")
    c = int(z.shape[-1])
    dev = z.device
    pm = _mask_to_bool(pair_mask, z.shape[:-1], dev)

    acc = torch.zeros((c,), device=dev, dtype=torch.float64)
    total_valid_t = torch.zeros((), device=dev, dtype=torch.float64)
    if z.ndim == 3 and z.shape[0] > chunk_rows:
        n = int(z.shape[0])
        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            sub = z[r0:r1].float()
            zc = sub - sub.mean(dim=-1, keepdim=True)
            if pm is not None:
                ms = pm[r0:r1]
                zc = torch.where(ms.unsqueeze(-1), zc, torch.zeros_like(zc))
                total_valid_t = total_valid_t + ms.sum(dtype=torch.float64)
            else:
                total_valid_t = total_valid_t + float(zc.shape[0] * zc.shape[1])
            acc = acc + zc.sum(dim=(0, 1), dtype=torch.float64)
            del sub, zc
    else:
        zf = z.float().reshape(-1, c)
        zc = zf - zf.mean(dim=-1, keepdim=True)
        if pm is not None:
            mf = pm.reshape(-1)
            zc = torch.where(mf.unsqueeze(-1), zc, torch.zeros_like(zc))
            total_valid_t = mf.sum(dtype=torch.float64)
        else:
            total_valid_t = torch.tensor(float(zc.shape[0]), device=dev, dtype=torch.float64)
        acc = zc.sum(dim=0, dtype=torch.float64)

    has_valid = total_valid_t > 0.0
    mu = torch.where(
        has_valid,
        (acc / total_valid_t.clamp_min(1.0)).float(),
        torch.zeros((c,), device=dev, dtype=torch.float32),
    )
    mu = mu - mu.mean()
    rms = mu.square().mean().sqrt().clamp_min(SG_R_FLOOR)
    return (mu / rms).float()


def _alloc_host_or_device(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    carry_on_host: bool,
    pin_host: bool,
    device: torch.device,
) -> tuple[torch.Tensor, HostTensor | None]:
    if not carry_on_host:
        return torch.empty(shape, device=device, dtype=dtype), None
    numel = math.prod(shape)
    if pin_host and device.type == "cuda":
        ht = HostTensor(numel, dtype, pin=True)
        assert ht.data is not None
        return ht.data.view(shape), ht
    return torch.empty(shape, device="cpu", dtype=dtype), None


def close_sg_state(state: Mapping[str, Any] | None) -> None:
    """Release any pinned ``HostTensor`` allocations attached to an ``SG-Pairformer`` state dict."""
    if not state:
        return
    for ht in state.get("_host_tensors") or ():
        ht.close()


@torch.no_grad()
def sg_encode_pair(
    z: torch.Tensor,
    mu_hat: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
    *,
    quantize_v: bool = True,
    bits_v: int = 4,
    group_size: int = SG_DEFAULT_GROUP_SIZE,
    chunk_rows: int = 256,
    carry_on_host: bool = True,
    pin_host: bool = False,
    out_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact orthogonal polar / spherical-gauge encoder for ``Z [..., C]``.

    For every valid pair ``(i, j)``:
      ``zbar = mean_c(z_ij)``, ``zc = z_ij - zbar``, ``r = sqrt(mean_c(zc^2))``,
      ``u = zc / max(r, 1e-8)`` (0 where ``r < 1e-8``),
      ``cos_t = clamp(mean_c(u * mu_hat), -1, 1)``, ``sin_t = sqrt(max(1 - cos_t^2, 0))``,
      ``v_raw = (u - cos_t * mu_hat) / sin_t`` (0 where ``sin_t < 1e-6``).

    When ``quantize_v=True``:
      - ``(zbar, r, cos_t)`` are stored in FP16 on ``z.device`` (ZERO ``diag_1d`` excision!).
      - ``v_hi`` is pair-local ``bits_v``-bit symmetric INT4 (``[-7, 7]`` per ``group_size`` ch)
        on ``z.device``.
      - ``e_v = quant_i4(v_raw - v_hi)`` is stored as 4-bit Host carry (pinned ``HostTensor``
        on CUDA when ``pin_host=True``, CPU tensor otherwise).
    When ``quantize_v=False``:
      - ``(zbar, r, cos_t, v_hi)`` are exact FP32 with ``e_v = None`` for exact algebraic checks.
    When ``out_state`` is provided, existing GPU and pinned Host buffers are overwritten in place
    with zero reallocations or ``cudaHostAlloc``/``cudaFreeHost`` churn.
    """
    if z.ndim < 2:
        raise ValueError(f"z must have at least 2 dims [..., C], got {tuple(z.shape)}")
    c = int(z.shape[-1])
    lead = tuple(int(s) for s in z.shape[:-1])
    dev = z.device
    mh = mu_hat.to(device=dev, dtype=torch.float32).reshape(c)
    pm = _mask_to_bool(pair_mask, lead, dev)
    eff_g = _effective_group_size(c, group_size)
    n_groups = c // eff_g

    gauge_dtype = torch.float16 if quantize_v else torch.float32
    shape_tuple = tuple(int(s) for s in z.shape)
    if out_state is not None:
        if (
            tuple(out_state["shape"]) != shape_tuple
            or bool(out_state["quantize_v"]) != bool(quantize_v)
            or int(out_state["bits_v"]) != int(bits_v)
            or int(out_state["group_size"]) != int(eff_g)
        ):
            raise ValueError("out_state shape/quantization layout does not match sg_encode_pair call")
        zbar_out = out_state["zbar"]
        r_out = out_state["r"]
        cos_out = out_state["cos_t"]
        host_tensors = list(out_state.get("_host_tensors") or ())
        if quantize_v:
            v_hi_q = out_state["v_hi"]["q"]
            v_hi_s = out_state["v_hi"]["s"]
            e_v_q = out_state["e_v"]["q"]
            e_v_s = out_state["e_v"]["s"]
            v_hi_exact: torch.Tensor | None = None
        else:
            v_hi_q = v_hi_s = e_v_q = e_v_s = None
            v_hi_exact = out_state["v_hi"]
    else:
        zbar_out = torch.zeros(lead, device=dev, dtype=gauge_dtype)
        r_out = torch.zeros(lead, device=dev, dtype=gauge_dtype)
        cos_out = torch.zeros(lead, device=dev, dtype=gauge_dtype)

        host_tensors = []
        if quantize_v:
            q_last = (c // 2) if (bits_v == 4 and (c % 2) == 0) else c
            q_dtype = torch.uint8 if (bits_v == 4 and (c % 2) == 0) else torch.int8
            v_hi_q = torch.zeros((*lead, q_last), device=dev, dtype=q_dtype)
            v_hi_s = torch.zeros((*lead, n_groups), device=dev, dtype=torch.float16)
            e_v_q, ht_q = _alloc_host_or_device(
                (*lead, q_last), q_dtype, carry_on_host=carry_on_host, pin_host=pin_host, device=dev
            )
            e_v_s, ht_s = _alloc_host_or_device(
                (*lead, n_groups), torch.float16, carry_on_host=carry_on_host, pin_host=pin_host, device=dev
            )
            if ht_q is not None:
                host_tensors.append(ht_q)
            if ht_s is not None:
                host_tensors.append(ht_s)
            v_hi_exact = None
        else:
            v_hi_q = v_hi_s = e_v_q = e_v_s = None
            v_hi_exact = torch.zeros((*lead, c), device=dev, dtype=torch.float32)

    sin2_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
    cos_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
    snr_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
    valid_cnt_t = torch.zeros((), device=dev, dtype=torch.float64)

    def _encode_slice(
        z_slc: torch.Tensor,
        pm_slc: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        zf = z_slc.float()
        zb = zf.mean(dim=-1)
        zc = zf - zb.unsqueeze(-1)
        r = zc.square().mean(dim=-1).sqrt()
        r_ok = r >= SG_R_FLOOR
        u = torch.where(r_ok.unsqueeze(-1), zc / r.clamp_min(SG_R_FLOOR).unsqueeze(-1), torch.zeros_like(zc))
        ct = (u * mh).mean(dim=-1).clamp(-1.0, 1.0)
        ct = torch.where(r_ok, ct, torch.zeros_like(ct))
        v_perp = u - ct.unsqueeze(-1) * mh
        # One re-orthogonalization pass prevents FP32 cancellation when sin_t is tiny.
        v_perp = v_perp - (v_perp * mh).mean(dim=-1, keepdim=True) * mh
        v_perp = v_perp - v_perp.mean(dim=-1, keepdim=True)
        st = v_perp.square().mean(dim=-1).sqrt()
        st_ok = r_ok & (st >= SG_SIN_FLOOR)
        v_raw = torch.where(
            st_ok.unsqueeze(-1),
            v_perp / st.clamp_min(SG_SIN_FLOOR).unsqueeze(-1),
            torch.zeros_like(u),
        )
        inv_st = 1.0 / st.clamp_min(0.05)
        if pm_slc is not None:
            zeros2d = torch.zeros_like(zb)
            zb = torch.where(pm_slc, zb, zeros2d)
            r = torch.where(pm_slc, r, zeros2d)
            ct = torch.where(pm_slc, ct, zeros2d)
            st = torch.where(pm_slc, st, zeros2d)
            v_raw = torch.where(pm_slc.unsqueeze(-1), v_raw, torch.zeros_like(v_raw))
            s2 = (st * st).sum(dtype=torch.float64)
            cs = ct.sum(dtype=torch.float64)
            sn = torch.where(pm_slc, inv_st, zeros2d).sum(dtype=torch.float64)
            vc = pm_slc.sum(dtype=torch.float64)
        else:
            s2 = (st * st).sum(dtype=torch.float64)
            cs = ct.sum(dtype=torch.float64)
            sn = inv_st.sum(dtype=torch.float64)
            vc = torch.tensor(float(st.numel()), device=dev, dtype=torch.float64)
        return zb, r, ct, v_raw, s2, cs, sn, vc

    if z.ndim == 3 and z.shape[0] > chunk_rows:
        n = int(z.shape[0])
        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            pm_s = pm[r0:r1] if pm is not None else None
            zb, r, ct, v_raw, s2, cs, sn, vc = _encode_slice(z[r0:r1], pm_s)
            sin2_sum_t = sin2_sum_t + s2
            cos_sum_t = cos_sum_t + cs
            snr_sum_t = snr_sum_t + sn
            valid_cnt_t = valid_cnt_t + vc
            if quantize_v:
                zbar_out[r0:r1].copy_(zb.clamp(-FP16_MAX, FP16_MAX).to(torch.float16))
                r_out[r0:r1].copy_(r.clamp(0.0, FP16_MAX).to(torch.float16))
                cos_out[r0:r1].copy_(ct.clamp(-1.0, 1.0).to(torch.float16))
                qh, sh, vh_rec = _pack_pair_local_sym(v_raw, bits=bits_v, group_size=eff_g)
                qe, se, _ = _pack_pair_local_sym(v_raw - vh_rec, bits=bits_v, group_size=eff_g)
                assert v_hi_q is not None and v_hi_s is not None and e_v_q is not None and e_v_s is not None
                v_hi_q[r0:r1].copy_(qh)
                v_hi_s[r0:r1].copy_(sh)
                e_v_q[r0:r1].copy_(qe, non_blocking=(dev.type == "cuda" and pin_host))
                e_v_s[r0:r1].copy_(se, non_blocking=(dev.type == "cuda" and pin_host))
                del qh, sh, vh_rec, qe, se
            else:
                assert v_hi_exact is not None
                zbar_out[r0:r1].copy_(zb)
                r_out[r0:r1].copy_(r)
                cos_out[r0:r1].copy_(ct)
                v_hi_exact[r0:r1].copy_(v_raw)
            del zb, r, ct, v_raw
    else:
        zb, r, ct, v_raw, s2, cs, sn, vc = _encode_slice(z, pm)
        sin2_sum_t = s2
        cos_sum_t = cs
        snr_sum_t = sn
        valid_cnt_t = vc
        if quantize_v:
            zbar_out.copy_(zb.clamp(-FP16_MAX, FP16_MAX).to(torch.float16))
            r_out.copy_(r.clamp(0.0, FP16_MAX).to(torch.float16))
            cos_out.copy_(ct.clamp(-1.0, 1.0).to(torch.float16))
            qh, sh, vh_rec = _pack_pair_local_sym(v_raw, bits=bits_v, group_size=eff_g)
            qe, se, _ = _pack_pair_local_sym(v_raw - vh_rec, bits=bits_v, group_size=eff_g)
            assert v_hi_q is not None and v_hi_s is not None and e_v_q is not None and e_v_s is not None
            v_hi_q.copy_(qh)
            v_hi_s.copy_(sh)
            e_v_q.copy_(qe, non_blocking=(dev.type == "cuda" and pin_host))
            e_v_s.copy_(se, non_blocking=(dev.type == "cuda" and pin_host))
        else:
            assert v_hi_exact is not None
            zbar_out.copy_(zb)
            r_out.copy_(r)
            cos_out.copy_(ct)
            v_hi_exact.copy_(v_raw)

    sin2_val, cos_val, snr_val, valid_val = torch.stack((sin2_sum_t, cos_sum_t, snr_sum_t, valid_cnt_t)).cpu().tolist()
    denom = max(float(valid_val), 1.0)
    if out_state is not None:
        out_state["mu_hat"] = mh
        out_state["eta_t"] = float(sin2_val / denom)
        out_state["cos_theta_mean"] = float(cos_val / denom)
        out_state["snr_boost"] = float(snr_val / denom)
        return out_state
    return {
        "zbar": zbar_out,
        "r": r_out,
        "cos_t": cos_out,
        "v_hi": {"q": v_hi_q, "s": v_hi_s} if quantize_v else v_hi_exact,
        "e_v": {"q": e_v_q, "s": e_v_s} if quantize_v else None,
        "mu_hat": mh,
        "quantize_v": bool(quantize_v),
        "bits_v": int(bits_v),
        "group_size": int(eff_g),
        "channels": c,
        "shape": shape_tuple,
        "eta_t": float(sin2_val / denom),
        "cos_theta_mean": float(cos_val / denom),
        "snr_boost": float(snr_val / denom),
        "_host_tensors": host_tensors,
    }


def _decode_sg_v_slice(
    state: Mapping[str, Any],
    *,
    include_carry: bool,
    row_slice: slice | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    c = int(state["channels"])
    bits_v = int(state["bits_v"])
    group_size = int(state["group_size"])
    target_dev = state["zbar"].device if device is None else device
    if not state["quantize_v"]:
        v_raw = state["v_hi"]
        v_slc = v_raw[row_slice] if row_slice is not None else v_raw
        return v_slc.to(device=target_dev, dtype=torch.float32)

    vh = state["v_hi"]
    qh = vh["q"][row_slice] if row_slice is not None else vh["q"]
    sh = vh["s"][row_slice] if row_slice is not None else vh["s"]
    v = _unpack_pair_local_sym(qh, sh, channels=c, bits=bits_v, group_size=group_size, device=target_dev)
    if include_carry and state.get("e_v") is not None:
        ev = state["e_v"]
        qe = ev["q"][row_slice] if row_slice is not None else ev["q"]
        se = ev["s"][row_slice] if row_slice is not None else ev["s"]
        v = v + _unpack_pair_local_sym(qe, se, channels=c, bits=bits_v, group_size=group_size, device=target_dev)
    return v


@torch.no_grad()
def sg_reconstruct_pair(
    state: Mapping[str, Any],
    *,
    include_carry: bool,
    out_dtype: torch.dtype | None = None,
    pair_mask: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Reconstruct ``zbar + r * (cos_t * mu_hat + sin_t * (v_hi + (e_v if include_carry else 0)))``."""
    zbar = state["zbar"]
    r = state["r"]
    cos_t = state["cos_t"]
    mu_hat = state["mu_hat"].float()
    dev = zbar.device
    shape = tuple(int(s) for s in state["shape"])
    dtype = (torch.bfloat16 if state["quantize_v"] else torch.float32) if out_dtype is None else out_dtype
    dst = torch.empty(shape, device=dev, dtype=dtype) if out is None else out
    pm = _mask_to_bool(pair_mask, shape[:-1], dev)

    def _rec_slice(slc: slice | None) -> torch.Tensor:
        zb = (zbar[slc] if slc is not None else zbar).float()
        rf = (r[slc] if slc is not None else r).float()
        ct = (cos_t[slc] if slc is not None else cos_t).float().clamp(-1.0, 1.0)
        st = (1.0 - ct * ct).clamp_min(0.0).sqrt()
        v = _decode_sg_v_slice(state, include_carry=include_carry, row_slice=slc, device=dev)
        rec = zb.unsqueeze(-1) + rf.unsqueeze(-1) * (ct.unsqueeze(-1) * mu_hat + st.unsqueeze(-1) * v)
        if pm is not None:
            pm_s = pm[slc] if slc is not None else pm
            rec = torch.where(pm_s.unsqueeze(-1), rec, torch.zeros_like(rec))
        return rec.to(dtype)

    if len(shape) == 3 and shape[0] > chunk_rows:
        n = shape[0]
        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            dst[r0:r1].copy_(_rec_slice(slice(r0, r1)))
    else:
        dst.copy_(_rec_slice(None))
    return dst


@torch.no_grad()
def sg_ln_linear_polar(
    state: Mapping[str, Any],
    ln_scale: torch.Tensor | None,
    ln_offset: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    eps: float = kconst.LAYER_NORM_EPS,
    include_carry: bool = False,
) -> torch.Tensor:
    """Exact LayerNorm-free spherical-gauge linear operator identity.

    Pre-folds ``W_gamma = ln_scale[:, None] * weight``, ``b_eff = ln_offset @ weight (+ bias)``,
    and ``w_mu = mu_hat @ W_gamma`` so every Pre-LN trunk projection evaluates directly in polar
    coordinates without materializing ``LayerNorm(Z)``:

      ``out = (r / sqrt(r^2 + eps)) * (cos_t * w_mu + sin_t * (v @ W_gamma)) + b_eff``.
    """
    dev = state["r"].device
    c = int(state["channels"])
    w_f = weight.to(device=dev, dtype=torch.float32)
    if w_f.ndim != 2 or w_f.shape[0] != c:
        raise ValueError(f"weight must have shape [{c}, C_out], got {tuple(w_f.shape)}")
    scale_f = (
        torch.ones((c,), device=dev, dtype=torch.float32)
        if ln_scale is None
        else ln_scale.to(device=dev, dtype=torch.float32)
    )
    offset_f = (
        torch.zeros((c,), device=dev, dtype=torch.float32)
        if ln_offset is None
        else ln_offset.to(device=dev, dtype=torch.float32)
    )
    w_gamma = scale_f[:, None] * w_f
    b_eff = offset_f @ w_f
    if bias is not None:
        b_eff = b_eff + bias.to(device=dev, dtype=torch.float32)
    w_mu = state["mu_hat"].to(device=dev, dtype=torch.float32) @ w_gamma

    r = state["r"].float()
    cos_t = state["cos_t"].float().clamp(-1.0, 1.0)
    sin_t = (1.0 - cos_t * cos_t).clamp_min(0.0).sqrt()
    r_scale = r * torch.rsqrt(r * r + float(eps))
    v = _decode_sg_v_slice(state, include_carry=include_carry, device=dev)
    v_proj = torch.matmul(v, w_gamma)
    return r_scale.unsqueeze(-1) * (cos_t.unsqueeze(-1) * w_mu + sin_t.unsqueeze(-1) * v_proj) + b_eff


@torch.no_grad()
def compute_delta_theta_mean(
    z_before: torch.Tensor,
    delta: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
    *,
    chunk_rows: int = 256,
) -> float:
    """Compute mean spherical rotation angle ``E_{valid}[||delta_perp||_RMS / r]`` (radians)."""
    dev = z_before.device
    pm = _mask_to_bool(pair_mask, z_before.shape[:-1], dev)
    angle_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
    cnt_t = torch.zeros((), device=dev, dtype=torch.float64)

    def _slice_angle(
        zb_s: torch.Tensor, d_s: torch.Tensor, pm_s: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zc = zb_s.float()
        zc = zc - zc.mean(dim=-1, keepdim=True)
        r = zc.square().mean(dim=-1).sqrt()
        r_ok = r >= 1e-6
        if pm_s is not None:
            r_ok = r_ok & pm_s
        r_safe = r.clamp_min(1e-6)
        u = torch.where(r_ok.unsqueeze(-1), zc / r_safe.unsqueeze(-1), torch.zeros_like(zc))
        dc = d_s.float()
        dc = dc - dc.mean(dim=-1, keepdim=True)
        alpha = (dc * u).mean(dim=-1, keepdim=True)
        d_perp = dc - alpha * u
        ang = d_perp.square().mean(dim=-1).sqrt() / r_safe
        ang_valid = torch.where(r_ok, ang, torch.zeros_like(ang))
        return ang_valid.sum(dtype=torch.float64), r_ok.sum(dtype=torch.float64)

    if z_before.ndim == 3 and z_before.shape[0] > chunk_rows:
        n = int(z_before.shape[0])
        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            pm_s = pm[r0:r1] if pm is not None else None
            a_s, c_s = _slice_angle(z_before[r0:r1], delta[r0:r1], pm_s)
            angle_sum_t = angle_sum_t + a_s
            cnt_t = cnt_t + c_s
    else:
        angle_sum_t, cnt_t = _slice_angle(z_before, delta, pm)
    angle_sum, cnt = torch.stack((angle_sum_t, cnt_t)).cpu().tolist()
    return float(angle_sum / max(float(cnt), 1.0))


# ------------------------------------------------------------------ Pure-Bulk NVFP4 TriMul & FP8 QKVP TriAttn


@torch.no_grad()
def quant_nvfp4_bulk(
    x: torch.Tensor,
    *,
    group_size: int = 16,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """100% pure-bulk NVFP4 quantization (``gate71._launch_triton_nvfp4_raw`` on CUDA, ``gate60.quant_nvfp4`` on CPU)."""
    if x.numel() == 0:
        return x.clone()
    if x.is_cuda and group_size in (16, 32) and gate71._ensure_triton_fp4_verified(x.device):
        vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x) if valid is not None else None
        clean = torch.where(vm, x, torch.zeros_like(x)) if vm is not None else x
        xp, orig_n = gate71._pad_last_contiguous(clean, group_size)
        out_p, _ = gate71._launch_triton_nvfp4_raw(xp, group_size=group_size, per_channel=False)
        out = out_p[..., :orig_n] if orig_n != xp.shape[-1] else out_p
        if vm is not None:
            out = torch.where(vm, out, torch.zeros_like(out))
        return out.to(x.dtype)
    vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x) if valid is not None else None
    clean = torch.where(vm, x, torch.zeros_like(x)) if vm is not None else x
    out = quant_nvfp4(clean, group_size=group_size, valid=vm)
    if vm is not None:
        out = torch.where(vm, out, torch.zeros_like(out))
    return out.to(x.dtype)


@torch.no_grad()
def nvfp4_bulk_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    band_rows: int | None,
    contraction: str,
    backend: str,
    fast_variance: bool,
    residual: bool = False,
    c_chunk: int = 32,
) -> torch.Tensor:
    """Pure-bulk NVFP4 ``TriangleMultiplication`` (100% of ``a, b`` quantized along ``k`` in NVFP4)."""
    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)
    band = n if band_rows is None else min(int(band_rows), n)

    def _quant_k_inplace(op: torch.Tensor, axis_k: int) -> None:
        view = op if axis_k == 2 else op.transpose(1, 2)  # [C, Outer, K]
        for c0 in range(0, c, c_chunk):
            c1 = min(c0 + c_chunk, c)
            q_sub = quant_nvfp4_bulk(view[c0:c1].contiguous(), group_size=16)
            view[c0:c1].copy_(q_sub)
            del q_sub

    axis_k = 2 if outgoing else 1
    if backend == "torch" or not act.is_cuda:
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a_full = p[:, 0].contiguous()
        b_full = p[:, 1].contiguous()
        _quant_k_inplace(a_full, axis_k)
        _quant_k_inplace(b_full, axis_k)
        out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a_full, b_full)
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
    b = stages.new_operand(n, act.device)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share
    _quant_k_inplace(b, axis_k)

    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        _quant_k_inplace(a, axis_k)
        cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
        del a
        stages._epilogue(cij, rows, dest, residual)
        del cij
    del b
    return out


def _cute_fp8_usable(device: torch.device, d: int) -> bool:
    if device.type != "cuda" or d > 128 or not is_cute_dsl_available() or not gate78._triton_available():
        return False
    try:
        check_cute_device(device)
        return True
    except Exception:
        return False


@torch.no_grad()
def _fp8_qkvp_online_chunked(
    q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_fp8_perm: torch.Tensor,
    s_v: torch.Tensor,
    *,
    tk: int,
    d: int,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = kconst.ADDITIVE_MASK_VALUE,
    bias_prescaled_log2: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    key_chunk: int = 256,
    corrupt_p_scale: bool = False,
) -> torch.Tensor:
    """Memory-safe key-chunked online-softmax FP8 E4M3 QKVP attention (exact match to Gate 78)."""
    b, h, tq, _ = (int(x) for x in q_fp8.shape)
    dev = q_fp8.device
    if b == 0 or h == 0 or tq == 0 or d == 0:
        return torch.empty((b, h, tq, d), device=dev, dtype=out_dtype)
    if tk == 0:
        return torch.zeros((b, h, tq, d), device=dev, dtype=out_dtype)

    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    log2_e = float(kconst.LOG2_E)
    q_f = q_fp8.float()
    k_f = k_fp8[:, :, :tk, :].float()
    v_f = gate78.unpermute_v_fp8_torch(v_fp8_perm, tk=tk, d=d)
    qk_scale_log2 = (sc * log2_e) * s_q.float().unsqueeze(-1) * s_k.float()[:, :, None, None]

    m_run = torch.full((b, h, tq, 1), float("-inf"), device=dev, dtype=torch.float32)
    l_run = torch.zeros((b, h, tq, 1), device=dev, dtype=torch.float32)
    o_run = torch.zeros((b, h, tq, d), device=dev, dtype=torch.float32)

    p_shift = 0.0 if corrupt_p_scale else float(gate78.FP8_P_SHIFT_LOG2)
    for k0 in range(0, tk, key_chunk):
        k1 = min(k0 + key_chunk, tk)
        logits = torch.einsum("bhqd,bhkd->bhqk", q_f, k_f[:, :, k0:k1, :]) * qk_scale_log2
        if bias is not None:
            b_slc = bias[..., k0:k1].expand(b, h, tq, k1 - k0).float()
            logits = logits + (b_slc if bias_prescaled_log2 else (b_slc * log2_e))
        if key_mask is not None:
            keep = key_mask.bool()[:, None, None, k0:k1]
            if mask_mode == "where":
                logits = logits.masked_fill(~keep, float(kconst.FLOAT32_MIN))
            else:
                logits = logits - (float(mask_value) * log2_e) * (~keep).float()

        m_blk = logits.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m_run, m_blk)
        has_prev = torch.isfinite(m_run)
        alpha = torch.where(has_prev, torch.exp2(m_run - m_new), torch.zeros_like(m_new))
        l_run = l_run * alpha
        o_run = o_run * alpha

        all_neg = torch.isneginf(m_new)
        m_safe = torch.where(all_neg, torch.zeros_like(m_new), m_new)
        p_s = torch.exp2((logits - m_safe) + p_shift)
        p_s = torch.where(all_neg, torch.zeros_like(p_s), p_s)
        l_run = l_run + p_s.sum(dim=-1, keepdim=True)
        p_q = p_s.clamp(0.0, gate78.FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
        o_run = o_run + torch.einsum("bhqk,bhkd->bhqd", p_q, v_f[:, :, k0:k1, :])
        m_run = m_new
        del logits, m_blk, m_new, alpha, p_s, p_q

    inv_l = torch.where(l_run > 0.0, torch.div(1.0, l_run), torch.zeros_like(l_run))
    out = o_run * inv_l * s_v[:, :, None, :d].float()
    if corrupt_p_scale:
        # Deliberate broken stand-in: drops s_v dequantization scale too so guard tests catch broken FP8.
        out = o_run * inv_l
    return out.to(out_dtype)


@torch.no_grad()
def fp8_qkvp_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = kconst.ADDITIVE_MASK_VALUE,
    bias_prescaled_log2: bool = False,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    backend: str = "auto",
    key_chunk: int = 256,
    corrupt_standin: bool = False,
) -> torch.Tensor:
    """Pure-bulk FP8 E4M3 QKVP FlashAttention matching Gate 78 ``_FlashFwdFp8Kernel``.

    Uses per-row ``s_q``, per-head ``s_k``, per-head-dim ``s_v``, and constant ``256.0`` FP8 ``P``.
    Dispatches to Gate 78's fused Triton prequant + CuTe DSL ``launch_flash_fp8`` on SM90+/SM120
    CUDA, falling back cleanly to key-chunked online-softmax FP8 attention on CPU or non-CuTe GPUs.
    """
    b, h, tq, d = (int(x) for x in q.shape)
    tk = int(k.shape[2])
    dtype = q.dtype if out_dtype is None else out_dtype

    if (
        not corrupt_standin
        and backend in ("auto", "triton", "cute")
        and _cute_fp8_usable(q.device, d)
    ):
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = gate78.prequant_qkv_fp8_triton(q, k, v)
        res = gate78.launch_flash_fp8(
            q_fp8,
            s_q,
            k_fp8,
            s_k,
            v_fp8_perm,
            s_v,
            tk=tk,
            d=d,
            bias=bias,
            key_mask=key_mask,
            scale=scale,
            mask_mode=mask_mode,
            mask_value=mask_value,
            bias_prescaled_log2=bias_prescaled_log2,
            out=out,
            out_dtype=dtype,
            batch_group=kconst.TRIANGLE_ATTENTION_BATCH_GROUP,
        )
        return res

    if q.is_cuda and gate78._triton_available() and backend in ("auto", "triton", "cute"):
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = gate78.prequant_qkv_fp8_triton(q, k, v)
    else:
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = gate78.prequant_qkv_fp8_torch(q, k, v)

    if not corrupt_standin and (tq * tk) <= 65536 and key_chunk >= tk:
        res = gate78.fp8_flash_attention_reference_torch(
            q_fp8,
            s_q,
            k_fp8,
            s_k,
            v_fp8_perm,
            s_v,
            tk=tk,
            d=d,
            bias=bias,
            key_mask=key_mask,
            scale=scale,
            mask_mode=mask_mode,
            mask_value=mask_value,
            bias_prescaled_log2=bias_prescaled_log2,
            out_dtype=dtype,
        )
    else:
        res = _fp8_qkvp_online_chunked(
            q_fp8,
            s_q,
            k_fp8,
            s_k,
            v_fp8_perm,
            s_v,
            tk=tk,
            d=d,
            bias=bias,
            key_mask=key_mask,
            scale=scale,
            mask_mode=mask_mode,
            mask_value=mask_value,
            bias_prescaled_log2=bias_prescaled_log2,
            out_dtype=dtype,
            key_chunk=key_chunk,
            corrupt_p_scale=corrupt_standin,
        )
    if out is not None:
        out.copy_(res)
        return out
    return res


@torch.no_grad()
def fp8_qkvp_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    residual: bool = False,
) -> torch.Tensor:
    """Pure-bulk FP8 E4M3 QKVP ``TriangleAttention`` returning ``delta`` (``residual=False``) or updated ``act``."""
    n = int(act.shape[0])
    dev = act.device
    eff_backend = backend if act.is_cuda else "torch"
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=eff_backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, dev)
    w_bias_log2 = (w.pair_bias.float() * float(kconst.LOG2_E)).to(act.dtype).contiguous()
    layer_norm_linear(
        act,
        w.norm_scale,
        w.norm_offset,
        w_bias_log2,
        out=bias.permute(1, 2, 0),
        fast_variance=fast_variance,
        backend=eff_backend,
    )
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias
    if eff_backend == "cute":
        bias_eff = attn.prepare_bias(bias, transpose=transpose)
    km_bool = pair_mask.transpose(0, 1).to(torch.bool) if key_mask_swapped else pair_mask.to(torch.bool)
    if transpose and not key_mask_swapped:
        km_bool = km_bool.transpose(0, 1)
    km_bool = km_bool.contiguous()

    heads, dim, hd = attn.heads, attn.dim, attn.hd

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    out_grid = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        r1 = r0 + band
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        dest = out_grid[:, r0:r1] if transpose else out_grid[r0:r1]
        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=eff_backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out_bh = fp8_qkvp_flash_attention(
            _by_head(q),
            _by_head(k),
            _by_head(v),
            bias=bias_eff[None].expand(band, heads, n, n),
            key_mask=km_bool[r0:r1],
            mask_mode=mask_mode,
            bias_prescaled_log2=True,
            out_dtype=act.dtype,
            backend=eff_backend,
        )
        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated_projection(
            out_band,
            gate,
            attn.w_out,
            residual=rows if residual else None,
            out=dest,
            backend=eff_backend,
        )
        del proj, q, k, v, gate, out_bh, out_band
    del bias, bias_eff, attn
    return out_grid


@torch.no_grad()
def _pair_transition_delta(
    act: torch.Tensor,
    w: TransitionWeights,
    policy: FastPolicy,
    conventions: Any,
) -> torch.Tensor:
    """Compute ``PairTransition(act)`` delta WITHOUT modifying ``act`` in place."""
    eff_backend = policy.backend if act.is_cuda else "torch"
    band_rows = policy.transition_band_rows
    if band_rows is None:
        return fused_transition(
            act,
            w.norm_scale,
            w.norm_offset,
            w.glu,
            w.output,
            fast_variance=conventions.transition_fast_variance,
            backend=eff_backend,
            residual=False,
            block_m=INPLACE_TRANSITION_BLOCK_M,
            block_i=INPLACE_TRANSITION_BLOCK_I,
            activation="swish",
        )
    out = torch.empty_like(act)
    n = int(act.shape[0])
    for r0 in range(0, n, int(band_rows)):
        r1 = min(r0 + int(band_rows), n)
        out[r0:r1] = fused_transition(
            act[r0:r1],
            w.norm_scale,
            w.norm_offset,
            w.glu,
            w.output,
            fast_variance=conventions.transition_fast_variance,
            backend=eff_backend,
            residual=False,
            block_m=INPLACE_TRANSITION_BLOCK_M,
            block_i=INPLACE_TRANSITION_BLOCK_I,
            activation="swish",
        )
    return out


# ------------------------------------------------------------------ Split-State Containers (C4, C1A, C1B)


def _compute_masked_channel_mean(
    z: torch.Tensor,
    pair_mask: torch.Tensor | None,
    *,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Compute 256-byte channel mean ``mu [C]`` (FP32) over valid pairs."""
    c = int(z.shape[-1])
    dev = z.device
    pm = _mask_to_bool(pair_mask, z.shape[:-1], dev)
    acc = torch.zeros((c,), device=dev, dtype=torch.float64)
    cnt_t = torch.zeros((), device=dev, dtype=torch.float64)
    if z.ndim == 3 and z.shape[0] > chunk_rows:
        n = int(z.shape[0])
        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            sub = z[r0:r1].float()
            if pm is not None:
                ms = pm[r0:r1]
                sub = torch.where(ms.unsqueeze(-1), sub, torch.zeros_like(sub))
                cnt_t = cnt_t + ms.sum(dtype=torch.float64)
            else:
                cnt_t = cnt_t + float(sub.shape[0] * sub.shape[1])
            acc = acc + sub.sum(dim=(0, 1), dtype=torch.float64)
            del sub
    else:
        zf = z.float().reshape(-1, c)
        if pm is not None:
            mf = pm.reshape(-1)
            zf = torch.where(mf.unsqueeze(-1), zf, torch.zeros_like(zf))
            cnt_t = mf.sum(dtype=torch.float64)
        else:
            cnt_t = torch.tensor(float(zf.shape[0]), device=dev, dtype=torch.float64)
        acc = zf.sum(dim=0, dtype=torch.float64)
    return (acc / cnt_t.clamp_min(1.0)).float()


def _de0_pack_band(
    band: torch.Tensor,
    *,
    r0: int,
    use_triton: bool,
) -> dict[str, torch.Tensor]:
    """Pack one ``[d0, N, C]`` band using ``gate75`` ``de0_i4_t16_c1`` (Triton on CUDA when ``C==128``)."""
    c = int(band.shape[2])
    if c == gate75.C_PAIR:
        if use_triton and band.is_cuda and gate75._triton_available():
            return gate75.pack_de0_i4_t16_c1_triton(band, r0=r0, c0=0)
        return gate75.pack_de0_i4_t16_c1_torch(band, r0=r0, c0=0)
    # Generic C fallback for small synthetic CPU tests when C != 128.
    d0, d1, _ = band.shape
    src = band.float()
    diag_1d = gate75._extract_diag_1d(src, r0, 0)
    dmask = gate75._diag_mask(r0, 0, d0, d1, band.device)
    clean = torch.where(dmask.unsqueeze(-1), torch.zeros_like(src), src)
    pad_r = (-d0) % gate75.TILE_SPATIAL
    pad_c = (-d1) % gate75.TILE_SPATIAL
    xp = F.pad(clean, (0, 0, 0, pad_c, 0, pad_r)) if (pad_r or pad_c) else clean
    nt_r = xp.shape[0] // gate75.TILE_SPATIAL
    nt_c = xp.shape[1] // gate75.TILE_SPATIAL
    tiles = xp.view(nt_r, gate75.TILE_SPATIAL, nt_c, gate75.TILE_SPATIAL, c)

    def _qlimb(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        amax = t.abs().amax(dim=(1, 3))
        s16 = (amax / INT4_QMAX).clamp(max=FP16_MAX).to(torch.float16)
        sf = s16.float()
        act = sf > SCALE_FLOOR
        safe_s = torch.where(act, sf, torch.ones_like(sf))
        qt = torch.where(
            act[:, None, :, None, :],
            torch.round((t / safe_s[:, None, :, None, :]).clamp(-INT4_QMAX, INT4_QMAX)),
            torch.zeros_like(t),
        )
        q_trim = qt.reshape(nt_r * gate75.TILE_SPATIAL, nt_c * gate75.TILE_SPATIAL, c)[:d0, :d1]
        return q_trim.to(torch.int8).contiguous(), s16.contiguous(), qt * sf[:, None, :, None, :]

    z_hi, s_hi, rec_hi = _qlimb(tiles)
    z_lo, s_lo, _ = _qlimb(tiles - rec_hi)
    return {"z_hi": z_hi, "s_hi": s_hi, "z_lo": z_lo, "s_lo": s_lo, "diag_1d": diag_1d}


def _de0_unpack_band(
    packed: Mapping[str, torch.Tensor],
    *,
    r0: int,
    channels: int,
    include_lo: bool,
    use_triton: bool,
) -> torch.Tensor:
    """Unpack one ``[d0, N, C]`` band using ``gate75`` ``de0_i4_t16_c1``."""
    if channels == gate75.C_PAIR:
        if use_triton and packed["z_hi"].is_cuda and gate75._triton_available():
            return gate75.unpack_de0_i4_t16_c1_triton(dict(packed), r0=r0, c0=0, include_lo=include_lo)
        return gate75.unpack_de0_i4_t16_c1_torch(dict(packed), r0=r0, c0=0, include_lo=include_lo)
    z_hi = packed["z_hi"]
    s_hi = packed["s_hi"]
    d0, d1, _ = z_hi.shape
    sh = s_hi.float().repeat_interleave(gate75.TILE_SPATIAL, dim=0).repeat_interleave(gate75.TILE_SPATIAL, dim=1)[
        :d0, :d1
    ]
    rec = z_hi.float() * sh
    if include_lo and packed.get("z_lo") is not None:
        sl = (
            packed["s_lo"]
            .float()
            .repeat_interleave(gate75.TILE_SPATIAL, dim=0)
            .repeat_interleave(gate75.TILE_SPATIAL, dim=1)[:d0, :d1]
        )
        rec = rec + packed["z_lo"].float() * sl
    out = rec.to(torch.bfloat16)
    gate75._restore_diag_1d(out, packed["diag_1d"], r0, 0)
    return out


def _de0_unpack_lo_only_fp32(
    z_lo: torch.Tensor,
    s_lo: torch.Tensor,
    *,
    channels: int,
) -> torch.Tensor:
    """Decode ONLY the 4-bit rounding residual limb ``r_t`` in FP32 (CPU Kahan accumulation)."""
    d0, d1 = int(z_lo.shape[0]), int(z_lo.shape[1])
    sl = (
        s_lo.float()
        .repeat_interleave(gate75.TILE_SPATIAL, dim=0)
        .repeat_interleave(gate75.TILE_SPATIAL, dim=1)[:d0, :d1]
    )
    if channels == gate75.C_PAIR and z_lo.dtype == torch.uint8:
        pi = z_lo.to(torch.int32)
        ql = torch.stack(((pi & 0x0F) - INT4_BIAS, ((pi >> 4) & 0x0F) - INT4_BIAS), dim=-1).view(d0, d1, channels)
        return ql.float() * sl
    return z_lo.float() * sl


class _SGStateManager:
    """Persistent state manager for ``c4_sg_pairformer_4b4b`` with causal lagged ``mu_hat``."""

    def __init__(
        self,
        pair: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        bits_v: int = 4,
        group_size: int = SG_DEFAULT_GROUP_SIZE,
        chunk_rows: int = 256,
        pin_host: bool = False,
    ) -> None:
        self.bits_v = int(bits_v)
        self.group_size = int(group_size)
        self.chunk_rows = int(chunk_rows)
        self.pin_host = bool(pin_host)
        self.dtype = pair.dtype
        mu0 = compute_cone_axis(pair, pair_mask, chunk_rows=self.chunk_rows)
        self.mu_hat_next = mu0.clone()
        self.state = sg_encode_pair(
            pair,
            mu0,
            pair_mask=pair_mask,
            quantize_v=True,
            bits_v=self.bits_v,
            group_size=self.group_size,
            chunk_rows=self.chunk_rows,
            carry_on_host=True,
            pin_host=self.pin_host,
        )
        self.telemetry: list[dict[str, Any]] = []

    def close(self) -> None:
        close_sg_state(self.state)

    def reconstruct_fwd_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        return sg_reconstruct_pair(
            self.state,
            include_carry=False,
            out_dtype=dst.dtype,
            pair_mask=pair_mask,
            out=dst,
            chunk_rows=self.chunk_rows,
        )

    def reconstruct_comp_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        return sg_reconstruct_pair(
            self.state,
            include_carry=True,
            out_dtype=dst.dtype,
            pair_mask=pair_mask,
            out=dst,
            chunk_rows=self.chunk_rows,
        )

    def integrate_delta(
        self,
        delta: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        work_buf: torch.Tensor,
        block_idx: int = -1,
        sublayer: str = "",
    ) -> dict[str, float]:
        # Reconstruct compensated state (reads Host e_v), record delta_theta_t, add delta, re-encode with lagged mu_hat.
        z_comp = self.reconstruct_comp_into(work_buf, pair_mask)
        dtheta = compute_delta_theta_mean(z_comp, delta, pair_mask, chunk_rows=self.chunk_rows)
        z_comp.add_(delta)
        pm = _mask_to_bool(pair_mask, z_comp.shape[:-1], z_comp.device)
        if pm is not None:
            for r0 in range(0, int(z_comp.shape[0]), self.chunk_rows):
                r1 = min(r0 + self.chunk_rows, int(z_comp.shape[0]))
                z_comp[r0:r1].masked_fill_(~pm[r0:r1].unsqueeze(-1), 0.0)

        mu_lagged = self.mu_hat_next
        sg_encode_pair(
            z_comp,
            mu_lagged,
            pair_mask=pair_mask,
            quantize_v=True,
            bits_v=self.bits_v,
            group_size=self.group_size,
            chunk_rows=self.chunk_rows,
            carry_on_host=True,
            pin_host=self.pin_host,
            out_state=self.state,
        )
        # Accumulate next causal axis from Y during the same epilogue sweep.
        self.mu_hat_next = compute_cone_axis(z_comp, pair_mask, chunk_rows=self.chunk_rows)

        rec = {
            "block": int(block_idx),
            "sublayer": sublayer,
            "eta_t": round(float(self.state["eta_t"]), 6),
            "cos_theta_mean": round(float(self.state["cos_theta_mean"]), 6),
            "delta_theta_t": round(float(dtheta), 6),
        }
        self.telemetry.append(rec)
        return {"eta_t": float(self.state["eta_t"]), "delta_theta_t": float(dtheta)}


class _KahanSublayerStateManager:
    """Persistent state manager for ``c1a_kahan_sublayer`` (lagged mean + ``de0_i4_t16_c1``)."""

    def __init__(
        self,
        pair: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        chunk_rows: int = 256,
        pin_host: bool = False,
        use_triton: bool = True,
    ) -> None:
        self.n = int(pair.shape[0])
        self.c = int(pair.shape[2])
        self.device = pair.device
        self.dtype = pair.dtype
        # Chunk rows must be a multiple of TILE_SPATIAL (16) for de0_i4_t16_c1 band offsets.
        self.band_rows = max(gate75.TILE_SPATIAL, (int(chunk_rows) // gate75.TILE_SPATIAL) * gate75.TILE_SPATIAL)
        self.pin_host = bool(pin_host)
        self.use_triton = bool(use_triton)
        self._host_tensors: list[HostTensor] = []

        mu0 = _compute_masked_channel_mean(pair, pair_mask, chunk_rows=self.band_rows)
        self.mu_stored = mu0.clone()
        self.mu_next = mu0.clone()
        self.bands_gpu: list[dict[str, torch.Tensor]] = []
        self.bands_host: list[dict[str, torch.Tensor]] = []
        self._pack_full(pair, pair_mask, mu_peel=mu0, alloc_new=True)

    def close(self) -> None:
        for ht in self._host_tensors:
            ht.close()
        self._host_tensors.clear()

    def _pack_full(
        self,
        src: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        mu_peel: torch.Tensor,
        alloc_new: bool,
    ) -> None:
        pm = _mask_to_bool(pair_mask, src.shape[:-1], self.device)
        mu_b = mu_peel.to(device=self.device, dtype=torch.float32)
        if alloc_new:
            self.bands_gpu = []
            self.bands_host = []
        for idx, r0 in enumerate(range(0, self.n, self.band_rows)):
            r1 = min(r0 + self.band_rows, self.n)
            res = src[r0:r1].float() - mu_b
            if pm is not None:
                res = torch.where(pm[r0:r1].unsqueeze(-1), res, torch.zeros_like(res))
            pk = _de0_pack_band(res.to(torch.bfloat16), r0=r0, use_triton=self.use_triton)
            if alloc_new:
                z_lo_h, ht_z = _alloc_host_or_device(
                    tuple(pk["z_lo"].shape),
                    pk["z_lo"].dtype,
                    carry_on_host=True,
                    pin_host=self.pin_host,
                    device=self.device,
                )
                s_lo_h, ht_s = _alloc_host_or_device(
                    tuple(pk["s_lo"].shape),
                    pk["s_lo"].dtype,
                    carry_on_host=True,
                    pin_host=self.pin_host,
                    device=self.device,
                )
                if ht_z is not None:
                    self._host_tensors.append(ht_z)
                if ht_s is not None:
                    self._host_tensors.append(ht_s)
                z_lo_h.copy_(pk["z_lo"], non_blocking=(self.device.type == "cuda" and self.pin_host))
                s_lo_h.copy_(pk["s_lo"], non_blocking=(self.device.type == "cuda" and self.pin_host))
                self.bands_gpu.append({"z_hi": pk["z_hi"], "s_hi": pk["s_hi"], "diag_1d": pk["diag_1d"]})
                self.bands_host.append({"z_lo": z_lo_h, "s_lo": s_lo_h})
            else:
                self.bands_gpu[idx]["z_hi"].copy_(pk["z_hi"])
                self.bands_gpu[idx]["s_hi"].copy_(pk["s_hi"])
                self.bands_gpu[idx]["diag_1d"].copy_(pk["diag_1d"])
                self.bands_host[idx]["z_lo"].copy_(
                    pk["z_lo"], non_blocking=(self.device.type == "cuda" and self.pin_host)
                )
                self.bands_host[idx]["s_lo"].copy_(
                    pk["s_lo"], non_blocking=(self.device.type == "cuda" and self.pin_host)
                )
            del res, pk

    def _reconstruct_into(
        self,
        dst: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        include_lo: bool,
    ) -> torch.Tensor:
        pm = _mask_to_bool(pair_mask, dst.shape[:-1], self.device)
        mu_b = self.mu_stored.to(device=self.device, dtype=torch.float32)
        for idx, r0 in enumerate(range(0, self.n, self.band_rows)):
            r1 = min(r0 + self.band_rows, self.n)
            pk = dict(self.bands_gpu[idx])
            if include_lo:
                hb = self.bands_host[idx]
                pk["z_lo"] = hb["z_lo"].to(device=self.device, non_blocking=(self.device.type == "cuda"))
                pk["s_lo"] = hb["s_lo"].to(device=self.device, non_blocking=(self.device.type == "cuda"))
            band_rec = _de0_unpack_band(pk, r0=r0, channels=self.c, include_lo=include_lo, use_triton=self.use_triton)
            band_f = band_rec.float() + mu_b
            if pm is not None:
                band_f = torch.where(pm[r0:r1].unsqueeze(-1), band_f, torch.zeros_like(band_f))
            dst[r0:r1].copy_(band_f.to(dst.dtype))
            del pk, band_rec, band_f
        return dst

    def reconstruct_fwd_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        return self._reconstruct_into(dst, pair_mask, include_lo=False)

    def reconstruct_comp_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        return self._reconstruct_into(dst, pair_mask, include_lo=True)

    def integrate_delta(
        self,
        delta: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        work_buf: torch.Tensor,
    ) -> None:
        y = self.reconstruct_comp_into(work_buf, pair_mask)
        y.add_(delta)
        pm = _mask_to_bool(pair_mask, y.shape[:-1], self.device)
        if pm is not None:
            for r0 in range(0, self.n, self.band_rows):
                r1 = min(r0 + self.band_rows, self.n)
                y[r0:r1].masked_fill_(~pm[r0:r1].unsqueeze(-1), 0.0)
        mu_lagged = self.mu_next
        self._pack_full(y, pair_mask, mu_peel=mu_lagged, alloc_new=False)
        self.mu_stored = mu_lagged
        self.mu_next = _compute_masked_channel_mean(y, pair_mask, chunk_rows=self.band_rows)


class _KahanBlockCPUStateManager:
    """Persistent state manager for ``c1b_kahan_block_cpu`` (D2H-only carry + 1x H2D flush/block).

    In this ``emulated_precision_only`` L3 accuracy probe, ``accum_on_device=True`` keeps the
    exact FP32 residual accumulator on ``pair.device`` so per-sublayer residual unpacking runs on
    GPU instead of stalling for hours in Python CPU loops while preserving identical FP32 Kahan
    carry math and once-per-block flush semantics.
    """

    def __init__(
        self,
        pair: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        chunk_rows: int = 256,
        use_triton: bool = True,
        accum_on_device: bool = True,
    ) -> None:
        self.n = int(pair.shape[0])
        self.c = int(pair.shape[2])
        self.device = pair.device
        self.accum_device = self.device if accum_on_device else torch.device("cpu")
        self.dtype = pair.dtype
        self.band_rows = max(gate75.TILE_SPATIAL, (int(chunk_rows) // gate75.TILE_SPATIAL) * gate75.TILE_SPATIAL)
        self.use_triton = bool(use_triton)

        mu0 = _compute_masked_channel_mean(pair, pair_mask, chunk_rows=self.band_rows)
        self.mu_stored = mu0.clone()
        self.mu_next = mu0.clone()
        self.bands_gpu: list[dict[str, torch.Tensor]] = []
        self.c_host = torch.zeros((self.n, self.n, self.c), device=self.accum_device, dtype=torch.float32)
        self._pack_and_accum_host(pair, pair_mask, mu_peel=mu0, alloc_new=True, reset_host=True)

    def close(self) -> None:
        # Release FP32 accumulator promptly.
        self.c_host = torch.empty((0,), device=self.accum_device, dtype=torch.float32)

    def _pack_and_accum_host(
        self,
        src: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        mu_peel: torch.Tensor,
        alloc_new: bool,
        reset_host: bool,
    ) -> None:
        pm = _mask_to_bool(pair_mask, src.shape[:-1], self.device)
        mu_b = mu_peel.to(device=self.device, dtype=torch.float32)
        if alloc_new:
            self.bands_gpu = []
        if reset_host:
            self.c_host.zero_()
        for idx, r0 in enumerate(range(0, self.n, self.band_rows)):
            r1 = min(r0 + self.band_rows, self.n)
            res = src[r0:r1].float() - mu_b
            if pm is not None:
                res = torch.where(pm[r0:r1].unsqueeze(-1), res, torch.zeros_like(res))
            pk = _de0_pack_band(res.to(torch.bfloat16), r0=r0, use_triton=self.use_triton)
            if alloc_new:
                self.bands_gpu.append({"z_hi": pk["z_hi"], "s_hi": pk["s_hi"], "diag_1d": pk["diag_1d"]})
            else:
                self.bands_gpu[idx]["z_hi"].copy_(pk["z_hi"])
                self.bands_gpu[idx]["s_hi"].copy_(pk["s_hi"])
                self.bands_gpu[idx]["diag_1d"].copy_(pk["diag_1d"])
            # Exact FP32 residual accumulation (on GPU when emulated_precision_only on CUDA, CPU otherwise).
            z_lo_acc = pk["z_lo"] if pk["z_lo"].device == self.accum_device else pk["z_lo"].to(self.accum_device)
            s_lo_acc = pk["s_lo"] if pk["s_lo"].device == self.accum_device else pk["s_lo"].to(self.accum_device)
            r_t = _de0_unpack_lo_only_fp32(z_lo_acc, s_lo_acc, channels=self.c)
            self.c_host[r0:r1].add_(r_t)
            del res, pk, z_lo_acc, s_lo_acc, r_t

    def reconstruct_fwd_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        pm = _mask_to_bool(pair_mask, dst.shape[:-1], self.device)
        mu_b = self.mu_stored.to(device=self.device, dtype=torch.float32)
        for idx, r0 in enumerate(range(0, self.n, self.band_rows)):
            r1 = min(r0 + self.band_rows, self.n)
            band_rec = _de0_unpack_band(
                self.bands_gpu[idx], r0=r0, channels=self.c, include_lo=False, use_triton=self.use_triton
            )
            band_f = band_rec.float() + mu_b
            if pm is not None:
                band_f = torch.where(pm[r0:r1].unsqueeze(-1), band_f, torch.zeros_like(band_f))
            dst[r0:r1].copy_(band_f.to(dst.dtype))
            del band_rec, band_f
        return dst

    def reconstruct_comp_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        pm = _mask_to_bool(pair_mask, dst.shape[:-1], self.device)
        mu_b = self.mu_stored.to(device=self.device, dtype=torch.float32)
        for idx, r0 in enumerate(range(0, self.n, self.band_rows)):
            r1 = min(r0 + self.band_rows, self.n)
            band_rec = _de0_unpack_band(
                self.bands_gpu[idx], r0=r0, channels=self.c, include_lo=False, use_triton=self.use_triton
            )
            c_slc = self.c_host[r0:r1].to(device=self.device, dtype=torch.float32)
            band_f = band_rec.float() + mu_b + c_slc
            if pm is not None:
                band_f = torch.where(pm[r0:r1].unsqueeze(-1), band_f, torch.zeros_like(band_f))
            dst[r0:r1].copy_(band_f.to(dst.dtype))
            del band_rec, c_slc, band_f
        return dst

    def integrate_delta_d2h_only(
        self,
        delta: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        work_buf: torch.Tensor,
    ) -> None:
        """Update GPU ``Z_hi`` without pulling ``C_host`` (ZERO H2D); stream residual D2H into ``C_host``."""
        y_gpu = self.reconstruct_fwd_into(work_buf, pair_mask)
        y_gpu.add_(delta)
        pm = _mask_to_bool(pair_mask, y_gpu.shape[:-1], self.device)
        if pm is not None:
            for r0 in range(0, self.n, self.band_rows):
                r1 = min(r0 + self.band_rows, self.n)
                y_gpu[r0:r1].masked_fill_(~pm[r0:r1].unsqueeze(-1), 0.0)
        mu_lagged = self.mu_next
        self._pack_and_accum_host(y_gpu, pair_mask, mu_peel=mu_lagged, alloc_new=False, reset_host=False)
        self.mu_stored = mu_lagged
        self.mu_next = _compute_masked_channel_mean(y_gpu, pair_mask, chunk_rows=self.band_rows)

    def flush_host_carry(
        self,
        pair_mask: torch.Tensor | None,
        *,
        work_buf: torch.Tensor,
    ) -> None:
        """Once-per-block H2D flush right before ``TriAttnEnd``: fold 100% of ``C_host`` into ``Z_hi``."""
        z_folded = self.reconstruct_comp_into(work_buf, pair_mask)
        mu_lagged = self.mu_next
        self._pack_and_accum_host(z_folded, pair_mask, mu_peel=mu_lagged, alloc_new=False, reset_host=True)
        self.mu_stored = mu_lagged
        self.mu_next = _compute_masked_channel_mean(z_folded, pair_mask, chunk_rows=self.band_rows)


# ------------------------------------------------------------------ Patched Trunk Context Manager


def _run_single_track_block(
    w: Any,
    pair_fwd: torch.Tensor,
    single: torch.Tensor | None,
    seq_mask: torch.Tensor | None,
    policy: FastPolicy,
    conventions: Any,
    extra_logit_bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run exact single-track attention + transition reading GPU-only ``pair_fwd``."""
    if single is None:
        return None
    if policy.stream_pair_logits:
        attn = attention_ops.PairBiasAttentionBands(
            single,
            seq_mask,
            w.single_attention,
            backend=policy.backend,
            fast_variance=conventions.single_attention_fast_variance,
            mask_mode=conventions.single_attention_mask_mode,
        )
        n = int(pair_fwd.shape[0])
        dtype = policy.single_track_dtype
        for start in range(0, n, policy.band_rows):
            stop = min(start + policy.band_rows, n)
            band_in = pair_fwd[start:stop] if pair_fwd.dtype == dtype else pair_fwd[start:stop].to(dtype)
            logits_band = attention_ops.project_pair_logits(
                band_in,
                w.single_pair_logits,
                backend=policy.backend,
                fast_variance=conventions.single_logits_fast_variance,
            )
            if extra_logit_bias is not None:
                logits_band = logits_band + extra_logit_bias[start:stop].to(logits_band.dtype)
            attn.add(start, stop, logits_band)
            del logits_band
        attn.finish()
    else:
        pair_logits = trunk_gpu.add_extra_logit_bias(
            trunk_gpu._single_pair_logits(w, pair_fwd, policy, conventions), extra_logit_bias
        )
        trunk_gpu.single_attention(w.single_attention, single, seq_mask, pair_logits, policy, conventions)
        del pair_logits
    trunk_gpu.transition(w.single_transition, single, policy, conventions)
    return single


@contextlib.contextmanager
def patch_gate79_trunk(
    arm: Gate79Arm | str,
    *,
    counts: dict[str, int],
    telemetry_out: list[dict[str, Any]] | None = None,
    chunk_rows: int = 256,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    pin_host: bool = False,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` cleanly for any Gate 79 arm.

    Applies ONLY to main Pairformer stacks with ``len(blocks) >= min_blocks`` (default 16);
    smaller template/MSA stacks pass through untouched. Always restores hooks and closes pinned
    host buffers on exit or exception.
    """
    arm_obj = GATE79_ARM_MAP[arm] if isinstance(arm, str) else arm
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

        if arm_obj.family == "control":
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            counts["ctrl_blocks"] = counts.get("ctrl_blocks", 0) + len(blocks)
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

        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        )
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"

        mgr: Any
        if arm_obj.family == "sg_pairformer":
            mgr = _SGStateManager(
                pair_buf,
                pair_mask,
                bits_v=arm_obj.bits_v,
                group_size=arm_obj.v_group_size,
                chunk_rows=chunk_rows,
                pin_host=pin_host,
            )
            counts["sg_encode_calls"] = counts.get("sg_encode_calls", 0) + 1
        elif arm_obj.family == "kahan_sublayer":
            mgr = _KahanSublayerStateManager(
                pair_buf,
                pair_mask,
                chunk_rows=chunk_rows,
                pin_host=pin_host,
                use_triton=(eff_backend != "torch"),
            )
            counts["kahan_pack_calls"] = counts.get("kahan_pack_calls", 0) + 1
        elif arm_obj.family == "kahan_block_cpu":
            mgr = _KahanBlockCPUStateManager(
                pair_buf,
                pair_mask,
                chunk_rows=chunk_rows,
                use_triton=(eff_backend != "torch"),
            )
            counts["kahan_pack_calls"] = counts.get("kahan_pack_calls", 0) + 1
        else:
            raise ValueError(f"unsupported Gate 79 arm family {arm_obj.family!r}")

        ta_conv = conventions.triangle_attention()
        try:
            for b_idx, w in enumerate(blocks):
                # 1. TriMulOut
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_gpu_only_reads"] = counts.get("fwd_gpu_only_reads", 0) + 1
                delta = nvfp4_bulk_triangle_multiplication(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_multiplication_outgoing,
                    outgoing=True,
                    band_rows=policy.trimul_band_rows,
                    contraction=policy.trimul_contraction,
                    backend=eff_backend,
                    fast_variance=conventions.triangle_multiplication_fast_variance,
                    residual=False,
                )
                counts["trimul_nvfp4_calls"] = counts.get("trimul_nvfp4_calls", 0) + 1
                _integrate_sublayer(mgr, arm_obj, delta, pair_mask, pair_buf, b_idx, "trimul_out", counts)
                del delta

                # 2. TriMulIn
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_gpu_only_reads"] = counts.get("fwd_gpu_only_reads", 0) + 1
                delta = nvfp4_bulk_triangle_multiplication(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_multiplication_incoming,
                    outgoing=False,
                    band_rows=policy.trimul_band_rows,
                    contraction=policy.trimul_contraction,
                    backend=eff_backend,
                    fast_variance=conventions.triangle_multiplication_fast_variance,
                    residual=False,
                )
                counts["trimul_nvfp4_calls"] = counts.get("trimul_nvfp4_calls", 0) + 1
                _integrate_sublayer(mgr, arm_obj, delta, pair_mask, pair_buf, b_idx, "trimul_in", counts)
                del delta

                # 3. TriAttnStart
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_gpu_only_reads"] = counts.get("fwd_gpu_only_reads", 0) + 1
                delta = fp8_qkvp_triangle_attention(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_attention_starting,
                    transpose=False,
                    band_rows=policy.band_rows,
                    backend=eff_backend,
                    residual=False,
                    **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                _integrate_sublayer(mgr, arm_obj, delta, pair_mask, pair_buf, b_idx, "triattn_start", counts)
                del delta

                # Pre-TriAttnEnd H2D carry flush for c1b_kahan_block_cpu (1x H2D/block!).
                if arm_obj.family == "kahan_block_cpu":
                    mgr.flush_host_carry(pair_mask, work_buf=pair_buf)
                    counts["c1b_h2d_flushes"] = counts.get("c1b_h2d_flushes", 0) + 1

                # 4. TriAttnEnd
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_gpu_only_reads"] = counts.get("fwd_gpu_only_reads", 0) + 1
                delta = fp8_qkvp_triangle_attention(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_attention_ending,
                    transpose=True,
                    band_rows=policy.band_rows,
                    backend=eff_backend,
                    residual=False,
                    **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                _integrate_sublayer(mgr, arm_obj, delta, pair_mask, pair_buf, b_idx, "triattn_end", counts)
                del delta

                # 5. PairTransition
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_gpu_only_reads"] = counts.get("fwd_gpu_only_reads", 0) + 1
                delta = _pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                counts["pair_transition_calls"] = counts.get("pair_transition_calls", 0) + 1
                _integrate_sublayer(mgr, arm_obj, delta, pair_mask, pair_buf, b_idx, "pair_transition", counts)
                del delta

                # 6. Single track (SingleLogits reads GPU-only pair_buf, ZERO Host carry read!)
                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                    counts["single_logits_gpu_only_reads"] = counts.get("single_logits_gpu_only_reads", 0) + 1
                    single_buf = _run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )

            # Final exact compensated reconstruction for recycle / distogram / diffusion heads.
            mgr.reconstruct_comp_into(pair_buf, pair_mask)
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            if telemetry_out is not None and arm_obj.family == "sg_pairformer":
                telemetry_out.extend(mgr.telemetry)
            return pair_buf, single_buf
        finally:
            mgr.close()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


def _integrate_sublayer(
    mgr: Any,
    arm: Gate79Arm,
    delta: torch.Tensor,
    pair_mask: torch.Tensor | None,
    work_buf: torch.Tensor,
    block_idx: int,
    sublayer: str,
    counts: dict[str, int],
) -> None:
    if arm.family == "sg_pairformer":
        mgr.integrate_delta(delta, pair_mask, work_buf=work_buf, block_idx=block_idx, sublayer=sublayer)
        counts["sg_encode_calls"] = counts.get("sg_encode_calls", 0) + 1
    elif arm.family == "kahan_sublayer":
        mgr.integrate_delta(delta, pair_mask, work_buf=work_buf)
        counts["kahan_pack_calls"] = counts.get("kahan_pack_calls", 0) + 1
        counts["c1a_h2d_reads"] = counts.get("c1a_h2d_reads", 0) + 1
    elif arm.family == "kahan_block_cpu":
        mgr.integrate_delta_d2h_only(delta, pair_mask, work_buf=work_buf)
        counts["kahan_pack_calls"] = counts.get("kahan_pack_calls", 0) + 1
        counts["c1b_d2h_accum"] = counts.get("c1b_d2h_accum", 0) + 1
    else:
        raise ValueError(f"unsupported arm family {arm.family!r}")


# ------------------------------------------------------------------ Stage: check & dry (CPU-Safe)


def run_check_polar_identity() -> dict[str, Any]:
    """Verify exact LayerNorm-free polar identity ``sg_ln_linear_polar`` vs ``layer_norm(z) @ W``."""
    gen = torch.Generator(device="cpu").manual_seed(7901)
    n, c, c_out = 37, 128, 64
    ln_scale = (1.0 + 0.25 * torch.randn((c,), generator=gen)).float()
    ln_offset = (0.15 * torch.randn((c,), generator=gen)).float()
    weight = (torch.randn((c, c_out), generator=gen) * (c**-0.5)).float()

    mu_dir = torch.randn((c,), generator=gen)
    mu_dir = mu_dir - mu_dir.mean()
    mu_dir = mu_dir / mu_dir.square().mean().sqrt()

    # Non-16-multiple N=37 with trailing padding mask + edge cases (r=0, sin_t=0, 25x diagonal spike).
    pm = torch.ones((n, n), dtype=torch.bool)
    pm[33:, :] = False
    pm[:, 33:] = False

    cases: list[tuple[str, torch.Tensor, torch.Tensor | None]] = []
    cases.append(("random_gaussian", torch.randn((n, n, c), generator=gen), pm))

    z_cone = 0.4 + 15.0 * mu_dir[None, None, :] + torch.randn((n, n, c), generator=gen)
    idx = torch.arange(n)
    z_cone[idx, idx] *= 25.0
    # Inject exact edge cases inside valid region:
    z_cone[1, 2] = 0.0  # r == 0 (all-zero pair)
    z_cone[2, 1] = 3.5  # r == 0 (constant-across-channels pair)
    z_cone[3, 4] = 1.2 + 12.0 * mu_dir  # sin_t == 0 (exact cone-aligned pair)
    z_cone = torch.where(pm.unsqueeze(-1), z_cone, torch.zeros_like(z_cone))
    cases.append(("gamma15_diag25x_edge_masked", z_cone, pm))

    results: list[dict[str, Any]] = []
    all_ok = True
    for name, z, mask in cases:
        mu_hat = compute_cone_axis(z, mask)
        state = sg_encode_pair(z, mu_hat, pair_mask=mask, quantize_v=False)
        for fast_var in (False, True):
            ref = linear(layer_norm(z, ln_scale, ln_offset, eps=1e-5, fast_variance=fast_var), weight)
            got = sg_ln_linear_polar(state, ln_scale, ln_offset, weight, eps=1e-5, include_carry=False)
            finite = bool(torch.isfinite(got).all().item())
            if mask is not None:
                diff = (got - ref)[mask]
                ref_v = ref[mask]
            else:
                diff = got - ref
                ref_v = ref
            rel_l2 = float(diff.norm().item() / max(float(ref_v.norm().item()), 1e-12))
            max_abs = float(diff.abs().max().item())
            ok = finite and (rel_l2 < 1e-5)
            all_ok = all_ok and ok
            results.append(
                {
                    "case": name,
                    "fast_variance": fast_var,
                    "finite": finite,
                    "rel_l2": float(f"{rel_l2:.3e}"),
                    "max_abs": float(f"{max_abs:.3e}"),
                    "ok": ok,
                }
            )
    return {"passed": all_ok, "cases": results}


def run_check_snr_boost() -> dict[str, Any]:
    """Verify 4-bit pair-local ``SG-Pairformer`` SNR boost (>=3.0x vs 4-bit, beats MXFP8, zero diag_1d)."""
    gen = torch.Generator(device="cpu").manual_seed(7902)
    n, c = 37, 128
    mu_dir = torch.randn((c,), generator=gen)
    mu_dir = mu_dir - mu_dir.mean()
    mu_dir = mu_dir / mu_dir.square().mean().sqrt()

    pm = torch.ones((n, n), dtype=torch.bool)
    pm[33:, :] = False
    pm[:, 33:] = False
    off_valid = pm & (~torch.eye(n, dtype=torch.bool))
    diag_valid = pm & torch.eye(n, dtype=torch.bool)

    regimes: dict[str, Any] = {}
    all_ok = True
    # Test BOTH gamma=15 (Track 2 Sec 1.1) and 94%-energy cone (cos_t ~ 0.97, 5% geometric variation).
    for label, cone_amp in (("gamma15_diag25x", 15.0), ("cone94pct_diag25x", 4.2)):
        z = 0.5 + cone_amp * mu_dir[None, None, :] + torch.randn((n, n, c), generator=gen)
        idx = torch.arange(n)
        z[idx, idx] *= 25.0
        z = torch.where(pm.unsqueeze(-1), z, torch.zeros_like(z))

        mu_hat = compute_cone_axis(z, pm)
        st = sg_encode_pair(z, mu_hat, pair_mask=pm, quantize_v=True, bits_v=4, carry_on_host=False)
        z_sg_hi = sg_reconstruct_pair(st, include_carry=False, out_dtype=torch.float32, pair_mask=pm)

        z_nv4 = quant_nvfp4(z, 16, valid=pm.unsqueeze(-1)).float()
        _, _, z_i4_unc = _pack_pair_local_sym(z, bits=4, group_size=16)
        z_mx8 = quant_mxfp8(z, 32, valid=pm.unsqueeze(-1)).float()

        def _rmse(pred: torch.Tensor, mask2d: torch.Tensor) -> float:
            return float((pred[mask2d] - z[mask2d]).square().mean().sqrt().item())

        rmse_sg = _rmse(z_sg_hi, off_valid)
        rmse_nv4 = _rmse(z_nv4, off_valid)
        rmse_i4 = _rmse(z_i4_unc, off_valid)
        rmse_mx8 = _rmse(z_mx8, off_valid)
        diag_rel_sg = float(
            (z_sg_hi[diag_valid] - z[diag_valid]).norm().item() / max(float(z[diag_valid].norm().item()), 1e-12)
        )

        boost_nv4 = rmse_nv4 / max(rmse_sg, 1e-12)
        boost_i4 = rmse_i4 / max(rmse_sg, 1e-12)
        boost_mx8 = rmse_mx8 / max(rmse_sg, 1e-12)
        ok = bool(boost_nv4 >= 3.0 and boost_i4 >= 3.0 and rmse_sg < rmse_mx8 and diag_rel_sg < 0.05)
        all_ok = all_ok and ok
        regimes[label] = {
            "offdiag_rmse_sg_4b": round(rmse_sg, 5),
            "offdiag_rmse_uncentered_nvfp4": round(rmse_nv4, 5),
            "offdiag_rmse_uncentered_i4": round(rmse_i4, 5),
            "offdiag_rmse_uncentered_mxfp8": round(rmse_mx8, 5),
            "boost_vs_nvfp4": round(boost_nv4, 2),
            "boost_vs_i4": round(boost_i4, 2),
            "boost_vs_mxfp8": round(boost_mx8, 2),
            "diag_rel_rmse_zero_diag1d": round(diag_rel_sg, 5),
            "ok": ok,
        }
    return {"passed": all_ok, "regimes": regimes}


def run_check_conservation_20step() -> dict[str, Any]:
    """Verify 20-step conservation for ``c4``, ``c1a``, ``c1b`` (<0.02 RMSE) vs ``4b+0b`` drift (>5x worse)."""
    gen = torch.Generator(device="cpu").manual_seed(7903)
    n, c, steps = 32, 128, 20
    mu_dir = torch.randn((c,), generator=gen)
    mu_dir = mu_dir - mu_dir.mean()
    mu_dir = mu_dir / mu_dir.square().mean().sqrt()

    pm = torch.ones((n, n), dtype=torch.bool)
    pm[29:, :] = False
    pm[:, 29:] = False

    z0 = 0.5 + 15.0 * mu_dir[None, None, :] + torch.randn((n, n, c), generator=gen)
    idx = torch.arange(n)
    z0[idx, idx] *= 25.0
    z0 = torch.where(pm.unsqueeze(-1), z0, torch.zeros_like(z0)).to(torch.bfloat16)

    deltas = [
        torch.where(pm.unsqueeze(-1), 0.12 * torch.randn((n, n, c), generator=gen), torch.zeros((n, n, c))).to(
            torch.bfloat16
        )
        for _ in range(steps)
    ]

    # Exact FP32 reference trajectory.
    z_ref = z0.float().clone()
    for d in deltas:
        z_ref = z_ref + d.float()

    # Uncompensated 4b+0b baseline (pair-local 4-bit without carry or diag_1d).
    _, _, z_4b0b = _pack_pair_local_sym(z0, bits=4, group_size=16)
    for d in deltas:
        y = torch.where(pm.unsqueeze(-1), z_4b0b + d.float(), torch.zeros_like(z_4b0b))
        _, _, z_4b0b = _pack_pair_local_sym(y, bits=4, group_size=16)

    work = torch.empty_like(z0)

    # c4_sg_pairformer_4b4b (ZERO diag_1d).
    m_c4 = _SGStateManager(z0, pm, bits_v=4, group_size=16, chunk_rows=32, pin_host=False)
    for step, d in enumerate(deltas):
        m_c4.integrate_delta(d, pm, work_buf=work, block_idx=step // 5, sublayer=f"step_{step}")
    z_c4 = m_c4.reconstruct_comp_into(torch.empty_like(z0), pm).float()
    m_c4.close()

    # c1a_kahan_sublayer.
    m_c1a = _KahanSublayerStateManager(z0, pm, chunk_rows=32, pin_host=False, use_triton=False)
    for d in deltas:
        m_c1a.integrate_delta(d, pm, work_buf=work)
    z_c1a = m_c1a.reconstruct_comp_into(torch.empty_like(z0), pm).float()
    m_c1a.close()

    # c1b_kahan_block_cpu (flush right before sublayer index 3 = TriAttnEnd in every 5-sublayer block).
    m_c1b = _KahanBlockCPUStateManager(z0, pm, chunk_rows=32, use_triton=False)
    for step, d in enumerate(deltas):
        if (step % 5) == 3:
            m_c1b.flush_host_carry(pm, work_buf=work)
        m_c1b.integrate_delta_d2h_only(d, pm, work_buf=work)
    z_c1b = m_c1b.reconstruct_comp_into(torch.empty_like(z0), pm).float()
    m_c1b.close()

    ref_norm = float(z_ref[pm].norm().item())
    rmse_4b0b = float((z_4b0b[pm] - z_ref[pm]).norm().item() / max(ref_norm, 1e-12))
    rmse_c4 = float((z_c4[pm] - z_ref[pm]).norm().item() / max(ref_norm, 1e-12))
    rmse_c1a = float((z_c1a[pm] - z_ref[pm]).norm().item() / max(ref_norm, 1e-12))
    rmse_c1b = float((z_c1b[pm] - z_ref[pm]).norm().item() / max(ref_norm, 1e-12))

    ok = bool(
        rmse_c4 < 0.02
        and rmse_c1a < 0.02
        and rmse_c1b < 0.02
        and rmse_4b0b > 5.0 * rmse_c4
        and rmse_4b0b > 5.0 * rmse_c1a
        and rmse_4b0b > 5.0 * rmse_c1b
    )
    return {
        "passed": ok,
        "steps": steps,
        "rel_rmse_4b0b": round(rmse_4b0b, 6),
        "rel_rmse_c4": round(rmse_c4, 6),
        "rel_rmse_c1a": round(rmse_c1a, 6),
        "rel_rmse_c1b": round(rmse_c1b, 6),
        "drift_ratio_vs_c4": round(rmse_4b0b / max(rmse_c4, 1e-12), 2),
        "drift_ratio_vs_c1a": round(rmse_4b0b / max(rmse_c1a, 1e-12), 2),
        "drift_ratio_vs_c1b": round(rmse_4b0b / max(rmse_c1b, 1e-12), 2),
    }


def run_check_fp8_attention_parity() -> dict[str, Any]:
    """Verify exact ``fp8_qkvp_flash_attention`` parity vs ``reference_attention`` + broken stand-in failure."""
    checks: list[dict[str, Any]] = []
    all_ok = True
    for n_tok in (16, 37):
        gen = torch.Generator(device="cpu").manual_seed(7904 + n_tok)
        b_sz, heads, dim = 2, 4, 32
        q = (0.4 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
        k = (0.4 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
        v = (0.5 + 0.3 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
        bias = (0.3 * torch.randn((1, heads, n_tok, n_tok), generator=gen)).to(torch.bfloat16)
        km = torch.ones((b_sz, n_tok), dtype=torch.bool)
        km[0, :] = False  # all-masked row
        km[1, n_tok // 2 :] = False

        for mask_mode in ("where", "additive"):
            ref = reference_attention(q, k, v, bias=bias, key_mask=km, mask_mode=mask_mode).float()
            got_full = fp8_qkvp_flash_attention(
                q, k, v, bias=bias, key_mask=km, mask_mode=mask_mode, backend="torch", key_chunk=256
            ).float()
            got_chunked = fp8_qkvp_flash_attention(
                q, k, v, bias=bias, key_mask=km, mask_mode=mask_mode, backend="torch", key_chunk=16
            ).float()
            broken = fp8_qkvp_flash_attention(
                q, k, v, bias=bias, key_mask=km, mask_mode=mask_mode, backend="torch", key_chunk=16, corrupt_standin=True
            ).float()

            ref_n = max(float(ref.norm().item()), 1e-12)
            rel_full = float((got_full - ref).norm().item() / ref_n)
            rel_chunk = float((got_chunked - ref).norm().item() / ref_n)
            rel_broken = float((broken - ref).norm().item() / ref_n)
            finite = bool(torch.isfinite(got_full).all().item() and torch.isfinite(got_chunked).all().item())
            ok = finite and rel_full < 0.02 and rel_chunk < 0.02 and rel_broken > 0.10
            all_ok = all_ok and ok
            checks.append(
                {
                    "n_tok": n_tok,
                    "mask_mode": mask_mode,
                    "finite": finite,
                    "rel_l2_full": round(rel_full, 6),
                    "rel_l2_chunked": round(rel_chunk, 6),
                    "broken_standin_rel_l2": round(rel_broken, 4),
                    "ok": ok,
                }
            )
    return {"passed": all_ok, "cases": checks}


def run_stage_check(args: argparse.Namespace) -> dict[str, Any]:
    """Run all 4 CPU-safe verification checks."""
    polar = run_check_polar_identity()
    snr = run_check_snr_boost()
    cons = run_check_conservation_20step()
    fp8 = run_check_fp8_attention_parity()
    passed = bool(polar["passed"] and snr["passed"] and cons["passed"] and fp8["passed"])
    doc = {
        "gate": "gate79",
        "stage": "check",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(args.device),
        "passed": passed,
        "polar_identity": polar,
        "snr_boost": snr,
        "conservation_20step": cons,
        "fp8_qkvp_attention": fp8,
    }
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(args.out / "gate79_check_summary.json", doc)
    return doc


# ------------------------------------------------------------------ Stage: telemetry (5-min GPU Diagnostic)


def summarize_phase_detector(
    blocks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Check whether ``eta_t`` or ``delta_theta_t`` rises cleanly across the late 20% blocks vs last 2 only."""
    n_blocks = len(blocks)
    if n_blocks == 0:
        return {"n_blocks": 0, "phase_detector_verdict": "no_separation", "metrics": {}}
    k20 = max(1, int(round(0.20 * n_blocks)))
    late_start = max(0, n_blocks - k20)
    last2_start = max(0, n_blocks - 2)

    early = [b for b in blocks if int(b["block"]) < late_start]
    late20 = [b for b in blocks if int(b["block"]) >= late_start]
    late_excl2 = [b for b in blocks if late_start <= int(b["block"]) < last2_start]
    last2 = [b for b in blocks if int(b["block"]) >= last2_start]

    metrics_out: dict[str, Any] = {}
    any_clean = False
    any_last2_only = False
    for key in ("eta_t", "delta_theta_t"):
        e_vals = [float(b[key]) for b in early if b.get(key) is not None]
        l_vals = [float(b[key]) for b in late20 if b.get(key) is not None]
        le_vals = [float(b[key]) for b in late_excl2 if b.get(key) is not None]
        l2_vals = [float(b[key]) for b in last2 if b.get(key) is not None]
        e_med = statistics.median(e_vals) if e_vals else 0.0
        e_max = max(e_vals) if e_vals else 0.0
        l_med = statistics.median(l_vals) if l_vals else 0.0
        le_med = statistics.median(le_vals) if le_vals else l_med
        le_min = min(le_vals) if le_vals else (min(l_vals) if l_vals else 0.0)
        l2_med = statistics.median(l2_vals) if l2_vals else 0.0
        l2_max = max(l2_vals) if l2_vals else 0.0

        denom = max(e_med, 1e-8)
        late20_ratio = l_med / denom
        excl2_ratio = le_med / denom
        last2_ratio = l2_max / denom
        clean = bool(excl2_ratio >= 1.5 and le_min > e_med)
        last2_only = bool((not clean) and last2_ratio >= 3.0)
        any_clean = any_clean or clean
        any_last2_only = any_last2_only or last2_only
        metrics_out[key] = {
            "early_80_median": round(e_med, 6),
            "early_80_max": round(e_max, 6),
            "late_20_median": round(l_med, 6),
            "late_20_excl_last2_median": round(le_med, 6),
            "late_20_excl_last2_min": round(le_min, 6),
            "last2_median": round(l2_med, 6),
            "last2_max": round(l2_max, 6),
            "late20_to_early80_ratio": round(late20_ratio, 3),
            "excl_last2_to_early80_ratio": round(excl2_ratio, 3),
            "last2_max_to_early80_ratio": round(last2_ratio, 3),
            "cleanly_separates_late20": clean,
            "spikes_only_last2": last2_only,
        }

    verdict = (
        "clean_late20_trigger"
        if any_clean
        else ("late2_spike_only" if any_last2_only else "no_separation")
    )
    return {
        "n_blocks": n_blocks,
        "late_20_range": [late_start, n_blocks - 1],
        "last2_range": [last2_start, n_blocks - 1],
        "phase_detector_verdict": verdict,
        "metrics": metrics_out,
    }


@torch.no_grad()
def measure_block_spherical_telemetry(
    z_before: torch.Tensor,
    z_after: torch.Tensor,
    pair_mask: torch.Tensor | None,
    *,
    block_idx: int,
    chunk_rows: int = 256,
) -> dict[str, Any]:
    """Measure per-block ``gamma``, ``eta_t``, ``delta_theta_t``, ``r_diag_to_off_ratio``, and 4-bit RMSEs."""
    n, _, c = z_before.shape
    dev = z_before.device
    pm = _mask_to_bool(pair_mask, (n, n), dev)
    mu_raw = _compute_masked_channel_mean(z_before, pm, chunk_rows=chunk_rows)
    mu_hat = compute_cone_axis(z_before, pm, chunk_rows=chunk_rows)

    tot_sq = 0.0
    sigma_sq = 0.0
    dz_sq = 0.0
    sin2_sum = 0.0
    cos_sum = 0.0
    snr_sum = 0.0
    dtheta_sum = 0.0
    dtheta_cnt = 0.0
    err_unc_sq = 0.0
    err_mp_sq = 0.0
    err_sg_sq = 0.0
    valid_cnt = 0.0

    r_diag_list: list[torch.Tensor] = []
    r_off_samples: list[torch.Tensor] = []
    row_idx_full = torch.arange(n, device=dev)

    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        zb = z_before[r0:r1].float()
        za = z_after[r0:r1].float()
        dl = za - zb
        pm_s = pm[r0:r1] if pm is not None else None

        zbar = zb.mean(dim=-1)
        zc = zb - zbar.unsqueeze(-1)
        r = zc.square().mean(dim=-1).sqrt()
        r_ok = r >= SG_R_FLOOR
        u = torch.where(r_ok.unsqueeze(-1), zc / r.clamp_min(SG_R_FLOOR).unsqueeze(-1), torch.zeros_like(zc))
        cos_t = torch.where(r_ok, (u * mu_hat).mean(dim=-1).clamp(-1.0, 1.0), torch.zeros_like(r))
        sin_t = (1.0 - cos_t * cos_t).clamp_min(0.0).sqrt()
        st_ok = r_ok & (sin_t >= SG_SIN_FLOOR)
        v_raw = torch.where(
            st_ok.unsqueeze(-1),
            (u - cos_t.unsqueeze(-1) * mu_hat) / sin_t.clamp_min(SG_SIN_FLOOR).unsqueeze(-1),
            torch.zeros_like(u),
        )

        # Quantization comparisons on this chunk (4-bit uncentered vs mean-peeled vs SG tangent).
        _, _, rec_unc = _pack_pair_local_sym(zb, bits=4, group_size=16)
        _, _, rec_mp_res = _pack_pair_local_sym(zb - mu_raw, bits=4, group_size=16)
        rec_mp = rec_mp_res + mu_raw
        _, _, vh_rec = _pack_pair_local_sym(v_raw, bits=4, group_size=16)
        zb16 = zbar.clamp(-FP16_MAX, FP16_MAX).to(torch.float16).float()
        r16 = r.clamp(0.0, FP16_MAX).to(torch.float16).float()
        c16 = cos_t.clamp(-1.0, 1.0).to(torch.float16).float()
        s16 = (1.0 - c16 * c16).clamp_min(0.0).sqrt()
        rec_sg = zb16.unsqueeze(-1) + r16.unsqueeze(-1) * (c16.unsqueeze(-1) * mu_hat + s16.unsqueeze(-1) * vh_rec)

        # Delta rotation angle ||delta_perp|| / r
        dc = dl - dl.mean(dim=-1, keepdim=True)
        d_perp = dc - (dc * u).mean(dim=-1, keepdim=True) * u
        ang = d_perp.square().mean(dim=-1).sqrt() / r.clamp_min(1e-6)
        ang_ok = (r >= 1e-6) & pm_s if pm_s is not None else (r >= 1e-6)
        if bool(ang_ok.any()):
            dtheta_sum += float(ang[ang_ok].sum().item())
            dtheta_cnt += float(ang_ok.sum().item())

        # Diag vs off-diag r samples
        rows_g = row_idx_full[r0:r1]
        is_diag = rows_g[:, None] == row_idx_full[None, :]
        diag_m = (is_diag & pm_s) if pm_s is not None else is_diag
        if bool(diag_m.any()):
            r_diag_list.append(r[diag_m].detach().cpu())
        off_m = ((~is_diag) & pm_s) if pm_s is not None else (~is_diag)
        if bool(off_m.any()):
            flat_off = r[off_m]
            stride = max(1, int(flat_off.numel()) // 4096)
            r_off_samples.append(flat_off[::stride].detach().cpu())

        if pm_s is not None:
            m3 = pm_s.unsqueeze(-1)
            tot_sq += float(torch.where(m3, zb, torch.zeros_like(zb)).square().sum().item())
            sigma_sq += float(torch.where(m3, zb - mu_raw, torch.zeros_like(zb)).square().sum().item())
            dz_sq += float(torch.where(m3, dl, torch.zeros_like(dl)).square().sum().item())
            err_unc_sq += float(torch.where(m3, rec_unc - zb, torch.zeros_like(zb)).square().sum().item())
            err_mp_sq += float(torch.where(m3, rec_mp - zb, torch.zeros_like(zb)).square().sum().item())
            err_sg_sq += float(torch.where(m3, rec_sg - zb, torch.zeros_like(zb)).square().sum().item())
            sin2_sum += float((sin_t * sin_t)[pm_s].sum().item())
            cos_sum += float(cos_t[pm_s].sum().item())
            snr_sum += float((1.0 / sin_t.clamp_min(0.05))[pm_s].sum().item())
            valid_cnt += float(pm_s.sum().item())
        else:
            tot_sq += float(zb.square().sum().item())
            sigma_sq += float((zb - mu_raw).square().sum().item())
            dz_sq += float(dl.square().sum().item())
            err_unc_sq += float((rec_unc - zb).square().sum().item())
            err_mp_sq += float((rec_mp - zb).square().sum().item())
            err_sg_sq += float((rec_sg - zb).square().sum().item())
            sin2_sum += float((sin_t * sin_t).sum().item())
            cos_sum += float(cos_t.sum().item())
            snr_sum += float((1.0 / sin_t.clamp_min(0.05)).sum().item())
            valid_cnt += float(sin_t.numel())
        del zb, za, dl, zbar, zc, r, u, cos_t, sin_t, v_raw, rec_unc, rec_mp_res, rec_mp, vh_rec, rec_sg, dc, d_perp

    vc = max(valid_cnt, 1.0)
    mu_norm = float(mu_raw.norm().item())
    sigma_rms = math.sqrt(sigma_sq / vc)
    gamma = mu_norm / max(sigma_rms, 1e-8)
    tot_norm = math.sqrt(max(tot_sq, 1e-30))

    r_diag_med = float(torch.cat(r_diag_list).median().item()) if r_diag_list else 0.0
    r_off_med = float(torch.cat(r_off_samples).median().item()) if r_off_samples else 0.0
    r_ratio = r_diag_med / max(r_off_med, 1e-8) if r_off_med > 0.0 else 0.0

    return {
        "block": int(block_idx),
        "gamma": round(gamma, 4),
        "eta_t": round(float(sin2_sum / vc), 6),
        "cos_theta_mean": round(float(cos_sum / vc), 6),
        "snr_boost": round(float(snr_sum / vc), 4),
        "delta_theta_t": round(float(dtheta_sum / max(dtheta_cnt, 1.0)), 6),
        "dz_over_z": round(math.sqrt(dz_sq) / tot_norm, 6),
        "r_diag_to_off_ratio": round(r_ratio, 4),
        "pair_4b_rmse_uncentered": round(math.sqrt(err_unc_sq) / tot_norm, 6),
        "pair_4b_rmse_mean_peeled": round(math.sqrt(err_mp_sq) / tot_norm, 6),
        "pair_4b_rmse_sg_tangent": round(math.sqrt(err_sg_sq) / tot_norm, 6),
    }


def run_stage_telemetry(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    device: torch.device,
) -> dict[str, Any]:
    """5-min diagnostic pass recording per-block SG telemetry across AF3 (48) & Boltz-2 (64)."""
    if args.out is None:
        raise ValueError("--out is required for --stage telemetry")
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "gate79_telemetry_summary.json"
    recycles_req = 0 if args.recycles is None else int(args.recycles)

    doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.is_file())
        else {
            "gate": "gate79",
            "stage": "telemetry",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "seed": int(args.seed),
            "recycles": recycles_req,
            "cells": {},
            "skipped_missing_batch": [],
        }
    )
    doc.update(_query_gpu_stats(device))

    for model_name in models:
        load_ns = argparse.Namespace(
            model=model_name,
            release="preview2",
            seed=int(args.seed),
            weights=args.weights,
            band_rows=int(args.band_rows),
            trimul_band=int(args.trimul_band),
            backend=args.backend,
        )
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(load_ns, device, wpath)

        for case in cases:
            cell_key = f"{model_name}/{case.name}"
            if args.resume and cell_key in doc["cells"]:
                print(f"[gate79-telemetry] skipping completed {cell_key} (--resume)", flush=True)
                continue
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                msg = f"{cell_key}: missing {model_name} batch ({bpath})"
                print(f"[gate79-telemetry] SKIP {msg}", flush=True)
                if cell_key not in doc["skipped_missing_batch"]:
                    doc["skipped_missing_batch"].append(cell_key)
                continue

            t0 = time.perf_counter()
            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            orig_pf_stack = trunk_gpu.pairformer_stack
            pass_counter = {"idx": -1}
            block_records: list[dict[str, Any]] = []

            @torch.no_grad()
            def _telemetry_pf_stack(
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
                if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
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
                pass_counter["idx"] += 1
                p_idx = pass_counter["idx"]
                if p_idx < recycles_req:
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
                act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
                s_act = (
                    trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
                    if single is not None
                    else None
                )
                z_prev_cpu = torch.empty(act.shape, dtype=act.dtype, device="cpu")
                for b_idx, blk in enumerate(blocks):
                    z_prev_cpu.copy_(act, non_blocking=False)
                    act, s_act = trunk_gpu._pairformer_iteration(
                        blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
                    )
                    z_prev_dev = z_prev_cpu.to(device=act.device)
                    rec = measure_block_spherical_telemetry(
                        z_prev_dev, act, pair_mask, block_idx=b_idx, chunk_rows=int(args.chunk_rows)
                    )
                    block_records.append(rec)
                    del z_prev_dev
                del z_prev_cpu
                raise _StopAfterPairformer()

            with _patched_attrs([(trunk_gpu, "pairformer_stack", _telemetry_pf_stack)]), contextlib.suppress(
                _StopAfterPairformer
            ):
                if model_name == "af3":
                    policy = FastPolicy(
                        backend=args.backend,
                        dtype=torch.bfloat16,
                        band_rows=int(args.band_rows),
                        trimul_band_rows=int(args.trimul_band),
                    )
                    af3_m = AF3Model(
                        params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
                    )
                    gathers = af3_m.atom_gathers(batch)
                    emb = af3_m.run_trunk(
                        batch,
                        num_recycles=recycles_req,
                        generator=torch.Generator(device="cpu").manual_seed(int(args.seed)),
                        gathers=gathers,
                    )
                    close_pair(emb)
                else:
                    b2_prec = boltz2_model.Boltz2Precision(
                        "native",
                        backend=args.backend,
                        band_rows=int(args.band_rows),
                        trimul_band_rows=int(args.trimul_band),
                    )
                    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))
                    boltz2_model.fold(
                        params,
                        batch,
                        recycling_steps=recycles_req,
                        sampling_steps=1,
                        samples=1,
                        msa_indices=None,
                        draws=draws,
                        mode="recompute",
                        precision=b2_prec,
                        config=config,
                        offload=boltz2_model.Offload(),
                    )

            phase_summary = summarize_phase_detector(block_records)
            doc["cells"][cell_key] = {
                "model": model_name,
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": int(tokens_actual),
                "recycles": recycles_req,
                "wall_s": round(time.perf_counter() - t0, 2),
                "phase_detector": phase_summary,
                "blocks": block_records,
            }
            bench_driver._write_json_atomic(summary_path, doc)
            print(
                f"[gate79-telemetry] {cell_key} ({len(block_records)} blocks): "
                f"verdict={phase_summary['phase_detector_verdict']} wall={doc['cells'][cell_key]['wall_s']}s",
                flush=True,
            )
            del batch
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not doc["cells"]:
        raise FileNotFoundError(
            f"no valid (model, case) batches found for models={list(models)} cases={[c.name for c in cases]}"
        )
    all_verdicts = [c["phase_detector"]["phase_detector_verdict"] for c in doc["cells"].values()]
    doc["overall_phase_detector_verdict"] = (
        "clean_late20_trigger"
        if all(v == "clean_late20_trigger" for v in all_verdicts)
        else ("partial_late20_trigger" if any(v == "clean_late20_trigger" for v in all_verdicts) else all_verdicts[0])
    )
    bench_driver._write_json_atomic(summary_path, doc)
    return doc


# ------------------------------------------------------------------ Stage: fold (Isolated Subprocess L3 Workers)


def _run_fold_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    *,
    recycles: int,
    steps: int,
    samples: int,
    tracker: e2e_driver._PhaseTracker | None = None,
) -> dict[str, Any]:
    """Run one AF3 or Boltz-2 E2E fold with paired CPU RNG draws."""
    mark = (lambda nm: tracker.mark(nm)) if tracker is not None else (lambda _nm: None)
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        af3_model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
        gathers = af3_model.atom_gathers(batch)
        embeddings = af3_model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
        mark("trunk")
        sampling: dict[str, Any] = {
            "num_steps": steps,
            "num_samples": samples,
            "attention_backend": args.backend,
            "token_bias_projection": "triton" if args.backend in ("triton", "cute") else "torch",
            "band_rows": int(args.band_rows),
            "offload_whole": True,
            "cache_dtype": torch.bfloat16,
            "generator": gen,
        }
        if gathers is not None:
            sampling["gathers"] = gathers
        try:
            diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
            mark("diffusion")
            restore_pair(embeddings, embeddings["single"].device)
            confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
            distogram = af3_model.distogram_head(batch, embeddings)
            out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
            out.update(af3_model.confidence_scores(batch, confidence))
            mark("heads")
            return out
        finally:
            close_pair(embeddings)

    b2_prec = boltz2_model.Boltz2Precision(
        "native", backend=args.backend, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
    )
    offload = parse_offload("pair:diffusion+confidence", gate70.BOLTZ2_RULES, mode="recompute")
    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))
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
        phase_hook=(lambda nm: mark("heads" if nm == "confidence" else nm)) if tracker is not None else None,
    )


def _run_l3_worker(args: argparse.Namespace) -> int:
    """Execute one isolated L3 E2E fold with ``patch_gate79_trunk`` and write mmCIF + record.json."""
    model_name = args.worker_model
    _validate_models((model_name,))
    arm_obj = GATE79_ARM_MAP[args.worker_arm]
    dir_arm = _dir_arm_label(arm_obj.name)
    args.model = model_name
    args.seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    sig = {
        "gate": "gate79_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate79-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate79_family": arm_obj.family,
        "uses_diag_1d": bool(arm_obj.use_diag_1d),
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
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        counts: dict[str, int] = {}
        sg_telem: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate79_trunk(
            arm_obj,
            counts=counts,
            telemetry_out=sg_telem if arm_obj.family == "sg_pairformer" else None,
            chunk_rows=int(args.chunk_rows),
            pin_host=(device.type == "cuda"),
        ):
            out = _run_fold_forward(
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
            raise ValueError("nonfinite coordinates produced in Gate 79 L3 forward")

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
        all_alloc = [
            float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None
        ]
        all_resv = [
            float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None
        ]
        sg_summary = None
        if sg_telem:
            etas = [float(x["eta_t"]) for x in sg_telem]
            dthetas = [float(x["delta_theta_t"]) for x in sg_telem]
            sg_summary = {
                "num_sublayer_records": len(sg_telem),
                "eta_t_median": round(statistics.median(etas), 6),
                "eta_t_max": round(max(etas), 6),
                "delta_theta_t_median": round(statistics.median(dthetas), 6),
                "delta_theta_t_max": round(max(dthetas), 6),
            }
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
            "gate79_call_counts": counts,
            "gate79_sg_telemetry": sg_summary,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "config_signature": sig,
                "record_path": str(record_path),
            },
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
        print(f"GATE79_L3_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
) -> dict[str, Any]:
    """Run all requested ``(model, arm, case)`` L3 folds in isolated subprocesses."""
    if args.out is None:
        raise ValueError("--out is required for --stage fold")
    folds_dir = args.out / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    # Run ctrl_bf16 first per (model, case).
    ordered_arms = sorted(arms, key=lambda a: 0 if a == "ctrl_bf16" else 1)
    ran: list[dict[str, Any]] = []
    skipped: list[str] = []

    for model_name in models:
        wl = bench_driver._effective_workload(args, model_name)
        for case in cases:
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                key = f"{model_name}/{case.name}"
                print(f"[gate79-fold] SKIP {key}: missing {model_name} batch ({bpath})", flush=True)
                skipped.append(key)
                continue
            for arm_name in ordered_arms:
                dir_arm = _dir_arm_label(arm_name)
                cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--worker-model", model_name,
                    "--worker-arm", arm_name,
                    "--worker-seed", str(int(args.seed)),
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
                    "--chunk-rows", str(args.chunk_rows),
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
                print(f"[gate79-fold] {model_name}/{arm_name}/{case.name}: rc={rc}", flush=True)
                ran.append(
                    {
                        "model": model_name,
                        "arm": arm_name,
                        "dir_arm": dir_arm,
                        "case": case.name,
                        "seed": int(args.seed),
                        "returncode": rc,
                        "cell_dir": str(cell_dir),
                    }
                )

    manifest = {
        "gate": "gate79",
        "stage": "fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": list(models),
        "arms": list(ordered_arms),
        "cases": [c.name for c in cases],
        "seed": int(args.seed),
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out / "gate79_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score & Verdict


def evaluate_gate79_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    telemetry_summary: Mapping[str, Any] | None = None,
    tm_tol: float = 0.015,
    lddt_tol: float = 0.015,
    dockq_tol: float = 0.030,
    bond_margin: int = 5,
    angle_margin: int = 10,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    boltz2_9h1g_bond_cap: int = DEFAULT_BOLTZ2_9H1G_BOND_CAP,
) -> dict[str, Any]:
    """Evaluate Gate 79 Track 2 GO / FALLBACK / KILL / HALT rules across all ``(model, case)`` cells.

    Rules (Track 2 Sections 1.4 & 4.4):
      - Control halt: if ``ctrl_bf16`` (or ``control_bf16``) is missing or failed for ANY cell,
        halt immediately with ``verdict="HALT_CTRL_FAILED"`` and ``go=False``.
      - Per-cell pass bar:
        * ``fit_ok``: ``status == "fit"``, ``coords_finite == True``, ``geometry_status == "ok"``.
        * ``tm_ok``: ``tm_score >= ctrl_tm - tm_tol``.
        * ``lddt_ok``: ``lddt >= ctrl_lddt - lddt_tol``.
        * ``dockq_ok``: ``dockq_global >= ctrl_dockq - dockq_tol`` whenever control has valid DockQ.
        * ``geom_ok``: ``clashes <= ctrl_clashes * clash_ratio + clash_margin``,
          ``angles <= ctrl_angles + angle_margin``, and:
          - Boltz-2 ``n2624_9h1g`` (``9H1G``): ``bond_outliers <= boltz2_9h1g_bond_cap`` (default ``80``,
            vs ``63`` control and ``202`` uncentered MXFP8).
          - AF3 when ``ctrl_bonds == 0`` (e.g. ``2k_30gd``): strict ``0`` bond outliers.
          - All other cells: ``bond_outliers <= ctrl_bonds + bond_margin``.
      - Winner selection:
        * ``GO_SG_PAIRFORMER``: ``c4_sg_pairformer_4b4b`` passes every cell AND holds an edge or
          tie over passing Kahan arms (zero ``diag_1d``, comparable/better TM & bonds, or clean
          automatic late-20% phase trigger).
        * ``FALLBACK_KAHAN``: ``c4`` fails (or clearly trails a passing Kahan arm without a clean
          automatic phase trigger) while ``c1b_kahan_block_cpu`` or ``c1a_kahan_sublayer`` passes
          every cell (preferring ``c1b`` when passing and within 0.005 TM of ``c1a``).
        * ``KILL_4B_DIRECT_READ``: no quantized arm passes every cell (next step: test mean-peeled
          or tangent FP8 forward read).
    """
    if not rows:
        return {
            "gate": "gate79_l3",
            "go": False,
            "verdict": "HALT_CTRL_FAILED",
            "winner": None,
            "reason": "no rows found",
            "margin_origin": "gate_chosen_not_measured_floor",
            "cells": {},
            "arm_summaries": {},
        }

    grouped: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        arm_raw = str(r.get("gate79_arm") or r.get("arm") or "")
        arm_norm = "ctrl_bf16" if arm_raw in ("control_bf16", "ctrl_bf16") else arm_raw
        grouped.setdefault((str(r["model"]), str(r["case"])), {})[arm_norm] = r

    cells_out: dict[str, Any] = {}
    ctrl_failed_cells: list[str] = []
    cand_names_seen: set[str] = set()

    for (model_name, case_name), arm_map in sorted(grouped.items()):
        cell_key = f"{model_name}/{case_name}"
        ctrl = arm_map.get("ctrl_bf16")
        ctrl_ok = (
            ctrl is not None
            and ctrl.get("status") == "fit"
            and bool(ctrl.get("coords_finite", True))
            and ctrl.get("geometry_status") == "ok"
            and _finite_float(ctrl.get("tm_score")) is not None
            and _finite_float(ctrl.get("lddt")) is not None
            and None not in (ctrl.get("clashes_top"), ctrl.get("bond_outliers_top"), ctrl.get("angle_outliers_top"))
        )
        if not ctrl_ok or ctrl is None:
            ctrl_failed_cells.append(cell_key)
            cells_out[cell_key] = {
                "ctrl_ok": False,
                "reason": "missing or failed ctrl_bf16",
                "arms": {},
            }
            continue

        ctrl_tm = float(ctrl["tm_score"])
        ctrl_lddt = float(ctrl["lddt"])
        ctrl_dq = _finite_float(ctrl.get("dockq_global"))
        ctrl_clashes = float(ctrl["clashes_top"])
        ctrl_bonds = int(ctrl["bond_outliers_top"])
        ctrl_angles = int(ctrl["angle_outliers_top"])

        is_b2_9h1g = (model_name == "boltz2") and ("9h1g" in case_name.lower())
        clash_cap = ctrl_clashes * float(clash_ratio) + float(clash_margin)
        angle_cap = ctrl_angles + int(angle_margin)
        if is_b2_9h1g:
            bond_cap = int(boltz2_9h1g_bond_cap)
        elif model_name == "af3" and ctrl_bonds == 0:
            bond_cap = 0
        else:
            bond_cap = ctrl_bonds + int(bond_margin)

        arm_verdicts: dict[str, Any] = {}
        for arm_name, cand in sorted(arm_map.items()):
            if arm_name == "ctrl_bf16":
                continue
            cand_names_seen.add(arm_name)
            coords_ok = bool(cand.get("coords_finite", cand.get("status") == "fit"))
            fit_ok = cand.get("status") == "fit" and coords_ok and cand.get("geometry_status") == "ok"
            cand_tm = _finite_float(cand.get("tm_score"))
            cand_lddt = _finite_float(cand.get("lddt"))
            tm_ok = bool(fit_ok and cand_tm is not None and cand_tm >= ctrl_tm - float(tm_tol))
            lddt_ok = bool(fit_ok and cand_lddt is not None and cand_lddt >= ctrl_lddt - float(lddt_tol))

            geom_ok = False
            if fit_ok and None not in (
                cand.get("clashes_top"),
                cand.get("bond_outliers_top"),
                cand.get("angle_outliers_top"),
            ):
                geom_ok = (
                    float(cand["clashes_top"]) <= clash_cap
                    and int(cand["bond_outliers_top"]) <= bond_cap
                    and int(cand["angle_outliers_top"]) <= angle_cap
                )

            dockq_ok: bool | None = None
            cand_dq = _finite_float(cand.get("dockq_global"))
            if ctrl.get("dockq_status") == "ok" and ctrl_dq is not None:
                if cand.get("dockq_status") == "ok" and cand_dq is not None:
                    dockq_ok = bool(fit_ok and cand_dq >= ctrl_dq - float(dockq_tol))
                elif cand.get("dockq_status") not in ("not_requested", None):
                    dockq_ok = False

            passes = bool(fit_ok and tm_ok and lddt_ok and geom_ok and (dockq_ok is not False))
            arm_verdicts[arm_name] = {
                "pass": passes,
                "fit_ok": fit_ok,
                "tm_ok": tm_ok,
                "lddt_ok": lddt_ok,
                "dockq_ok": dockq_ok,
                "geom_ok": geom_ok,
                "tm_score": cand_tm,
                "tm_delta": round(cand_tm - ctrl_tm, 5) if cand_tm is not None else None,
                "lddt": cand_lddt,
                "lddt_delta": round(cand_lddt - ctrl_lddt, 5) if cand_lddt is not None else None,
                "dockq_global": cand_dq,
                "dockq_delta": round(cand_dq - ctrl_dq, 5) if (cand_dq is not None and ctrl_dq is not None) else None,
                "clashes_top": cand.get("clashes_top"),
                "bond_outliers_top": cand.get("bond_outliers_top"),
                "angle_outliers_top": cand.get("angle_outliers_top"),
                "caps": {"clash_cap": round(clash_cap, 2), "bond_cap": bond_cap, "angle_cap": angle_cap},
            }

        cells_out[cell_key] = {
            "ctrl_ok": True,
            "control": {
                "tm_score": ctrl_tm,
                "lddt": ctrl_lddt,
                "dockq_global": ctrl_dq,
                "clashes_top": ctrl_clashes,
                "bond_outliers_top": ctrl_bonds,
                "angle_outliers_top": ctrl_angles,
            },
            "caps": {"clash_cap": round(clash_cap, 2), "bond_cap": bond_cap, "angle_cap": angle_cap},
            "arms": arm_verdicts,
        }

    if ctrl_failed_cells:
        return {
            "gate": "gate79_l3",
            "go": False,
            "verdict": "HALT_CTRL_FAILED",
            "winner": None,
            "reason": f"ctrl_bf16 missing or failed in cell(s): {ctrl_failed_cells}",
            "margin_origin": "gate_chosen_not_measured_floor",
            "cells": cells_out,
            "arm_summaries": {},
        }

    # Aggregate candidate arms across all cells.
    n_cells = len(cells_out)
    arm_summaries: dict[str, Any] = {}
    for arm_name in sorted(cand_names_seen):
        entries = [cells_out[ck]["arms"].get(arm_name) for ck in cells_out]
        present = [e for e in entries if e is not None]
        passes_all = bool(len(present) == n_cells and all(e["pass"] for e in present))
        tm_ds = [float(e["tm_delta"]) for e in present if e.get("tm_delta") is not None]
        lddt_ds = [float(e["lddt_delta"]) for e in present if e.get("lddt_delta") is not None]
        bonds = [int(e["bond_outliers_top"]) for e in present if e.get("bond_outliers_top") is not None]
        clashes = [float(e["clashes_top"]) for e in present if e.get("clashes_top") is not None]
        arm_spec = GATE79_ARM_MAP.get(arm_name)
        arm_summaries[arm_name] = {
            "cells_present": len(present),
            "cells_total": n_cells,
            "cells_passed": sum(1 for e in present if e["pass"]),
            "passes_all_cells": passes_all,
            "uses_diag_1d": bool(arm_spec.use_diag_1d) if arm_spec is not None else False,
            "mean_tm_delta": round(statistics.fmean(tm_ds), 5) if tm_ds else None,
            "mean_lddt_delta": round(statistics.fmean(lddt_ds), 5) if lddt_ds else None,
            "total_bond_outliers": sum(bonds) if bonds else None,
            "total_clashes": round(sum(clashes), 2) if clashes else None,
        }

    auto_phase_ok = False
    if telemetry_summary is not None:
        auto_phase_ok = telemetry_summary.get("overall_phase_detector_verdict") == "clean_late20_trigger"

    c4_sum = arm_summaries.get("c4_sg_pairformer_4b4b")
    c1a_sum = arm_summaries.get("c1a_kahan_sublayer")
    c1b_sum = arm_summaries.get("c1b_kahan_block_cpu")

    c4_ok = bool(c4_sum and c4_sum["passes_all_cells"])
    c1a_ok = bool(c1a_sum and c1a_sum["passes_all_cells"])
    c1b_ok = bool(c1b_sum and c1b_sum["passes_all_cells"])

    # Pick best passing Kahan arm (prefer c1b when passing and within 0.005 TM of c1a due to 3.09x PCIe cut).
    best_kahan: str | None = None
    if c1b_ok and c1a_ok:
        assert c1a_sum is not None and c1b_sum is not None
        tm_a = c1a_sum["mean_tm_delta"] or 0.0
        tm_b = c1b_sum["mean_tm_delta"] or 0.0
        best_kahan = "c1b_kahan_block_cpu" if (tm_b >= tm_a - 0.005) else "c1a_kahan_sublayer"
    elif c1b_ok:
        best_kahan = "c1b_kahan_block_cpu"
    elif c1a_ok:
        best_kahan = "c1a_kahan_sublayer"

    if c4_ok:
        assert c4_sum is not None
        if best_kahan is None:
            verdict, go, winner = "GO_SG_PAIRFORMER", True, "c4_sg_pairformer_4b4b"
            reason = "c4_sg_pairformer_4b4b passed all cells (zero diag_1d) while no Kahan arm passed"
        else:
            bk_sum = arm_summaries[best_kahan]
            c4_tm = c4_sum["mean_tm_delta"] or 0.0
            bk_tm = bk_sum["mean_tm_delta"] or 0.0
            c4_bonds = c4_sum["total_bond_outliers"] if c4_sum["total_bond_outliers"] is not None else 0
            bk_bonds = bk_sum["total_bond_outliers"] if bk_sum["total_bond_outliers"] is not None else 0
            # c4 wins if it clears all cells without diag_1d and is not clearly beaten by Kahan (or has auto trigger).
            c4_competitive = (c4_tm >= bk_tm - 0.005) and (c4_bonds <= bk_bonds + 5)
            if auto_phase_ok or c4_competitive:
                verdict, go, winner = "GO_SG_PAIRFORMER", True, "c4_sg_pairformer_4b4b"
                reason = (
                    "c4_sg_pairformer_4b4b cleared all cells without diag_1d"
                    + (" with clean late-20% auto phase trigger" if auto_phase_ok else " and matched/beat Kahan")
                )
            else:
                verdict, go, winner = "FALLBACK_KAHAN", True, best_kahan
                reason = f"{best_kahan} clearly outperformed c4_sg_pairformer_4b4b without a clean auto phase trigger"
    elif best_kahan is not None:
        verdict, go, winner = "FALLBACK_KAHAN", True, best_kahan
        reason = f"c4_sg_pairformer_4b4b failed at least one cell; {best_kahan} passed all cells"
    else:
        verdict, go, winner = "KILL_4B_DIRECT_READ", False, None
        reason = "all 4-bit direct-read arms failed at least one cell; test mean-peeled/tangent FP8 forward read next"

    return {
        "gate": "gate79_l3",
        "go": go,
        "verdict": verdict,
        "winner": winner,
        "reason": reason,
        "auto_phase_trigger_ok": auto_phase_ok,
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {
            "tm_tol": tm_tol,
            "lddt_tol": lddt_tol,
            "dockq_tol": dockq_tol,
            "bond_margin": bond_margin,
            "angle_margin": angle_margin,
            "clash_ratio": clash_ratio,
            "clash_margin": clash_margin,
            "boltz2_9h1g_bond_cap": boltz2_9h1g_bond_cap,
        },
        "cells": cells_out,
        "arm_summaries": arm_summaries,
    }


def render_gate79_report(verdict_doc: Mapping[str, Any]) -> str:
    """Render concise Markdown report for Gate 79 L3 results."""
    lines = [
        "# Gate 79: SG-Pairformer vs. Kahan Split-State L3 Verdict",
        "",
        f"- Verdict: **{verdict_doc.get('verdict')}** (`go={verdict_doc.get('go')}`, winner=`{verdict_doc.get('winner')}`)",
        f"- Reason: {verdict_doc.get('reason')}",
        f"- Margin origin: `{verdict_doc.get('margin_origin')}`",
        "",
        "| Cell | Arm | Pass | TM (dTM) | lDDT (dlDDT) | DockQ (dDockQ) | Clashes | Bonds | Angles |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ck, cinfo in sorted((verdict_doc.get("cells") or {}).items()):
        ctrl = cinfo.get("control")
        if ctrl:
            dq_s = f"{ctrl['dockq_global']:.4f}" if ctrl.get("dockq_global") is not None else "n/a"
            lines.append(
                f"| `{ck}` | `ctrl_bf16` | CTRL | {ctrl['tm_score']:.4f} | {ctrl['lddt']:.4f} | {dq_s} | "
                f"{ctrl['clashes_top']} | {ctrl['bond_outliers_top']} | {ctrl['angle_outliers_top']} |"
            )
        for aname, ainfo in sorted((cinfo.get("arms") or {}).items()):
            tm_s = f"{ainfo['tm_score']:.4f} ({ainfo['tm_delta']:+.4f})" if ainfo.get("tm_score") is not None else "n/a"
            ld_s = f"{ainfo['lddt']:.4f} ({ainfo['lddt_delta']:+.4f})" if ainfo.get("lddt") is not None else "n/a"
            dq_s = (
                f"{ainfo['dockq_global']:.4f} ({ainfo['dockq_delta']:+.4f})"
                if ainfo.get("dockq_global") is not None and ainfo.get("dockq_delta") is not None
                else "n/a"
            )
            lines.append(
                f"| `{ck}` | `{aname}` | {'PASS' if ainfo['pass'] else 'FAIL'} | {tm_s} | {ld_s} | {dq_s} | "
                f"{ainfo.get('clashes_top')} | {ainfo.get('bond_outliers_top')} | {ainfo.get('angle_outliers_top')} |"
            )
    return "\n".join(lines) + "\n"


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
) -> dict[str, Any]:
    """Score Gate 79 L3 folds under BioIR/USalign/CCP4 MonLib + DockQ v2 and emit verdict JSON/MD."""
    if args.out is None:
        raise ValueError("--out is required for --stage score")
    folds_dir = args.out / "l3_folds"
    dir_arms = [_dir_arm_label(a) for a in arms]
    payload = bench_driver._score_and_aggregate(
        out_dir=folds_dir,
        models=list(models),
        arms=dir_arms,
        cases=cases,
        seeds=(int(args.seed),),
        usalign_bin=args.usalign,
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"], dockq_bin=args.dockq_bin, dockq_n_cpu=args.dockq_n_cpu
    )
    # Filter out rows whose record_path does not exist (e.g., skipped missing model batch) while preserving failures.
    kept_rows: list[dict[str, Any]] = []
    for row in enriched:
        rec_path = Path(str(row.get("record_path") or ""))
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate79_arm", row.get("arm"))
            row["gate79_family"] = rec.get("gate79_family")
            row["gate79_call_counts"] = rec.get("gate79_call_counts")
            row["gate79_sg_telemetry"] = rec.get("gate79_sg_telemetry")
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    telem_path = args.out / "gate79_telemetry_summary.json"
    telem_doc = json.loads(telem_path.read_text(encoding="utf-8")) if telem_path.is_file() else None

    verdict = evaluate_gate79_verdict(kept_rows, telemetry_summary=telem_doc)
    doc = {
        **verdict,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out / "gate79_l3_verdict.json", doc)
    (args.out / "gate79_report.md").write_text(render_gate79_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: dry


def run_stage_dry(args: argparse.Namespace) -> dict[str, Any]:
    """Fast CPU dry run verifying all 4 math checks + hook install/restore + verdict rules."""
    check_doc = run_stage_check(args)

    # Verify hook install, restoration on normal exit and exception, and unsupported model rejection.
    orig_pf = trunk_gpu.pairformer_stack
    hook_ok = True
    for arm in GATE79_ARMS:
        counts: dict[str, int] = {}
        with patch_gate79_trunk(arm, counts=counts):
            if trunk_gpu.pairformer_stack is orig_pf:
                hook_ok = False
        if trunk_gpu.pairformer_stack is not orig_pf:
            hook_ok = False

    try:
        with patch_gate79_trunk("c4_sg_pairformer_4b4b", counts={}):
            raise RuntimeError("intentional exception test")
    except RuntimeError:
        pass
    hook_restore_exc_ok = trunk_gpu.pairformer_stack is orig_pf

    rejected_of3 = False
    try:
        _validate_models(("openfold3",))
    except ValueError:
        rejected_of3 = True

    # Quick synthetic verdict check (GO_SG_PAIRFORMER + Boltz-2 9H1G 80-bond cap + ctrl failure halt).
    base_rows = [
        {"model": "af3", "case": "2k_30gd", "arm": "control_bf16", "status": "fit", "coords_finite": True, "geometry_status": "ok", "tm_score": 0.988, "lddt": 0.930, "clashes_top": 10, "bond_outliers_top": 0, "angle_outliers_top": 0},
        {"model": "af3", "case": "2k_30gd", "arm": "c4_sg_pairformer_4b4b", "status": "fit", "coords_finite": True, "geometry_status": "ok", "tm_score": 0.987, "lddt": 0.929, "clashes_top": 12, "bond_outliers_top": 0, "angle_outliers_top": 1},
        {"model": "boltz2", "case": "n2624_9h1g", "arm": "control_bf16", "status": "fit", "coords_finite": True, "geometry_status": "ok", "tm_score": 0.850, "lddt": 0.810, "clashes_top": 200, "bond_outliers_top": 63, "angle_outliers_top": 2},
        {"model": "boltz2", "case": "n2624_9h1g", "arm": "c4_sg_pairformer_4b4b", "status": "fit", "coords_finite": True, "geometry_status": "ok", "tm_score": 0.848, "lddt": 0.808, "clashes_top": 210, "bond_outliers_top": 72, "angle_outliers_top": 3},
    ]
    v_go = evaluate_gate79_verdict(base_rows)
    bad_9h1g = [dict(r) for r in base_rows]
    bad_9h1g[3]["bond_outliers_top"] = 85
    v_kill = evaluate_gate79_verdict(bad_9h1g)
    bad_ctrl = [dict(r) for r in base_rows]
    bad_ctrl[0]["status"] = "oom"
    v_halt = evaluate_gate79_verdict(bad_ctrl)

    verdict_ok = (
        v_go["verdict"] == "GO_SG_PAIRFORMER"
        and v_kill["verdict"] == "KILL_4B_DIRECT_READ"
        and v_halt["verdict"] == "HALT_CTRL_FAILED"
    )
    passed = bool(check_doc["passed"] and hook_ok and hook_restore_exc_ok and rejected_of3 and verdict_ok)
    doc = {
        "gate": "gate79",
        "stage": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "passed": passed,
        "check_passed": check_doc["passed"],
        "hook_ok": hook_ok,
        "hook_restore_exc_ok": hook_restore_exc_ok,
        "rejected_unsupported_model": rejected_of3,
        "verdict_checks_ok": verdict_ok,
    }
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(args.out / "gate79_dry_summary.json", doc)
    return doc


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 79: Pre-LN SG-Pairformer vs. Kahan Split-State Falsification Probe",
        allow_abbrev=False,
    )
    p.add_argument("--stage", default="check", choices=VALID_STAGES)
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES), help="Comma-separated prepared cases")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="Comma-separated Gate 79 arms")
    p.add_argument("--prepared-dir", type=Path, default=bench_driver.DEFAULT_PREPARED_DIR)
    p.add_argument(
        "--extra-prepared-dirs",
        type=str,
        default="/mnt/fuse4_data/tae/external_bench_inputs",
        help="Optional colon- or comma-separated extra prepared case directories searched in order.",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=256)
    p.add_argument("--backend", default="triton", choices=("triton", "cute", "torch"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--usalign", type=str, default=bench_driver.DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=None)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    # Hidden isolated L3 worker flags.
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="ctrl_bf16", choices=tuple(GATE79_ARM_MAP), help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def discover_cases_multi_root(
    prepared_dir: Path,
    case_names: Sequence[str],
    *,
    extra_prepared_dirs: Sequence[Path] = (),
) -> list[bench_driver.CaseSpec]:
    """Resolve each requested case across ``prepared_dir`` and optional ``extra_prepared_dirs`` in order."""
    roots: list[Path] = []
    for raw in (prepared_dir, *extra_prepared_dirs):
        p = Path(raw)
        if p not in roots:
            roots.append(p)
    existing_roots = [r for r in roots if r.is_dir()]
    if not existing_roots:
        raise FileNotFoundError(f"none of the prepared directories exist: {[str(r) for r in roots]}")
    resolved: list[bench_driver.CaseSpec] = []
    for name in case_names:
        found: bench_driver.CaseSpec | None = None
        for root in existing_roots:
            try:
                matches = bench_driver.discover_cases(prepared_dir=root, cases_filter=[name])
            except FileNotFoundError:
                continue
            if matches:
                found = matches[0]
                break
        if found is None:
            raise FileNotFoundError(
                f"requested case {name!r} not found under any prepared root: {[str(r) for r in existing_roots]}"
            )
        resolved.append(found)
    return resolved


def _parse_extra_dirs(spec: str | None) -> list[Path]:
    if not spec:
        return []
    out: list[Path] = []
    for chunk in spec.replace(",", ":").split(":"):
        s = chunk.strip()
        if s:
            out.append(Path(s))
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_l3_worker(args)

    models = _validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    arms = _validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))

    if args.stage == "check":
        doc = run_stage_check(args)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if doc["passed"] else 1

    if args.stage == "dry":
        doc = run_stage_dry(args)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if doc["passed"] else 1

    device = torch.device(args.device)
    if args.stage in ("telemetry", "fold") and device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = discover_cases_multi_root(
        args.prepared_dir,
        case_names,
        extra_prepared_dirs=_parse_extra_dirs(args.extra_prepared_dirs),
    )

    if args.stage == "telemetry":
        doc = run_stage_telemetry(args, models, case_specs, device)
        print(
            f"[gate79-telemetry] complete -> {args.out / 'gate79_telemetry_summary.json'} "
            f"(verdict={doc.get('overall_phase_detector_verdict')})",
            flush=True,
        )
        return 0

    if args.stage == "fold":
        manifest = run_stage_fold(args, models, case_specs, arms)
        n_fail = sum(1 for r in manifest["ran"] if r["returncode"] != 0)
        print(
            f"[gate79-fold] complete -> {args.out / 'gate79_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={n_fail}, skipped={len(manifest['skipped_missing_batch'])})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    if args.stage == "score":
        doc = run_stage_score(args, models, case_specs, arms)
        print(
            f"[gate79-score] complete -> {args.out / 'gate79_l3_verdict.json'} "
            f"(verdict={doc['verdict']}, winner={doc['winner']}, go={doc['go']})",
            flush=True,
        )
        return 0 if doc["verdict"] != "HALT_CTRL_FAILED" else 1

    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
