"""Gate 90 (Decision 101a): Unmodified-BF16 4-Plot Pairformer Characterization + GPU SR & Physical Bin-Crossing Probe.

Standalone diagnostic and Level-3 falsification harness strictly outside ``src/`` for AlphaFold 3
and Boltz-2:

  1. ``--stage characterize`` (Zero-Perturbation BF16 4-Plot Model Characterization):
     Monkeypatches ``src.stacks.gpu.pairformer_stack`` with ZERO numerical modification to the
     BF16 forward pass (exact bit-identity to unmodified ``orig_pf_stack``), stepping sublayer by
     sublayer (``trimul_out``, ``trimul_in``, ``triattn_start``, ``triattn_end``,
     ``pair_transition``) across all recycles and blocks using chunked (``c_chunk=16``) GPU
     reductions (no extra full FP32 ``[N, N, 128]`` grids):
       - Plot 1 (Update velocity vs. NVFP4 rounding floor): ``z_rms``, ``delta_rms``, ``rel_vel``
         (global, covalent ``1 <= |i-j| <= 16``, far ``|i-j| > 16``), NVFP4 ``1x16`` E2M1 floor
         ``sigma_q``, ``vel_to_noise`` vs. Chmiel's ``sqrt(3)``, and exact rounding deadband
         fraction ``P(|delta_t| < 0.5 * local_nvfp4_step(Z_t))``.
       - Plot 2 (Full-rank spectrum + 2D spatial skew + steps-to-cross-0.5-bin): landmark SVDs on
         4 strided channels plus channel-RMS ``[N, N]`` (ranks ``8..256`` + effective rank),
         per-sublayer ``16 x 16`` tile Lorenz/Pareto shares (top 5/10/20/50%) + covalent/far tile
         velocity ratio, and observational per-tile cumulative bin-crossing tracker
         (``p10/p25/p50/p75/p90`` steps-to-cross + mean crossing fraction).
       - Plot 3 (Cross-sublayer coherence & temporal persistence): ``cos(delta_t, delta_{t-1})``
         and ``cos(r_t, r_{t-1})`` (global, covalent ``1 <= |i-j| <= 16``, far, per sublayer
         type), plus Jaccard overlap of top-20% active ``16 x 16`` tiles across consecutive
         sublayers and consecutive blocks.

  2. ``--stage fold`` & ``--stage score`` (Plot 4: Bias-vs-Variance + Physical Bin-Crossing L3):
     Compares four arms (all using standard unpatched ``NVFP4 TriMul`` + ``FP8 E4M3 TriAttn``,
     paired against cached ``ctrl_bf16`` via Gate 88 / BioIR / USalign / CCP4 MonLib / DockQ):
       - ``gpu_4b_rtn_raw_tm``: GPU-only pure 4-bit NVFP4 ``Z_hat`` (``band_w=-1``, RTN).
       - ``gpu_4b_sr_raw_tm``: GPU-only pure 4-bit NVFP4 ``Z_hat`` (``band_w=-1``, unbiased SR).
       - ``fb_d1_binx050_znone_raw_tm``: Async ``lag=1``, pure 4-bit ``Z_hat`` (``band_w=-1``),
         ``INT8`` CPU ``E_cpu``, physical bin-crossing carry trigger
         ``tile_rms(E_cpu) >= 0.50 * tile_rms(local_nvfp4_step)`` (exact mass conservation).
       - ``fb_d1_binx050_z16_raw_tm``: Same physical bin-crossing trigger (``tau=0.50``) with
         ``band_w=16`` (controlled comparison against Gate 88A ``fb_d1_p20_raw_tm``).

Emulates storage, delayed sparse H2D packets, and compute precision numerically on GPU buffers
for Level-3 accuracy, covalent geometry, and H2D sparsity telemetry only (zero Level-4 wall-time
or VRAM claims).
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
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter, deque  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, fields, is_dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84  # noqa: E402
from benchmarks.accuracy import gate85_polymer_4bit_l3_gate as gate85  # noqa: E402
from benchmarks.accuracy import gate88_async_cpu_feedback_l3_gate as gate88  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    _patched_attrs,
    _query_gpu_stats,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "characterize", "fold", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
SUBLAYER_NAMES: tuple[str, ...] = gate80.SUBLAYER_NAMES
DEFAULT_TILE_SIZE: int = 16
DEFAULT_ROW_CHUNK: int = 512

NVFP4_GROUP: int = gate84.NVFP4_GROUP  # 16
E2M1_MAX: float = gate84.E2M1_MAX  # 6.0
UE4M3_MAX: float = gate84.UE4M3_MAX  # 448.0
UE4M3_MIN_SUBNORMAL: float = 2.0**-9
CHMIEL_SQRT3: float = math.sqrt(3.0)

SVD_RANKS: tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128, 256)
PARETO_FRACS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.50)


class _StopAfterTrunk(Exception):
    """Raised cleanly after the final main Pairformer recycle completes during characterization."""


@dataclass(frozen=True)
class Gate90Arm:
    name: str
    mode: str  # "ctrl" | "gpu_only" | "async_binx" | "async_rr"
    stochastic: bool = False
    band_w: int = -1
    lag: int = 0
    binx_tau: float = 0.50
    rr_period: int = 0
    host_bits: int = 8
    tile_size: int = DEFAULT_TILE_SIZE
    trimul_mode: str = "raw_nvfp4"

    def __post_init__(self) -> None:
        if self.mode not in ("ctrl", "gpu_only", "async_binx", "async_rr"):
            raise ValueError(f"invalid mode={self.mode!r}")
        if self.band_w < -1:
            raise ValueError(f"band_w must be >= -1, got {self.band_w}")
        if self.lag < 0:
            raise ValueError(f"lag must be >= 0, got {self.lag}")
        if self.mode == "async_binx" and self.binx_tau <= 0.0:
            raise ValueError(f"binx_tau must be > 0 for async_binx, got {self.binx_tau}")
        if self.mode == "async_rr" and self.rr_period < 2:
            raise ValueError(f"rr_period must be >= 2 for async_rr, got {self.rr_period}")
        if self.mode != "async_rr" and self.rr_period != 0:
            raise ValueError(f"rr_period must be 0 unless mode=='async_rr', got {self.rr_period}")
        if self.host_bits not in (0, 4, 8, 32):
            raise ValueError(f"host_bits must be 0, 4, 8, or 32, got {self.host_bits}")
        if self.tile_size <= 0:
            raise ValueError(f"tile_size must be > 0, got {self.tile_size}")
        if self.trimul_mode not in ("raw_nvfp4", "bf16"):
            raise ValueError(f"invalid trimul_mode={self.trimul_mode!r}")

    @property
    def is_ctrl(self) -> bool:
        return self.mode == "ctrl"


GATE90_ARMS: tuple[Gate90Arm, ...] = (
    Gate90Arm("ctrl_bf16", mode="ctrl", stochastic=False, band_w=-1, lag=0, binx_tau=0.0, host_bits=0, trimul_mode="bf16"),
    Gate90Arm("gpu_4b_rtn_raw_tm", mode="gpu_only", stochastic=False, band_w=-1, lag=0, binx_tau=0.0, host_bits=0),
    Gate90Arm("gpu_4b_sr_raw_tm", mode="gpu_only", stochastic=True, band_w=-1, lag=0, binx_tau=0.0, host_bits=0),
    Gate90Arm("gpu_4b_sr_z16_raw_tm", mode="gpu_only", stochastic=True, band_w=16, lag=0, binx_tau=0.0, host_bits=0),
    Gate90Arm("fb_d1_binx050_znone_raw_tm", mode="async_binx", stochastic=False, band_w=-1, lag=1, binx_tau=0.50, host_bits=8),
    Gate90Arm("fb_d1_binx050_z16_raw_tm", mode="async_binx", stochastic=False, band_w=16, lag=1, binx_tau=0.50, host_bits=8),
    Gate90Arm(
        "fb_d1_rr20_z16_raw_tm",
        mode="async_rr",
        stochastic=False,
        band_w=16,
        lag=1,
        binx_tau=0.0,
        rr_period=5,
        host_bits=8,
    ),
)
GATE90_ARM_MAP: dict[str, Gate90Arm] = {a.name: a for a in GATE90_ARMS}
DEFAULT_SCREEN_ARMS: tuple[str, ...] = (
    "gpu_4b_rtn_raw_tm",
    "gpu_4b_sr_raw_tm",
    "fb_d1_binx050_znone_raw_tm",
    "fb_d1_binx050_z16_raw_tm",
)


def _dir_arm_label(arm_name: str) -> str:
    return gate88._dir_arm_label(arm_name)


def _move_tree_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors inside frozen weight dataclasses to ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if is_dataclass(obj) and not isinstance(obj, type):
        return type(obj)(**{f.name: _move_tree_to_device(getattr(obj, f.name), device) for f in fields(obj)})
    return obj


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = "ctrl_bf16" if raw in ("ctrl_bf16", "control_bf16") else str(raw)
        if a not in GATE90_ARM_MAP:
            raise ValueError(f"unsupported arm {raw!r}; expected subset of {tuple(GATE90_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


def resolve_recycles_map(
    default_recycles: int | None,
    spec: str | None,
    models: Sequence[str],
) -> dict[str, int]:
    """Resolve per-model recycle counts defaulting to each model's full production workload."""
    base = {
        m: int(bench_driver.WORKLOAD_DEFAULTS[m]["recycles"] if default_recycles is None else default_recycles)
        for m in models
    }
    if any(v < 0 for v in base.values()):
        raise ValueError(f"--recycles must be >= 0, got {default_recycles}")
    if not spec:
        return base
    parsed = gate80.parse_recycles_map(0, spec, SUPPORTED_MODELS)
    for raw_item in spec.replace("+", ",").split(","):
        item = raw_item.strip()
        if not item:
            continue
        m_name = item.split(":", 1)[0].strip()
        if m_name in base:
            base[m_name] = int(parsed[m_name])
    return base


# ------------------------------------------------------------------ Exact NVFP4 1x16 E2M1 RTN, SR, & Local Bin Step


def _round_e4m3_ceil(s_raw: torch.Tensor) -> torch.Tensor:
    """Return smallest non-negative FP8 E4M3FN value >= ``s_raw`` (clamped at ``448.0``).

    Guarantees ``eff_scale * 6.0 >= b_max`` on every 16-element group so NVFP4 stochastic
    rounding never clips group maxima and remains strictly unbiased across all E2M1 intervals.
    """
    clamped = s_raw.clamp(0.0, UE4M3_MAX)
    s_fp8 = clamped.to(torch.float8_e4m3fn)
    s_f32 = s_fp8.to(torch.float32)
    needs_up = (clamped > 0.0) & (s_f32 < clamped)
    bits = s_fp8.view(torch.uint8)
    bits_up = torch.where(needs_up & (bits < 0x7E), bits + 1, bits)
    return bits_up.view(torch.float8_e4m3fn).to(torch.float32)


def _e2m1_bracket_lo_hi(ax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Locate adjacent E2M1 magnitude levels ``[lo, hi]`` from ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``."""
    lo = torch.zeros_like(ax)
    hi = torch.full_like(ax, 0.5)
    for lvl_lo, lvl_hi in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0)):
        m = ax >= lvl_lo
        lo = torch.where(m, lvl_lo, lo)
        hi = torch.where(m, lvl_hi, hi)
    return lo, hi


def _draw_uniform_01(
    shape: tuple[int, ...],
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw ``U[0, 1)`` FP32 tensor on ``device`` safely even if ``generator`` lives on CPU."""
    if generator is None:
        return torch.rand(shape, device=device, dtype=torch.float32)
    if generator.device == device:
        return torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
    sub_seed = int(torch.randint(0, (1 << 62) - 1, (1,), generator=generator).item())
    dev_gen = torch.Generator(device=device).manual_seed(sub_seed)
    return torch.rand(shape, device=device, dtype=torch.float32, generator=dev_gen)


def _compute_nvfp4_scales_1x16(
    xb: torch.Tensor,
    *,
    global_amax: torch.Tensor | float | None,
    use_e4m3_scale: bool,
    ceil_scale: bool,
) -> torch.Tensor:
    """Compute effective per-16-group scale ``eff_scale`` of shape ``xb.shape[:-1]``."""
    b_max = xb.abs().amax(dim=-1)
    if not use_e4m3_scale:
        return b_max / E2M1_MAX

    if global_amax is None:
        gmax = b_max.amax()
    elif isinstance(global_amax, torch.Tensor):
        gmax = global_amax.to(device=xb.device, dtype=torch.float32)
        while gmax.ndim < b_max.ndim:
            gmax = gmax.unsqueeze(-1)
    else:
        gmax = torch.tensor(float(global_amax), device=xb.device, dtype=torch.float32)

    alpha = gmax / (E2M1_MAX * UE4M3_MAX)
    alpha_pos = alpha > 0.0
    safe_alpha = torch.where(alpha_pos, alpha, torch.ones_like(alpha))
    s_raw = torch.where(alpha_pos, b_max / (E2M1_MAX * safe_alpha), torch.zeros_like(b_max))
    if ceil_scale:
        s_fp8 = _round_e4m3_ceil(s_raw)
    else:
        s_fp8 = s_raw.clamp(0.0, UE4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
        s_fp8 = torch.where(b_max > 0.0, s_fp8.clamp(min=UE4M3_MIN_SUBNORMAL), torch.zeros_like(s_fp8))
    return torch.where((b_max > 0.0) & alpha_pos, alpha * s_fp8, torch.zeros_like(b_max))


@torch.no_grad()
def nvfp4_e2m1_quantize_1x16(
    x: torch.Tensor,
    *,
    stochastic: bool = False,
    generator: torch.Generator | None = None,
    global_amax: torch.Tensor | float | None = None,
    valid_mask: torch.Tensor | None = None,
    use_e4m3_scale: bool = True,
    return_step: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact NVFP4 ``1x16`` E2M1 quantize/dequantize along the last axis (``C``), RTN or SR.

    Groups 16 elements along the last axis (matching NVFP4 ``1x16`` E4M3 micro-scaling), scales by
    ``max(|x|) / 6.0``, locates adjacent E2M1 levels ``[lo, hi]`` from
    ``{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`` on magnitude, rounds either to nearest-even
    (``stochastic=False``) or stochastically up with probability ``(|x_scaled| - lo) / (hi - lo)``
    (``stochastic=True``), and restores sign and scale.

    Returns FP32 dequantized tensor ``dq`` (or ``(dq, local_step)`` when ``return_step=True``).
    """
    orig_c = int(x.shape[-1])
    xf = x.to(torch.float32)
    vm: torch.Tensor | None = None
    if valid_mask is not None:
        vm = valid_mask.to(device=xf.device, dtype=torch.bool)
        if vm.ndim < xf.ndim:
            vm = vm.unsqueeze(-1)
        vm = vm.expand_as(xf)
        xf = torch.where(vm, xf, torch.zeros_like(xf))

    pad_c = (NVFP4_GROUP - (orig_c % NVFP4_GROUP)) % NVFP4_GROUP
    xp = torch.nn.functional.pad(xf, (0, pad_c)) if pad_c else xf
    n_blk = xp.shape[-1] // NVFP4_GROUP
    xb = xp.reshape(*xp.shape[:-1], n_blk, NVFP4_GROUP)

    eff = _compute_nvfp4_scales_1x16(
        xb, global_amax=global_amax, use_e4m3_scale=use_e4m3_scale, ceil_scale=bool(stochastic)
    )
    active = eff > 0.0
    safe_eff = torch.where(active, eff, torch.ones_like(eff)).unsqueeze(-1)
    scaled = xb / safe_eff
    ax = scaled.abs().clamp(max=E2M1_MAX)

    if stochastic:
        lo, hi = _e2m1_bracket_lo_hi(ax)
        step_u = hi - lo
        prob_hi = ((ax - lo) / step_u).clamp(0.0, 1.0)
        u = _draw_uniform_01(tuple(ax.shape), ax.device, generator)
        q_mag = torch.where(u < prob_hi, hi, lo)
        q_signed = torch.where(active.unsqueeze(-1), torch.copysign(q_mag, xb), torch.zeros_like(xb))
    else:
        q_signed = torch.where(active.unsqueeze(-1), gate84.quantize_e2m1(scaled), torch.zeros_like(xb))
        if return_step:
            lo, hi = _e2m1_bracket_lo_hi(ax)
            step_u = hi - lo

    dq = (q_signed * eff.unsqueeze(-1)).reshape(*xp.shape[:-1], n_blk * NVFP4_GROUP)
    if pad_c:
        dq = dq[..., :orig_c]
    if vm is not None:
        dq = torch.where(vm, dq, torch.zeros_like(dq))

    if not return_step:
        return dq

    step_val = torch.where(active.unsqueeze(-1), step_u * eff.unsqueeze(-1), torch.zeros_like(xb))
    step_out = step_val.reshape(*xp.shape[:-1], n_blk * NVFP4_GROUP)
    if pad_c:
        step_out = step_out[..., :orig_c]
    if vm is not None:
        step_out = torch.where(vm, step_out, torch.zeros_like(step_out))
    return dq, step_out


@torch.no_grad()
def nvfp4_local_step_1x16(
    x: torch.Tensor,
    *,
    global_amax: torch.Tensor | float | None = None,
    valid_mask: torch.Tensor | None = None,
    use_e4m3_scale: bool = True,
) -> torch.Tensor:
    """Return exact local NVFP4 ``1x16`` E2M1 bin width ``(hi - lo) * scale`` along the last axis."""
    orig_c = int(x.shape[-1])
    xf = x.to(torch.float32)
    vm: torch.Tensor | None = None
    if valid_mask is not None:
        vm = valid_mask.to(device=xf.device, dtype=torch.bool)
        if vm.ndim < xf.ndim:
            vm = vm.unsqueeze(-1)
        vm = vm.expand_as(xf)
        xf = torch.where(vm, xf, torch.zeros_like(xf))

    pad_c = (NVFP4_GROUP - (orig_c % NVFP4_GROUP)) % NVFP4_GROUP
    xp = torch.nn.functional.pad(xf, (0, pad_c)) if pad_c else xf
    n_blk = xp.shape[-1] // NVFP4_GROUP
    xb = xp.reshape(*xp.shape[:-1], n_blk, NVFP4_GROUP)

    eff = _compute_nvfp4_scales_1x16(xb, global_amax=global_amax, use_e4m3_scale=use_e4m3_scale, ceil_scale=False)
    active = eff > 0.0
    safe_eff = torch.where(active, eff, torch.ones_like(eff)).unsqueeze(-1)
    ax = (xb.abs() / safe_eff).clamp(max=E2M1_MAX)
    lo, hi = _e2m1_bracket_lo_hi(ax)
    step_val = torch.where(active.unsqueeze(-1), (hi - lo) * eff.unsqueeze(-1), torch.zeros_like(xb))
    step_out = step_val.reshape(*xp.shape[:-1], n_blk * NVFP4_GROUP)
    if pad_c:
        step_out = step_out[..., :orig_c]
    if vm is not None:
        step_out = torch.where(vm, step_out, torch.zeros_like(step_out))
    return step_out


@torch.no_grad()
def compute_deadband_fraction(
    z: torch.Tensor,
    delta: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
    *,
    global_amax: torch.Tensor | float | None = None,
    c_chunk: int = 16,
    use_e4m3_scale: bool = True,
) -> float:
    """Compute exact fraction of valid elements with ``|delta| < 0.5 * nvfp4_local_step_1x16(z)``."""
    if z.shape != delta.shape:
        raise ValueError(f"z and delta shapes must match, got {tuple(z.shape)} vs {tuple(delta.shape)}")
    dev = z.device
    c = int(z.shape[-1])
    vm_2d: torch.Tensor | None = None
    if pair_mask is not None:
        pm = pair_mask.to(device=dev)
        vm_2d = pm if pm.dtype == torch.bool else (pm > 0.5)
        if tuple(vm_2d.shape) != tuple(z.shape[:-1]):
            vm_2d = vm_2d.expand(z.shape[:-1])

    if global_amax is None:
        if vm_2d is not None:
            gmax = torch.where(vm_2d.unsqueeze(-1), z.float(), torch.zeros((), device=dev)).abs().amax()
        else:
            gmax = z.float().abs().amax()
    else:
        gmax = global_amax

    in_db = torch.zeros((), device=dev, dtype=torch.float64)
    tot = torch.zeros((), device=dev, dtype=torch.float64)
    step_c = max(NVFP4_GROUP, (int(c_chunk) // NVFP4_GROUP) * NVFP4_GROUP)
    for c0 in range(0, c, step_c):
        c1 = min(c0 + step_c, c)
        zc = z[..., c0:c1].to(torch.float32)
        dc = delta[..., c0:c1].to(torch.float32)
        lstep = nvfp4_local_step_1x16(zc, global_amax=gmax, valid_mask=vm_2d, use_e4m3_scale=use_e4m3_scale)
        hit = dc.abs() < (0.5 * lstep)
        if vm_2d is not None:
            m3 = vm_2d.unsqueeze(-1).expand_as(hit)
            in_db = in_db + (hit & m3).sum(dtype=torch.float64)
            tot = tot + m3.sum(dtype=torch.float64)
        else:
            in_db = in_db + hit.sum(dtype=torch.float64)
            tot = tot + float(hit.numel())
    vals = torch.stack((in_db, tot)).cpu().tolist()
    return float(vals[0] / vals[1]) if vals[1] > 0.0 else 0.0


# ------------------------------------------------------------------ Rank Spectrum, Tile Skew & Histograms


def select_landmark_indices(total: int, kind: str) -> list[int]:
    """Select sorted landmark indices: ``{0, L//4, L//2, 3*L//4, L-1}`` (blocks) or ``{0, R//2, R-1}`` (recycles)."""
    n = int(total)
    if n <= 0:
        return []
    if kind == "block":
        raw = (0, n // 4, n // 2, (3 * n) // 4, n - 1)
    elif kind == "recycle":
        raw = (0, n // 2, n - 1)
    else:
        raise ValueError(f"unsupported landmark kind={kind!r}")
    return sorted({max(0, min(n - 1, idx)) for idx in raw})


@torch.no_grad()
def compute_matrix_rank_spectrum(
    mat: torch.Tensor,
    *,
    ranks: Sequence[int] = SVD_RANKS,
    svd_exact_max_n: int = 4096,
) -> dict[str, Any]:
    """Compute singular value energy captured at ``ranks`` and effective rank ``exp(H(s^2 / ||M||_F^2))``."""
    if mat.ndim != 2:
        raise ValueError(f"mat must be 2D [N, M], got {tuple(mat.shape)}")
    mf = mat.to(torch.float32)
    min_dim = min(int(mf.shape[0]), int(mf.shape[1]))
    total_energy = float(mf.to(torch.float64).square().sum().item())
    if min_dim == 0 or total_energy <= 1e-30:
        return {
            "svd_method": "empty",
            "fro_norm": 0.0,
            "top1_sv": 0.0,
            "effective_rank": 0.0,
            "energy_by_rank": {str(int(r)): 0.0 for r in ranks},
        }

    if min_dim <= int(svd_exact_max_n):
        sv = torch.linalg.svdvals(mf)
        svd_method = "exact"
        s2 = sv.to(torch.float64).square()
        denom = max(float(s2.sum().item()), 1e-30)
        p = s2 / denom
        p_pos = p[p > 0.0]
        entropy = float(-(p_pos * torch.log(p_pos)).sum().item())
        erank = math.exp(entropy)
    else:
        q = min(max(max(int(r) for r in ranks) + 32, 288), min_dim)
        _, sv, _ = torch.svd_lowrank(mf, q=q, niter=4)
        svd_method = "lowrank"
        s2 = sv.to(torch.float64).square()
        denom = max(total_energy, 1e-30)
        p = (s2 / denom).clamp(min=0.0, max=1.0)
        p_pos = p[p > 0.0]
        entropy = float(-(p_pos * torch.log(p_pos)).sum().item())
        rem = max(0.0, 1.0 - float(p.sum().item()))
        if rem > 1e-12:
            entropy += -rem * math.log(rem)
        erank = math.exp(entropy)

    sv_len = int(s2.numel())
    energy_by_rank: dict[str, float] = {}
    for r in ranks:
        k = min(int(r), sv_len)
        energy_by_rank[str(int(r))] = round(min(1.0, float(s2[:k].sum().item()) / denom), 6)

    return {
        "svd_method": svd_method,
        "fro_norm": round(math.sqrt(total_energy), 6),
        "top1_sv": round(float(sv[0].item()), 6) if sv_len > 0 else 0.0,
        "effective_rank": round(erank, 4),
        "energy_by_rank": energy_by_rank,
    }


@torch.no_grad()
def compute_tile_pareto_shares(
    tile_energy: torch.Tensor,
    valid_tile_mask: torch.Tensor,
    *,
    fracs: Sequence[float] = PARETO_FRACS,
) -> dict[str, float]:
    """Return share of total valid-tile energy captured by the top ``p`` fraction of valid tiles."""
    valid_vals = tile_energy[valid_tile_mask].to(torch.float64)
    n_valid = int(valid_vals.numel())
    if n_valid == 0:
        return {f"top_{int(round(100 * p)):02d}pct": 0.0 for p in fracs}
    total = float(valid_vals.sum().item())
    if total <= 1e-30:
        return {f"top_{int(round(100 * p)):02d}pct": 0.0 for p in fracs}
    sorted_vals = torch.sort(valid_vals, descending=True).values
    cumsum = torch.cumsum(sorted_vals, dim=0)
    out: dict[str, float] = {}
    for p in fracs:
        k = max(1, min(n_valid, int(math.ceil(float(p) * n_valid))))
        out[f"top_{int(round(100 * p)):02d}pct"] = round(min(1.0, float(cumsum[k - 1].item()) / total), 6)
    return out


def _top_p_tile_mask(tile_score: torch.Tensor, valid_tile_mask: torch.Tensor, frac: float = 0.20) -> torch.Tensor:
    n_valid = int(valid_tile_mask.sum().item())
    if n_valid == 0:
        return torch.zeros_like(valid_tile_mask)
    k = max(1, min(n_valid, int(math.ceil(float(frac) * n_valid))))
    scores = torch.where(valid_tile_mask, tile_score.to(torch.float32), torch.full_like(tile_score, -1.0)).reshape(-1)
    idx = torch.topk(scores, k=k, largest=True, sorted=False).indices
    sel = torch.zeros_like(scores, dtype=torch.bool)
    sel[idx] = True
    return sel.view_as(valid_tile_mask) & valid_tile_mask


def _bool_jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    inter = int((a & b).sum().item())
    union = int((a | b).sum().item())
    return 1.0 if union == 0 else float(inter) / float(union)


def _histogram_percentiles(hist: Mapping[int, int]) -> dict[str, Any]:
    """Compute exact integer percentiles ``p10/p25/p50/p75/p90`` and mean from an age histogram."""
    items = sorted((int(k), int(v)) for k, v in hist.items() if int(v) > 0)
    total = sum(v for _, v in items)
    if total == 0:
        return {
            "events": 0,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    mean_v = sum(k * v for k, v in items) / float(total)
    out: dict[str, Any] = {
        "events": int(total),
        "mean": round(mean_v, 4),
        "min": int(items[0][0]),
        "max": int(items[-1][0]),
    }
    for label, q in (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90)):
        target = max(1, int(math.ceil(q * total)))
        cum = 0
        chosen = items[-1][0]
        for age, cnt in items:
            cum += cnt
            if cum >= target:
                chosen = age
                break
        out[label] = int(chosen)
    return out


# ------------------------------------------------------------------ Stage: characterize (Zero-Perturbation BF16)


class _BF16DynamicsObserver:
    """Zero-perturbation observational tracker for Plots 1, 2, and 3 on unmodified BF16 ``Z``.

    Keeps only compact BF16 scratch buffers (``z_before``, ``delta_prev``, ``r_prev``,
    ``cum_delta_vec``) and ``[nt, nt]`` tile scalars; never allocates a full FP32 ``[N, N, C]``
    tensor and never writes into the model's ``act`` buffer.
    """

    def __init__(
        self,
        shape: tuple[int, int, int],
        pair_mask: torch.Tensor | None,
        device: torch.device,
        *,
        tile_size: int = DEFAULT_TILE_SIZE,
        c_chunk: int = 16,
        row_chunk: int = DEFAULT_ROW_CHUNK,
        svd_exact_max_n: int = 4096,
    ) -> None:
        self.n, n_col, self.c = (int(s) for s in shape)
        if self.n != n_col:
            raise ValueError(f"expected square [N, N, C], got {shape}")
        self.device = device
        self.tile_size = int(tile_size)
        self.c_chunk = max(NVFP4_GROUP, (int(c_chunk) // NVFP4_GROUP) * NVFP4_GROUP)
        self.row_chunk = max(self.tile_size, (int(row_chunk) // self.tile_size) * self.tile_size)
        self.svd_exact_max_n = int(svd_exact_max_n)

        self.nt = (self.n + self.tile_size - 1) // self.tile_size
        self.n_pad = self.nt * self.tile_size
        self.pad = self.n_pad - self.n

        if pair_mask is None:
            self.m1d = torch.ones((self.n,), device=device, dtype=torch.bool)
        else:
            self.m1d = gate84._valid_1d_mask(pair_mask.to(device=device))
        self.valid2d = self.m1d[:, None] & self.m1d[None, :]
        idx = torch.arange(self.n, device=device)
        dist = (idx[:, None] - idx[None, :]).abs()
        self.cov_mask = self.valid2d & (dist >= 1) & (dist <= 16)
        self.far_mask = self.valid2d & (dist > 16)
        self.n_valid_pairs = int(self.valid2d.sum().item())
        self.n_cov_pairs = int(self.cov_mask.sum().item())
        self.n_far_pairs = int(self.far_mask.sum().item())

        valid_pad = (
            torch.nn.functional.pad(self.valid2d, (0, self.pad, 0, self.pad), value=False)
            if self.pad
            else self.valid2d
        )
        self.tile_valid_counts = valid_pad.view(self.nt, self.tile_size, self.nt, self.tile_size).sum(dim=(1, 3)).float()
        self.valid_tile_mask = self.tile_valid_counts > 0
        self.n_valid_tiles = int(self.valid_tile_mask.sum().item())

        t_idx = torch.arange(self.nt, device=device)
        t_dist = (t_idx[:, None] - t_idx[None, :]).abs()
        self.cov_tile_mask = self.valid_tile_mask & (t_dist <= 1)
        self.far_tile_mask = self.valid_tile_mask & (t_dist > 1)
        self.n_cov_tiles = int(self.cov_tile_mask.sum().item())
        self.n_far_tiles = int(self.far_tile_mask.sum().item())
        self.strided_channels = list(dict.fromkeys([0, self.c // 4, self.c // 2, (3 * self.c) // 4]))

        # BF16 working state (zero extra FP32 [N, N, C] grids).
        self.z_before = torch.empty((self.n, self.n, self.c), device=device, dtype=torch.bfloat16)
        self.delta_prev = torch.empty((self.n, self.n, self.c), device=device, dtype=torch.bfloat16)
        self.r_prev = torch.empty((self.n, self.n, self.c), device=device, dtype=torch.bfloat16)
        self.cum_delta_vec = torch.zeros((self.n, self.n, self.c), device=device, dtype=torch.bfloat16)

        self.tile_age_vec = torch.zeros((self.nt, self.nt), device=device, dtype=torch.int32)
        self.tile_cum_l1 = torch.zeros((self.nt, self.nt), device=device, dtype=torch.float32)
        self.tile_age_l1 = torch.zeros((self.nt, self.nt), device=device, dtype=torch.int32)
        self.block_tile_delta_sq = torch.zeros((self.nt, self.nt), device=device, dtype=torch.float32)

        self.has_prev: bool = False
        self.prev_top20_sub: torch.Tensor | None = None
        self.prev_top20_blk: torch.Tensor | None = None

        self.vec_age_hist: Counter[int] = Counter()
        self.l1_age_hist: Counter[int] = Counter()
        self.block_jaccards: list[dict[str, Any]] = []
        self.sublayer_records: list[dict[str, Any]] = []
        self.landmark_svd_records: list[dict[str, Any]] = []

    def close(self) -> None:
        empty = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
        self.z_before = empty
        self.delta_prev = empty
        self.r_prev = empty
        self.cum_delta_vec = empty

    def _tile_mask_to_pixel_mask(self, tile_mask: torch.Tensor) -> torch.Tensor:
        expanded = tile_mask.repeat_interleave(self.tile_size, dim=0).repeat_interleave(self.tile_size, dim=1)
        return expanded[: self.n, : self.n] & self.valid2d

    def _global_amax_valid(self, z_nnc: torch.Tensor) -> torch.Tensor:
        gmax = torch.zeros((), device=self.device, dtype=torch.float32)
        for r0 in range(0, self.n, self.row_chunk):
            r1 = min(r0 + self.row_chunk, self.n)
            sub = z_nnc[r0:r1].float()
            sub = torch.where(self.valid2d[r0:r1].unsqueeze(-1), sub, torch.zeros((), device=self.device))
            gmax = torch.maximum(gmax, sub.abs().amax())
            del sub
        return gmax

    @torch.no_grad()
    def observe_sublayer(
        self,
        z_after: torch.Tensor,
        *,
        pass_idx: int,
        block_idx: int,
        sublayer_idx: int,
        sublayer_name: str,
        collect_svd: bool,
    ) -> dict[str, Any]:
        """Compute Plot 1, 2, and 3 metrics for ``delta_t = z_after - self.z_before`` with zero mutation to ``z_after``."""
        gmax_z = self._global_amax_valid(self.z_before)

        # Single FP64 GPU accumulator vector (28 scalars -> 1 CPU sync at sublayer end).
        # [0..2]: z_sq (all, cov, far)
        # [3..5]: d_sq (all, cov, far)
        # [6..8]: r_sq (all, cov, far)
        # [9..11]: deadband_hits (all, cov, far)
        # [12..14]: deadband_tot (all, cov, far)
        # [15..17]: dot(d_t, d_{t-1}) (all, cov, far)
        # [18..20]: ||d_{t-1}||^2 (all, cov, far)
        # [21..23]: dot(r_t, r_{t-1}) (all, cov, far)
        # [24..26]: ||r_{t-1}||^2 (all, cov, far)
        acc = torch.zeros((27,), device=self.device, dtype=torch.float64)

        tile_d_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        tile_cum_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        tile_step_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        ch_rms_sq = torch.zeros((self.n, self.n), device=self.device, dtype=torch.float32) if collect_svd else None

        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            cc = c1 - c0
            for r0 in range(0, self.n, self.row_chunk):
                r1 = min(r0 + self.row_chunk, self.n)
                rb = r1 - r0
                ti0 = r0 // self.tile_size
                nt_r = (rb + self.tile_size - 1) // self.tile_size
                pad_r = nt_r * self.tile_size - rb

                vm_r = self.valid2d[r0:r1]
                cm_r = self.cov_mask[r0:r1]
                fm_r = self.far_mask[r0:r1]
                vm3 = vm_r.unsqueeze(-1)
                cm3 = cm_r.unsqueeze(-1)
                fm3 = fm_r.unsqueeze(-1)

                zb = torch.where(vm3, self.z_before[r0:r1, :, c0:c1].float(), 0.0)
                za = torch.where(vm3, z_after[r0:r1, :, c0:c1].float(), 0.0)
                dl = torch.where(vm3, za - zb, 0.0)
                del za

                zq, lstep = nvfp4_e2m1_quantize_1x16(
                    zb, stochastic=False, global_amax=gmax_z, valid_mask=vm_r, use_e4m3_scale=True, return_step=True
                )
                rt = torch.where(vm3, zb - zq, 0.0)
                del zq

                # Plot 1 reductions (all, covalent, far).
                z2 = zb.square().sum(dim=-1, dtype=torch.float64)
                d2 = dl.square().sum(dim=-1, dtype=torch.float64)
                r2 = rt.square().sum(dim=-1, dtype=torch.float64)
                zero2 = torch.zeros_like(z2)
                acc[0] += z2.sum(dtype=torch.float64)
                acc[1] += torch.where(cm_r, z2, zero2).sum(dtype=torch.float64)
                acc[2] += torch.where(fm_r, z2, zero2).sum(dtype=torch.float64)
                acc[3] += d2.sum(dtype=torch.float64)
                acc[4] += torch.where(cm_r, d2, zero2).sum(dtype=torch.float64)
                acc[5] += torch.where(fm_r, d2, zero2).sum(dtype=torch.float64)
                acc[6] += r2.sum(dtype=torch.float64)
                acc[7] += torch.where(cm_r, r2, zero2).sum(dtype=torch.float64)
                acc[8] += torch.where(fm_r, r2, zero2).sum(dtype=torch.float64)

                in_db = dl.abs() < (0.5 * lstep)
                acc[9] += (in_db & vm3).sum(dtype=torch.float64)
                acc[10] += (in_db & cm3).sum(dtype=torch.float64)
                acc[11] += (in_db & fm3).sum(dtype=torch.float64)
                acc[12] += vm_r.sum(dtype=torch.float64) * float(cc)
                acc[13] += cm_r.sum(dtype=torch.float64) * float(cc)
                acc[14] += fm_r.sum(dtype=torch.float64) * float(cc)
                del z2, d2, r2, in_db

                # Plot 3 cosines against previous sublayer.
                if self.has_prev:
                    dp = torch.where(vm3, self.delta_prev[r0:r1, :, c0:c1].float(), 0.0)
                    rp = torch.where(vm3, self.r_prev[r0:r1, :, c0:c1].float(), 0.0)
                    dd_dot = (dl * dp).sum(dim=-1, dtype=torch.float64)
                    dp2 = dp.square().sum(dim=-1, dtype=torch.float64)
                    rr_dot = (rt * rp).sum(dim=-1, dtype=torch.float64)
                    rp2 = rp.square().sum(dim=-1, dtype=torch.float64)
                    acc[15] += dd_dot.sum(dtype=torch.float64)
                    acc[16] += torch.where(cm_r, dd_dot, zero2).sum(dtype=torch.float64)
                    acc[17] += torch.where(fm_r, dd_dot, zero2).sum(dtype=torch.float64)
                    acc[18] += dp2.sum(dtype=torch.float64)
                    acc[19] += torch.where(cm_r, dp2, zero2).sum(dtype=torch.float64)
                    acc[20] += torch.where(fm_r, dp2, zero2).sum(dtype=torch.float64)
                    acc[21] += rr_dot.sum(dtype=torch.float64)
                    acc[22] += torch.where(cm_r, rr_dot, zero2).sum(dtype=torch.float64)
                    acc[23] += torch.where(fm_r, rr_dot, zero2).sum(dtype=torch.float64)
                    acc[24] += rp2.sum(dtype=torch.float64)
                    acc[25] += torch.where(cm_r, rp2, zero2).sum(dtype=torch.float64)
                    acc[26] += torch.where(fm_r, rp2, zero2).sum(dtype=torch.float64)
                    del dp, rp, dd_dot, dp2, rr_dot, rp2

                self.delta_prev[r0:r1, :, c0:c1].copy_(dl.to(torch.bfloat16))
                self.r_prev[r0:r1, :, c0:c1].copy_(rt.to(torch.bfloat16))

                # Observational vector accumulation for bin-crossing tracker.
                cum_c = torch.where(vm3, self.cum_delta_vec[r0:r1, :, c0:c1].float() + dl, 0.0)
                self.cum_delta_vec[r0:r1, :, c0:c1].copy_(cum_c.to(torch.bfloat16))

                if ch_rms_sq is not None:
                    ch_rms_sq[r0:r1].add_(dl.square().sum(dim=-1))

                # Per-tile energy reductions for Plot 2 (Pareto shares + bin-crossing).
                if pad_r or self.pad:
                    dl_p = torch.nn.functional.pad(dl, (0, 0, 0, self.pad, 0, pad_r), value=0.0)
                    cum_p = torch.nn.functional.pad(cum_c, (0, 0, 0, self.pad, 0, pad_r), value=0.0)
                    st_p = torch.nn.functional.pad(lstep, (0, 0, 0, self.pad, 0, pad_r), value=0.0)
                else:
                    dl_p, cum_p, st_p = dl, cum_c, lstep
                ti1 = ti0 + nt_r
                tile_d_sq[ti0:ti1].add_(dl_p.view(nt_r, self.tile_size, self.nt, self.tile_size, cc).square().sum(dim=(1, 3, 4)))
                tile_cum_sq[ti0:ti1].add_(cum_p.view(nt_r, self.tile_size, self.nt, self.tile_size, cc).square().sum(dim=(1, 3, 4)))
                tile_step_sq[ti0:ti1].add_(st_p.view(nt_r, self.tile_size, self.nt, self.tile_size, cc).square().sum(dim=(1, 3, 4)))
                del zb, dl, rt, lstep, cum_c, dl_p, cum_p, st_p, zero2

        # Plot 2: tile skew, Pareto shares, cov/far tile velocity, and bin-crossing events.
        denom_t = (self.tile_valid_counts * float(self.c)).clamp(min=1.0)
        tile_d_rms = torch.where(self.valid_tile_mask, torch.sqrt(tile_d_sq / denom_t), 0.0)
        tile_cum_rms = torch.where(self.valid_tile_mask, torch.sqrt(tile_cum_sq / denom_t), 0.0)
        tile_step_rms = torch.where(self.valid_tile_mask, torch.sqrt(tile_step_sq / denom_t), 0.0)

        pareto = compute_tile_pareto_shares(tile_d_sq, self.valid_tile_mask)
        cov_tile_vel = float(tile_d_rms[self.cov_tile_mask].mean().item()) if self.n_cov_tiles > 0 else 0.0
        far_tile_vel = float(tile_d_rms[self.far_tile_mask].mean().item()) if self.n_far_tiles > 0 else 0.0
        cov_to_far_tile_vel = cov_tile_vel / max(far_tile_vel, 1e-12) if far_tile_vel > 0.0 else None

        # Vector bin-crossing update & counter reset.
        self.tile_age_vec = torch.where(self.valid_tile_mask, self.tile_age_vec + 1, self.tile_age_vec)
        crossed_vec = self.valid_tile_mask & (tile_step_rms > 0.0) & (tile_cum_rms >= 0.5 * tile_step_rms)
        n_cross_vec = int(crossed_vec.sum().item())
        cross_frac_vec = float(n_cross_vec) / float(max(self.n_valid_tiles, 1))
        if n_cross_vec > 0:
            ages = self.tile_age_vec[crossed_vec].to(torch.int64)
            bc = torch.bincount(ages).cpu().tolist()
            for age_v, cnt in enumerate(bc):
                if cnt > 0:
                    self.vec_age_hist[age_v] += int(cnt)
            self.tile_age_vec = torch.where(crossed_vec, torch.zeros_like(self.tile_age_vec), self.tile_age_vec)
            keep_2d = ~self._tile_mask_to_pixel_mask(crossed_vec)
            for c0 in range(0, self.c, self.c_chunk):
                c1 = min(c0 + self.c_chunk, self.c)
                self.cum_delta_vec[:, :, c0:c1].mul_(keep_2d.unsqueeze(-1))

        # Companion scalar-L1 bin-crossing update.
        self.tile_cum_l1 = torch.where(self.valid_tile_mask, self.tile_cum_l1 + tile_d_rms, 0.0)
        self.tile_age_l1 = torch.where(self.valid_tile_mask, self.tile_age_l1 + 1, self.tile_age_l1)
        crossed_l1 = self.valid_tile_mask & (tile_step_rms > 0.0) & (self.tile_cum_l1 >= 0.5 * tile_step_rms)
        n_cross_l1 = int(crossed_l1.sum().item())
        cross_frac_l1 = float(n_cross_l1) / float(max(self.n_valid_tiles, 1))
        if n_cross_l1 > 0:
            ages_l1 = self.tile_age_l1[crossed_l1].to(torch.int64)
            bc_l1 = torch.bincount(ages_l1).cpu().tolist()
            for age_v, cnt in enumerate(bc_l1):
                if cnt > 0:
                    self.l1_age_hist[age_v] += int(cnt)
            self.tile_age_l1 = torch.where(crossed_l1, torch.zeros_like(self.tile_age_l1), self.tile_age_l1)
            self.tile_cum_l1 = torch.where(crossed_l1, torch.zeros_like(self.tile_cum_l1), self.tile_cum_l1)

        # Plot 3: top-20% active tile Jaccard across sublayers + accumulate block tile energy.
        top20_sub = _top_p_tile_mask(tile_d_sq, self.valid_tile_mask, frac=0.20)
        sub_jaccard = _bool_jaccard(top20_sub, self.prev_top20_sub) if self.prev_top20_sub is not None else None
        self.prev_top20_sub = top20_sub
        self.block_tile_delta_sq.add_(tile_d_sq)

        # Landmark SVDs (4 strided channels + channel-RMS [N, N]).
        if collect_svd and ch_rms_sq is not None:
            rms_mat = torch.where(self.valid2d, torch.sqrt(ch_rms_sq / float(self.c)), 0.0)
            rms_spec = compute_matrix_rank_spectrum(rms_mat, svd_exact_max_n=self.svd_exact_max_n)
            del rms_mat, ch_rms_sq
            ch_specs: dict[str, Any] = {}
            for ch in self.strided_channels:
                mat_ch = torch.where(
                    self.valid2d,
                    z_after[:, :, ch].float() - self.z_before[:, :, ch].float(),
                    0.0,
                )
                ch_specs[str(ch)] = compute_matrix_rank_spectrum(mat_ch, svd_exact_max_n=self.svd_exact_max_n)
                del mat_ch
            self.landmark_svd_records.append(
                {
                    "pass_idx": int(pass_idx),
                    "block_idx": int(block_idx),
                    "sublayer_idx": int(sublayer_idx),
                    "sublayer": sublayer_name,
                    "channel_rms": rms_spec,
                    "strided_channels": ch_specs,
                }
            )

        vals = acc.cpu().tolist()
        had_prev = self.has_prev
        self.has_prev = True

        def _reg_metrics(off: int, pair_cnt: int) -> dict[str, Any]:
            z_sq, d_sq, r_sq = vals[off], vals[off + 3], vals[off + 6]
            db_hit, db_tot = vals[off + 9], vals[off + 12]
            z_n = math.sqrt(max(z_sq, 0.0))
            d_n = math.sqrt(max(d_sq, 0.0))
            r_n = math.sqrt(max(r_sq, 0.0))
            elems = max(float(pair_cnt * self.c), 1.0)
            cos_d = None
            cos_r = None
            if had_prev:
                dp_n = math.sqrt(max(vals[off + 18], 0.0))
                rp_n = math.sqrt(max(vals[off + 24], 0.0))
                if d_n > 1e-12 and dp_n > 1e-12:
                    cos_d = max(-1.0, min(1.0, vals[off + 15] / (d_n * dp_n)))
                if r_n > 1e-12 and rp_n > 1e-12:
                    cos_r = max(-1.0, min(1.0, vals[off + 21] / (r_n * rp_n)))
            return {
                "z_rms": round(math.sqrt(max(z_sq, 0.0) / elems), 6) if pair_cnt > 0 else 0.0,
                "delta_rms": round(math.sqrt(max(d_sq, 0.0) / elems), 6) if pair_cnt > 0 else 0.0,
                "rel_vel": round(d_n / max(z_n, 1e-12), 6) if z_n > 0.0 else 0.0,
                "sigma_q": round(r_n / max(z_n, 1e-12), 6) if z_n > 0.0 else 0.0,
                "vel_to_noise": round(d_n / max(r_n, 1e-12), 6) if r_n > 0.0 else 0.0,
                "deadband_frac": round(db_hit / db_tot, 6) if db_tot > 0.0 else 0.0,
                "cos_delta_prev": None if cos_d is None else round(cos_d, 5),
                "cos_r_prev": None if cos_r is None else round(cos_r, 5),
            }

        rec: dict[str, Any] = {
            "pass_idx": int(pass_idx),
            "block_idx": int(block_idx),
            "sublayer_idx": int(sublayer_idx),
            "sublayer": sublayer_name,
            "global": _reg_metrics(0, self.n_valid_pairs),
            "covalent": _reg_metrics(1, self.n_cov_pairs),
            "far": _reg_metrics(2, self.n_far_pairs),
            "tile_pareto": pareto,
            "cov_to_far_tile_vel_ratio": None if cov_to_far_tile_vel is None else round(cov_to_far_tile_vel, 4),
            "tile_crossing_frac_vec": round(cross_frac_vec, 6),
            "tile_crossing_frac_l1": round(cross_frac_l1, 6),
            "top20_sublayer_jaccard": None if sub_jaccard is None else round(sub_jaccard, 5),
        }
        self.sublayer_records.append(rec)
        return rec

    def finish_block(self, *, pass_idx: int, block_idx: int) -> None:
        top20_blk = _top_p_tile_mask(self.block_tile_delta_sq, self.valid_tile_mask, frac=0.20)
        if self.prev_top20_blk is not None:
            j = _bool_jaccard(top20_blk, self.prev_top20_blk)
            self.block_jaccards.append({"pass_idx": int(pass_idx), "block_idx": int(block_idx), "jaccard": round(j, 5)})
        self.prev_top20_blk = top20_blk
        self.block_tile_delta_sq.zero_()

    def pass_summary(self, *, pass_idx: int, num_blocks: int) -> dict[str, Any]:
        uncrossed_vec = int((self.valid_tile_mask & (self.tile_age_vec > 0)).sum().item())
        return {
            "pass_idx": int(pass_idx),
            "num_blocks": int(num_blocks),
            "num_sublayers": len(self.sublayer_records),
            "n_valid_tiles": self.n_valid_tiles,
            "uncrossed_end_tile_frac": round(uncrossed_vec / float(max(self.n_valid_tiles, 1)), 6),
            "steps_to_cross_vec": _histogram_percentiles(self.vec_age_hist),
            "steps_to_cross_l1": _histogram_percentiles(self.l1_age_hist),
            "vec_age_hist": {str(k): int(v) for k, v in sorted(self.vec_age_hist.items())},
            "l1_age_hist": {str(k): int(v) for k, v in sorted(self.l1_age_hist.items())},
            "sublayers": self.sublayer_records,
            "block_jaccards": self.block_jaccards,
            "landmark_svds": self.landmark_svd_records,
        }


@contextlib.contextmanager
def patch_gate90_characterize(
    *,
    pass_outputs: list[dict[str, Any]],
    total_passes_expected: int,
    counts: dict[str, int] | None = None,
    c_chunk: int = 16,
    row_chunk: int = DEFAULT_ROW_CHUNK,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    svd_exact_max_n: int = 4096,
    stop_after_last_pass: bool = False,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` with ZERO perturbation to BF16 outputs."""
    orig_pf_stack = trunk_gpu.pairformer_stack
    pass_counter = {"idx": -1}
    landmark_passes = set(select_landmark_indices(total_passes_expected, "recycle"))
    cnt = counts if counts is not None else {}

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
            cnt["pf_bypassed_small"] = cnt.get("pf_bypassed_small", 0) + 1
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
        landmark_blocks = set(select_landmark_indices(len(blocks), "block"))
        is_landmark_pass = (p_idx in landmark_passes) or (p_idx == 0 and not landmark_passes)

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
            if single is not None
            else None
        )

        obs = _BF16DynamicsObserver(
            tuple(int(s) for s in act.shape),
            pair_mask,
            act.device,
            tile_size=DEFAULT_TILE_SIZE,
            c_chunk=c_chunk,
            row_chunk=row_chunk,
            svd_exact_max_n=svd_exact_max_n,
        )
        try:
            for b_idx, w in enumerate(blocks):
                sublayer_fns: tuple[tuple[str, Callable[[], Any]], ...] = (
                    (
                        "trimul_out",
                        lambda _w=w: trunk_gpu.triangle_multiplication(
                            _w.pair.triangle_multiplication_outgoing,
                            act,
                            pair_mask,
                            outgoing=True,
                            policy=policy,
                            conventions=conventions,
                        ),
                    ),
                    (
                        "trimul_in",
                        lambda _w=w: trunk_gpu.triangle_multiplication(
                            _w.pair.triangle_multiplication_incoming,
                            act,
                            pair_mask,
                            outgoing=False,
                            policy=policy,
                            conventions=conventions,
                        ),
                    ),
                    (
                        "triattn_start",
                        lambda _w=w: trunk_gpu.triangle_attention(
                            _w.pair.triangle_attention_starting,
                            act,
                            pair_mask,
                            transpose=False,
                            policy=policy,
                            conventions=conventions,
                        ),
                    ),
                    (
                        "triattn_end",
                        lambda _w=w: trunk_gpu.triangle_attention(
                            _w.pair.triangle_attention_ending,
                            act,
                            pair_mask,
                            transpose=True,
                            policy=policy,
                            conventions=conventions,
                        ),
                    ),
                    (
                        "pair_transition",
                        lambda _w=w: trunk_gpu.transition(_w.pair.pair_transition, act, policy, conventions),
                    ),
                )
                collect_svd_blk = is_landmark_pass and (b_idx in landmark_blocks)
                for s_idx, (s_name, s_fn) in enumerate(sublayer_fns):
                    obs.z_before.copy_(act)
                    s_fn()
                    obs.observe_sublayer(
                        act,
                        pass_idx=p_idx,
                        block_idx=b_idx,
                        sublayer_idx=s_idx,
                        sublayer_name=s_name,
                        collect_svd=collect_svd_blk,
                    )
                obs.finish_block(pass_idx=p_idx, block_idx=b_idx)
                if s_act is not None:
                    s_act = gate79._run_single_track_block(
                        w, act, s_act, seq_mask, policy, conventions, extra_logit_bias
                    )

            pass_outputs.append(obs.pass_summary(pass_idx=p_idx, num_blocks=len(blocks)))
            cnt["pf_calls"] = cnt.get("pf_calls", 0) + 1
            cnt["blocks_observed"] = cnt.get("blocks_observed", 0) + len(blocks)
        finally:
            obs.close()

        if stop_after_last_pass and (p_idx + 1 >= total_passes_expected):
            raise _StopAfterTrunk()
        return act, s_act

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


def _stat_med(vals: Sequence[float | None], digits: int = 5) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(statistics.median(clean), digits) if clean else None


def _stat_mean(vals: Sequence[float | None], digits: int = 5) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(statistics.fmean(clean), digits) if clean else None


def summarize_characterization_cell(pass_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Roll up all recycles and sublayers into concise Plot 1, 2, and 3 summaries."""
    all_subs = [s for p in pass_records for s in (p.get("sublayers") or ())]
    all_bj = [b for p in pass_records for b in (p.get("block_jaccards") or ())]
    all_svds = [v for p in pass_records for v in (p.get("landmark_svds") or ())]

    vec_hist_tot: Counter[int] = Counter()
    l1_hist_tot: Counter[int] = Counter()
    for p in pass_records:
        for k, v in (p.get("vec_age_hist") or {}).items():
            vec_hist_tot[int(k)] += int(v)
        for k, v in (p.get("l1_age_hist") or {}).items():
            l1_hist_tot[int(k)] += int(v)

    def _reg_summary(rows: Sequence[Mapping[str, Any]], reg: str) -> dict[str, Any]:
        vtn = [r[reg]["vel_to_noise"] for r in rows]
        below = sum(1 for x in vtn if x < CHMIEL_SQRT3)
        return {
            "z_rms_med": _stat_med([r[reg]["z_rms"] for r in rows], 5),
            "delta_rms_med": _stat_med([r[reg]["delta_rms"] for r in rows], 5),
            "rel_vel_med": _stat_med([r[reg]["rel_vel"] for r in rows], 5),
            "rel_vel_mean": _stat_mean([r[reg]["rel_vel"] for r in rows], 5),
            "sigma_q_med": _stat_med([r[reg]["sigma_q"] for r in rows], 5),
            "vel_to_noise_med": _stat_med(vtn, 4),
            "vel_to_noise_mean": _stat_mean(vtn, 4),
            "frac_below_chmiel_sqrt3": round(below / float(max(len(vtn), 1)), 5) if vtn else None,
            "deadband_frac_med": _stat_med([r[reg]["deadband_frac"] for r in rows], 5),
            "deadband_frac_mean": _stat_mean([r[reg]["deadband_frac"] for r in rows], 5),
            "cos_delta_prev_med": _stat_med([r[reg]["cos_delta_prev"] for r in rows], 5),
            "cos_delta_prev_mean": _stat_mean([r[reg]["cos_delta_prev"] for r in rows], 5),
            "cos_r_prev_med": _stat_med([r[reg]["cos_r_prev"] for r in rows], 5),
            "cos_r_prev_mean": _stat_mean([r[reg]["cos_r_prev"] for r in rows], 5),
        }

    per_sublayer_type: dict[str, Any] = {}
    for s_name in SUBLAYER_NAMES:
        rows = [r for r in all_subs if r["sublayer"] == s_name]
        if not rows:
            continue
        per_sublayer_type[s_name] = {
            "count": len(rows),
            "global": _reg_summary(rows, "global"),
            "covalent": _reg_summary(rows, "covalent"),
            "far": _reg_summary(rows, "far"),
            "top20_tile_energy_share_med": _stat_med([r["tile_pareto"]["top_20pct"] for r in rows], 5),
            "tile_crossing_frac_vec_mean": _stat_mean([r["tile_crossing_frac_vec"] for r in rows], 5),
            "top20_sublayer_jaccard_med": _stat_med([r["top20_sublayer_jaccard"] for r in rows], 5),
        }

    # Plot 2 SVD aggregate across landmark blocks.
    svd_rms_rank_med: dict[str, float | None] = {}
    svd_ch_rank_med: dict[str, float | None] = {}
    for r in SVD_RANKS:
        rk = str(r)
        svd_rms_rank_med[rk] = _stat_med([v["channel_rms"]["energy_by_rank"].get(rk) for v in all_svds], 5)
        ch_vals = [
            spec["energy_by_rank"].get(rk)
            for v in all_svds
            for spec in (v.get("strided_channels") or {}).values()
        ]
        svd_ch_rank_med[rk] = _stat_med(ch_vals, 5)
    svd_erank_rms_med = _stat_med([v["channel_rms"]["effective_rank"] for v in all_svds], 3)
    svd_erank_ch_med = _stat_med(
        [spec["effective_rank"] for v in all_svds for spec in (v.get("strided_channels") or {}).values()], 3
    )

    pareto_med = {
        f"top_{int(round(100 * p)):02d}pct": _stat_med(
            [r["tile_pareto"][f"top_{int(round(100 * p)):02d}pct"] for r in all_subs], 5
        )
        for p in PARETO_FRACS
    }

    return {
        "passes": len(pass_records),
        "total_sublayers": len(all_subs),
        "chmiel_sqrt3": round(CHMIEL_SQRT3, 5),
        "plot1": {
            "global": _reg_summary(all_subs, "global"),
            "covalent": _reg_summary(all_subs, "covalent"),
            "far": _reg_summary(all_subs, "far"),
        },
        "plot2": {
            "landmark_svd_samples": len(all_svds),
            "channel_rms_energy_by_rank_med": svd_rms_rank_med,
            "strided_channel_energy_by_rank_med": svd_ch_rank_med,
            "channel_rms_effective_rank_med": svd_erank_rms_med,
            "strided_channel_effective_rank_med": svd_erank_ch_med,
            "tile_pareto_med": pareto_med,
            "cov_to_far_tile_vel_ratio_med": _stat_med([r["cov_to_far_tile_vel_ratio"] for r in all_subs], 4),
            "mean_tile_crossing_frac_vec": _stat_mean([r["tile_crossing_frac_vec"] for r in all_subs], 5),
            "mean_tile_crossing_frac_l1": _stat_mean([r["tile_crossing_frac_l1"] for r in all_subs], 5),
            "steps_to_cross_vec": _histogram_percentiles(vec_hist_tot),
            "steps_to_cross_l1": _histogram_percentiles(l1_hist_tot),
        },
        "plot3": {
            "cos_delta_prev_global_med": _stat_med([r["global"]["cos_delta_prev"] for r in all_subs], 5),
            "cos_delta_prev_cov_med": _stat_med([r["covalent"]["cos_delta_prev"] for r in all_subs], 5),
            "cos_r_prev_global_med": _stat_med([r["global"]["cos_r_prev"] for r in all_subs], 5),
            "cos_r_prev_cov_med": _stat_med([r["covalent"]["cos_r_prev"] for r in all_subs], 5),
            "top20_sublayer_jaccard_med": _stat_med([r["top20_sublayer_jaccard"] for r in all_subs], 5),
            "top20_block_jaccard_med": _stat_med([b["jaccard"] for b in all_bj], 5),
        },
        "per_sublayer_type": per_sublayer_type,
    }


def _fmt(val: Any, spec: str = ".4f") -> str:
    return "n/a" if val is None else format(float(val), spec)


def render_characterization_report(doc: Mapping[str, Any]) -> str:
    """Render concise Markdown summary for Plots 1, 2, and 3 across all characterized cells."""
    lines = [
        "# Gate 90: Unmodified-BF16 Pairformer 4-Plot Dynamics Characterization (AF3 & Boltz-2)",
        "",
        f"- Commit: `{doc.get('commit', 'unknown')}`  Host: `{doc.get('hostname', 'unknown')}`  "
        f"GPU: `{doc.get('gpu_name', 'n/a')}`",
        f"- Recycles map: `{doc.get('recycles_map')}`  Chmiel threshold: `sqrt(3) = {CHMIEL_SQRT3:.4f}`",
        "",
        "## Plot 1: Update Velocity vs. NVFP4 Rounding Floor & Deadband",
        "",
        "| Cell (passes) | rel_vel (glob/cov/far) | sigma_q (NVFP4) | vel/noise (<sqrt3%) | deadband% (glob/cov/far) |",
        "| --- | --- | ---: | --- | --- |",
    ]
    cells = doc.get("cells") or {}
    for ck, cinfo in sorted(cells.items()):
        p1 = (cinfo.get("summary") or {}).get("plot1") or {}
        g, cv, fr = p1.get("global") or {}, p1.get("covalent") or {}, p1.get("far") or {}
        below = g.get("frac_below_chmiel_sqrt3")
        dg, dc, df = g.get("deadband_frac_med"), cv.get("deadband_frac_med"), fr.get("deadband_frac_med")
        lines.append(
            f"| `{ck}` ({cinfo.get('passes')}p) | "
            f"{_fmt(g.get('rel_vel_med'))}/{_fmt(cv.get('rel_vel_med'))}/{_fmt(fr.get('rel_vel_med'))} | "
            f"{_fmt(g.get('sigma_q_med'))} | "
            f"{_fmt(g.get('vel_to_noise_med'), '.3f')} ({_fmt(100.0 * below if below is not None else None, '.1f')}%) | "
            f"{_fmt(100.0 * dg if dg is not None else None, '.1f')}% / "
            f"{_fmt(100.0 * dc if dc is not None else None, '.1f')}% / "
            f"{_fmt(100.0 * df if df is not None else None, '.1f')}% |"
        )

    lines.extend(
        [
            "",
            "## Plot 2: Rank Spectrum, 2D Tile Energy Skew & Steps-to-Cross-0.5-Bin",
            "",
            "| Cell | E(r=16/64/256) ch | erank (ch/rms) | Tile Pareto (5/10/20/50%) | Cov/Far tile vel | Cross%/step | Steps-to-Cross (p10/p50/p90) |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for ck, cinfo in sorted(cells.items()):
        p2 = (cinfo.get("summary") or {}).get("plot2") or {}
        ce = p2.get("strided_channel_energy_by_rank_med") or {}
        tp = p2.get("tile_pareto_med") or {}
        sc = p2.get("steps_to_cross_vec") or {}
        cf = p2.get("mean_tile_crossing_frac_vec")
        lines.append(
            f"| `{ck}` | "
            f"{_fmt(ce.get('16'), '.3f')}/{_fmt(ce.get('64'), '.3f')}/{_fmt(ce.get('256'), '.3f')} | "
            f"{_fmt(p2.get('strided_channel_effective_rank_med'), '.1f')}/{_fmt(p2.get('channel_rms_effective_rank_med'), '.1f')} | "
            f"{_fmt(100.0 * tp['top_05pct'] if tp.get('top_05pct') is not None else None, '.1f')}/"
            f"{_fmt(100.0 * tp['top_10pct'] if tp.get('top_10pct') is not None else None, '.1f')}/"
            f"{_fmt(100.0 * tp['top_20pct'] if tp.get('top_20pct') is not None else None, '.1f')}/"
            f"{_fmt(100.0 * tp['top_50pct'] if tp.get('top_50pct') is not None else None, '.1f')}% | "
            f"{_fmt(p2.get('cov_to_far_tile_vel_ratio_med'), '.2f')}x | "
            f"{_fmt(100.0 * cf if cf is not None else None, '.1f')}% | "
            f"{sc.get('p10', 'n/a')}/{sc.get('p50', 'n/a')}/{sc.get('p90', 'n/a')} |"
        )

    lines.extend(
        [
            "",
            "## Plot 3: Cross-Sublayer Coherence & Top-20% Tile Temporal Persistence",
            "",
            "| Cell | cos(d_t, d_{t-1}) (glob/cov) | cos(r_t, r_{t-1}) (glob/cov) | Jaccard top-20% (sublayer/block) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for ck, cinfo in sorted(cells.items()):
        p3 = (cinfo.get("summary") or {}).get("plot3") or {}
        lines.append(
            f"| `{ck}` | "
            f"{_fmt(p3.get('cos_delta_prev_global_med'), '.3f')}/{_fmt(p3.get('cos_delta_prev_cov_med'), '.3f')} | "
            f"{_fmt(p3.get('cos_r_prev_global_med'), '.3f')}/{_fmt(p3.get('cos_r_prev_cov_med'), '.3f')} | "
            f"{_fmt(p3.get('top20_sublayer_jaccard_med'), '.3f')}/{_fmt(p3.get('top20_block_jaccard_med'), '.3f')} |"
        )
    return "\n".join(lines) + "\n"


def run_stage_characterize(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    device: torch.device,
) -> dict[str, Any]:
    """Run unmodified-BF16 4-plot Pairformer characterization across all recycles & blocks."""
    if args.out is None:
        raise ValueError("--out is required for --stage characterize")
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "gate90_bf16_characterization.json"
    report_path = args.out / "gate90_bf16_characterization_report.md"
    recycles_map = resolve_recycles_map(args.recycles, args.recycles_map, models)

    doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.is_file())
        else {
            "gate": "gate90",
            "stage": "characterize",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "seed": int(args.seed),
            "backend": args.backend,
            "recycles_map": dict(recycles_map),
            "cells": {},
            "skipped_missing_batch": [],
        }
    )
    doc["recycles_map"] = {**(doc.get("recycles_map") or {}), **recycles_map}
    doc.update(_query_gpu_stats(device))

    for model_name in models:
        recycles_req = int(recycles_map[model_name])
        total_passes = recycles_req + 1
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
            if (
                args.resume
                and cell_key in doc["cells"]
                and int(doc["cells"][cell_key].get("recycles", -1)) == recycles_req
            ):
                print(
                    f"[gate90-char] skipping completed {cell_key} (recycles={recycles_req}, --resume)",
                    flush=True,
                )
                continue
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                print(f"[gate90-char] SKIP {cell_key}: missing batch ({bpath})", flush=True)
                if cell_key not in doc["skipped_missing_batch"]:
                    doc["skipped_missing_batch"].append(cell_key)
                continue

            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            pass_outputs: list[dict[str, Any]] = []
            counts: dict[str, int] = {}

            with (
                patch_gate90_characterize(
                    pass_outputs=pass_outputs,
                    total_passes_expected=total_passes,
                    counts=counts,
                    c_chunk=int(args.c_chunk),
                    row_chunk=int(args.row_chunk),
                    stop_after_last_pass=(model_name == "boltz2"),
                ),
                contextlib.suppress(_StopAfterTrunk),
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
                    draws = boltz2_dm.SamplerDraws(
                        generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1)
                    )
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

            peak_alloc = (
                round(float(torch.cuda.max_memory_allocated(device)) / gate70.GIB, 4) if device.type == "cuda" else None
            )
            peak_resv = (
                round(float(torch.cuda.max_memory_reserved(device)) / gate70.GIB, 4) if device.type == "cuda" else None
            )
            cell_sum = summarize_characterization_cell(pass_outputs)
            doc["cells"][cell_key] = {
                "model": model_name,
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": int(tokens_actual),
                "recycles": recycles_req,
                "passes": len(pass_outputs),
                "wall_s": round(time.perf_counter() - t0, 2),
                "peak_allocated_gib": peak_alloc,
                "peak_reserved_gib": peak_resv,
                "call_counts": counts,
                "summary": cell_sum,
                "pass_records": pass_outputs,
            }
            bench_driver._write_json_atomic(summary_path, doc)
            report_path.write_text(render_characterization_report(doc), encoding="utf-8")
            p1g = cell_sum["plot1"]["global"]
            p2 = cell_sum["plot2"]
            p3 = cell_sum["plot3"]
            print(
                f"[gate90-char] {cell_key} ({len(pass_outputs)}p, {cell_sum['total_sublayers']} subs): "
                f"vel/noise={p1g['vel_to_noise_med']} deadband={p1g['deadband_frac_med']} "
                f"cross/step={p2['mean_tile_crossing_frac_vec']} p50_steps={p2['steps_to_cross_vec']['p50']} "
                f"cos_r={p3['cos_r_prev_global_med']} wall={doc['cells'][cell_key]['wall_s']}s",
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
    bench_driver._write_json_atomic(summary_path, doc)
    report_path.write_text(render_characterization_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: fold (GPU RTN, GPU SR, Async Bin-Crossing)


def _quantize_host_residual_c(rem_nnc: torch.Tensor, *, host_bits: int) -> torch.Tensor:
    """Quantize residual chunk ``[N, N, Cc]`` to host storage precision along ``C`` (INT4/INT8 1x16 or exact FP32)."""
    if host_bits == 32:
        return rem_nnc.to(torch.float32)
    qmax = gate85._epilogue_qmax(host_bits)
    return gate85._quantize_int_1x16_torch(rem_nnc, qmax=qmax)


class _Gate90PairStateManager:
    """Emulates GPU-only NVFP4 (RTN or unbiased SR) and async physical bin-crossing CPU carry.

    For ``mode == "async_binx"``:
      - GPU keeps 4-bit NVFP4 ``Z_hat`` (pure ``band_w=-1`` or ``band_w=16`` BF16 band).
      - CPU accumulates remainder ``E_cpu`` at ``host_bits`` (``INT8`` in L3 runs, ``FP32`` in
        exact conservation tests).
      - Physical bin-crossing trigger (zero magic ``p%`` knob): push ``16 x 16`` tile iff
        ``tile_rms(E_cpu) >= binx_tau * tile_rms(local_nvfp4_step)``.
      - Exact conservation law:
        ``z_fwd + e_cpu + sum(inflight) == Z_0 + sum(delta_t)`` (exact in FP32 when ``host_bits=32``).
    """

    def __init__(
        self,
        pair_nnc: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        mode: str,
        stochastic: bool,
        band_w: int,
        lag: int,
        binx_tau: float,
        host_bits: int,
        rr_period: int = 0,
        tile_size: int = DEFAULT_TILE_SIZE,
        c_chunk: int = 16,
        sr_seed: int = 9000,
    ) -> None:
        self.n, _, self.c = (int(s) for s in pair_nnc.shape)
        self.device = pair_nnc.device
        self.mode = str(mode)
        self.stochastic = bool(stochastic)
        self.band_w = int(band_w)
        self.lag = int(lag)
        self.binx_tau = float(binx_tau)
        self.rr_period = int(rr_period)
        self.host_bits = int(host_bits)
        self.tile_size = int(tile_size)
        self.c_chunk = max(NVFP4_GROUP, (int(c_chunk) // NVFP4_GROUP) * NVFP4_GROUP)
        self.sr_seed = int(sr_seed)
        self._sr_gen = torch.Generator(device=self.device)

        self.nt = (self.n + self.tile_size - 1) // self.tile_size
        self.n_pad = self.nt * self.tile_size
        self.pad = self.n_pad - self.n

        if pair_mask is None:
            self.m1d = torch.ones((self.n,), device=self.device, dtype=torch.bool)
        else:
            self.m1d = gate84._valid_1d_mask(pair_mask.to(device=self.device))
        self.valid2d = self.m1d[:, None] & self.m1d[None, :]
        self.band_mask, self.far_mask = gate84._band_and_far_masks(self.n, self.m1d, self.band_w)

        valid_pad = self._pad_2d(self.valid2d, False)
        far_pad = self._pad_2d(self.far_mask, False)
        self.tile_valid_counts = valid_pad.view(self.nt, self.tile_size, self.nt, self.tile_size).sum(dim=(1, 3)).float()
        self.tile_far_counts = far_pad.view(self.nt, self.tile_size, self.nt, self.tile_size).sum(dim=(1, 3)).float()
        self.valid_tile_mask = self.tile_valid_counts > 0
        self.n_valid_tiles = int(self.valid_tile_mask.sum().item())
        self.n_valid_elems = int(self.valid2d.sum().item())

        t_idx = torch.arange(self.nt, device=self.device)
        t_dist = (t_idx[:, None] - t_idx[None, :]).abs()
        self.cov_tile_mask = self.valid_tile_mask & (t_dist <= 1)
        self.far_tile_mask = self.valid_tile_mask & (t_dist > 1)
        self.n_cov_tiles = int(self.cov_tile_mask.sum().item())
        self.n_far_tiles = int(self.far_tile_mask.sum().item())
        # Symmetric 2D cyclic phase (ti + tj) % rr_period refreshes 1/rr_period of every row and column per step.
        self._tile_rr_phase = (t_idx[:, None] + t_idx[None, :]) % max(self.rr_period, 1)

        self.z_fwd_nnc = torch.empty((self.n, self.n, self.c), device=self.device, dtype=torch.bfloat16)
        self.has_cpu = self.mode in ("async_binx", "async_rr")
        self.host_dtype = torch.float32 if self.host_bits == 32 else torch.float16
        self.e_cpu_nnc: torch.Tensor | None = (
            torch.zeros((self.n, self.n, self.c), device=self.device, dtype=self.host_dtype) if self.has_cpu else None
        )
        self.inflight_queue: deque[tuple[str, Any] | None] = deque([None] * self.lag) if self.has_cpu else deque()
        self._last_tile_step_rms = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)

        # Telemetry accumulators.
        self.steps: int = 0
        self.sum_h2d_tile_frac: float = 0.0
        self.sum_h2d_elem_frac: float = 0.0
        self.sum_cov_refresh_frac: float = 0.0
        self.sum_far_refresh_frac: float = 0.0
        self.sum_e_cpu_rms: float = 0.0
        self.max_e_cpu_rms: float = 0.0
        self.max_tile_drift_rms: float = 0.0
        self.sum_step_4b_rms: float = 0.0
        self.sum_e_over_step: float = 0.0

        self._init_pack_from_nnc(pair_nnc)

    def _pad_2d(self, x_nn: torch.Tensor, val: Any) -> torch.Tensor:
        if self.pad == 0:
            return x_nn
        return torch.nn.functional.pad(x_nn, (0, self.pad, 0, self.pad), value=val)

    def _pad_nnc(self, x_nnc: torch.Tensor) -> torch.Tensor:
        if self.pad == 0:
            return x_nnc
        return torch.nn.functional.pad(x_nnc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)

    def _step_generator(self, step_tag: int) -> torch.Generator | None:
        if not self.stochastic:
            return None
        self._sr_gen.manual_seed(self.sr_seed + 97 * int(step_tag))
        return self._sr_gen

    def _apply_packet_to_nnc(self, target_nnc: torch.Tensor, pkt: tuple[str, Any] | None) -> None:
        if pkt is None:
            return
        kind, payload = pkt
        if kind == "dense":
            target_nnc.add_(payload.to(target_nnc.dtype))
            return
        tile_flat_idx, tile_vals = payload
        if int(tile_flat_idx.numel()) == 0:
            return
        if self.pad == 0:
            tiles = target_nnc.view(self.nt, self.tile_size, self.nt, self.tile_size, self.c).permute(0, 2, 1, 3, 4)
            flat = tiles.reshape(self.nt * self.nt, self.tile_size, self.tile_size, self.c)
            flat.index_add_(0, tile_flat_idx, tile_vals.to(target_nnc.dtype))
            target_nnc.copy_(
                flat.view(self.nt, self.nt, self.tile_size, self.tile_size, self.c)
                .permute(0, 2, 1, 3, 4)
                .reshape(self.n, self.n, self.c)
            )
        else:
            padded = self._pad_nnc(target_nnc)
            tiles = padded.view(self.nt, self.tile_size, self.nt, self.tile_size, self.c).permute(0, 2, 1, 3, 4)
            flat = tiles.reshape(self.nt * self.nt, self.tile_size, self.tile_size, self.c)
            flat.index_add_(0, tile_flat_idx, tile_vals.to(target_nnc.dtype))
            restored = (
                flat.view(self.nt, self.nt, self.tile_size, self.tile_size, self.c)
                .permute(0, 2, 1, 3, 4)
                .reshape(self.n_pad, self.n_pad, self.c)
            )
            target_nnc.copy_(restored[: self.n, : self.n])

    def _extract_packet_and_clear_cpu(self, sel_mask: torch.Tensor) -> tuple[str, Any] | None:
        assert self.e_cpu_nnc is not None
        n_sel = int(sel_mask.sum().item())
        if n_sel == 0:
            return None
        if n_sel == self.n_valid_tiles:
            pkt_tensor = self.e_cpu_nnc.clone()
            self.e_cpu_nnc.zero_()
            return ("dense", pkt_tensor)

        tile_flat_idx = torch.nonzero(sel_mask.reshape(-1), as_tuple=False).squeeze(-1)
        padded = self._pad_nnc(self.e_cpu_nnc)
        tiles = padded.view(self.nt, self.tile_size, self.nt, self.tile_size, self.c).permute(0, 2, 1, 3, 4).contiguous()
        flat = tiles.reshape(self.nt * self.nt, self.tile_size, self.tile_size, self.c)
        tile_vals = flat.index_select(0, tile_flat_idx).clone()
        flat.index_fill_(0, tile_flat_idx, 0.0)
        restored = (
            flat.view(self.nt, self.nt, self.tile_size, self.tile_size, self.c)
            .permute(0, 2, 1, 3, 4)
            .reshape(self.n_pad, self.n_pad, self.c)
        )
        self.e_cpu_nnc.copy_(restored[: self.n, : self.n])
        return ("sparse", (tile_flat_idx, tile_vals))

    def _far_global_amax(self, src_nnc: torch.Tensor, delta_nnc: torch.Tensor | None, corr_nnc: torch.Tensor | None) -> torch.Tensor:
        gmax = torch.zeros((), device=self.device, dtype=torch.float32)
        fm3 = self.far_mask.unsqueeze(-1)
        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            xc = src_nnc[:, :, c0:c1].float()
            if delta_nnc is not None:
                xc = xc + delta_nnc[:, :, c0:c1].float()
            if corr_nnc is not None:
                xc = xc + corr_nnc[:, :, c0:c1].float()
            xc = torch.where(fm3, xc, 0.0)
            gmax = torch.maximum(gmax, xc.abs().amax())
            del xc
        return gmax

    def _init_pack_from_nnc(self, src_nnc: torch.Tensor) -> None:
        gmax = self._far_global_amax(src_nnc, None, None)
        step_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        gen = self._step_generator(0)
        vm3 = self.valid2d.unsqueeze(-1)
        bm3 = self.band_mask.unsqueeze(-1)
        fm3 = self.far_mask.unsqueeze(-1)

        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            xc = torch.where(vm3, src_nnc[:, :, c0:c1].float(), 0.0)
            far_q, far_step = nvfp4_e2m1_quantize_1x16(
                xc,
                stochastic=self.stochastic,
                generator=gen,
                global_amax=gmax,
                valid_mask=self.far_mask,
                use_e4m3_scale=True,
                return_step=True,
            )
            fwd_f32 = torch.where(bm3, xc, far_q) if self.band_w >= 0 else far_q
            fwd_bf16 = torch.where(vm3, fwd_f32, 0.0).to(torch.bfloat16)
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_bf16)

            if self.e_cpu_nnc is not None:
                rem_c = torch.where(vm3, xc - fwd_bf16.float(), 0.0)
                e_q = torch.where(vm3, _quantize_host_residual_c(rem_c, host_bits=self.host_bits), 0.0)
                self.e_cpu_nnc[:, :, c0:c1].copy_(e_q.to(self.host_dtype))
                st_p = self._pad_nnc(torch.where(fm3, far_step, 0.0))
                step_sq.add_(st_p.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).square().sum(dim=(1, 3, 4)))

        if self.has_cpu:
            denom = (self.tile_far_counts * float(self.c)).clamp(min=1.0)
            self._last_tile_step_rms = torch.where(self.tile_far_counts > 0, torch.sqrt(step_sq / denom), 0.0)

    def reconstruct_fwd_into(self, dst_nnc: torch.Tensor) -> torch.Tensor:
        dst_nnc.copy_(self.z_fwd_nnc.to(dst_nnc.dtype))
        return dst_nnc

    def reconstruct_total_conserved_into(self, dst_nnc: torch.Tensor) -> torch.Tensor:
        acc = self.z_fwd_nnc.float()
        if self.e_cpu_nnc is not None:
            acc = acc + self.e_cpu_nnc.float()
        for pkt in self.inflight_queue:
            self._apply_packet_to_nnc(acc, pkt)
        acc = torch.where(self.valid2d.unsqueeze(-1), acc, 0.0)
        dst_nnc.copy_(acc.to(dst_nnc.dtype))
        return dst_nnc

    def _select_h2d_mask(self, e_far_rms: torch.Tensor, step_far_rms: torch.Tensor) -> torch.Tensor:
        if self.mode == "async_rr":
            phase = (self.steps - 1) % self.rr_period
            return self.valid_tile_mask & (self._tile_rr_phase == phase)
        return self.valid_tile_mask & (step_far_rms > 0.0) & (e_far_rms >= self.binx_tau * step_far_rms)

    def integrate_delta(self, delta_nnc: torch.Tensor) -> None:
        """Execute one sublayer writeback (GPU-only RTN/SR, async bin-crossing, or cyclic round-robin carry)."""
        if tuple(delta_nnc.shape) != (self.n, self.n, self.c):
            raise ValueError(f"delta_nnc shape must be {(self.n, self.n, self.c)}, got {tuple(delta_nnc.shape)}")
        self.steps += 1
        arrived_pkt: tuple[str, Any] | None = None
        h2d_sel_mask: torch.Tensor | None = None

        if self.has_cpu:
            assert self.e_cpu_nnc is not None
            if self.lag == 0:
                # Sync check path: select against last known NVFP4 local step (or cyclic RR phase) before packing.
                e_sq_pre = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
                fm3 = self.far_mask.unsqueeze(-1)
                for c0 in range(0, self.c, self.c_chunk):
                    c1 = min(c0 + self.c_chunk, self.c)
                    ec = self._pad_nnc(torch.where(fm3, self.e_cpu_nnc[:, :, c0:c1].float(), 0.0))
                    e_sq_pre.add_(ec.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).square().sum(dim=(1, 3, 4)))
                denom_f = (self.tile_far_counts * float(self.c)).clamp(min=1.0)
                pre_rms = torch.where(self.tile_far_counts > 0, torch.sqrt(e_sq_pre / denom_f), 0.0)
                sel_mask = self._select_h2d_mask(pre_rms, self._last_tile_step_rms)
                arrived_pkt = self._extract_packet_and_clear_cpu(sel_mask)
                h2d_sel_mask = sel_mask
            else:
                arrived_pkt = self.inflight_queue.popleft()

        corr_full: torch.Tensor | None = None
        if arrived_pkt is not None:
            corr_full = torch.zeros((self.n, self.n, self.c), device=self.device, dtype=self.host_dtype)
            self._apply_packet_to_nnc(corr_full, arrived_pkt)

        gmax = self._far_global_amax(self.z_fwd_nnc, delta_nnc, corr_full)
        gen = self._step_generator(self.steps)
        vm3 = self.valid2d.unsqueeze(-1)
        bm3 = self.band_mask.unsqueeze(-1)
        fm3 = self.far_mask.unsqueeze(-1)

        e_far_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        e_all_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        step_far_sq = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)

        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            z_upd_c = self.z_fwd_nnc[:, :, c0:c1].float() + delta_nnc[:, :, c0:c1].float()
            if corr_full is not None:
                z_upd_c = z_upd_c + corr_full[:, :, c0:c1].float()
            z_upd_c = torch.where(vm3, z_upd_c, 0.0)

            far_q, far_step = nvfp4_e2m1_quantize_1x16(
                z_upd_c,
                stochastic=self.stochastic,
                generator=gen,
                global_amax=gmax,
                valid_mask=self.far_mask,
                use_e4m3_scale=True,
                return_step=True,
            )
            fwd_f32 = torch.where(bm3, z_upd_c, far_q) if self.band_w >= 0 else far_q
            fwd_bf16 = torch.where(vm3, fwd_f32, 0.0).to(torch.bfloat16)
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_bf16)

            if self.e_cpu_nnc is not None:
                rem_c = torch.where(vm3, z_upd_c - fwd_bf16.float(), 0.0)
                e_prev = self.e_cpu_nnc[:, :, c0:c1].float()
                e_new = torch.where(vm3, _quantize_host_residual_c(e_prev + rem_c, host_bits=self.host_bits), 0.0)
                self.e_cpu_nnc[:, :, c0:c1].copy_(e_new.to(self.host_dtype))

                e_far_p = self._pad_nnc(torch.where(fm3, e_new, 0.0))
                e_all_p = self._pad_nnc(e_new)
                st_p = self._pad_nnc(torch.where(fm3, far_step, 0.0))
                cc = c1 - c0
                e_far_sq.add_(e_far_p.view(self.nt, self.tile_size, self.nt, self.tile_size, cc).square().sum(dim=(1, 3, 4)))
                e_all_sq.add_(e_all_p.view(self.nt, self.tile_size, self.nt, self.tile_size, cc).square().sum(dim=(1, 3, 4)))
                step_far_sq.add_(st_p.view(self.nt, self.tile_size, self.nt, self.tile_size, cc).square().sum(dim=(1, 3, 4)))

        del corr_full

        if self.has_cpu:
            denom_f = (self.tile_far_counts * float(self.c)).clamp(min=1.0)
            denom_v = (self.tile_valid_counts * float(self.c)).clamp(min=1.0)
            has_far = self.tile_far_counts > 0
            e_far_rms = torch.where(has_far, torch.sqrt(e_far_sq / denom_f), 0.0)
            e_all_rms = torch.where(self.valid_tile_mask, torch.sqrt(e_all_sq / denom_v), 0.0)
            step_far_rms = torch.where(has_far, torch.sqrt(step_far_sq / denom_f), 0.0)
            self._last_tile_step_rms = step_far_rms

            if self.lag >= 1:
                sel_mask = self._select_h2d_mask(e_far_rms, step_far_rms)
                out_pkt = self._extract_packet_and_clear_cpu(sel_mask)
                self.inflight_queue.append(out_pkt)
                h2d_sel_mask = sel_mask

            if self.n_valid_tiles > 0 and h2d_sel_mask is not None:
                self.sum_h2d_tile_frac += float(h2d_sel_mask.sum().item()) / float(self.n_valid_tiles)
                sel_elems = float(torch.where(h2d_sel_mask, self.tile_valid_counts, 0.0).sum().item())
                self.sum_h2d_elem_frac += sel_elems / float(max(self.n_valid_elems, 1))
                if self.n_cov_tiles > 0:
                    self.sum_cov_refresh_frac += float((h2d_sel_mask & self.cov_tile_mask).sum().item()) / float(self.n_cov_tiles)
                if self.n_far_tiles > 0:
                    self.sum_far_refresh_frac += float((h2d_sel_mask & self.far_tile_mask).sum().item()) / float(self.n_far_tiles)
                e_mean = float(e_all_rms[self.valid_tile_mask].mean().item())
                e_max = float(e_all_rms[self.valid_tile_mask].max().item())
                self.sum_e_cpu_rms += e_mean
                self.max_e_cpu_rms = max(self.max_e_cpu_rms, e_mean)
                self.max_tile_drift_rms = max(self.max_tile_drift_rms, e_max)
                active_st = has_far & (step_far_rms > 0.0)
                if bool(active_st.any()):
                    st_mean = float(step_far_rms[active_st].mean().item())
                    ratio_mean = float((e_far_rms[active_st] / step_far_rms[active_st]).mean().item())
                    self.sum_step_4b_rms += st_mean
                    self.sum_e_over_step += ratio_mean

    def telemetry_summary(self) -> dict[str, Any]:
        s = max(self.steps, 1)
        h2d_frac = self.sum_h2d_tile_frac / s if self.has_cpu else 0.0
        cov_ref = self.sum_cov_refresh_frac / s if self.has_cpu else 0.0
        far_ref = self.sum_far_refresh_frac / s if self.has_cpu else 0.0
        return {
            "sublayer_steps": self.steps,
            "mode": self.mode,
            "stochastic": self.stochastic,
            "lag": self.lag,
            "band_w": self.band_w,
            "binx_tau": self.binx_tau,
            "rr_period": self.rr_period,
            "host_bits": self.host_bits,
            "tile_size": self.tile_size,
            "n_valid_tiles": self.n_valid_tiles,
            "mean_h2d_tile_frac": round(h2d_frac, 6),
            "mean_h2d_elem_frac": round(self.sum_h2d_elem_frac / s if self.has_cpu else 0.0, 6),
            "h2d_reduction_vs_dense": round(1.0 / max(h2d_frac, 1e-6), 3) if self.has_cpu else None,
            "mean_cov_tile_refresh_frac": round(cov_ref, 6),
            "mean_far_tile_refresh_frac": round(far_ref, 6),
            "cov_to_far_refresh_ratio": round(cov_ref / max(far_ref, 1e-6), 3) if (self.has_cpu and far_ref > 0.0) else None,
            "mean_e_cpu_rms": round(self.sum_e_cpu_rms / s, 6) if self.has_cpu else 0.0,
            "max_step_mean_e_cpu_rms": round(self.max_e_cpu_rms, 6) if self.has_cpu else 0.0,
            "max_tile_drift_rms": round(self.max_tile_drift_rms, 6) if self.has_cpu else 0.0,
            "mean_tile_step_4b_rms": round(self.sum_step_4b_rms / s, 6) if self.has_cpu else 0.0,
            "mean_e_over_step_ratio": round(self.sum_e_over_step / s, 5) if self.has_cpu else 0.0,
        }

    def close(self) -> None:
        self.z_fwd_nnc = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
        self.e_cpu_nnc = None
        self.inflight_queue.clear()


@contextlib.contextmanager
def patch_gate90_trunk(
    arm: Gate90Arm | str,
    *,
    counts: dict[str, int],
    telemetry_list: list[dict[str, Any]],
    c_chunk: int = 16,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    sr_seed: int = 9000,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` for Gate 90 L3 evaluation."""
    arm_obj = GATE90_ARM_MAP[arm] if isinstance(arm, str) else arm
    orig_pf_stack = trunk_gpu.pairformer_stack
    pass_counter = {"idx": 0}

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

        if arm_obj.is_ctrl:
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

        p_idx = pass_counter["idx"]
        pass_counter["idx"] += 1

        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
            if single is not None
            else None
        )
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"
        ta_conv = conventions.triangle_attention()
        fv = bool(conventions.triangle_multiplication_fast_variance)

        mgr = _Gate90PairStateManager(
            pair_buf,
            pair_mask,
            mode=arm_obj.mode,
            stochastic=arm_obj.stochastic,
            band_w=arm_obj.band_w,
            lag=arm_obj.lag,
            binx_tau=arm_obj.binx_tau,
            rr_period=arm_obj.rr_period,
            host_bits=arm_obj.host_bits,
            tile_size=arm_obj.tile_size,
            c_chunk=c_chunk,
            sr_seed=int(sr_seed) + 100003 * p_idx,
        )
        counts["state_init_packs"] = counts.get("state_init_packs", 0) + 1
        try:
            for w in blocks:
                # 1. TriMulOut (standard unpatched NVFP4)
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.nvfp4_bulk_triangle_multiplication(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_multiplication_outgoing,
                    outgoing=True,
                    band_rows=policy.trimul_band_rows,
                    contraction=policy.trimul_contraction,
                    backend=eff_backend,
                    fast_variance=fv,
                    residual=False,
                )
                counts["trimul_raw_nvfp4_calls"] = counts.get("trimul_raw_nvfp4_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 2. TriMulIn (standard unpatched NVFP4)
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.nvfp4_bulk_triangle_multiplication(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_multiplication_incoming,
                    outgoing=False,
                    band_rows=policy.trimul_band_rows,
                    contraction=policy.trimul_contraction,
                    backend=eff_backend,
                    fast_variance=fv,
                    residual=False,
                )
                counts["trimul_raw_nvfp4_calls"] = counts.get("trimul_raw_nvfp4_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 3. TriAttnStart (FP8 E4M3)
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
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
                mgr.integrate_delta(delta)
                del delta

                # 4. TriAttnEnd (FP8 E4M3)
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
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
                mgr.integrate_delta(delta)
                del delta

                # 5. PairTransition
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79._pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                counts["pair_transition_calls"] = counts.get("pair_transition_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 6. Single track
                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf)
                    counts["single_track_calls"] = counts.get("single_track_calls", 0) + 1
                    single_buf = gate79._run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )

            mgr.reconstruct_total_conserved_into(pair_buf)
            telemetry_list.append(mgr.telemetry_summary())
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf
        finally:
            mgr.close()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


def _aggregate_gate90_telemetry(per_pass: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not per_pass:
        return {}
    p0 = per_pass[0]
    has_cpu = p0.get("mode") in ("async_binx", "async_rr")
    n = float(len(per_pass))
    h2d_frac = sum(float(p["mean_h2d_tile_frac"]) for p in per_pass) / n
    cov_ref = sum(float(p["mean_cov_tile_refresh_frac"]) for p in per_pass) / n
    far_ref = sum(float(p["mean_far_tile_refresh_frac"]) for p in per_pass) / n
    return {
        "passes": len(per_pass),
        "total_sublayer_steps": sum(int(p["sublayer_steps"]) for p in per_pass),
        "mode": p0["mode"],
        "stochastic": bool(p0["stochastic"]),
        "lag": int(p0["lag"]),
        "band_w": int(p0["band_w"]),
        "binx_tau": float(p0["binx_tau"]),
        "rr_period": int(p0.get("rr_period", 0)),
        "host_bits": int(p0["host_bits"]),
        "mean_h2d_tile_frac": round(h2d_frac, 6),
        "mean_h2d_elem_frac": round(sum(float(p["mean_h2d_elem_frac"]) for p in per_pass) / n, 6),
        "h2d_reduction_vs_dense": round(1.0 / max(h2d_frac, 1e-6), 3) if has_cpu else None,
        "mean_cov_tile_refresh_frac": round(cov_ref, 6),
        "mean_far_tile_refresh_frac": round(far_ref, 6),
        "cov_to_far_refresh_ratio": round(cov_ref / max(far_ref, 1e-6), 3) if (has_cpu and far_ref > 0.0) else None,
        "mean_e_cpu_rms": round(sum(float(p["mean_e_cpu_rms"]) for p in per_pass) / n, 6),
        "max_step_mean_e_cpu_rms": round(max(float(p["max_step_mean_e_cpu_rms"]) for p in per_pass), 6),
        "max_tile_drift_rms": round(max(float(p["max_tile_drift_rms"]) for p in per_pass), 6),
        "mean_tile_step_4b_rms": round(sum(float(p["mean_tile_step_4b_rms"]) for p in per_pass) / n, 6),
        "mean_e_over_step_ratio": round(sum(float(p["mean_e_over_step_ratio"]) for p in per_pass) / n, 5),
    }


def diagnose_gate90_l3(agg: Mapping[str, Any]) -> dict[str, Any]:
    """Classify Gate 90 Plot-4 Bias-vs-Variance + Physical Bin-Crossing L3 outcome."""
    pmv = agg.get("paired_median_verdict") or {}
    summaries = pmv.get("arm_summaries") or {}

    def _status(arm_name: str) -> bool | None:
        entry = summaries.get(arm_name)
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("cells_total", 0)) == 0 or int(entry.get("cells_present", 0)) < int(entry.get("cells_total", 0)):
            return None
        return bool(entry.get("passes_all_cells", False))

    arm_pass = {
        "gpu_4b_rtn_raw_tm": _status("gpu_4b_rtn_raw_tm"),
        "gpu_4b_sr_raw_tm": _status("gpu_4b_sr_raw_tm"),
        "gpu_4b_sr_z16_raw_tm": _status("gpu_4b_sr_z16_raw_tm"),
        "fb_d1_binx050_znone_raw_tm": _status("fb_d1_binx050_znone_raw_tm"),
        "fb_d1_binx050_z16_raw_tm": _status("fb_d1_binx050_z16_raw_tm"),
        "fb_d1_rr20_z16_raw_tm": _status("fb_d1_rr20_z16_raw_tm"),
    }
    preference: tuple[tuple[str, str, str], ...] = (
        ("gpu_4b_rtn_raw_tm", "GO_GPU_ONLY_4B_RTN", "GPU-only 4-bit NVFP4 RTN passes all strict L3 cells with zero offload"),
        ("gpu_4b_sr_raw_tm", "GO_GPU_ONLY_4B_SR", "GPU-only 4-bit NVFP4 Stochastic Rounding passes all strict L3 cells with zero offload"),
        (
            "gpu_4b_sr_z16_raw_tm",
            "GO_GPU_ONLY_4B_SR_Z16",
            "GPU-only 4-bit NVFP4 Stochastic Rounding with W=16 BF16 band passes all strict L3 cells with zero offload",
        ),
        (
            "fb_d1_binx050_znone_raw_tm",
            "GO_PURE_4B_BINX_CARRY",
            "Pure 4-bit Z + parameter-free physical bin-crossing carry (tau=0.50, W=-1) passes all strict L3 cells",
        ),
        (
            "fb_d1_binx050_z16_raw_tm",
            "GO_Z16_BINX_CARRY",
            "Physical bin-crossing carry (tau=0.50, W=16) passes all strict L3 cells",
        ),
        (
            "fb_d1_rr20_z16_raw_tm",
            "GO_Z16_RR20_CARRY",
            "Zero-heuristic cyclic 20% round-robin carry (rr_period=5, W=16) passes all strict L3 cells",
        ),
    )
    for arm_name, code, reason in preference:
        if arm_pass[arm_name] is True:
            return {
                "gate": "gate90_bf16_dynamics_and_sr",
                "diagnosis": code,
                "go": True,
                "winner": arm_name,
                "arm_pass": arm_pass,
                "reason": reason,
            }
    if any(v is False for v in arm_pass.values()):
        return {
            "gate": "gate90_bf16_dynamics_and_sr",
            "diagnosis": "KILL_OR_REFINE_GATE90",
            "go": False,
            "winner": None,
            "arm_pass": arm_pass,
            "reason": f"Evaluated Gate 90 arms failed at least one strict L3 cell: { {k: v for k, v in arm_pass.items() if v is not None} }",
        }
    return {
        "gate": "gate90_bf16_dynamics_and_sr",
        "diagnosis": "INCOMPLETE",
        "go": False,
        "winner": None,
        "arm_pass": arm_pass,
        "reason": "No complete Gate 90 L3 arms evaluated yet",
    }


def run_worker_fold(args: argparse.Namespace) -> int:
    arm_obj = GATE90_ARM_MAP[args.worker_arm]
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
        "gate": "gate90_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "mode": arm_obj.mode,
        "stochastic": arm_obj.stochastic,
        "band_w": arm_obj.band_w,
        "lag": arm_obj.lag,
        "binx_tau": arm_obj.binx_tau,
        "host_bits": arm_obj.host_bits,
        "tile_size": arm_obj.tile_size,
        "trimul_mode": arm_obj.trimul_mode,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
    }
    if arm_obj.rr_period > 0:
        sig["rr_period"] = arm_obj.rr_period
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate90-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate90_arm": arm_obj.name,
        "gate90_config": {
            "mode": arm_obj.mode,
            "stochastic": arm_obj.stochastic,
            "band_w": arm_obj.band_w,
            "lag": arm_obj.lag,
            "binx_tau": arm_obj.binx_tau,
            "rr_period": arm_obj.rr_period,
            "host_bits": arm_obj.host_bits,
            "tile_size": arm_obj.tile_size,
            "trimul_mode": arm_obj.trimul_mode,
        },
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
        telemetry_list: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate90_trunk(
            arm_obj,
            counts=counts,
            telemetry_list=telemetry_list,
            c_chunk=int(args.c_chunk),
            sr_seed=9000 + 1009 * int(args.seed),
        ):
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
            raise ValueError("nonfinite coordinates produced in Gate 90 L3 forward")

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
            "gate90_call_counts": counts,
            "gate90_telemetry": _aggregate_gate90_telemetry(telemetry_list),
            "gate90_per_pass_telemetry": telemetry_list,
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
        print(f"GATE90_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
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
                    print(f"[gate90-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
                    ran.append(
                        {"model": model_name, "arm": arm_name, "dir_arm": dir_arm, "case": case.name, "seed": int(seed), "returncode": rc, "cell_dir": str(cell_dir)}
                    )

    manifest = {
        "gate": "gate90",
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
    bench_driver._write_json_atomic(args.out / "gate90_fold_manifest.json", manifest)
    return manifest


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Score Gate 90 L3 folds paired against cached ``ctrl_bf16`` via Gate 88 / BioIR / USalign / DockQ."""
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
    telemetry_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = rec.get("gate90_arm", rec.get("gate88_arm", rec.get("gate79_arm", row.get("arm"))))
            row["gate79_arm"] = arm_label
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            tel = rec.get("gate90_telemetry")
            if isinstance(tel, Mapping) and tel:
                row["gate90_telemetry"] = dict(tel)
                telemetry_rows.append(
                    {"model": row["model"], "case": row["case"], "seed": row["seed"], "arm": arm_label, **tel}
                )
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    diag = diagnose_gate90_l3(agg)
    doc = {
        **agg,
        "gate90_diagnosis": diag,
        "gate90_telemetry": telemetry_rows,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_folds_dir": None if ctrl_folds_dir is None else str(ctrl_folds_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out / "gate90_l3_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    if telemetry_rows:
        report += "\n## Gate 90 Plot-4 Telemetry (SR & Physical Bin-Crossing Carry)\n\n"
        report += "| Cell | Seed | Arm | Mode | W | H2D Tile% (Cut) | Cov/Far | Mean E_cpu RMS | E/Step |\n"
        report += "| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: |\n"
        for t in telemetry_rows:
            h2d_cut = f"{t['h2d_reduction_vs_dense']:.1f}x" if t.get("h2d_reduction_vs_dense") is not None else "n/a"
            cf_str = f"{t['cov_to_far_refresh_ratio']:.2f}x" if t.get("cov_to_far_refresh_ratio") is not None else "n/a"
            report += (
                f"| `{t['model']}/{t['case']}` | {t['seed']} | `{t['arm']}` | `{t['mode']}` | {t['band_w']} | "
                f"{100.0 * t['mean_h2d_tile_frac']:.1f}% ({h2d_cut}) | {cf_str} | "
                f"{t['mean_e_cpu_rms']:.4f} | {t['mean_e_over_step_ratio']:.3f} |\n"
            )
    report += (
        f"\n## Gate 90 Plot-4 Diagnosis\n\n"
        f"- Verdict: **{diag['diagnosis']}** (`go={diag['go']}`, winner=`{diag['winner']}`)\n"
        f"- Arm pass map: `{diag['arm_pass']}`\n"
        f"- Reason: {diag['reason']}\n"
    )
    (args.out / "gate90_l3_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check


def run_stage_check(device_str: str = "cpu", out_dir: Path | None = None) -> dict[str, Any]:
    """Run all Gate 90 mathematical, bit-identity, SR, SVD, deadband, and conservation self-checks."""
    device = torch.device(device_str)
    backend = "torch" if device.type == "cpu" else "triton"

    # 1. Exact BF16 characterization bit-identity on AF3 & Boltz-2 synthetic blocks (N=16, N=32, padded N=37).
    bit_identity: dict[str, bool] = {}
    for model_tag, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)):
        for n, n_valid in ((16, 16), (32, 32), (37, 31)):
            c_pair, c_single = 32, 32
            gen = torch.Generator(device="cpu").manual_seed(9010 + n)
            pair0 = (torch.randn((n, n, c_pair), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
            single0 = (torch.randn((n, c_single), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
            m1d = torch.zeros(n, dtype=torch.float32, device=device)
            m1d[:n_valid] = 1.0
            pm = m1d[:, None] * m1d[None, :]
            pair0 = pair0 * pm.unsqueeze(-1).to(torch.bfloat16)
            blocks = [
                gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=9020 + i)
                for i in range(2)
            ]
            if device.type == "cuda":
                blocks = [_move_tree_to_device(b, device) for b in blocks]  # pragma: no cover
            policy = FastPolicy(dtype=torch.bfloat16, backend=backend, band_rows=16, trimul_band_rows=16)

            ref_p, ref_s = trunk_gpu.pairformer_stack(
                blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
            )
            pass_out: list[dict[str, Any]] = []
            counts: dict[str, int] = {}
            with patch_gate90_characterize(
                pass_outputs=pass_out, total_passes_expected=1, counts=counts, c_chunk=16, min_blocks=2
            ):
                got_p, got_s = trunk_gpu.pairformer_stack(
                    blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
                )
            key = f"{model_tag}_n{n}_v{n_valid}"
            bit_identity[key] = bool(
                torch.equal(got_p, ref_p) and torch.equal(got_s, ref_s) and len(pass_out) == 1 and pass_out[0]["num_sublayers"] == 10
            )

    # 2. NVFP4 E2M1 SR unbiasedness across all 7 E2M1 intervals + fixed-seed determinism.
    probe_vals = torch.tensor(
        [0.0, 0.13, 0.37, 0.62, 0.89, 1.18, 1.42, 1.67, 1.91, 2.25, 2.78, 3.31, 3.85, 4.45, 5.25, -5.80],
        device=device,
        dtype=torch.float32,
    )
    n_trials = 4096
    x_rep = probe_vals.unsqueeze(0).expand(n_trials, -1).contiguous()
    sr_a = nvfp4_e2m1_quantize_1x16(x_rep, stochastic=True, generator=torch.Generator(device=device).manual_seed(9099))
    sr_b = nvfp4_e2m1_quantize_1x16(x_rep, stochastic=True, generator=torch.Generator(device=device).manual_seed(9099))
    sr_deterministic = bool(torch.equal(sr_a, sr_b))
    sr_mean = sr_a.mean(dim=0)
    sr_stderr = sr_a.std(dim=0, unbiased=True) / math.sqrt(float(n_trials))
    sr_z_max = float(
        ((sr_mean - probe_vals).abs() / sr_stderr.clamp(min=1e-7)).masked_fill(sr_stderr == 0.0, 0.0).max().item()
    )
    sr_max_abs_err = float((sr_mean - probe_vals).abs().max().item())
    sr_unbiased = bool(sr_z_max < 3.0 and sr_max_abs_err < 0.05)

    # 3. Deadband detector: 1.0 on tiny updates, 0.0 on large updates.
    gen_db = torch.Generator(device="cpu").manual_seed(9030)
    z_db = (torch.randn((24, 24, 32), generator=gen_db) * 2.0 + 0.5).to(device)
    pm_db = torch.ones((24, 24), device=device, dtype=torch.float32)
    pm_db[20:, :] = 0.0
    pm_db[:, 20:] = 0.0
    db_tiny = compute_deadband_fraction(z_db, torch.full_like(z_db, 1e-5), pm_db)
    db_large = compute_deadband_fraction(z_db, torch.full_like(z_db, 100.0), pm_db)
    deadband_ok = bool(db_tiny == 1.0 and db_large == 0.0)

    # 4. Rank spectrum: >99% rank-1 on outer product, <40% rank-4 on banded full-rank N=32.
    gen_svd = torch.Generator(device="cpu").manual_seed(9040)
    u_vec = torch.randn((32,), generator=gen_svd, device="cpu").to(device)
    v_vec = torch.randn((32,), generator=gen_svd, device="cpu").to(device)
    spec_r1 = compute_matrix_rank_spectrum(torch.outer(u_vec, v_vec))
    idx32 = torch.arange(32, device=device)
    band_full = torch.eye(32, device=device) * 3.0 + torch.where(
        (idx32[:, None] - idx32[None, :]).abs() == 1, 0.25, 0.0
    )
    spec_band = compute_matrix_rank_spectrum(band_full)
    svd_ok = bool(
        spec_r1["energy_by_rank"]["1"] > 0.99
        and spec_r1["effective_rank"] < 1.05
        and spec_band["energy_by_rank"]["4"] < 0.40
        and spec_band["effective_rank"] > 20.0
    )

    # 5. Physical bin-crossing exact conservation (aligned N=32 & padded tail N=37) + adaptive crossing fraction (0 < frac < 1).
    binx_conservation: dict[str, float] = {}
    binx_crossing_fracs: dict[str, float] = {}
    for n, n_valid in ((32, 32), (37, 31)):
        for bw in (-1, 16):
            gen_c = torch.Generator(device="cpu").manual_seed(9050 + n + bw)
            c = 32
            m1d = torch.zeros(n, dtype=torch.bool)
            m1d[:n_valid] = True
            pm = (m1d[:, None] & m1d[None, :]).to(device=device, dtype=torch.float32)
            valid2d = (m1d[:, None] & m1d[None, :]).to(device)
            z0 = ((torch.randn((n, n, c), generator=gen_c) * 1.5 + 0.5).to(device) * pm.unsqueeze(-1)).to(torch.bfloat16)
            # Spatially skewed directional updates so hot tiles cross half-bin while quiet tiles stay below.
            idx = torch.arange(n, device=device)
            hot = ((idx[:, None] - idx[None, :]).abs() > max(bw, 0)) & ((idx[:, None] - idx[None, :]).abs() <= max(bw + 12, 16))
            d_step = torch.where(
                hot.unsqueeze(-1),
                torch.full((n, n, c), 0.08, device=device),
                torch.full((n, n, c), 0.005, device=device),
            )
            deltas = [(d_step * pm.unsqueeze(-1)).to(torch.bfloat16) for _ in range(10)]
            z_ref = z0.float().clone()
            for d in deltas:
                z_ref = z_ref + d.float()
            z_ref_norm = max(float(z_ref[valid2d].norm().item()), 1e-6)

            mgr = _Gate90PairStateManager(
                z0, pm, mode="async_binx", stochastic=False, band_w=bw, lag=1, binx_tau=0.50, host_bits=32, c_chunk=16
            )
            for d in deltas:
                mgr.integrate_delta(d)
            out = torch.empty((n, n, c), device=device, dtype=torch.float32)
            mgr.reconstruct_total_conserved_into(out)
            tel = mgr.telemetry_summary()
            mgr.close()
            rel_err = float((out[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
            pad_max = float(out[~valid2d].abs().max().item()) if n_valid < n else 0.0
            label = f"n{n}_v{n_valid}_bw{bw}"
            binx_conservation[label] = round(max(rel_err, pad_max), 7)
            binx_crossing_fracs[label] = float(tel["mean_h2d_tile_frac"])

    conservation_ok = bool(
        all(e < 1e-5 for e in binx_conservation.values())
        and all(0.0 < f < 1.0 for f in binx_crossing_fracs.values())
    )

    passed = bool(all(bit_identity.values()) and sr_deterministic and sr_unbiased and deadband_ok and svd_ok and conservation_ok)
    res: dict[str, Any] = {
        "gate": "gate90_check",
        "device": str(device),
        "passed": passed,
        "bf16_bit_identity": bit_identity,
        "nvfp4_sr": {
            "deterministic": sr_deterministic,
            "unbiased": sr_unbiased,
            "max_z_score": round(sr_z_max, 4),
            "max_abs_mean_err": round(sr_max_abs_err, 6),
        },
        "deadband": {"tiny": db_tiny, "large": db_large, "passed": deadband_ok},
        "rank_spectrum": {
            "rank1_e1": spec_r1["energy_by_rank"]["1"],
            "rank1_erank": spec_r1["effective_rank"],
            "banded_e4": spec_band["energy_by_rank"]["4"],
            "banded_erank": spec_band["effective_rank"],
            "passed": svd_ok,
        },
        "binx_conservation_rel_err": binx_conservation,
        "binx_mean_h2d_tile_frac": binx_crossing_fracs,
        "binx_passed": conservation_ok,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate90_check_summary.json", res)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-arm", default="fb_d1_binx050_znone_raw_tm")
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
    p.add_argument("--arms", default=",".join(DEFAULT_SCREEN_ARMS))
    p.add_argument("--seeds", default="1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--recycles-map", default="")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--row-chunk", type=int, default=DEFAULT_ROW_CHUNK)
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
        dev_str = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev_str, out_dir=args.out)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    if args.stage == "characterize":
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested without available CUDA GPU")
        doc = run_stage_characterize(args, models, case_specs, device)
        print(
            f"[gate90-char] complete -> {args.out / 'gate90_bf16_characterization.json'} "
            f"(cells={len(doc['cells'])})",
            flush=True,
        )
        return 0

    arms = validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]

    if args.stage == "fold":
        manifest = run_stage_fold(args, models, case_specs, arms, seeds)
        n_fail = sum(1 for r in manifest["ran"] if r["returncode"] != 0)
        print(
            f"[gate90-fold] complete -> {args.out / 'gate90_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={n_fail}, skipped={len(manifest['skipped_missing_batch'])})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, case_specs, arms, seeds)
    diag = doc["gate90_diagnosis"]
    print(
        f"[gate90-score] complete -> {args.out / 'gate90_l3_summary.json'} "
        f"(diagnosis={diag['diagnosis']}, go={diag['go']}, winner={diag['winner']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
