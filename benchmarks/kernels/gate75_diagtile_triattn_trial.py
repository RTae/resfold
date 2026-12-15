"""Gate 75 Phase 1 Track B Trial B2: Blackwell ``sm_120a`` NVFP4/FP8/DiagTile ``TriAttn`` Full-Op Trial.

Strictly outside ``src/``. Compiles the standalone ``sm_120a`` Flash-TriAttn CUDA C++20 extension from
``benchmarks.kernels._gate75_diagtile_triattn_cuda`` and benchmarks full-op AF3 ``TriAttn`` (LayerNorm + QKVG
projection + pair bias + Flash-TriAttn + gated output projection + residual add) against shipping ``bf16_cute``
(``src.ops.triangle.triangle_attention``) on real AF3 Pairformer block-0 inputs at ``4k_10fd`` and ``8k_8vb4``.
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
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.cluster import node_cards  # noqa: E402
from benchmarks.kernels import _gate75_diagtile_triattn_cuda as triattn_cuda  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3 import bind as af3_bind  # noqa: E402
from src.models.af3.config import OfficialAF3Config  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE  # noqa: E402
from src.models.af3.weights import OfficialParams, ParamScope, load_official_params  # noqa: E402
from src.ops.triangle import TriangleAttentionBands, triangle_attention  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

# ------------------------------------------------------------------ Constants & Arm Specs

GIB = float(1024**3)
MIB = float(1024**2)
DEFAULT_PREPARED_DIR = Path("/home/tae/protein-sequence-input-data")
DEFAULT_CASES = ("4k_10fd", "8k_8vb4")
DEFAULT_ORIENTATIONS = ("starting", "ending")
SYNTHETIC_CASE_TOKENS: dict[str, int] = {
    "2k_30gd": 2560,
    "4k_10fd": 4096,
    "8k_8vb4": 8256,
}

ARM_SPECS: dict[str, dict[str, Any]] = {
    "bf16_cute": {"kind": "shipping", "backend": "cute"},
    "fp8_bulk": {"kind": "sm120a", "mode": triattn_cuda.MODE_FP8_QKVP, "hp_mode": triattn_cuda.HP_MODE_BULK},
    "fp8_diagtile": {"kind": "sm120a", "mode": triattn_cuda.MODE_FP8_QKVP, "hp_mode": triattn_cuda.HP_MODE_DIAGTILE},
    "hybrid_fp8qk_nvfp4pv_bulk": {
        "kind": "sm120a",
        "mode": triattn_cuda.MODE_HYBRID_FP8QK_NVFP4PV,
        "hp_mode": triattn_cuda.HP_MODE_BULK,
    },
    "hybrid_fp8qk_nvfp4pv_diagtile": {
        "kind": "sm120a",
        "mode": triattn_cuda.MODE_HYBRID_FP8QK_NVFP4PV,
        "hp_mode": triattn_cuda.HP_MODE_DIAGTILE,
    },
    "nvfp4_bulk": {"kind": "sm120a", "mode": triattn_cuda.MODE_NVFP4_QKVP, "hp_mode": triattn_cuda.HP_MODE_BULK},
    "nvfp4_custom_k20": {
        "kind": "sm120a",
        "mode": triattn_cuda.MODE_NVFP4_QKVP,
        "hp_mode": triattn_cuda.HP_MODE_BITMASK,
        "router_top_k": 20,
    },
}
DEFAULT_ARMS: tuple[str, ...] = tuple(ARM_SPECS.keys())

# Trial B2 stop-rule thresholds.
MIN_SPEEDUP_4K = 1.25
MIN_SPEEDUP_8K = 1.35
MAX_FULLOP_REL_RMSE = 0.08


# ------------------------------------------------------------------ AF3 Block-0 Loader & Synthetic Inputs


class _CaptureTriAttnBlock0Done(Exception):
    """Sentinel stopping ``AF3Model.run_trunk`` right at Pairformer block 0."""


def _bind_block0_triattn_weights(
    params: OfficialParams,
    device: torch.device,
) -> tuple[TriangleAttentionWeights, TriangleAttentionWeights]:
    pf0 = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, 0)
    w_start_raw = af3_bind.triangle_attention(pf0.child("pair_attention1"))
    w_end_raw = af3_bind.triangle_attention(pf0.child("pair_attention2"))

    def _to_dev(w: TriangleAttentionWeights) -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=w.norm_scale.to(device=device, dtype=torch.bfloat16).contiguous(),
            norm_offset=w.norm_offset.to(device=device, dtype=torch.bfloat16).contiguous(),
            pair_bias=w.pair_bias.to(device=device, dtype=torch.bfloat16).contiguous(),
            q=w.q.to(device=device, dtype=torch.bfloat16).contiguous(),
            k=w.k.to(device=device, dtype=torch.bfloat16).contiguous(),
            v=w.v.to(device=device, dtype=torch.bfloat16).contiguous(),
            gate=w.gate.to(device=device, dtype=torch.bfloat16).contiguous(),
            output=w.output.to(device=device, dtype=torch.bfloat16).contiguous(),
            num_heads=int(w.num_heads),
        )

    return _to_dev(w_start_raw), _to_dev(w_end_raw)


def load_real_af3_block0_triattn_input(
    case_dir: Path,
    weights_path: Path | None,
    device: torch.device,
    *,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, TriangleAttentionWeights, TriangleAttentionWeights]:
    """Load real AF3 weights + prepared batch and extract exact Pairformer block-0 ``TriAttn`` inputs."""
    wpath = e2e_driver._resolve_weights_path("af3", weights_path)
    if wpath is None or not wpath.is_file():
        raise FileNotFoundError(f"Missing AF3 weights (set --weights or STREAMFOLD_AF3_WEIGHTS): {wpath}")
    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for("af3")
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"Missing af3 batch under {case_dir}: {bpath}")

    params = load_official_params(wpath).to(device=device)
    config = OfficialAF3Config()
    batch, _, _ = e2e_driver._load_batch_from_path("af3", bpath, device)
    try:
        w_start, w_end = _bind_block0_triattn_weights(params, device)
        fast_policy = (
            FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
            if device.type == "cuda"
            else None
        )
        model = AF3Model(
            params,
            config,
            AF3PrecisionPolicy("official"),
            fast_policy=fast_policy,
            offload_whole_template=(device.type == "cuda"),
            offload_whole_trunk=False,
        )
        captured: dict[str, torch.Tensor] = {}

        def _capture_pf_stack(params_, pair, single, pair_mask, seq_mask, *args, **kwargs):
            del params_, single, seq_mask, args, kwargs
            captured["act"] = pair.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            captured["pair_mask"] = (pair_mask > 0.5).to(device=device, dtype=torch.bool).contiguous()
            raise _CaptureTriAttnBlock0Done

        model.trunk_ops = dataclasses.replace(model.trunk_ops, pairformer_stack=_capture_pf_stack)
        gathers = model.atom_gathers(batch)
        with torch.no_grad(), contextlib.suppress(_CaptureTriAttnBlock0Done):
            model.run_trunk(batch, num_recycles=0, generator=torch.Generator("cpu").manual_seed(seed), gathers=gathers)
        if "act" not in captured:
            raise RuntimeError("AF3 block-0 capture hook was not invoked during run_trunk")
        act_cpu = captured["act"]
        pair_mask = captured["pair_mask"]
        del model, gathers
        return act_cpu, pair_mask, w_start, w_end
    finally:
        del params, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def make_synthetic_triattn_input(
    n: int,
    device: torch.device,
    *,
    c: int = 128,
    heads: int = 4,
    dim: int = 32,
    seed: int = 75,
) -> tuple[torch.Tensor, torch.Tensor, TriangleAttentionWeights, TriangleAttentionWeights]:
    """Deterministic synthetic ``TriAttn`` inputs with covalent-band diagonal spikes (returns CPU ``act``)."""
    gen = torch.Generator(device="cpu").manual_seed(seed + n)
    act_cpu = (0.4 * torch.randn((n, n, c), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    idx = torch.arange(n)
    act_cpu[idx, idx] *= 16.0
    if n > 1:
        act_cpu[idx[:-1], idx[1:]] *= 5.0
        act_cpu[idx[1:], idx[:-1]] *= 5.0
    pair_mask = torch.ones((n, n), device=device, dtype=torch.bool)
    hd = heads * dim

    def _mk_w(offset: int) -> TriangleAttentionWeights:
        g = torch.Generator(device="cpu").manual_seed(seed + offset)
        sc = 1.0 / math.sqrt(c)
        return TriangleAttentionWeights(
            norm_scale=torch.ones(c, dtype=torch.bfloat16, device=device),
            norm_offset=torch.zeros(c, dtype=torch.bfloat16, device=device),
            pair_bias=(sc * torch.randn((c, heads), generator=g)).to(device=device, dtype=torch.bfloat16),
            q=(sc * torch.randn((c, hd), generator=g)).to(device=device, dtype=torch.bfloat16),
            k=(sc * torch.randn((c, hd), generator=g)).to(device=device, dtype=torch.bfloat16),
            v=(sc * torch.randn((c, hd), generator=g)).to(device=device, dtype=torch.bfloat16),
            gate=(sc * torch.randn((c, hd), generator=g)).to(device=device, dtype=torch.bfloat16),
            output=(sc * torch.randn((hd, c), generator=g)).to(device=device, dtype=torch.bfloat16),
            num_heads=heads,
        )

    return act_cpu.contiguous(), pair_mask, _mk_w(101), _mk_w(202)


# ------------------------------------------------------------------ SM120a Full-Op TriAttn Runner


class SM120aTriAttnRunner:
    """Reusable full-op AF3 ``TriAttn`` runner backed by the compiled ``sm_120a`` CUDA extension."""

    def __init__(
        self,
        ext: Any,
        *,
        sf_layout: int,
        n_tok: int,
        band_rows: int,
        heads: int = triattn_cuda.TRIATTN_H,
        dim: int = triattn_cuda.TRIATTN_D,
        device: torch.device,
    ) -> None:
        self.ext = ext
        self.sf_layout = int(sf_layout)
        self.n_tok = int(n_tok)
        self.band_rows = int(band_rows)
        self.heads = int(heads)
        self.dim = int(dim)
        self.device = device
        self.n_qtiles = (n_tok + triattn_cuda.TRIATTN_BQ - 1) // triattn_cuda.TRIATTN_BQ
        self.n_ktiles = self.n_qtiles
        self.n_kwords = (self.n_ktiles + 31) // 32
        self.n_p16 = (n_tok + 15) // 16

        b, h, n = self.band_rows, self.heads, self.n_tok
        self.q_q = torch.empty((b, h, n, 32), device=device, dtype=torch.uint8)
        self.k_q = torch.empty((b, h, n, 32), device=device, dtype=torch.uint8)
        self.q_sf = torch.empty((b, h, n), device=device, dtype=torch.float32)
        self.k_sf = torch.empty((b, h, n), device=device, dtype=torch.float32)
        self.q_ue = torch.empty((b, h, n, 4), device=device, dtype=torch.uint8)
        self.k_ue = torch.empty((b, h, n, 4), device=device, dtype=torch.uint8)
        self.v_fp8_t = torch.empty((b, h, self.n_ktiles, 32, 64), device=device, dtype=torch.uint8)
        self.v_nv4_t = torch.empty((b, h, self.n_ktiles, 32, 32), device=device, dtype=torch.uint8)
        self.v_sf_t = torch.empty((b, h, self.n_ktiles, 32), device=device, dtype=torch.float32)
        self.v_ue_t = torch.empty((b, h, self.n_ktiles, 32, 4), device=device, dtype=torch.uint8)
        self.out_bh = torch.empty((b, h, n, dim), device=device, dtype=torch.bfloat16)
        self.q16 = torch.empty((b, h, self.n_p16, dim), device=device, dtype=torch.float32)
        self.k16 = torch.empty((b, h, self.n_p16, dim), device=device, dtype=torch.float32)
        self.m16 = torch.empty((b, h, self.n_p16), device=device, dtype=torch.uint8)
        self.bm_4d = torch.empty((b, h, self.n_qtiles, self.n_kwords), device=device, dtype=torch.int32)
        self.empty_bm = torch.empty((0,), device=device, dtype=torch.int32)

    def run_band_attention(
        self,
        q_bh: torch.Tensor,
        k_bh: torch.Tensor,
        v_bh: torch.Tensor,
        bias: torch.Tensor,
        key_mask_u8: torch.Tensor,
        *,
        mode: int,
        hp_mode: int,
        smooth_k: bool = False,
        tile_bitmask: torch.Tensor | None = None,
        router_top_k: int | None = None,
    ) -> torch.Tensor:
        b = int(q_bh.shape[0])
        sc = 1.0 / math.sqrt(self.dim)
        q_q = self.q_q[:b]
        k_q = self.k_q[:b]
        q_sf = self.q_sf[:b]
        k_sf = self.k_sf[:b]
        q_ue = self.q_ue[:b]
        k_ue = self.k_ue[:b]
        v_sf = self.v_sf_t[:b]
        v_ue = self.v_ue_t[:b]
        out_bh = self.out_bh[:b]

        if smooth_k and (hp_mode != triattn_cuda.HP_MODE_BULK or mode == triattn_cuda.MODE_NVFP4_QKVP):
            raise ValueError(
                "smooth_k=True is only mathematically shift-invariant when hp_mode=HP_MODE_BULK "
                "and mode in (MODE_FP8_QKVP, MODE_HYBRID_FP8QK_NVFP4PV)"
            )
        if mode == triattn_cuda.MODE_FP8_QKVP:
            v_q = self.v_fp8_t[:b]
            self.ext.triattn_prequant_fp8(
                q_bh, k_bh, v_bh, key_mask_u8, q_q, q_sf, k_q, k_sf, v_q, v_sf, 1 if smooth_k else 0, 1
            )
        elif mode == triattn_cuda.MODE_HYBRID_FP8QK_NVFP4PV:
            # FP8 for Q/K (D=32), NVFP4 for V (BK=64); pack_v=0 skips redundant FP8 V packing.
            self.ext.triattn_prequant_fp8(
                q_bh, k_bh, v_bh, key_mask_u8, q_q, q_sf, k_q, k_sf, self.v_fp8_t[:b], v_sf, 1 if smooth_k else 0, 0
            )
            v_q = self.v_nv4_t[:b]
            self.ext.triattn_prequant_nvfp4(
                q_bh, k_bh, v_bh, q_q, q_ue, q_sf, k_q, k_ue, k_sf, v_q, v_ue, v_sf, 0
            )
        elif mode == triattn_cuda.MODE_NVFP4_QKVP:
            v_q = self.v_nv4_t[:b]
            self.ext.triattn_prequant_nvfp4(
                q_bh, k_bh, v_bh, q_q, q_ue, q_sf, k_q, k_ue, k_sf, v_q, v_ue, v_sf, 1
            )
        else:
            raise ValueError(f"unsupported mode: {mode}")

        bm = self.empty_bm
        bm_per_bh = 0
        if hp_mode == triattn_cuda.HP_MODE_BITMASK:
            if router_top_k is not None:
                bm = self.bm_4d[:b]
                bm_per_bh = 1
                self.ext.triattn_coarse_router(
                    q_bh, k_bh, key_mask_u8, bias, self.q16[:b], self.k16[:b], self.m16[:b], bm, sc, int(router_top_k), 1
                )
            elif tile_bitmask is not None:
                bm = tile_bitmask.contiguous()
                bm_per_bh = 1 if bm.dim() == 4 else 0

        self.ext.triattn_flash_sm120a(
            q_bh, k_bh, v_bh, q_q, q_sf, q_ue, k_q, k_sf, k_ue, v_q, v_sf, v_ue,
            bias, key_mask_u8, bm, out_bh, sc, int(mode), int(hp_mode), bm_per_bh, self.sf_layout,
        )
        return out_bh

    def run_full_op(
        self,
        act: torch.Tensor,
        pair_mask: torch.Tensor,
        w: TriangleAttentionWeights,
        *,
        transpose: bool,
        mode: int,
        hp_mode: int,
        smooth_k: bool = False,
        router_top_k: int | None = None,
    ) -> torch.Tensor:
        """Full-op ``act += TriAttn(act)`` matching ``AF3_TRUNK_CONVENTIONS``."""
        n = int(act.shape[0])
        heads, dim = self.heads, self.dim
        hd = heads * dim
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
        attn_bands.bias_rows(act, bias, 0)
        key_mask_u8 = pair_mask.transpose(0, 1).to(torch.uint8).contiguous()  # AF3 key_mask_swapped=True
        w_qkvg = attn_bands.w_qkvg
        w_out = attn_bands.w_out

        for r0 in range(0, n, self.band_rows):
            band = min(self.band_rows, n - r0)
            rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
            proj = layer_norm_linear(
                rows, w.norm_scale, w.norm_offset, w_qkvg,
                fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance, backend="cute",
            )
            q, k, v, gate = proj.split(hd, dim=-1)

            def _to_bh(t: torch.Tensor) -> torch.Tensor:
                u = t.unflatten(-1, (heads, dim))
                return (u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)).contiguous()

            out_bh = self.run_band_attention(
                _to_bh(q), _to_bh(k), _to_bh(v), bias, key_mask_u8[r0 : r0 + band],
                mode=mode, hp_mode=hp_mode, smooth_k=smooth_k, router_top_k=router_top_k,
            )
            out_band = (out_bh.permute(2, 0, 1, 3) if transpose else out_bh.permute(0, 2, 1, 3)).reshape(*rows.shape[:2], hd)
            gated_projection(out_band, gate, w_out, residual=rows, out=rows, backend="cute")
            del proj, q, k, v, gate, out_band
        del bias, key_mask_u8, attn_bands
        return act


# ------------------------------------------------------------------ Hardware Guard, Timing, Precheck, Verdict


def _validate_card_pin(node: str | None, card: str | None, device: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    bus = _active_pci_bus_id(device)
    l2_bytes = int(getattr(props, "L2_cache_size", 0))
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "device_name": str(props.name),
        "sm": f"{props.major}.{props.minor}",
        "total_memory_gib": round(props.total_memory / GIB, 3),
        "l2_cache_bytes": l2_bytes,
        "l2_cache_mib": round(l2_bytes / MIB, 3),
        "pci_bus_id": bus,
        "node_arg": node,
        "card_arg": card,
        "pin_checked": False,
    }
    if node and card:
        row = node_cards.read_row(node, card)
        allowed = {node_cards.bus_key(b) for b in node_cards.guard_buses(row)}
        if not bus or node_cards.bus_key(bus) not in allowed:
            raise RuntimeError(f"Card pin FAILED: node={node} card={card} allowed={sorted(allowed)} active={bus}")
        info["pin_checked"] = True
        info["allowed_buses"] = sorted(allowed)
    return info


def _time_steady_stretch(
    run_fn: Callable[[], torch.Tensor],
    act_saved_pin: torch.Tensor,
    act_work: torch.Tensor,
    device: torch.device,
    *,
    warmup: int,
    min_repeats: int,
    stretch_seconds: float,
    pci_bus_id: str | None = None,
) -> dict[str, Any]:
    for _ in range(max(1, warmup)):
        act_work.copy_(act_saved_pin, non_blocking=False)
        run_fn()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    samples_ms: list[float] = []
    t_wall0 = time.perf_counter()
    while len(samples_ms) < max(2, min_repeats) or (time.perf_counter() - t_wall0) < stretch_seconds:
        act_work.copy_(act_saved_pin, non_blocking=False)
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        run_fn()
        ev1.record()
        torch.cuda.synchronize(device)
        samples_ms.append(float(ev0.elapsed_time(ev1)))
        if len(samples_ms) >= 200:
            break

    drop_first_ms = samples_ms[0]
    steady = samples_ms[1:] if len(samples_ms) > 1 else samples_ms
    med_ms = float(statistics.median(steady))
    spread_pct = ((max(steady) - min(steady)) / med_ms * 100.0) if med_ms > 0.0 else 0.0
    tel = _query_gpu_telemetry(pci_bus_id)
    return {
        "median_ms": round(med_ms, 4),
        "drop_first_ms": round(drop_first_ms, 4),
        "repeats": len(steady),
        "spread_pct": round(spread_pct, 3),
        "min_ms": round(min(steady), 4),
        "max_ms": round(max(steady), 4),
        "wall_stretch_s": round(time.perf_counter() - t_wall0, 2),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / GIB, 4),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / GIB, 4),
        "sm_clock_mhz": tel.get("sm_clock_mhz"),
        "sm_clock_max_mhz": tel.get("sm_clock_max_mhz"),
        "throttle_reasons": tel.get("throttle_reasons"),
        "power_draw_w": tel.get("power_draw_w"),
        "power_limit_w": tel.get("power_limit_w"),
    }


def _check_determinism_5x(
    run_fn: Callable[[], torch.Tensor],
    act_saved_pin: torch.Tensor,
    act_work: torch.Tensor,
    device: torch.device,
) -> bool:
    act_work.copy_(act_saved_pin, non_blocking=False)
    ref = run_fn()[: min(32, act_work.shape[0])].detach().clone()
    torch.cuda.synchronize(device)
    for _ in range(4):
        act_work.copy_(act_saved_pin, non_blocking=False)
        cur = run_fn()[: ref.shape[0]]
        torch.cuda.synchronize(device)
        if not torch.equal(ref, cur):
            return False
    return True


def _sampled_accuracy_metrics(cand: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    n = int(cand.shape[0])
    rows = sorted({0, 1, min(31, n - 1), n // 2, n - 1})
    c_sub = cand[rows].detach().float().cpu()
    r_sub = ref[rows].detach().float().cpu()
    diff = c_sub - r_sub
    rmse = float(torch.sqrt((diff * diff).mean()).item())
    ref_rms = float(torch.sqrt((r_sub * r_sub).mean()).item())
    max_abs = float(diff.abs().max().item())
    cos = float(torch.nn.functional.cosine_similarity(c_sub.reshape(1, -1), r_sub.reshape(1, -1)).item())
    idx = torch.arange(n)
    c_diag = cand[idx, idx].detach().float().cpu()
    r_diag = ref[idx, idx].detach().float().cpu()
    d_diff = c_diag - r_diag
    d_rel = float(torch.sqrt((d_diff * d_diff).mean()).item() / max(float(torch.sqrt((r_diag * r_diag).mean()).item()), 1e-12))
    finite = bool(torch.isfinite(c_sub).all().item() and torch.isfinite(c_diag).all().item())
    return {
        "finite": finite,
        "rel_rmse": round(rmse / max(ref_rms, 1e-12), 6),
        "diag_rel_rmse": round(d_rel, 6),
        "max_abs": round(max_abs, 6),
        "cosine_sim": round(cos, 6),
    }


def run_precheck_worker(device: torch.device) -> dict[str, Any]:
    """Child-process GPU precheck: tail N=67/131, all-masked rows, orientations, hp_mode=0/1/2 vs CPU ref."""
    ext, meta = triattn_cuda.compile_triattn_sm120a_extension()
    sf_layout = int(meta["nvfp4_sf_layout"])
    checks: list[dict[str, Any]] = []
    all_ok = True

    for n_tok in (67, 131):
        runner = SM120aTriAttnRunner(ext, sf_layout=sf_layout, n_tok=n_tok, band_rows=4, device=device)
        gen = torch.Generator(device="cpu").manual_seed(750 + n_tok)
        q = (0.5 * torch.randn((4, 4, n_tok, 32), generator=gen)).to(device=device, dtype=torch.bfloat16)
        k = (0.5 * torch.randn((4, 4, n_tok, 32), generator=gen)).to(device=device, dtype=torch.bfloat16)
        v = (0.5 * torch.randn((4, 4, n_tok, 32), generator=gen)).to(device=device, dtype=torch.bfloat16)
        bias = (0.2 * torch.randn((4, n_tok, n_tok), generator=gen)).to(device=device, dtype=torch.bfloat16)
        km = torch.ones((4, n_tok), device=device, dtype=torch.uint8)
        km[0, :] = 0  # Row 0 all-masked!
        km[1, n_tok // 2 :] = 0
        custom_bm = triattn_cuda.build_tile_bitmask(n_tok, hp_tiles=[(0, 0), (0, 1)]).to(device)

        for mode, hp_mode, bm, tol in (
            (triattn_cuda.MODE_FP8_QKVP, triattn_cuda.HP_MODE_BULK, None, 0.08),
            (triattn_cuda.MODE_FP8_QKVP, triattn_cuda.HP_MODE_DIAGTILE, None, 0.08),
            (triattn_cuda.MODE_HYBRID_FP8QK_NVFP4PV, triattn_cuda.HP_MODE_DIAGTILE, None, 0.12),
            (triattn_cuda.MODE_NVFP4_QKVP, triattn_cuda.HP_MODE_BULK, None, 0.15),
            (triattn_cuda.MODE_NVFP4_QKVP, triattn_cuda.HP_MODE_BITMASK, custom_bm, 0.15),
        ):
            gpu_out = runner.run_band_attention(q, k, v, bias, km, mode=mode, hp_mode=hp_mode, tile_bitmask=bm)
            torch.cuda.synchronize(device)
            ref_out = triattn_cuda.triattn_sm120a_cpu_ref(q, k, v, bias, km, mode=mode, hp_mode=hp_mode, tile_bitmask=bm)
            g_cpu = gpu_out.detach().float().cpu()
            r_cpu = ref_out.detach().float().cpu()
            all_masked_zero = bool((g_cpu[0] == 0.0).all().item())
            finite = bool(torch.isfinite(g_cpu).all().item())
            max_abs = float((g_cpu - r_cpu).abs().max().item())
            ok = finite and all_masked_zero and (max_abs <= tol)
            all_ok = all_ok and ok
            checks.append({
                "n_tok": n_tok, "mode": mode, "hp_mode": hp_mode,
                "finite": finite, "all_masked_zero": all_masked_zero, "max_abs_vs_cpu_ref": round(max_abs, 5), "ok": ok,
            })

        # Coarse router kernel parity check (top_k=1 exercises non-trivial selection at N=131, plus top_k=20).
        for router_k in (1, 20):
            gpu_out_r = runner.run_band_attention(
                q, k, v, bias, km,
                mode=triattn_cuda.MODE_NVFP4_QKVP,
                hp_mode=triattn_cuda.HP_MODE_BITMASK,
                router_top_k=router_k,
            )
            torch.cuda.synchronize(device)
            gpu_bm = runner.bm_4d[:4].detach().cpu()
            cpu_bm = triattn_cuda.build_coarse_k20_bitmask_cpu(q, k, bias, km, top_k=router_k, include_diag=True)
            bm_match = bool(torch.equal(gpu_bm, cpu_bm))
            ref_out_r = triattn_cuda.triattn_sm120a_cpu_ref(
                q, k, v, bias, km,
                mode=triattn_cuda.MODE_NVFP4_QKVP,
                hp_mode=triattn_cuda.HP_MODE_BITMASK,
                tile_bitmask=gpu_bm,
            )
            g_r = gpu_out_r.detach().float().cpu()
            r_r = ref_out_r.detach().float().cpu()
            all_masked_zero_r = bool((g_r[0] == 0.0).all().item())
            finite_r = bool(torch.isfinite(g_r).all().item())
            max_abs_r = float((g_r - r_r).abs().max().item())
            ok_r = bm_match and finite_r and all_masked_zero_r and (max_abs_r <= 0.15)
            all_ok = all_ok and ok_r
            checks.append({
                "n_tok": n_tok, "router_top_k": router_k, "bitmask_exact_match": bm_match,
                "finite": finite_r, "all_masked_zero": all_masked_zero_r,
                "max_abs_vs_cpu_ref": round(max_abs_r, 5), "ok": ok_r,
            })

        # Both full-op orientations check on tail N.
        act_cpu, pmask, ws, we = make_synthetic_triattn_input(n_tok, device)
        for orient, w_op, tr in (("starting", ws, False), ("ending", we, True)):
            act_dev = act_cpu.to(device)
            out_dev = runner.run_full_op(
                act_dev, pmask, w_op, transpose=tr,
                mode=triattn_cuda.MODE_HYBRID_FP8QK_NVFP4PV, hp_mode=triattn_cuda.HP_MODE_DIAGTILE,
            )
            torch.cuda.synchronize(device)
            ok = bool(torch.isfinite(out_dev).all().item())
            all_ok = all_ok and ok
            checks.append({"n_tok": n_tok, "orientation": orient, "full_op_finite": ok, "ok": ok})

    return {"passed": all_ok, "nvfp4_sf_layout": sf_layout, "checks": checks, "sass_audit": meta.get("sass_audit")}


def _spawn_child_precheck(device_str: str, timeout_s: int = 240) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--precheck-worker", "--device", device_str]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    if proc.returncode != 0:
        return {"passed": False, "returncode": proc.returncode, "stderr": (proc.stderr or "")[-1000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def evaluate_trial_b2_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Hard Gate 75 Trial B2 GO/NO-GO evaluator (includes explicit 0.0 ms timing fail guard)."""
    reasons: list[str] = []
    pre = report.get("precheck") or {}
    if not pre.get("passed"):
        reasons.append("child precheck failed")

    sass = report.get("sass_audit") or {}
    dup_syms = sass.get("duplicate_symbols")
    if isinstance(dup_syms, list) and len(dup_syms) > 0:
        reasons.append(f"cuobjdump duplicate_symbols non-empty: {dup_syms}")
    families = set(sass.get("all_mma_opcodes") or [])
    for req_fam in ("OMMA", "QMMA", "HMMA"):
        if sass.get("cuobjdump_available") and req_fam not in families:
            reasons.append(f"missing expected SASS MMA family: {req_fam}")

    rows = report.get("rows") or []
    if not rows:
        reasons.append("no benchmark rows recorded")

    best_4k = 0.0
    best_8k = 0.0
    for row in rows:
        ms = row.get("median_ms")
        if not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0.0:
            reasons.append(f"invalid non-positive timing {ms!r} for {row.get('case')}/{row.get('orientation')}/{row.get('arm')}")
        if row.get("det_5x_ok") is False:
            reasons.append(f"5x determinism failed for {row.get('case')}/{row.get('orientation')}/{row.get('arm')}")
        acc = row.get("accuracy") or {}
        if acc and acc.get("finite") is False:
            reasons.append(f"non-finite output for {row.get('case')}/{row.get('orientation')}/{row.get('arm')}")
        spd = row.get("speedup_vs_bf16_cute")
        rel_rmse = acc.get("rel_rmse", 0.0)
        if row.get("arm") != "bf16_cute" and isinstance(spd, (int, float)) and rel_rmse <= MAX_FULLOP_REL_RMSE:
            toks = int(row.get("tokens", 0))
            if toks >= 8000:
                best_8k = max(best_8k, float(spd))
            elif toks >= 4000:
                best_4k = max(best_4k, float(spd))

    if best_4k < MIN_SPEEDUP_4K:
        reasons.append(f"best 4k speedup {best_4k:.3f}x < {MIN_SPEEDUP_4K:.2f}x")
    if best_8k < MIN_SPEEDUP_8K:
        reasons.append(f"best 8k speedup {best_8k:.3f}x < {MIN_SPEEDUP_8K:.2f}x")

    status = "GO" if not reasons else "NO_GO"
    return {
        "status": status,
        "passed": status == "GO",
        "best_4k_speedup": round(best_4k, 4),
        "best_8k_speedup": round(best_8k, 4),
        "reasons": reasons,
    }


# ------------------------------------------------------------------ Main Benchmark Driver


def _log(msg: str) -> None:
    """Emit immediately flushed progress lines for Slurm log visibility."""
    print(f"[gate75-b2] {msg}", flush=True)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write report JSON atomically so partial runs preserve completed rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_trial_b2(args: argparse.Namespace) -> dict[str, Any]:
    t_run0 = time.perf_counter()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    card_info = _validate_card_pin(args.node, args.card, device)
    _log(f"card={card_info['device_name']} bus={card_info['pci_bus_id']} sm={card_info['sm']}")

    t0 = time.perf_counter()
    _log("running child precheck...")
    precheck = _spawn_child_precheck(args.device)
    _log(
        f"precheck passed={precheck.get('passed')} elapsed={time.perf_counter() - t0:.1f}s "
        f"sf_layout={precheck.get('nvfp4_sf_layout')}"
    )

    t0 = time.perf_counter()
    ext, ext_meta = triattn_cuda.compile_triattn_sm120a_extension()
    sf_layout = int(ext_meta["nvfp4_sf_layout"])
    sass_ops = (ext_meta.get("sass_audit") or {}).get("all_mma_opcodes")
    _log(f"extension ready in {time.perf_counter() - t0:.1f}s sf_layout={sf_layout} mma_opcodes={sass_ops}")

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    orientations = [o.strip() for o in args.orientations.split(",") if o.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a!r}; expected one of {sorted(ARM_SPECS)}")

    rows_out: list[dict[str, Any]] = []
    l2_bytes = max(int(card_info["l2_cache_bytes"]), 1)

    for case_name in cases:
        t_case0 = time.perf_counter()
        case_dir = Path(args.prepared_dir) / case_name
        use_real = (not args.synthetic) and case_dir.is_dir()
        if use_real:
            act_cpu, pair_mask, w_start, w_end = load_real_af3_block0_triattn_input(
                case_dir, Path(args.weights) if args.weights else None, device
            )
            origin = "real_af3_block0"
        else:
            n_syn = SYNTHETIC_CASE_TOKENS.get(case_name, 4096)
            act_cpu, pair_mask, w_start, w_end = make_synthetic_triattn_input(n_syn, device)
            origin = "synthetic"

        n_tok = int(act_cpu.shape[0])
        _log(f"loaded case={case_name} tokens={n_tok} origin={origin} in {time.perf_counter() - t_case0:.1f}s")
        act_saved_pin = act_cpu.pin_memory()
        del act_cpu
        act_work = torch.empty((n_tok, n_tok, 128), device=device, dtype=torch.bfloat16)
        runner = SM120aTriAttnRunner(ext, sf_layout=sf_layout, n_tok=n_tok, band_rows=args.band_rows, device=device)

        grid_bytes = act_work.nbytes
        band_bytes = args.band_rows * n_tok * 128 * 2
        b_l2_multiple = round(band_bytes / l2_bytes, 3)
        grid_l2_multiple = round(grid_bytes / l2_bytes, 3)

        for orient in orientations:
            transpose = orient == "ending"
            w_op = w_end if transpose else w_start
            ref_out_cpu: torch.Tensor | None = None
            base_ms: float | None = None

            for arm in arms:
                if args.ncu_target and args.ncu_target != f"{case_name}:{orient}:{arm}":
                    continue
                spec = ARM_SPECS[arm]

                def _make_run(
                    _spec=spec,
                    _tr=transpose,
                    _w=w_op,
                    _act=act_work,
                    _pm=pair_mask,
                    _runner=runner,
                ) -> Callable[[], torch.Tensor]:
                    if _spec["kind"] == "shipping":
                        return lambda: triangle_attention(
                            _act, _pm, _w, transpose=_tr, band_rows=args.band_rows,
                            backend=_spec["backend"],
                            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
                            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
                            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                        )
                    return lambda: _runner.run_full_op(
                        _act, _pm, _w, transpose=_tr,
                        mode=_spec["mode"], hp_mode=_spec["hp_mode"],
                        smooth_k=bool(args.smooth_k), router_top_k=_spec.get("router_top_k"),
                    )

                run_fn = _make_run()
                if args.ncu_target:
                    act_work.copy_(act_saved_pin, non_blocking=False)
                    run_fn()
                    torch.cuda.synchronize(device)
                    rows_out.append({"case": case_name, "orientation": orient, "arm": arm, "ncu_target_executed": True})
                    continue

                t_arm0 = time.perf_counter()
                _log(f"start {case_name}/{orient}/{arm} (n={n_tok})")
                det_ok = _check_determinism_5x(run_fn, act_saved_pin, act_work, device)
                act_work.copy_(act_saved_pin, non_blocking=False)
                run_fn()
                torch.cuda.synchronize(device)
                if arm == "bf16_cute":
                    ref_out_cpu = act_work.detach().cpu()
                    acc_metrics = {"finite": bool(torch.isfinite(ref_out_cpu).all().item()), "rel_rmse": 0.0, "diag_rel_rmse": 0.0, "max_abs": 0.0, "cosine_sim": 1.0}
                elif ref_out_cpu is not None:
                    acc_metrics = _sampled_accuracy_metrics(act_work, ref_out_cpu)
                else:
                    acc_metrics = {"finite": bool(torch.isfinite(act_work[:32]).all().item())}

                t_rec = _time_steady_stretch(
                    run_fn, act_saved_pin, act_work, device,
                    warmup=args.warmup, min_repeats=args.min_repeats, stretch_seconds=args.stretch_seconds,
                    pci_bus_id=card_info.get("pci_bus_id"),
                )
                if arm == "bf16_cute":
                    base_ms = float(t_rec["median_ms"])
                spd = round(base_ms / t_rec["median_ms"], 4) if (base_ms and t_rec["median_ms"] > 0.0) else None
                row = {
                    "case": case_name,
                    "tokens": n_tok,
                    "orientation": orient,
                    "arm": arm,
                    "band_rows": int(args.band_rows),
                    "input_origin": origin,
                    "b_l2_multiple": b_l2_multiple,
                    "grid_l2_multiple": grid_l2_multiple,
                    "det_5x_ok": det_ok,
                    "speedup_vs_bf16_cute": spd,
                    "accuracy": acc_metrics,
                    **t_rec,
                }
                rows_out.append(row)
                _log(
                    f"done  {case_name}/{orient}/{arm}: med={t_rec['median_ms']:.2f}ms "
                    f"spd={spd}x spread={t_rec['spread_pct']:.2f}% rmse={acc_metrics.get('rel_rmse')} "
                    f"det5={det_ok} peak={t_rec['peak_alloc_gib']:.2f}GiB wall={time.perf_counter() - t_arm0:.1f}s"
                )
                if args.out is not None:
                    _write_json_atomic(
                        args.out,
                        {
                            "trial": "gate75_trial_b2_diagtile_triattn_sm120a",
                            "partial": True,
                            "git_head": _git_head(),
                            "card": card_info,
                            "smem_bytes": triattn_cuda.compute_triattn_smem_bytes(),
                            "nvfp4_sf_layout": sf_layout,
                            "sass_audit": ext_meta.get("sass_audit"),
                            "precheck": precheck,
                            "rows": rows_out,
                        },
                    )

            del ref_out_cpu
        del act_saved_pin, act_work, pair_mask, w_start, w_end, runner
        gc.collect()
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "trial": "gate75_trial_b2_diagtile_triattn_sm120a",
        "partial": False,
        "wall_total_s": round(time.perf_counter() - t_run0, 2),
        "git_head": _git_head(),
        "card": card_info,
        "smem_bytes": triattn_cuda.compute_triattn_smem_bytes(),
        "nvfp4_sf_layout": sf_layout,
        "sass_audit": ext_meta.get("sass_audit"),
        "precheck": precheck,
        "rows": rows_out,
    }
    report["verdict"] = evaluate_trial_b2_verdict(report)
    _log(f"finished wall={report['wall_total_s']:.1f}s verdict={report['verdict']['status']}")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 75 Trial B2: Blackwell sm_120a NVFP4/FP8/DiagTile TriAttn trial")
    p.add_argument("--node", type=str, default=None)
    p.add_argument("--card", type=str, default=None)
    p.add_argument("--cases", type=str, default=",".join(DEFAULT_CASES))
    p.add_argument("--orientations", type=str, default=",".join(DEFAULT_ORIENTATIONS))
    p.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--stretch-seconds", type=float, default=30.0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--min-repeats", type=int, default=11)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--smooth-k", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--check-syntax", action="store_true")
    p.add_argument("--precheck-worker", action="store_true")
    p.add_argument("--ncu-target", type=str, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_syntax:
        res = triattn_cuda.check_triattn_cuda_syntax()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.precheck_worker:
        res = run_precheck_worker(torch.device(args.device))
        print(json.dumps(res))
        return 0 if res["passed"] else 1
    report = run_trial_b2(args)
    txt = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if report["verdict"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
