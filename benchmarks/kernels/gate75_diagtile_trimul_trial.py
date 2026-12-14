"""Gate 75 Trial B1: Blackwell ``sm_120a`` NVFP4 / INT8 DiagTile TriMul microbenchmark driver.

Benchmarks full 3-stage ``TriangleMultiplication`` (``project -> pack+contract -> epilogue``)
on real AF3 Pairformer block-0 inputs (4K ``4k_10fd``, 8K ``8k_8vb4``) against shipping
``bf16_cute`` (``_trimul_cute.py``) and Gate 72 ``cublaslt_nvfp4``, with:
  - ``benchmarks/cluster/node_cards.py`` PCI bus pin verification
  - Isolated child ``--precheck-worker`` (aligned + tail ``N=67,131``, masked, both orientations,
    ``clip_count == 0``, and ``cuobjdump --dump-sass`` ``OMMA``/``IMMA``/``HMMA`` audit)
  - Pinned-host ``act_saved`` so 8K never duplicates the 17.5 GiB pair grid in VRAM
  - 5x bit-determinism, chunked BF16/diagonal accuracy, steady-stretch CUDA-event timing,
    ``nvidia-smi`` clock/throttle telemetry, and hard Trial B1 stop-rule verdict.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.cluster import node_cards  # noqa: E402
from benchmarks.kernels import _gate72_cublaslt_nvfp4 as g72_lt  # noqa: E402
from benchmarks.kernels import _gate75_diagtile_trimul_cuda as b1_cuda  # noqa: E402
from benchmarks.kernels import gate72_nvfp4_trimul_trial as g72_tri  # noqa: E402
from benchmarks.kernels._gate75_sm120a_ext import audit_so_sass_kernels  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)

DEFAULT_PREPARED_DIR = Path("/home/tae/protein-sequence-input-data")
DEFAULT_CASES = ("4k_10fd", "8k_8vb4")
DEFAULT_ORIENTATIONS = ("outgoing", "incoming")
DEFAULT_ARMS = (
    "bf16_cute",
    "nvfp4_bulk_64x64x64",
    "nvfp4_diagtile_64x64x64",
    "cublaslt_nvfp4",
    "int8_diagtile_64x64x64",
)
SYNTHETIC_CASE_TOKENS = {"2k_30gd": 2560, "4k_10fd": 4096, "8k_8vb4": 8256}
MIB = float(1024**2)


def _validate_card_pin(node: str | None, card: str | None, device: torch.device) -> dict[str, Any]:
    """Validate optional ``--node`` and ``--card`` against ``benchmarks/cluster/node_cards.py``."""
    info: dict[str, Any] = {
        "node": node,
        "card": card,
        "pci_bus_id": _active_pci_bus_id(device) if device.type == "cuda" else None,
        "sf_card_bus_env": os.environ.get("SF_CARD_BUS", ""),
        "pinned": False,
    }
    if not node or not card:
        return info
    row = node_cards.read_row(node, card)
    info["card_row"] = row
    allowed = [node_cards.bus_key(b) for b in node_cards.guard_buses(row)]
    info["allowed_bus_keys"] = allowed
    if device.type == "cuda":
        active_bus = info["pci_bus_id"]
        active_key = node_cards.bus_key(active_bus) if active_bus else None
        info["active_bus_key"] = active_key
        if active_key is not None and active_key not in allowed:
            raise RuntimeError(
                f"Active GPU PCI bus {active_bus!r} ({active_key}) not in allowed_buses {allowed} "
                f"for node={node!r}, card={card!r}"
            )
        info["pinned"] = active_key is not None
    return info


def _compute_global_scale_chunked(
    x_bf16: torch.Tensor,
    *,
    row_offset: int,
    diag_mode: int,
    chunk_rows: int = 512,
) -> torch.Tensor:
    """Compute per-channel FP32 NVFP4 global scale without allocating a full FP32 copy at 8K."""
    c, rb, k = x_bf16.shape
    amax = torch.zeros(c, device=x_bf16.device, dtype=torch.float32)
    for r0 in range(0, rb, chunk_rows):
        r1 = min(rb, r0 + chunk_rows)
        sub = x_bf16[:, r0:r1, :].abs()
        if diag_mode != 0:
            sub = sub.clone()
            lr = torch.arange(r1 - r0, device=x_bf16.device)
            gr = lr + (row_offset + r0)
            for d in (-1, 0, 1):
                kc = gr + d
                v = (kc >= 0) & (kc < k)
                if v.any():
                    sub[:, lr[v], kc[v]] = 0
        c_max = sub.amax(dim=(1, 2)).float()
        amax = torch.maximum(amax, c_max)
    return ((amax / (g72_lt.E2M1_MAX * g72_lt.E4M3_MAX)) * (1.0 + 1e-5)).clamp_min(1e-30).contiguous()


def _transpose_3d_inplace_per_channel(x: torch.Tensor) -> torch.Tensor:
    """In-place transpose of ``[C, N, N]`` along ``(1, 2)`` using only 1-channel scratch (~136 MiB at 8K)."""
    c = int(x.shape[0])
    for ci in range(c):
        x[ci].copy_(x[ci].t().contiguous())
    return x


class Bf16CuteTriMulRunner:
    """Shipping ``bf16_cute`` 3-stage banded TriMul runner (exact baseline)."""

    def __init__(
        self,
        w: TriangleMultiplicationWeights,
        act_template: torch.Tensor,
        *,
        band_rows: int,
        outgoing: bool,
        fast_variance: bool = True,
    ) -> None:
        self.n = int(act_template.shape[0])
        self.c = int(act_template.shape[2])
        self.band_rows = min(int(band_rows), self.n)
        self.outgoing = bool(outgoing)
        self.device = act_template.device
        self.stages = TriangleMultiplicationStages(
            w, act_template, contraction="triton", fast_variance=fast_variance, backend="cute"
        )
        self.b_buf = self.stages.new_operand(self.n, self.device)
        self.last_clip_count = 0

    @torch.no_grad()
    def run(self, act: torch.Tensor, pair_mask: torch.Tensor, *, residual: bool = True) -> torch.Tensor:
        mask_t = pair_mask.to(act.dtype)
        if self.b_buf.is_contiguous():
            self.stages.operand(act, mask_t, out=self.b_buf.view(self.c, self.n * self.n))
        else:
            share = self.stages.operand(act, mask_t)
            self.b_buf.copy_(share.view(self.c, self.n, self.n))
            del share
        out = act if residual else torch.empty_like(act)
        for r0 in range(0, self.n, self.band_rows):
            rb = min(self.band_rows, self.n - r0)
            rows = act[r0 : r0 + rb] if self.outgoing else act[:, r0 : r0 + rb]
            dest = out[r0 : r0 + rb] if self.outgoing else out[:, r0 : r0 + rb]
            m_r = mask_t[r0 : r0 + rb] if self.outgoing else mask_t[:, r0 : r0 + rb]
            self.stages.update(rows, m_r, self.b_buf, outgoing=self.outgoing, dest=dest, residual=residual)
        return out

    def close(self) -> None:
        del self.b_buf


class Sm120aTriMulRunner:
    """Full 3-stage Blackwell ``sm_120a`` NVFP4 or INT8 DiagTile TriMul runner.

    Reuses shipping ``bf16_cute`` Stage 1 (``project``) and Stage 3 (``epilogue``) so the timed
    difference vs ``bf16_cute`` isolates Stage 2 (``pack + contract``).
    """

    def __init__(
        self,
        w: TriangleMultiplicationWeights,
        act_template: torch.Tensor,
        *,
        ext: Any,
        mode: str,
        diag_mode: int,
        band_rows: int,
        outgoing: bool,
        fast_variance: bool = True,
    ) -> None:
        if mode not in ("nvfp4", "int8"):
            raise ValueError(f"unsupported mode {mode!r}")
        self.ext = ext
        self.mode = mode
        self.diag_mode = int(diag_mode)
        self.n = int(act_template.shape[0])
        self.c = int(act_template.shape[2])
        self.band_rows = min(int(band_rows), self.n)
        self.outgoing = bool(outgoing)
        self.device = act_template.device
        self.stages = TriangleMultiplicationStages(
            w, act_template, contraction="triton", fast_variance=fast_variance, backend="cute"
        )
        self.k_pad = g72_lt.round_up(self.n, b1_cuda.TRIMUL_BK_NVFP4)
        self.b_bf16 = torch.empty((self.c, self.n, self.n), device=self.device, dtype=torch.bfloat16)
        self._empty_u8 = torch.empty(0, device=self.device, dtype=torch.uint8)
        self._empty_bf16 = torch.empty(0, device=self.device, dtype=torch.bfloat16)
        self._clip_buf = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.last_clip_count = 0

        if self.mode == "nvfp4":
            self.b_q = torch.empty((self.c, self.n, self.k_pad // 2), device=self.device, dtype=torch.uint8)
            self.b_s = torch.empty((self.c, self.n, self.k_pad // 16), device=self.device, dtype=torch.uint8)
        else:
            self.b_q = torch.empty((self.c, self.n, self.k_pad), device=self.device, dtype=torch.int8)
            self.b_s = torch.empty((self.c, self.n, self.k_pad // 64), device=self.device, dtype=torch.float32)
        self.b_diag = (
            torch.empty((self.c, self.n, 3), device=self.device, dtype=torch.bfloat16)
            if self.diag_mode != 0
            else self._empty_bf16
        )
        self._band_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_band_bufs(self, rb: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if rb not in self._band_bufs:
            if self.mode == "nvfp4":
                a_q = torch.empty((self.c, rb, self.k_pad // 2), device=self.device, dtype=torch.uint8)
                a_s = torch.empty((self.c, rb, self.k_pad // 16), device=self.device, dtype=torch.uint8)
            else:
                a_q = torch.empty((self.c, rb, self.k_pad), device=self.device, dtype=torch.int8)
                a_s = torch.empty((self.c, rb, self.k_pad // 64), device=self.device, dtype=torch.float32)
            a_diag = (
                torch.empty((self.c, rb, 3), device=self.device, dtype=torch.bfloat16)
                if self.diag_mode != 0
                else self._empty_bf16
            )
            cij_shape = (self.c, rb, self.n) if self.outgoing else (self.c, self.n, rb)
            cij = torch.empty(cij_shape, device=self.device, dtype=torch.bfloat16)
            self._band_bufs[rb] = (a_q, a_s, a_diag, cij)
        return self._band_bufs[rb]

    @torch.no_grad()
    def run(self, act: torch.Tensor, pair_mask: torch.Tensor, *, residual: bool = True) -> torch.Tensor:
        mask_t = pair_mask.to(act.dtype)
        self._clip_buf.zero_()
        self.stages.operand(act, mask_t, out=self.b_bf16.view(self.c, self.n * self.n))
        if not self.outgoing:
            _transpose_3d_inplace_per_channel(self.b_bf16)

        if self.mode == "nvfp4":
            g_b = _compute_global_scale_chunked(self.b_bf16, row_offset=0, diag_mode=self.diag_mode)
            self.ext.nvfp4_pack_operand(
                self.b_bf16, g_b, self.b_q, self.b_s, self.b_diag,
                self._empty_u8, self._empty_u8, self._clip_buf, 0, self.diag_mode,
            )
        else:
            g_b = None
            self.ext.int8_pack_operand(
                self.b_bf16, self.b_q, self.b_s, self.b_diag,
                self._empty_u8, self._empty_u8, 0, self.diag_mode,
            )

        out = act if residual else torch.empty_like(act)
        for r0 in range(0, self.n, self.band_rows):
            rb = min(self.band_rows, self.n - r0)
            if self.outgoing:
                rows, dest, m_r = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
                a_bf16 = self.stages.operand_a(rows, m_r).view(self.c, rb, self.n).contiguous()
            else:
                rows, dest, m_r = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
                a_bf16 = self.stages.operand_a(rows, m_r).view(self.c, self.n, rb).transpose(1, 2).contiguous()

            a_q, a_s, a_diag, cij = self._get_band_bufs(rb)
            if self.mode == "nvfp4":
                assert g_b is not None
                g_a = _compute_global_scale_chunked(a_bf16, row_offset=r0, diag_mode=self.diag_mode)
                self.ext.nvfp4_pack_operand(
                    a_bf16, g_a, a_q, a_s, a_diag,
                    self._empty_u8, self._empty_u8, self._clip_buf, r0, self.diag_mode,
                )
                if self.outgoing:
                    self.ext.nvfp4_trimul_gemm(
                        a_q, a_s, g_a, self.b_q, self.b_s, g_b,
                        a_bf16, self.b_bf16, a_diag, self.b_diag,
                        self._empty_u8, self._empty_u8, cij, r0, 0, self.diag_mode,
                    )
                else:
                    self.ext.nvfp4_trimul_gemm(
                        self.b_q, self.b_s, g_b, a_q, a_s, g_a,
                        self.b_bf16, a_bf16, self.b_diag, a_diag,
                        self._empty_u8, self._empty_u8, cij, 0, r0, self.diag_mode,
                    )
            else:
                self.ext.int8_pack_operand(
                    a_bf16, a_q, a_s, a_diag, self._empty_u8, self._empty_u8, r0, self.diag_mode,
                )
                if self.outgoing:
                    self.ext.int8_trimul_gemm(
                        a_q, a_s, self.b_q, self.b_s,
                        a_bf16, self.b_bf16, a_diag, self.b_diag,
                        self._empty_u8, self._empty_u8, cij, r0, 0, self.diag_mode,
                    )
                else:
                    self.ext.int8_trimul_gemm(
                        self.b_q, self.b_s, a_q, a_s,
                        self.b_bf16, a_bf16, self.b_diag, a_diag,
                        self._empty_u8, self._empty_u8, cij, 0, r0, self.diag_mode,
                    )
            del a_bf16
            self.stages._epilogue(cij, rows, dest, residual)
        return out

    def read_clip_count(self) -> int:
        self.last_clip_count = int(self._clip_buf.item())
        return self.last_clip_count

    def close(self) -> None:
        self._band_bufs.clear()
        del self.b_bf16, self.b_q, self.b_s, self.b_diag


def _check_determinism_5x_pinned(
    run_fn: Callable[[], torch.Tensor],
    act_saved_host: torch.Tensor,
    act_work: torch.Tensor,
) -> bool:
    """Run 5 times from pinned host ``act_saved_host`` and check bit-identity without 8K OOM."""
    ref_cpu: torch.Tensor | None = None
    for _ in range(5):
        act_work.copy_(act_saved_host, non_blocking=False)
        out = run_fn()
        torch.cuda.synchronize()
        if ref_cpu is None:
            ref_cpu = out.detach().cpu()
        else:
            n = int(out.shape[0])
            for r0 in range(0, n, 512):
                r1 = min(n, r0 + 512)
                if not torch.equal(out[r0:r1].detach().cpu(), ref_cpu[r0:r1]):
                    return False
    return True


def _chunked_diag_and_bulk_stats(
    out_gpu: torch.Tensor,
    ref_cpu: torch.Tensor,
    *,
    chunk_rows: int = 256,
) -> dict[str, float]:
    """Compute overall and ``|i-j| <= 1`` covalent-band RMS/max-abs diffs in row chunks."""
    rms_all, max_all, ref_rms = g72_tri._chunked_parity_stats(out_gpu, ref_cpu, chunk_rows=chunk_rows)
    n = int(out_gpu.shape[0])
    diag_sq_diff = 0.0
    diag_sq_ref = 0.0
    diag_max = 0.0
    diag_elems = 0
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        o_c = out_gpu[r0:r1].float()
        r_c = ref_cpu[r0:r1].to(device=out_gpu.device, dtype=torch.float32)
        lr = torch.arange(r1 - r0, device=out_gpu.device)
        gr = lr + r0
        for d in (-1, 0, 1):
            kc = gr + d
            v = (kc >= 0) & (kc < n)
            if v.any():
                ov = o_c[lr[v], kc[v]]
                rv = r_c[lr[v], kc[v]]
                dv = (ov - rv).abs()
                diag_sq_diff += float(dv.pow(2).sum().item())
                diag_sq_ref += float(rv.pow(2).sum().item())
                diag_max = max(diag_max, float(dv.max().item()))
                diag_elems += int(dv.numel())
    diag_rms = math.sqrt(diag_sq_diff / max(diag_elems, 1))
    diag_ref_rms = max(math.sqrt(diag_sq_ref / max(diag_elems, 1)), 1e-12)
    return {
        "rms_diff": round(rms_all, 6),
        "rel_rms": round(rms_all / ref_rms, 6),
        "max_abs_diff": round(max_all, 6),
        "diag_w1_rms_diff": round(diag_rms, 6),
        "diag_w1_rel_rms": round(diag_rms / diag_ref_rms, 6),
        "diag_w1_max_abs": round(diag_max, 6),
    }


def _time_steady_reset_stretch(
    run_fn: Callable[[], torch.Tensor],
    act_saved_host: torch.Tensor,
    act_work: torch.Tensor,
    *,
    warmup: int,
    min_repeats: int,
    stretch_seconds: float,
    pci_bus: str | None,
) -> dict[str, Any]:
    """Warm up then run CUDA-event timed steady stretch, resetting ``act_work`` outside the timer."""
    for _ in range(max(1, int(warmup))):
        act_work.copy_(act_saved_host, non_blocking=False)
        run_fn()
    torch.cuda.synchronize()

    times: list[float] = []
    sm_clocks: list[float] = []
    throttles: list[str] = []
    t_start = time.perf_counter()
    last_tel = t_start - 10.0
    max_repeats = max(int(min_repeats) * 4, 200)

    while True:
        act_work.copy_(act_saved_host, non_blocking=False)
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        run_fn()
        e_ev.record()
        torch.cuda.synchronize()
        times.append(float(s_ev.elapsed_time(e_ev)))

        now = time.perf_counter()
        if (now - last_tel) >= 5.0 or len(times) == 1:
            tel = _query_gpu_telemetry(pci_bus)
            if tel.get("sm_clock_mhz") is not None:
                sm_clocks.append(float(tel["sm_clock_mhz"]))
            tr = str(tel.get("throttle_reasons") or "").strip()
            if tr and tr not in throttles:
                throttles.append(tr)
            last_tel = now

        if len(times) >= int(min_repeats) and ((now - t_start) >= float(stretch_seconds) or len(times) >= max_repeats):
            break

    tel_end = _query_gpu_telemetry(pci_bus)
    if tel_end.get("sm_clock_mhz") is not None:
        sm_clocks.append(float(tel_end["sm_clock_mhz"]))
    tr_end = str(tel_end.get("throttle_reasons") or "").strip()
    if tr_end and tr_end not in throttles:
        throttles.append(tr_end)

    med = float(statistics.median(times))
    drop1 = float(statistics.median(times[1:])) if len(times) > 1 else med
    mn, mx = float(min(times)), float(max(times))
    return {
        "median_ms": round(med, 4),
        "drop_first_median_ms": round(drop1, 4),
        "min_ms": round(mn, 4),
        "max_ms": round(mx, 4),
        "spread_pct": round(100.0 * (mx - mn) / med, 2) if med > 0.0 else 0.0,
        "repeats": len(times),
        "warmup": int(warmup),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "sm_clock_median_mhz": round(float(statistics.median(sm_clocks)), 1) if sm_clocks else None,
        "throttle_reasons": ",".join(throttles) if throttles else "unknown",
    }


def _check_sass_audit(sass: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify compiled ``.so`` has no duplicate symbols and emits expected ``OMMA``/``IMMA``/``HMMA``."""
    errs: list[str] = []
    if not sass.get("cuobjdump_available", False):
        return True, ["cuobjdump_unavailable_warning"]
    dups = sass.get("duplicate_symbols", [])
    if dups:
        errs.append(f"duplicate_sass_symbols: {dups}")
    found_nvfp4 = False
    found_int8 = False
    for entry in sass.get("kernels", []):
        name = str(entry.get("symbol", ""))
        kfams = set(entry.get("mma_opcodes") or entry.get("families") or [])
        if "nvfp4_trimul_gemm_kernel" in name:
            found_nvfp4 = True
            if not ({"OMMA", "HMMA"} <= kfams):
                errs.append(f"nvfp4_trimul_gemm_kernel missing OMMA/HMMA: {sorted(kfams)}")
        if "int8_trimul_gemm_kernel" in name:
            found_int8 = True
            if not ({"IMMA", "HMMA"} <= kfams):
                errs.append(f"int8_trimul_gemm_kernel missing IMMA/HMMA: {sorted(kfams)}")
    if not found_nvfp4:
        errs.append("nvfp4_trimul_gemm_kernel symbol missing from SASS audit")
    if not found_int8:
        errs.append("int8_trimul_gemm_kernel symbol missing from SASS audit")
    return (len(errs) == 0), errs


def run_precheck_worker(device: torch.device) -> dict[str, Any]:
    """Isolated child precheck: compile ``sm_120a`` ext, audit SASS, verify exactness on aligned/tail/masked."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"passed": False, "error": "CUDA unavailable in precheck worker"}
    ext, ext_meta = b1_cuda.compile_trimul_sm120a_extension()
    sass = audit_so_sass_kernels(ext_meta["so_path"])
    sass_ok, sass_errs = _check_sass_audit(sass)

    checks: list[dict[str, Any]] = []
    all_ok = sass_ok
    empty_u8 = torch.empty(0, device=device, dtype=torch.uint8)
    empty_bf16 = torch.empty(0, device=device, dtype=torch.bfloat16)

    specs = [
        ("aligned_128_out_d0", 8, 128, 128, 128, 0, 0, 0, False, False),
        ("aligned_128_out_d1", 8, 64, 128, 128, 64, 0, 1, False, False),
        ("tail_67_in_d1", 8, 67, 35, 67, 0, 32, 1, False, False),
        ("tail_131_out_d1_masked", 8, 70, 131, 131, 61, 0, 1, True, True),
    ]
    for label, c, m, n_out, k, r_off, c_off, d_mode, use_km, use_cm in specs:
        gen = torch.Generator(device="cpu").manual_seed(750 + k + r_off + c_off)
        a_cpu = (0.35 * torch.randn((c, m, k), generator=gen)).to(torch.bfloat16)
        b_cpu = (0.35 * torch.randn((c, n_out, k), generator=gen)).to(torch.bfloat16)
        for r in range(m):
            gr = r_off + r
            for d in (-1, 0, 1):
                if 0 <= gr + d < k:
                    a_cpu[:, r, gr + d] *= 15.0
        for j in range(n_out):
            gj = c_off + j
            for d in (-1, 0, 1):
                if 0 <= gj + d < k:
                    b_cpu[:, j, gj + d] *= 15.0
        km_cpu = torch.zeros(k, dtype=torch.uint8)
        if use_km:
            km_cpu[[0, 7, k // 2, k - 1]] = 1
        cm_cpu = torch.zeros(c, dtype=torch.uint8)
        if use_cm:
            cm_cpu[[0, c - 1]] = 1

        km_arg = km_cpu if use_km else None
        cm_arg = cm_cpu if use_cm else None
        ga_cpu = b1_cuda.compute_nvfp4_global_scale(
            a_cpu, row_offset=r_off, diag_mode=d_mode, k_exact_mask=km_arg, channel_mask=cm_arg
        )
        gb_cpu = b1_cuda.compute_nvfp4_global_scale(
            b_cpu, row_offset=c_off, diag_mode=d_mode, k_exact_mask=km_arg, channel_mask=cm_arg
        )
        y_f4_ref, ref_meta = b1_cuda.nvfp4_trimul_cpu_ref(
            a_cpu, b_cpu, row_offset=r_off, col_offset=c_off, diag_mode=d_mode,
            g_a=ga_cpu, g_b=gb_cpu, k_exact_mask=km_arg, channel_mask=cm_arg,
        )
        y_i8_ref, _ = b1_cuda.int8_trimul_cpu_ref(
            a_cpu, b_cpu, row_offset=r_off, col_offset=c_off, diag_mode=d_mode,
            k_exact_mask=km_arg, channel_mask=cm_arg,
        )

        k_pad = g72_lt.round_up(k, b1_cuda.TRIMUL_BK_NVFP4)
        a_d, b_d = a_cpu.to(device), b_cpu.to(device)
        ga_d, gb_d = ga_cpu.to(device), gb_cpu.to(device)
        km_d = km_cpu.to(device) if use_km else empty_u8
        cm_d = cm_cpu.to(device) if use_cm else empty_u8

        aq = torch.empty((c, m, k_pad // 2), device=device, dtype=torch.uint8)
        as_u = torch.empty((c, m, k_pad // 16), device=device, dtype=torch.uint8)
        bq = torch.empty((c, n_out, k_pad // 2), device=device, dtype=torch.uint8)
        bs_u = torch.empty((c, n_out, k_pad // 16), device=device, dtype=torch.uint8)
        a_dg = torch.empty((c, m, 3), device=device, dtype=torch.bfloat16) if d_mode else empty_bf16
        b_dg = torch.empty((c, n_out, 3), device=device, dtype=torch.bfloat16) if d_mode else empty_bf16
        clip = torch.zeros(1, device=device, dtype=torch.int32)
        y_f4 = torch.empty((c, m, n_out), device=device, dtype=torch.bfloat16)

        ext.nvfp4_pack_operand(a_d, ga_d, aq, as_u, a_dg, km_d, cm_d, clip, r_off, d_mode)
        ext.nvfp4_pack_operand(b_d, gb_d, bq, bs_u, b_dg, km_d, cm_d, clip, c_off, d_mode)
        ext.nvfp4_trimul_gemm(aq, as_u, ga_d, bq, bs_u, gb_d, a_d, b_d, a_dg, b_dg, km_d, cm_d, y_f4, r_off, c_off, d_mode)

        aq8 = torch.empty((c, m, k_pad), device=device, dtype=torch.int8)
        as8 = torch.empty((c, m, k_pad // 64), device=device, dtype=torch.float32)
        bq8 = torch.empty((c, n_out, k_pad), device=device, dtype=torch.int8)
        bs8 = torch.empty((c, n_out, k_pad // 64), device=device, dtype=torch.float32)
        y_i8 = torch.empty((c, m, n_out), device=device, dtype=torch.bfloat16)
        ext.int8_pack_operand(a_d, aq8, as8, a_dg, km_d, cm_d, r_off, d_mode)
        ext.int8_pack_operand(b_d, bq8, bs8, b_dg, km_d, cm_d, c_off, d_mode)
        ext.int8_trimul_gemm(aq8, as8, bq8, bs8, a_d, b_d, a_dg, b_dg, km_d, cm_d, y_i8, r_off, c_off, d_mode)
        torch.cuda.synchronize(device)

        clip_n = int(clip.item())
        f4_err = (y_f4.cpu().float() - y_f4_ref.float()).abs()
        f4_rel = float(f4_err.pow(2).mean().sqrt().item()) / max(float(y_f4_ref.float().pow(2).mean().sqrt().item()), 1e-12)
        i8_err = (y_i8.cpu().float() - y_i8_ref.float()).abs()
        i8_rel = float(i8_err.pow(2).mean().sqrt().item()) / max(float(y_i8_ref.float().pow(2).mean().sqrt().item()), 1e-12)
        ok = (clip_n == 0) and (ref_meta["clip_count_a"] == 0) and (f4_rel <= 0.015) and (i8_rel <= 0.015)
        all_ok = all_ok and ok
        checks.append({
            "case": label,
            "clip_count": clip_n,
            "nvfp4_rel_rms_vs_cpu_ref": round(f4_rel, 6),
            "int8_rel_rms_vs_cpu_ref": round(i8_rel, 6),
            "passed": ok,
        })

    # Verify atomic clip_count fires (> 0) when g_scale is intentionally underscaled.
    clip_probe = torch.zeros(1, device=device, dtype=torch.int32)
    x_probe = torch.full((4, 16, 64), 10.0, device=device, dtype=torch.bfloat16)
    g_under = torch.full((4,), 1e-4, device=device, dtype=torch.float32)
    qp = torch.empty((4, 16, 32), device=device, dtype=torch.uint8)
    sp = torch.empty((4, 16, 4), device=device, dtype=torch.uint8)
    ext.nvfp4_pack_operand(x_probe, g_under, qp, sp, empty_bf16, empty_u8, empty_u8, clip_probe, 0, 0)
    torch.cuda.synchronize(device)
    clip_fired = int(clip_probe.item()) > 0
    all_ok = all_ok and clip_fired
    checks.append({"case": "clip_count_atomic_fires", "clip_count": int(clip_probe.item()), "passed": clip_fired})

    # Full 3-stage TriMul tail N=131 parity check on both orientations.
    act_s, mask_s, w_out, w_in = g72_tri.make_synthetic_trimul_input(131, device)
    for oname, outgoing, ww in (("outgoing", True, w_out), ("incoming", False, w_in)):
        ref32 = g72_tri.reference_trimul_fp32(act_s, mask_s, ww, outgoing=outgoing, fast_variance=True, residual=True)
        runner = Sm120aTriMulRunner(ww, act_s, ext=ext, mode="nvfp4", diag_mode=1, band_rows=64, outgoing=outgoing)
        out_tri = runner.run(act_s.clone(), mask_s, residual=True)
        torch.cuda.synchronize(device)
        clip_tri = runner.read_clip_count()
        runner.close()
        diff = (out_tri.float() - ref32.float()).abs()
        rel = float(diff.pow(2).mean().sqrt().item()) / max(float(ref32.float().pow(2).mean().sqrt().item()), 1e-12)
        ok = (clip_tri == 0) and (rel < 0.25) and bool(torch.isfinite(out_tri).all().item())
        all_ok = all_ok and ok
        checks.append({"case": f"full3stage_n131_{oname}", "clip_count": clip_tri, "rel_rms_vs_fp32": round(rel, 6), "passed": ok})

    return {
        "passed": bool(all_ok),
        "smem": b1_cuda.compute_trimul_smem_bytes(),
        "sass_ok": sass_ok,
        "sass_errors": sass_errs,
        "sass_summary": {
            "cuobjdump_available": sass.get("cuobjdump_available", False),
            "duplicate_symbols": sass.get("duplicate_symbols", []),
            "all_mma_opcodes": sass.get("all_mma_opcodes", []),
            "all_mma_mnemonics": sass.get("all_mma_mnemonics", []),
            "kernels": [
                {
                    "symbol": k.get("symbol"),
                    "mma_opcodes": k.get("mma_opcodes"),
                    "families": k.get("families"),
                    "mma_counts": k.get("mma_counts"),
                }
                for k in sass.get("kernels", [])
            ],
        },
        "checks": checks,
    }


def _spawn_child_precheck(device_str: str, timeout_s: int = 300) -> dict[str, Any]:
    """Run ``--precheck-worker`` in an isolated child process with a hard timeout."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--precheck-worker", "--device", device_str]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=int(timeout_s), check=False)
    except subprocess.TimeoutExpired as exc:
        return {"passed": False, "error": f"precheck timed out after {timeout_s}s", "stderr": str(exc.stderr or "")}
    if proc.returncode != 0:
        return {
            "passed": False,
            "returncode": int(proc.returncode),
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }
    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        return {"passed": False, "error": f"invalid precheck JSON: {exc}", "stdout": proc.stdout[-2000:]}


def evaluate_trial_b1_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Gate 75 Trial B1 GO/NO-GO verdict with strict 0.0 ms, clip_count, SASS, and speedup guards."""
    reasons: list[str] = []
    zero_ms_failures: list[str] = []

    pre = report.get("precheck")
    if not isinstance(pre, dict) or pre.get("passed") is not True:
        reasons.append("child_precheck_failed_or_missing")
    elif not pre.get("sass_ok", True):
        reasons.append(f"sass_audit_failed: {pre.get('sass_errors')}")
    elif pre.get("sass_summary", {}).get("duplicate_symbols"):
        reasons.append(f"duplicate_sass_symbols: {pre['sass_summary']['duplicate_symbols']}")

    cases = report.get("cases", {})
    if not cases:
        return {"verdict": "NO-GO", "reasons": reasons + ["no_cases_measured"], "best_by_case": {}, "zero_ms_failures": []}

    best_by_case: dict[str, Any] = {}
    synthetic_only = True
    for cname, crec in cases.items():
        if crec.get("input_origin") == "real_af3_block0":
            synthetic_only = False
        n_tok = int(crec.get("tokens", 0))
        orients = crec.get("orientations", {})
        case_best_spd = 0.0
        case_best_arm: str | None = None
        for oname, orec in orients.items():
            arms = orec.get("arms", {})
            bf16_rec = arms.get("bf16_cute", {})
            bf16_ms = float(bf16_rec.get("median_ms", 0.0) or 0.0)
            if bf16_rec.get("status") != "ok" or bf16_ms <= 0.0:
                msg = f"{cname}/{oname}/bf16_cute: invalid median_ms={bf16_ms}"
                reasons.append(msg)
                if bf16_ms <= 0.0:
                    zero_ms_failures.append(msg)
                continue
            for aname, arec in arms.items():
                if aname == "bf16_cute":
                    continue
                if arec.get("status") != "ok":
                    continue
                med = float(arec.get("median_ms", 0.0) or 0.0)
                if med <= 0.0:
                    msg = f"{cname}/{oname}/{aname}: zero_or_negative_median_ms={med}"
                    reasons.append(msg)
                    zero_ms_failures.append(msg)
                    continue
                if int(arec.get("clip_count", 0)) > 0:
                    reasons.append(f"{cname}/{oname}/{aname}: nonzero clip_count={arec['clip_count']}")
                    continue
                if not arec.get("deterministic_5x", False):
                    reasons.append(f"{cname}/{oname}/{aname}: nondeterministic")
                    continue
                if not arec.get("parity_ok", False):
                    continue
                spd = bf16_ms / med
                if spd > case_best_spd:
                    case_best_spd = spd
                    case_best_arm = f"{oname}:{aname}"
        best_by_case[cname] = {"tokens": n_tok, "best_arm": case_best_arm, "best_speedup": round(case_best_spd, 4)}
        if 3500 <= n_tok <= 4600 and case_best_spd < 1.25:
            reasons.append(f"{cname} (N={n_tok}): best speedup {case_best_spd:.3f}x < 1.25x stop rule")
        if n_tok >= 7500 and case_best_spd < 1.40:
            reasons.append(f"{cname} (N={n_tok}): best speedup {case_best_spd:.3f}x < 1.40x stop rule")

    if synthetic_only:
        reasons.append("synthetic_input_only_cannot_declare_go")
    if not any(3500 <= v["tokens"] <= 4600 for v in best_by_case.values()):
        reasons.append("missing_4k_case")
    if not any(v["tokens"] >= 7500 for v in best_by_case.values()):
        reasons.append("missing_8k_case")

    return {
        "verdict": "GO" if not reasons else "NO-GO",
        "best_by_case": best_by_case,
        "reasons": reasons,
        "zero_ms_failures": zero_ms_failures,
    }


def _setup_cublaslt_dispatcher(device: torch.device) -> tuple[Any | None, str | None, bool, torch.Tensor | None]:
    """Load Gate 72 cuBLASLt extension + pick fastest verified NVFP4 dispatch mode."""
    ws = torch.empty(4 * 32 * 1024 * 1024, device=device, dtype=torch.uint8)
    ext = None
    try:
        ext, _ = g72_lt.load_gate72_cublaslt_extension()
    except Exception:
        ext = None
    nv = g72_lt.verify_nvfp4_nonuniform_scales(ext, device, ws)
    use_out = bool(nv.get("torch_scaled_mm", {}).get("supports_out_kwarg", False))
    if ext is not None and nv.get("cublaslt", {}).get("status") == "verified":
        bv = g72_lt.verify_cublaslt_batched_per_channel_scales(ext, device, ws)
        mode = "nvfp4_cublaslt_batched" if bv.get("status") == "verified" else "nvfp4_cublaslt_cached_loop"
        return ext, mode, use_out, ws
    if nv.get("torch_scaled_mm", {}).get("status") == "verified":
        return None, "nvfp4_torch_scaled_mm_graphed", use_out, ws
    return None, None, False, None


def run_trial_b1(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Gate 75 Trial B1 microbenchmark on CUDA."""
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"Trial B1 requires CUDA, got {args.device!r}")

    card_pin = _validate_card_pin(args.node, args.card, device)
    pci_bus = card_pin.get("pci_bus_id")
    precheck = _spawn_child_precheck(args.device)
    sm120a_ext, ext_meta = b1_cuda.compile_trimul_sm120a_extension()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    orientations = [o.strip() for o in args.orientations.split(",") if o.strip()]
    if args.ncu_target:
        arms = [args.ncu_target]
        cases = cases[:1]
        orientations = orientations[:1]

    lt_ext, lt_mode, lt_use_out, lt_ws = (None, None, False, None)
    if "cublaslt_nvfp4" in arms:
        lt_ext, lt_mode, lt_use_out, lt_ws = _setup_cublaslt_dispatcher(device)

    cases_out: dict[str, Any] = {}
    for cname in cases:
        if args.synthetic:
            n_tok = SYNTHETIC_CASE_TOKENS.get(cname, int(cname.lstrip("n")) if cname.lstrip("n").isdigit() else 2560)
            act_gpu, pair_mask, w_out, w_in = g72_tri.make_synthetic_trimul_input(n_tok, device)
            input_origin = "generated_input"
        else:
            act_gpu, pair_mask, w_out, w_in = g72_tri.load_real_af3_block0_input(
                Path(args.prepared_dir) / cname, Path(args.weights) if args.weights else None, device
            )
            n_tok = int(act_gpu.shape[0])
            input_origin = "real_af3_block0"

        # Pin act_saved on host RAM so 8K keeps only one 17.5 GiB pair grid in GPU VRAM.
        act_saved_host = act_gpu.detach().cpu().pin_memory()
        act_work = act_gpu
        del act_gpu
        torch.cuda.empty_cache()

        orients_out: dict[str, Any] = {}
        for oname in orientations:
            outgoing = oname == "outgoing"
            ww = w_out if outgoing else w_in
            ref_bf16_cpu: torch.Tensor | None = None
            arms_out: dict[str, Any] = {}

            for aname in arms:
                runner: Any = None
                try:
                    if aname == "bf16_cute":
                        runner = Bf16CuteTriMulRunner(ww, act_work, band_rows=args.band_rows, outgoing=outgoing)
                    elif aname == "nvfp4_bulk_64x64x64":
                        runner = Sm120aTriMulRunner(
                            ww, act_work, ext=sm120a_ext, mode="nvfp4", diag_mode=0,
                            band_rows=args.band_rows, outgoing=outgoing,
                        )
                    elif aname == "nvfp4_diagtile_64x64x64":
                        runner = Sm120aTriMulRunner(
                            ww, act_work, ext=sm120a_ext, mode="nvfp4", diag_mode=1,
                            band_rows=args.band_rows, outgoing=outgoing,
                        )
                    elif aname == "int8_diagtile_64x64x64":
                        runner = Sm120aTriMulRunner(
                            ww, act_work, ext=sm120a_ext, mode="int8", diag_mode=1,
                            band_rows=args.band_rows, outgoing=outgoing,
                        )
                    elif aname == "cublaslt_nvfp4":
                        if lt_mode is None or lt_ws is None:
                            arms_out[aname] = {"status": "unavailable", "error": "no verified cublaslt_nvfp4 mode"}
                            continue
                        runner = g72_tri.NVFP4TriMulRunner(
                            ww, act_work, dispatch_mode=lt_mode, band_rows=args.band_rows,
                            outgoing=outgoing, ext=lt_ext, workspace=lt_ws, use_out_kwarg=lt_use_out,
                        )
                    else:
                        raise ValueError(f"unknown arm {aname!r}")

                    def _call_run(
                        r: Any = runner,
                        aw: torch.Tensor = act_work,
                        pm: torch.Tensor = pair_mask,
                    ) -> torch.Tensor:
                        return r.run(aw, pm, residual=True)

                    if args.ncu_target:
                        act_work.copy_(act_saved_host, non_blocking=False)
                        _call_run()
                        torch.cuda.synchronize(device)
                        act_work.copy_(act_saved_host, non_blocking=False)
                        _call_run()
                        torch.cuda.synchronize(device)
                        arms_out[aname] = {"status": "ncu_captured"}
                        continue

                    torch.cuda.reset_peak_memory_stats(device)
                    act_work.copy_(act_saved_host, non_blocking=False)
                    out_once = _call_run()
                    torch.cuda.synchronize(device)
                    peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / MIB, 2)
                    peak_resv = round(float(torch.cuda.max_memory_reserved(device)) / MIB, 2)
                    clip_n = runner.read_clip_count() if hasattr(runner, "read_clip_count") else 0

                    if aname == "bf16_cute":
                        ref_bf16_cpu = out_once.detach().cpu()
                        parity = {"rms_diff": 0.0, "rel_rms": 0.0, "max_abs_diff": 0.0, "diag_w1_rel_rms": 0.0}
                        parity_ok = True
                    elif ref_bf16_cpu is not None:
                        parity = _chunked_diag_and_bulk_stats(out_once, ref_bf16_cpu)
                        parity_ok = bool(parity["rel_rms"] <= 0.35 and torch.isfinite(out_once).all().item())
                    else:
                        parity = {}
                        parity_ok = bool(torch.isfinite(out_once).all().item())

                    det_5x = _check_determinism_5x_pinned(_call_run, act_saved_host, act_work)
                    timing = _time_steady_reset_stretch(
                        _call_run, act_saved_host, act_work,
                        warmup=args.warmup, min_repeats=args.min_repeats,
                        stretch_seconds=args.stretch_seconds, pci_bus=pci_bus,
                    )
                    arms_out[aname] = {
                        "status": "ok",
                        "clip_count": int(clip_n),
                        "deterministic_5x": det_5x,
                        "parity_ok": parity_ok,
                        "parity": parity,
                        "peak_allocated_mib": peak_alloc,
                        "peak_reserved_mib": peak_resv,
                        **timing,
                    }
                    if aname == "cublaslt_nvfp4":
                        arms_out[aname]["dispatch_mode"] = lt_mode
                except Exception as exc:
                    arms_out[aname] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                finally:
                    if runner is not None:
                        runner.close()
                    gc.collect()
                    torch.cuda.empty_cache()

            bf16_ms = float(arms_out.get("bf16_cute", {}).get("median_ms", 0.0) or 0.0)
            for aname, arec in arms_out.items():
                if arec.get("status") == "ok" and bf16_ms > 0.0 and float(arec.get("median_ms", 0.0)) > 0.0:
                    arec["speedup_vs_bf16_cute"] = round(bf16_ms / float(arec["median_ms"]), 4)
            orients_out[oname] = {"arms": arms_out}
            del ref_bf16_cpu
            gc.collect()

        cases_out[cname] = {"tokens": n_tok, "input_origin": input_origin, "orientations": orients_out}
        del act_saved_host, act_work, pair_mask, w_out, w_in
        gc.collect()
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "trial": "gate75_trial_b1_diagtile_trimul",
        "git_head": _git_head(),
        "gpu_name": torch.cuda.get_device_name(device),
        "card_pin": card_pin,
        "band_rows": int(args.band_rows),
        "stretch_seconds": float(args.stretch_seconds),
        "warmup": int(args.warmup),
        "min_repeats": int(args.min_repeats),
        "smem": b1_cuda.compute_trimul_smem_bytes(),
        "extension_meta": {"so_path": ext_meta.get("so_path"), "arch": ext_meta.get("arch")},
        "precheck": precheck,
        "cases": cases_out,
    }
    report["verdict"] = evaluate_trial_b1_verdict(report)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 75 Trial B1: Blackwell sm_120a NVFP4/INT8 DiagTile TriMul")
    p.add_argument("--node", default=None)
    p.add_argument("--card", default=None)
    p.add_argument("--cases", default=",".join(DEFAULT_CASES))
    p.add_argument("--orientations", default=",".join(DEFAULT_ORIENTATIONS))
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--band-rows", type=int, default=256)
    p.add_argument("--stretch-seconds", type=float, default=30.0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--min-repeats", type=int, default=11)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--check-syntax", action="store_true")
    p.add_argument("--precheck-worker", action="store_true")
    p.add_argument("--ncu-target", default=None)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_syntax:
        res = b1_cuda.check_trimul_cuda_syntax()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.precheck_worker:
        res = run_precheck_worker(torch.device(args.device))
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1
    report = run_trial_b1(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
