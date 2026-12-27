"""Comprehensive pytest suite for Gate 108 Stage 3 (P3a & P3b): Pure-CS Ring-Window TriMul & Spatial MSA.

Covers:
  1. Exact FP32 (``rel_rmse <= 1e-5``) and BF16 parity of ``orbit_trimul_ring_window`` (in-VRAM) and
     ``orbit_trimul_ring_window_ooc`` (OOC ``T_A = 1``) against BOTH dense ``triangle_multiplication``
     and ``gate103.orbit_trimul_fft_fast`` for BOTH ``outgoing=True`` and ``outgoing=False`` across
     non-symmetric ``M = 2, 3, 4``, smallest + non-aligned ``L`` (``L = 4, 13, 19``), and both
     ``fast_variance=True/False``.
  2. Exact OOC ``T_A = 1`` PCIe byte accounting (``9 * S_d / M`` default, ``11 * S_d / M`` with
     ``store_gate=True``, ``10 * S_d / M`` with ``store_gate=True, residual=False``, slabs ``<= 3 * S_d / M``),
     ``HostOrbitTable`` direct path, and ``active_pinned_bytes() == 0`` on both normal exit and mid-run
     exception.
  3. Exact FP32 parity of ``orbit_msa_attention_spatial`` against dense ``msa_attention`` for both
     ``pair_additive`` (with & without custom ``pair_mask``) and ``max_additive`` (copy-invariant &
     copy-asymmetric masks), including non-contiguous layouts and ``inplace=True/False``.
  4. **Zero-FFT proof test:** monkey-patches ``torch.fft.rfft``, ``torch.fft.irfft``,
     ``gate103._real_cyclic_dft_matrices``, ``gate103.orbit_trimul_fft_fast``,
     ``gate105.orbit_msa_attention_dft``, and ``gate105.orbit_outer_product_mean_dft`` to raise
     ``AssertionError``, then runs a full mini ``orbit_msa_stack`` + ``orbit_pairformer_stack`` (for
     both AF3 and Boltz-2 conventions!) with ``trimul_engine="ring_window"``, ``msa_engine="spatial"``,
     ``opm_mode="exact_per_copy"`` and asserts 0 FFT/Butterfly calls AND exact parity against dense
     ``trunk_gpu.msa_stack`` + ``trunk_gpu.pairformer_stack``.
  5. Gate 105 ``--pure-cs`` CLI, ``resolve_pure_cs_engines``, ``_resume_matches_g105`` non-collision,
     and ``patch_gate105_whole_trunk_runtime(..., pure_cs=True)`` wiring.
  6. Planted-fault negative control: wrong cyclic shift direction on ``M = 3`` MUST fail parity
     (``rel_rmse > 1e-1``).
  7. Probe CPU stages (``--stage check``, tiny ``--stage pcie_16k_m2``, host-RAM safety guard,
     dense ``16k`` 128 GiB estimate, backend refusal) and ``STAGE=check bash gate108_symstream_job.sh``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.accuracy import _gate108_ring_window as g108_ring
from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104
from benchmarks.accuracy import gate105_whole_trunk_bench as gate105
from benchmarks.accuracy import gate108_ring_window_probe as gate108_probe
from src.kernels.primitives import full_float32_matmul
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.models.af3 import OfficialParams, ParamScope
from src.models.af3 import evoformer as af3_evo
from src.models.af3 import fast_trunk as af3_fast_trunk
from src.models.af3 import trunk as af3_trunk
from src.models.boltz2 import trunk as boltz2_trunk
from src.ops import msa as msa_ops
from src.runtime.host_grid import HostSlabs, active_pinned_bytes
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from tests.helpers.boltz2_batch import SMALL_CONFIG, small_params

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_SCRIPT = REPO_ROOT / "benchmarks" / "accuracy" / "gate108_ring_window_probe.py"
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate108_symstream_job.sh"


# ------------------------------------------------------------------ Helpers


def _rel_rmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = got.float() - ref.float()
    ref_norm = max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))
    return float(torch.linalg.vector_norm(diff).item()) / ref_norm


def _make_trimul_case(
    m: int,
    unit_len: int,
    channels: int,
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 108,
) -> tuple[TriangleMultiplicationWeights, torch.Tensor, torch.Tensor, torch.Tensor, gate102.CyclicUnitLayout]:
    cpu = torch.device("cpu")
    w = gate108_probe._make_trimul_weights(channels, cpu, dtype=dtype, seed=seed)
    g = torch.Generator(device="cpu").manual_seed(seed + 17)
    # Intentionally non-symmetric Z_orb (Z_orb[h] != Z_orb[h]^T and Z_orb[1] != Z_orb[2]) so M >= 3 catches sign bugs!
    z_orb = (torch.randn((m, unit_len, unit_len, channels), generator=g, dtype=torch.float32) * 0.35).to(dtype=dtype)
    n_tot = m * unit_len
    u_idx = torch.arange(n_tot, dtype=torch.long).view(m, unit_len)
    layout = gate102.CyclicUnitLayout(
        m=m, unit_len=unit_len, unit_idx=u_idx,
        entity_copy_counts={0: m}, entity_lengths={0: unit_len},
    )
    z_dense = torch.zeros((n_tot, n_tot, channels), dtype=dtype)
    gate102.expand_orbit_to_pair(z_orb, z_dense, layout)
    pair_mask = torch.ones((n_tot, n_tot), dtype=dtype)
    return w, z_orb, z_dense, pair_mask, layout


def _make_orbit_layout(
    m: int,
    unit_len: int,
    *,
    pad_extra: int = 2,
    permute: bool = False,
    seed: int = 0,
) -> gate104.OrbitLayout:
    n_val = m * unit_len
    n_pad = n_val + pad_extra
    asym = torch.repeat_interleave(torch.arange(m, dtype=torch.long), unit_len)
    ent = torch.zeros(n_val, dtype=torch.long)
    sym = asym + 1
    valid_idx = torch.arange(n_val, dtype=torch.long)
    if permute:
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(n_val, generator=g)
        asym = asym[perm]
        ent = ent[perm]
        sym = sym[perm]
    layout = gate104.build_orbit_layout(
        asym, ent, sym, valid_idx, n_pad, device=torch.device("cpu"), use_cyclic_relsym=True,
    )
    assert layout is not None
    return layout


# ------------------------------------------------------------------ 1. TriMul Ring-Window FP32 & BF16 Parity


@pytest.mark.parametrize(
    ("m", "unit_len", "channels", "chunk", "row_band", "fast_variance"),
    [
        (2, 4, 16, 8, 2, True),      # smallest M=2, L=4, AF3 fast_variance
        (3, 13, 16, 6, 5, True),     # non-symmetric M=3, prime non-aligned L=13, non-divisible chunk/band
        (4, 19, 16, 8, 7, False),    # non-symmetric M=4, non-aligned L=19, Boltz-2/OF3 two-pass variance
    ],
)
@pytest.mark.parametrize("outgoing", [True, False])
def test_trimul_ring_window_and_ooc_fp32_exact_parity(
    m: int,
    unit_len: int,
    channels: int,
    chunk: int,
    row_band: int,
    fast_variance: bool,
    outgoing: bool,
) -> None:
    """In-VRAM and OOC T_A=1 Ring-Window TriMul match dense reference AND Group-DFT to rel_rmse <= 1e-5."""
    with full_float32_matmul():
        w, z_orb, z_dense, pair_mask, layout = _make_trimul_case(
            m, unit_len, channels, dtype=torch.float32, seed=1080 + 10 * m + unit_len,
        )
        ref_dense = z_dense + reference_triangle_multiplication(
            z_dense, pair_mask, w, outgoing=outgoing, fast_variance=fast_variance,
        )
        ref_orb = gate102.project_pair_to_orbit(ref_dense, layout)

        got_fft = gate103.orbit_trimul_fft_fast(
            w, z_orb.clone(), outgoing=outgoing, fast_variance=fast_variance,
            bmm_dtype=torch.float32, channel_chunk=chunk, backend="torch",
        )
        got_ring = g108_ring.orbit_trimul_ring_window(
            w, z_orb.clone(), outgoing=outgoing, fast_variance=fast_variance,
            bmm_dtype=torch.float32, channel_chunk=chunk, backend="torch",
        )
        got_ooc, tel = g108_ring.orbit_trimul_ring_window_ooc(
            w, z_orb.clone(), outgoing=outgoing, fast_variance=fast_variance,
            bmm_dtype=torch.float32, channel_chunk=chunk, row_band=row_band, backend="torch",
        )
        assert _rel_rmse(got_ring, ref_orb) <= 1e-5
        assert _rel_rmse(got_ring, got_fft) <= 1e-5
        assert _rel_rmse(got_ooc, ref_orb) <= 1e-5
        assert _rel_rmse(got_ooc, got_ring) <= 1e-6
        assert tel["t_a_sweeps"] == 1
        assert tel["active_pinned_bytes_after"] == 0
        assert active_pinned_bytes() == 0


@pytest.mark.parametrize(("m", "unit_len"), [(2, 4), (3, 13), (4, 19)])
@pytest.mark.parametrize("outgoing", [True, False])
def test_trimul_ring_window_and_ooc_bf16_parity(m: int, unit_len: int, outgoing: bool) -> None:
    """BF16 in-VRAM & OOC Ring-Window TriMul match dense BF16 and BF16 Group-DFT tightly across M=2,3,4."""
    w, z_orb, z_dense, pair_mask, layout = _make_trimul_case(
        m, unit_len, 16, dtype=torch.bfloat16, seed=2080 + 10 * m + unit_len,
    )
    ref_dense = z_dense + reference_triangle_multiplication(
        z_dense, pair_mask, w, outgoing=outgoing, fast_variance=True,
    )
    ref_orb = gate102.project_pair_to_orbit(ref_dense, layout)
    got_fft = gate103.orbit_trimul_fft_fast(
        w, z_orb.clone(), outgoing=outgoing, fast_variance=True,
        bmm_dtype=torch.bfloat16, channel_chunk=8, backend="torch",
    )
    got_ring = g108_ring.orbit_trimul_ring_window(
        w, z_orb.clone(), outgoing=outgoing, fast_variance=True,
        bmm_dtype=torch.bfloat16, channel_chunk=8, backend="torch",
    )
    got_ooc, tel = g108_ring.orbit_trimul_ring_window_ooc(
        w, z_orb.clone(), outgoing=outgoing, fast_variance=True,
        bmm_dtype=torch.bfloat16, channel_chunk=8, row_band=5, backend="torch",
    )
    assert _rel_rmse(got_ring, ref_orb) < 2e-2
    assert _rel_rmse(got_ring, got_fft) < 2e-2
    assert _rel_rmse(got_ooc, ref_orb) < 2e-2
    assert _rel_rmse(got_ooc, got_ring) < 2e-2
    assert tel["t_a_sweeps"] == 1
    assert active_pinned_bytes() == 0


# ------------------------------------------------------------------ 2. OOC PCIe Byte Accounting & Lifecycle Cleanup


@pytest.mark.parametrize(
    ("store_gate", "residual", "exp_slabs_mult", "exp_h2d_mult", "exp_d2h_mult", "exp_total_mult"),
    [
        (False, True, 2.0, 5.0, 4.0, 9.0),
        (True, True, 3.0, 6.0, 5.0, 11.0),
        (True, False, 3.0, 5.0, 5.0, 10.0),
    ],
)
def test_ooc_exact_pcie_byte_accounting_and_host_orbit_table(
    store_gate: bool,
    residual: bool,
    exp_slabs_mult: float,
    exp_h2d_mult: float,
    exp_d2h_mult: float,
    exp_total_mult: float,
) -> None:
    """Verify exact per-stage H2D/D2H byte counts, slab bound <= 3*S_d/M, and HostOrbitTable parity."""
    m, unit_len, channels = 3, 13, 16
    w, z_orb, _, _, _ = _make_trimul_case(m, unit_len, channels, dtype=torch.float32, seed=3081)
    unit_bytes = m * unit_len * unit_len * channels * 4

    out_tensor, tel = g108_ring.orbit_trimul_ring_window_ooc(
        w, z_orb.clone(), outgoing=True, fast_variance=True,
        channel_chunk=6, row_band=5, backend="torch", residual=residual, store_gate=store_gate,
    )
    assert tel["t_a_sweeps"] == 1
    assert tel["unit_bytes"] == unit_bytes
    assert tel["dense_s_d_bytes"] == m * unit_bytes
    assert tel["peak_slab_bytes"] == int(exp_slabs_mult * unit_bytes) <= 3 * unit_bytes
    assert tel["stage1_h2d_bytes"] == unit_bytes
    assert tel["stage1_d2h_bytes"] == int((3 if store_gate else 2) * unit_bytes)
    assert tel["stage2_h2d_bytes"] == 2 * unit_bytes
    assert tel["stage2_d2h_bytes"] == unit_bytes
    assert tel["stage3_d2h_bytes"] == unit_bytes
    assert tel["total_h2d_bytes"] == int(exp_h2d_mult * unit_bytes)
    assert tel["total_d2h_bytes"] == int(exp_d2h_mult * unit_bytes)
    assert tel["total_pcie_bytes"] == int(exp_total_mult * unit_bytes)
    assert tel["pcie_multiple_of_unit"] == exp_total_mult
    assert active_pinned_bytes() == 0

    # HostOrbitTable direct path matches tensor path bit-for-bit and closes cleanly.
    with g108_ring.HostOrbitTable(m, unit_len, channels, torch.float32, row_band=5, pin=False) as table:
        table.copy_from_tensor(z_orb)
        _, tel_tbl = g108_ring.orbit_trimul_ring_window_ooc(
            w, table, outgoing=True, fast_variance=True,
            channel_chunk=6, row_band=5, backend="torch", residual=residual, store_gate=store_gate, pin=False,
        )
        got_from_table = table.to_tensor()
        assert torch.equal(got_from_table, out_tensor)
        assert tel_tbl["total_pcie_bytes"] == tel["total_pcie_bytes"]
    assert table.closed
    assert active_pinned_bytes() == 0


def test_ooc_closes_all_host_slabs_on_midrun_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every HostSlabs buffer is closed and active_pinned_bytes() == 0 when an exception fires in Stage 2."""
    created_slabs: list[HostSlabs] = []
    orig_init = HostSlabs.__init__

    def _track_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created_slabs.append(self)

    def _boom_bmm(*_args, **_kwargs):
        raise RuntimeError("injected stage2 bmm fault")

    monkeypatch.setattr(HostSlabs, "__init__", _track_init)
    monkeypatch.setattr(torch, "bmm", _boom_bmm)

    w, z_orb, _, _, _ = _make_trimul_case(3, 5, 16, dtype=torch.float32, seed=3089)
    with pytest.raises(RuntimeError, match="injected stage2 bmm fault"):
        g108_ring.orbit_trimul_ring_window_ooc(
            w, z_orb.clone(), outgoing=True, fast_variance=True,
            channel_chunk=8, row_band=3, backend="torch", store_gate=True,
        )
    assert len(created_slabs) > 0
    assert all(sl.closed for sl in created_slabs)
    assert active_pinned_bytes() == 0


def test_ooc_bounded_staging_buffers_and_event_synchronization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stages 1, 2, and 3 reuse fixed staging buffers and synchronize copy events so VRAM cannot pile up."""
    orig_load = HostSlabs.load
    orig_store = HostSlabs.store

    pending_events: set[int] = set()
    inflight_storage_bytes: dict[int, int] = {}
    all_copy_storage_ptrs: set[int] = set()
    max_inflight_storages = 0
    max_inflight_bytes = 0
    sync_calls = 0
    next_id = [0]

    class _FakeEvent:
        def __init__(self, stream_key: tuple[int, str], storage_ptr: int, nbytes: int) -> None:
            self.eid = next_id[0]
            next_id[0] += 1
            self.stream_key = stream_key
            self.storage_ptr = storage_ptr
            self.nbytes = nbytes
            self.synced = False
            pending_events.add(self.eid)
            inflight_storage_bytes[storage_ptr] = max(inflight_storage_bytes.get(storage_ptr, 0), nbytes)

        def synchronize(self) -> None:
            nonlocal sync_calls
            if not self.synced:
                sync_calls += 1
                # Mirror CUDA FIFO stream semantics: syncing an event completes it and all earlier ops on that stream.
                for ev in created_events:
                    if ev.stream_key == self.stream_key and ev.eid <= self.eid and not ev.synced:
                        ev.synced = True
                        pending_events.discard(ev.eid)
                        if not any(other.storage_ptr == ev.storage_ptr and not other.synced for other in created_events):
                            inflight_storage_bytes.pop(ev.storage_ptr, None)

    created_events: list[_FakeEvent] = []

    def _record_copy(slab_obj: HostSlabs, direction: str, tensor: torch.Tensor) -> _FakeEvent:
        nonlocal max_inflight_storages, max_inflight_bytes
        sptr = int(tensor.untyped_storage().data_ptr())
        sbytes = int(tensor.untyped_storage().nbytes())
        all_copy_storage_ptrs.add(sptr)
        ev = _FakeEvent((id(slab_obj), direction), sptr, sbytes)
        created_events.append(ev)
        max_inflight_storages = max(max_inflight_storages, len(inflight_storage_bytes))
        max_inflight_bytes = max(max_inflight_bytes, sum(inflight_storage_bytes.values()))
        return ev

    def _wrapped_load(self, start: int, stop: int, out: torch.Tensor, **kwargs):
        orig_load(self, start, stop, out, **kwargs)
        return _record_copy(self, "load", out)

    def _wrapped_store(self, start: int, stop: int, slab: torch.Tensor, **kwargs):
        orig_store(self, start, stop, slab, **kwargs)
        return _record_copy(self, "store", slab)

    monkeypatch.setattr(HostSlabs, "load", _wrapped_load)
    monkeypatch.setattr(HostSlabs, "store", _wrapped_store)

    # 8 row bands (L=16, row_band=2) x 4 channel chunks (C=16, chunk=4) -> 32 band-chunks per operand.
    m, unit_len, channels, chunk, row_band = 2, 16, 16, 4, 2
    w, z_orb, _, _, _ = _make_trimul_case(m, unit_len, channels, dtype=torch.float32, seed=3091)
    ref = g108_ring.orbit_trimul_ring_window(
        w, z_orb.clone(), outgoing=True, fast_variance=True, channel_chunk=chunk, backend="torch",
    )
    got, tel = g108_ring.orbit_trimul_ring_window_ooc(
        w, z_orb.clone(), outgoing=True, fast_variance=True,
        channel_chunk=chunk, row_band=row_band, backend="torch",
    )
    assert _rel_rmse(got, ref) <= 1e-6
    assert tel["stage13_backend"] == "torch"
    # Every copy event must have been synchronized on host before return (0 deferred-free blocks!).
    assert len(pending_events) == 0
    assert sync_calls > 0
    # Fixed staging buffers only (Stage 1: 1 Z + 2 A + 2 B = 5; Stage 2: 1 io_stage; Stage 3: 2 Z + 1 o_sub = 3 -> <= 9).
    assert len(all_copy_storage_ptrs) <= 9
    # Max concurrent unsynchronized staging buffers <= 4 (2-slot A + 2-slot B D2H in Stage 1).
    assert max_inflight_storages <= 4
    # Max concurrent unsynchronized staging bytes strictly bounded by 1 Stage-2 chunk or 4 Stage-1 band slots.
    one_band_bytes = m * row_band * unit_len * channels * 4
    one_chunk_bytes = unit_len * chunk * m * unit_len * 4
    assert max_inflight_bytes <= max(4 * one_band_bytes, one_chunk_bytes)
    assert active_pinned_bytes() == 0


def test_ooc_preallocated_scratch_slabs_and_store_gate_backend_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-allocated HostRingScratchSlabs does zero allocation/close inside OOC call; store_gate refuses cute/triton."""
    m, unit_len, channels, chunk, row_band = 3, 7, 16, 8, 3
    w, z_orb, _, _, _ = _make_trimul_case(m, unit_len, channels, dtype=torch.float32, seed=3092)

    for gpu_backend in ("cute", "triton"):
        with pytest.raises(NotImplementedError, match="store_gate=True"):
            g108_ring.orbit_trimul_ring_window_ooc(
                w, z_orb.clone(), outgoing=True, fast_variance=True,
                channel_chunk=chunk, row_band=row_band, backend=gpu_backend, store_gate=True,
            )

    ref, _ = g108_ring.orbit_trimul_ring_window_ooc(
        w, z_orb.clone(), outgoing=True, fast_variance=True,
        channel_chunk=chunk, row_band=row_band, backend="torch",
    )
    with (
        g108_ring.HostOrbitTable(m, unit_len, channels, torch.float32, row_band=row_band, pin=False) as table,
        g108_ring.HostRingScratchSlabs(
            m, unit_len, channels, torch.float32, channel_chunk=chunk, row_band=row_band, store_gate=False, pin=False,
        ) as scratch,
    ):
        table.copy_from_tensor(z_orb)
        # Forbid any HostSlabs.__init__ inside orbit_trimul_ring_window_ooc when scratch_slabs is pre-allocated!
        monkeypatch.setattr(
            HostSlabs,
            "__init__",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected HostSlabs allocation inside OOC")),
        )
        _, tel = g108_ring.orbit_trimul_ring_window_ooc(
            w, table, outgoing=True, fast_variance=True,
            channel_chunk=chunk, row_band=row_band, backend="torch", pin=False, scratch_slabs=scratch,
        )
        assert not scratch.closed
        assert not table.closed
        assert tel["page_lock_s"] == 0.0
        assert torch.equal(table.to_tensor(), ref)
    assert scratch.closed and table.closed
    assert active_pinned_bytes() == 0


def test_summarize_gpu_telemetry_power_draw_w_and_na_handling() -> None:
    """_summarize_gpu_telemetry reads power_draw_w cleanly and ignores [N/A] without crashing."""
    samples = [
        {"sm_clock_mhz": "1755", "power_draw_w": "245.5", "throttle_reasons": "0x0000000000000000"},
        {"sm_clock_mhz": "[N/A]", "power_draw_w": "[N/A]", "throttle_reasons": "0x0000000000000000"},
        {"sm_clock_mhz": 1800, "power_draw_w": 250.0, "throttle_reasons": "0x0000000000000004"},
    ]
    summary = gate108_probe._summarize_gpu_telemetry(samples)
    assert summary["sample_count"] == 3
    assert summary["sm_clock_mhz_min"] == 1755.0
    assert summary["sm_clock_mhz_median"] == 1777.5
    assert summary["sm_clock_mhz_max"] == 1800.0
    assert summary["power_draw_w_median"] == 247.75
    assert summary["power_w_median"] == 247.75
    assert summary["throttle_reasons"] == ["0x0000000000000000", "0x0000000000000004"]

    na_only = gate108_probe._summarize_gpu_telemetry([{"sm_clock_mhz": "[N/A]", "power_draw_w": "[Not Supported]"}])
    assert na_only["sm_clock_mhz_median"] is None
    assert na_only["power_draw_w_median"] is None
    assert na_only["power_w_median"] is None


# ------------------------------------------------------------------ 3. Pure-Spatial MSAAttention Parity


@pytest.mark.parametrize("m", [2, 3, 4])
@pytest.mark.parametrize("permute", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_msa_attention_spatial_exact_parity_both_masks(m: int, permute: bool, inplace: bool) -> None:
    """orbit_msa_attention_spatial matches dense msa_attention for max_additive & pair_additive (zero DFT)."""
    with full_float32_matmul():
        cpu = torch.device("cpu")
        unit_len = 7
        n_val = m * unit_len
        n_pad = n_val + 2
        layout = _make_orbit_layout(m, unit_len, pad_extra=2, permute=permute, seed=4080 + m)
        w_attn, _ = gate105._make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=cpu, seed=4180 + m)
        g = torch.Generator(device="cpu").manual_seed(4280 + m)

        msa_act = torch.randn((8, n_pad, 16), generator=g, dtype=torch.float32) * 0.4
        msa_act[:, n_val:] = 0.0
        # Copy-asymmetric mask (column 1 masked across all rows on copy 0 only)
        msa_mask_asym = torch.ones((8, n_pad), dtype=torch.float32)
        msa_mask_asym[:, n_val:] = 0.0
        msa_mask_asym[:, int(layout.unit_idx[0, 1].item())] = 0.0
        # Copy-invariant mask (local token 2 masked across all copies)
        msa_mask_inv = torch.ones((8, n_pad), dtype=torch.float32)
        msa_mask_inv[:, n_val:] = 0.0
        for u in range(m):
            msa_mask_inv[:, int(layout.unit_idx[u, 2].item())] = 0.0

        z_orb = torch.randn((m, unit_len, unit_len, 16), generator=g, dtype=torch.float32) * 0.3
        z_dense = torch.zeros((n_pad, n_pad, 16), dtype=torch.float32)
        gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
        seq_m = torch.zeros(n_pad, dtype=torch.float32)
        seq_m[:n_val] = 1.0
        pair_mask = seq_m[:, None] * seq_m[None, :]
        policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=3)

        # (a) AF3 max_additive (both copy-invariant and copy-asymmetric masks)
        for msk in (msa_mask_inv, msa_mask_asym):
            ref_af3 = msa_ops.msa_attention(
                msa_act.clone(), msk, z_dense, w_attn,
                backend="torch",
                fast_variance=af3_fast_trunk.AF3_TRUNK_CONVENTIONS.msa_attention_fast_variance,
                mask_mode="max_additive",
                inplace=inplace,
            )
            tel: dict[str, Any] = {}
            got_af3 = g108_ring.orbit_msa_attention_spatial(
                w_attn, msa_act.clone(), msk, z_orb, layout,
                policy=policy, conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
                seq_chunk=4, q_band=3, inplace=inplace, telemetry=tel,
            )
            assert _rel_rmse(got_af3[:, :n_val], ref_af3[:, :n_val]) <= 1e-5
            assert tel["msa_attn_spatial_calls"] == 1

        # (b) Boltz-2 pair_additive (default unit_idx pair_mask AND explicit custom pair_mask)
        ref_b2 = msa_ops.msa_attention(
            msa_act.clone(), msa_mask_inv, z_dense, w_attn,
            backend="torch",
            fast_variance=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS.msa_attention_fast_variance,
            mask_mode="pair_additive",
            pair_mask=pair_mask,
            inplace=inplace,
        )
        got_b2 = g108_ring.orbit_msa_attention_spatial(
            w_attn, msa_act.clone(), msa_mask_inv, z_orb, layout,
            policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
            seq_chunk=4, q_band=3, inplace=inplace,
        )
        assert _rel_rmse(got_b2[:, :n_val], ref_b2[:, :n_val]) <= 1e-5

        custom_pm = pair_mask.clone()
        custom_pm[int(layout.unit_idx[0, 0].item()), int(layout.unit_idx[m - 1, 3].item())] = 0.0
        ref_b2_pm = msa_ops.msa_attention(
            msa_act.clone(), msa_mask_inv, z_dense, w_attn,
            backend="torch",
            fast_variance=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS.msa_attention_fast_variance,
            mask_mode="pair_additive",
            pair_mask=custom_pm,
            inplace=inplace,
        )
        got_b2_pm = g108_ring.orbit_msa_attention_spatial(
            w_attn, msa_act.clone(), msa_mask_inv, z_orb, layout,
            policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
            pair_mask=custom_pm, seq_chunk=4, q_band=3, inplace=inplace,
        )
        assert _rel_rmse(got_b2_pm[:, :n_val], ref_b2_pm[:, :n_val]) <= 1e-5


# ------------------------------------------------------------------ 4. Zero-FFT / Zero-Butterfly Proof Test


def _build_mini_af3_blocks(random_af3_params: OfficialParams):
    p = ParamScope(random_af3_params, af3_evo.EVOFORMER_SCOPE)
    msa_scope = p.full_scope(af3_evo.MSA_STACK_SUBSCOPE)
    msa_blocks = [
        af3_fast_trunk.msa_block(ParamScope(p.params, msa_scope, layer))
        for layer in af3_trunk._layers(p.params, msa_scope, 2)
    ]
    pf_scope = p.full_scope(af3_evo.PAIRFORMER_SUBSCOPE)
    pf_blocks = [
        af3_fast_trunk.pairformer_block(ParamScope(p.params, pf_scope, layer), single=True)
        for layer in af3_trunk._layers(p.params, pf_scope, 2)
    ]
    return msa_blocks, pf_blocks


def _build_mini_b2_blocks():
    params = small_params(seed=1085)
    msa_blocks = [
        boltz2_trunk.msa_block(params.scope(f"{boltz2_trunk.MSA_MODULE}.layers.{i}"))
        for i in range(SMALL_CONFIG.msa_blocks)
    ]
    pf_blocks = boltz2_trunk._blocks(params, boltz2_trunk.PAIRFORMER, SMALL_CONFIG.pairformer_blocks)
    return msa_blocks, pf_blocks


@pytest.mark.parametrize("model_name", ["af3", "boltz2"])
def test_zero_fft_zero_butterfly_full_msa_and_pairformer_stacks(
    model_name: str,
    random_af3_params: OfficialParams,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With FFT/DFT/Butterfly functions poisoned to raise AssertionError, pure-CS runs with 0 calls & exact parity."""

    def _forbid(name: str):
        def _boom(*_args, **_kwargs):
            raise AssertionError(f"forbidden FFT/Butterfly function called in pure-CS mode: {name}")
        return _boom

    monkeypatch.setattr(torch.fft, "rfft", _forbid("torch.fft.rfft"))
    monkeypatch.setattr(torch.fft, "irfft", _forbid("torch.fft.irfft"))
    monkeypatch.setattr(gate103, "_real_cyclic_dft_matrices", _forbid("gate103._real_cyclic_dft_matrices"))
    monkeypatch.setattr(gate103, "orbit_trimul_fft_fast", _forbid("gate103.orbit_trimul_fft_fast"))
    monkeypatch.setattr(gate105, "orbit_msa_attention_dft", _forbid("gate105.orbit_msa_attention_dft"))
    monkeypatch.setattr(gate105, "orbit_outer_product_mean_dft", _forbid("gate105.orbit_outer_product_mean_dft"))

    with full_float32_matmul():
        m, unit_len = 3, 5
        n_val = m * unit_len
        n_pad = n_val
        layout = _make_orbit_layout(m, unit_len, pad_extra=0)
        policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)

        if model_name == "af3":
            msa_blocks, pf_blocks = _build_mini_af3_blocks(random_af3_params)
            conv = af3_fast_trunk.AF3_TRUNK_CONVENTIONS
            cm = int(msa_blocks[0].msa_attention.norm_scale.shape[0])
            cz = int(msa_blocks[0].pair.triangle_multiplication_outgoing.ln_scale.shape[0])
            cs = int(pf_blocks[0].single_attention.norm_scale.shape[0])
        else:
            msa_blocks, pf_blocks = _build_mini_b2_blocks()
            conv = boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS
            cm = int(msa_blocks[0].msa_attention.norm_scale.shape[0])
            cz = int(msa_blocks[0].pair.triangle_multiplication_outgoing.ln_scale.shape[0])
            cs = int(pf_blocks[0].single_attention.norm_scale.shape[0])

        g = torch.Generator(device="cpu").manual_seed(5080 + (1 if model_name == "af3" else 2))
        s_rows = 6
        # Symmetric 1D MSA across copies so dense MSA stack preserves cyclic orbit symmetry cleanly for exact check!
        msa_unit = torch.randn((s_rows, unit_len, cm), generator=g, dtype=torch.float32) * 0.25
        msa_act = msa_unit.repeat(1, m, 1).contiguous()
        msa_mask = torch.ones((s_rows, n_pad), dtype=torch.float32)
        z_orb = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.25
        s_orb = torch.randn((unit_len, cs), generator=g, dtype=torch.float32) * 0.25

        z_dense = torch.zeros((n_pad, n_pad, cz), dtype=torch.float32)
        gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
        s_dense = torch.zeros((n_pad, cs), dtype=torch.float32)
        gate102.expand_orbit_to_single(s_orb, s_dense, layout.as_cyclic_layout())
        seq_mask = torch.ones(n_pad, dtype=torch.float32)
        pair_mask = torch.ones((n_pad, n_pad), dtype=torch.float32)

        # Reference dense MSA stack + dense Pairformer stack
        ref_msa, ref_z = trunk_gpu.msa_stack(
            msa_blocks, msa_act.clone(), z_dense.clone(), msa_mask, pair_mask,
            policy=policy, conventions=conv,
        )
        ref_z_pf, ref_s_pf = trunk_gpu.pairformer_stack(
            pf_blocks, ref_z.clone(), s_dense.clone(), pair_mask, seq_mask,
            policy=policy, conventions=conv,
        )
        ref_z_orb = gate104.project_pair_to_orbit_layout(ref_z_pf, layout, torch.device("cpu"), dtype=torch.float32)
        ref_s_orb = gate102.project_single_to_orbit(ref_s_pf, layout.as_cyclic_layout())

        # Pure-CS Orbit MSA stack + Orbit Pairformer stack (ZERO FFT/Butterfly calls allowed!)
        tel: dict[str, Any] = {}
        got_msa, got_z_msa = gate105.orbit_msa_stack(
            msa_blocks, msa_act.clone(), z_orb.clone(), msa_mask, layout,
            policy=policy, conventions=conv, bmm_dtype=torch.float32, channel_chunk=8,
            opm_mode="exact_per_copy", trimul_engine="ring_window", msa_engine="spatial",
            telemetry=tel,
        )
        got_z_pf, got_s_pf = gate105.orbit_pairformer_stack(
            pf_blocks, got_z_msa, s_orb.clone(),
            policy=policy, conventions=conv, bmm_dtype=torch.float32, channel_chunk=8,
            trimul_engine="ring_window",
        )
        assert got_s_pf is not None
        assert tel["msa_attn_spatial_calls"] >= 1
        assert tel["opm_exact_fallbacks"] == len(msa_blocks)
        assert _rel_rmse(got_msa, ref_msa) <= 1e-4
        assert _rel_rmse(got_z_pf, ref_z_orb) <= 1e-4
        assert _rel_rmse(got_s_pf, ref_s_orb) <= 1e-4


# ------------------------------------------------------------------ 5. Gate 105 --pure-cs Wiring & Resume Isolation


def test_gate105_pure_cs_cli_resolution_and_resume_isolation(tmp_path: Path) -> None:
    """--pure-cs forces ring_window/spatial/exact_per_copy and never collides with fft runs on --resume."""
    # Defaults preserve 100% backward compatibility
    ns_default = gate105.parse_args(["--stage", "check"])
    assert ns_default.trimul_engine == "fft"
    assert ns_default.msa_engine == "dft"
    assert ns_default.pure_cs is False
    assert gate105.resolve_pure_cs_engines(
        ns_default.trimul_engine, ns_default.msa_engine, ns_default.opm_mode, pure_cs=ns_default.pure_cs,
    ) == ("fft", "dft", "auto", False)

    # --pure-cs forces all three engines even if defaults were fft/dft/auto
    ns_pure = gate105.parse_args(["--stage", "check", "--pure-cs"])
    assert ns_pure.pure_cs is True
    assert gate105.resolve_pure_cs_engines(
        ns_pure.trimul_engine, ns_pure.msa_engine, ns_pure.opm_mode, pure_cs=ns_pure.pure_cs,
    ) == ("ring_window", "spatial", "exact_per_copy", True)

    # patch_gate105_whole_trunk_runtime records resolved engines in state
    layout = _make_orbit_layout(2, 4, pad_extra=0)
    with gate105.patch_gate105_whole_trunk_runtime(
        "af3", layout=layout, l_orb_dtype=torch.bfloat16, pure_cs=True,
    ) as st:
        assert st["trimul_engine"] == "ring_window"
        assert st["msa_engine"] == "spatial"
        assert st["opm_mode"] == "exact_per_copy"
        assert st["pure_cs"] is True

    # Resume isolation: legacy FFT record matches default FFT, NEVER matches pure-CS!
    st_path = tmp_path / "status.json"
    rec_path = tmp_path / "record.json"
    st_path.write_text(json.dumps({"status": "fit", "arm": "stage2_whole_trunk_cyclic"}), encoding="utf-8")
    legacy_rec = {
        "status": "fit",
        "gate105_arm": "stage2_whole_trunk_cyclic",
        "seed": 1,
        "samples": 5,
        "steps": 200,
        "recycles": 10,
        "bmm_dtype": "bfloat16",
        "l_orb_dtype": "bfloat16",
        "opm_mode": "auto",
        "atom_layout": "padded",
        "l_orb_backend": "cute",
        "backend": "cute",
        "structures": {"structure_root": "/tmp/s"},
    }
    rec_path.write_text(json.dumps(legacy_rec), encoding="utf-8")
    common = dict(
        arm_name="stage2_whole_trunk_cyclic", seed=1, samples=5, steps=200, recycles=10,
        bmm_dtype_label="bfloat16", l_orb_dtype_label="bfloat16", atom_layout="padded",
        l_orb_backend="cute", backend="cute",
    )
    assert gate105._resume_matches_g105(
        st_path, rec_path, opm_mode="auto", trimul_engine="fft", msa_engine="dft", pure_cs=False, **common,
    ) is True
    assert gate105._resume_matches_g105(
        st_path, rec_path, opm_mode="exact_per_copy", trimul_engine="ring_window",
        msa_engine="spatial", pure_cs=True, **common,
    ) is False

    # Pure-CS record matches pure-CS, NEVER matches FFT!
    pure_rec = {
        **legacy_rec,
        "opm_mode": "exact_per_copy",
        "trimul_engine": "ring_window",
        "msa_engine": "spatial",
        "pure_cs": True,
    }
    rec_path.write_text(json.dumps(pure_rec), encoding="utf-8")
    assert gate105._resume_matches_g105(
        st_path, rec_path, opm_mode="exact_per_copy", trimul_engine="ring_window",
        msa_engine="spatial", pure_cs=True, **common,
    ) is True
    assert gate105._resume_matches_g105(
        st_path, rec_path, opm_mode="exact_per_copy", trimul_engine="fft",
        msa_engine="dft", pure_cs=False, **common,
    ) is False


# ------------------------------------------------------------------ 6. Planted-Fault Negative Control


@pytest.mark.parametrize("outgoing", [True, False])
def test_planted_wrong_cyclic_shift_direction_on_m3_fails_parity(outgoing: bool) -> None:
    """Wrong cyclic shift direction (t + r) % M instead of (t - r) % M on M=3 MUST fail with rel_rmse > 1e-1."""
    g = torch.Generator(device="cpu").manual_seed(6081)
    ac = torch.randn((8, 3, 7, 7), generator=g, dtype=torch.float32)
    bc = torch.randn((8, 3, 7, 7), generator=g, dtype=torch.float32)
    good = g108_ring.contract_orbit_chunk_ring_window(
        ac, bc, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32,
    )
    bad = gate108_probe._planted_wrong_sign_ring_chunk(ac, bc, outgoing=outgoing)
    assert _rel_rmse(bad, good) > 1e-1


# ------------------------------------------------------------------ 7. Probe Stages, Host RAM Guard & Slurm Wrapper


def test_probe_dense_16k_host_ram_calculation_and_tiny_pcie_stage_cpu(tmp_path: Path) -> None:
    """Verify exact 128 GiB dense 16k host-RAM estimate, backend refusal, and tiny CPU pcie_16k_m2 execution."""
    est = gate108_probe.estimate_dense_ooc_host_gib(16384, 128, torch.bfloat16)
    assert est["s_d_gib"] == 64.0
    assert est["host_grid_gib"] == 64.0
    assert est["host_slabs_gib"] == 64.0
    assert est["total_pinned_host_gib"] == 128.0

    # GPU-only backends must fail loudly on CPU (never silently fall back).
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        g108_ring._validate_backend("cute", torch.device("cpu"))

    # Tiny CPU pcie_16k_m2 smoke writes valid JSON + MD and leaves 0 pinned bytes.
    rc = gate108_probe.main([
        "--stage", "pcie_16k_m2",
        "--n-tokens", "16",
        "--m-copies", "2",
        "--channels", "16",
        "--channel-chunk", "8",
        "--row-band", "4",
        "--dtype", "fp32",
        "--bmm-dtype", "fp32",
        "--backend", "torch",
        "--device", "cpu",
        "--dense-slab-tokens", "8",
        "--out", str(tmp_path),
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "gate108_pcie_16k_m2.json").read_text(encoding="utf-8"))
    assert doc["status"] == "PASS"
    assert doc["ring_window_ooc"]["t_a_sweeps"] == 1
    assert doc["ring_window_ooc"]["pcie_multiple_of_unit"] == 9.0
    assert doc["ring_window_ooc"]["active_pinned_bytes_after"] == 0
    assert doc["ring_page_lock_s"] == doc["ring_window_ooc"]["page_lock_s"]
    assert doc["dense_ooc"]["status"] == "fit"
    assert doc["dense_page_lock_s"] == doc["dense_ooc"]["page_lock_s"]
    assert (tmp_path / "gate108_pcie_16k_m2.md").is_file()
    assert active_pinned_bytes() == 0


def test_probe_host_ram_guard_and_ab_trimul_alternating_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-RAM guard skips dense safely when below budget; ab_trimul_gpu runs alternating rounds & writes JSON/MD."""
    monkeypatch.setattr(
        gate108_probe,
        "detect_host_ram_budget_gib",
        lambda: {"effective_gib": 0.000001, "source": "synthetic_tight_cgroup", "candidates": {}},
    )
    out_guard = tmp_path / "guard"
    rc = gate108_probe.main([
        "--stage", "pcie_16k_m2",
        "--n-tokens", "16",
        "--m-copies", "2",
        "--channels", "16",
        "--channel-chunk", "8",
        "--row-band", "4",
        "--dtype", "fp32",
        "--bmm-dtype", "fp32",
        "--backend", "torch",
        "--device", "cpu",
        "--out", str(out_guard),
    ])
    assert rc == 0
    doc_g = json.loads((out_guard / "gate108_pcie_16k_m2.json").read_text(encoding="utf-8"))
    assert doc_g["dense_ooc"]["status"] == "skipped"
    assert "host_ram_guard" in doc_g["dense_ooc"]["skip_reason"]
    assert active_pinned_bytes() == 0

    monkeypatch.setattr(
        gate108_probe,
        "AB_SHAPE_SPECS",
        {"tiny_m3": {"n_tokens": 18, "m_copies": 3, "unit_len": 6, "channels": 16}},
    )
    out_ab = tmp_path / "ab"
    rc_ab = gate108_probe.main([
        "--stage", "ab_trimul_gpu",
        "--shapes", "tiny_m3",
        "--directions", "outgoing+incoming",
        "--backend", "torch",
        "--dtype", "fp32",
        "--bmm-dtype", "fp32",
        "--channel-chunk", "8",
        "--warmup", "1",
        "--repeats", "3",
        "--device", "cpu",
        "--out", str(out_ab),
    ])
    assert rc_ab == 0
    doc_ab = json.loads((out_ab / "gate108_ab_trimul_gpu.json").read_text(encoding="utf-8"))
    assert doc_ab["status"] == "PASS"
    assert len(doc_ab["rows"]) == 2
    for row in doc_ab["rows"]:
        assert row["parity"]["rel_rmse"] <= 1e-5
        assert row["resolved_order"] == ["fft", "ring_window", "ring_window", "fft", "fft", "ring_window"]
        assert row["timing_fft"]["repeats"] == 3
        assert row["timing_ring_window"]["repeats"] == 3
    assert (out_ab / "gate108_ab_trimul_gpu.md").is_file()


def test_probe_check_cli_and_slurm_wrapper_check_stage_exit_zero(tmp_path: Path) -> None:
    """Both gate108_ring_window_probe.py --stage check and STAGE=check bash gate108_symstream_job.sh exit 0."""
    p_probe = subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), "--stage", "check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_probe.returncode == 0, f"probe --stage check failed:\n{p_probe.stdout}\n{p_probe.stderr}"
    payload = json.loads(p_probe.stdout)
    assert payload["status"] == "PASS"
    assert payload["active_pinned_bytes_after"] == 0

    p_syntax = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert p_syntax.returncode == 0, f"bash -n failed:\n{p_syntax.stderr}"

    env = dict(os.environ)
    env["STAGE"] = "check"
    env["PY"] = sys.executable
    env["SF_DATA"] = str(tmp_path / "sf_data")
    env["OUT_DIR"] = str(tmp_path / "out_check")
    p_job = subprocess.run(
        ["bash", str(JOB_SCRIPT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_job.returncode == 0, f"STAGE=check wrapper failed:\n{p_job.stdout}\n{p_job.stderr}"
    assert "done gate108: dry-run check exit 0" in p_job.stdout
