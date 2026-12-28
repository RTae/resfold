"""CPU unit tests for Gate 107 VirtualPair falsification probe, planner, and evaluators."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as g102
from benchmarks.accuracy import gate103_symfold_e2e_bench as g103
from benchmarks.accuracy import gate107_virtualpair_probe as g107
from benchmarks.kernels import gate107_sm120_prebutterfly_trimul_bench as g107_sm120
from src.kernels.packed_bias_attention import pack_int4_bias, unpack_int4_bias
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.ops.weights import TriangleAttentionWeights, TriangleMultiplicationWeights
from src.runtime.policy import FastPolicy


def _make_spiked_operands(
    *,
    cc: int,
    m: int,
    unit_len: int,
    band_w: int,
    spike_scale: float = 40.0,
    seed: int = 1070,
    valid_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((cc, m, unit_len, unit_len), generator=gen, dtype=torch.float32)
    b = torch.randn((cc, m, unit_len, unit_len), generator=gen, dtype=torch.float32)
    idx = torch.arange(unit_len)
    band = (idx[:, None] - idx[None, :]).abs() <= band_w
    if m > 1:
        a[:, 1:] = a[:, 1:] * 0.3
        b[:, 1:] = b[:, 1:] * 0.3
    a[:, 0] = torch.where(band, a[:, 0] * spike_scale, a[:, 0])
    b[:, 0] = torch.where(band, b[:, 0] * spike_scale, b[:, 0])

    valid_mask = None
    if valid_len is not None:
        valid_mask = torch.zeros((unit_len,), dtype=torch.bool)
        valid_mask[:valid_len] = True
    return a, b, valid_mask


def _make_trimul_weights(c: int = 16, seed: int = 1071) -> TriangleMultiplicationWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, dtype=torch.float32),
        ln_offset=torch.zeros(c, dtype=torch.float32),
        w_gate=torch.randn((c, 2 * c), generator=gen, dtype=torch.float32) * 0.25,
        w_projection=torch.randn((c, 2 * c), generator=gen, dtype=torch.float32) * 0.25,
        center_scale=torch.ones(c, dtype=torch.float32),
        center_offset=torch.zeros(c, dtype=torch.float32),
        w_output=torch.randn((c, c), generator=gen, dtype=torch.float32) * 0.25,
        w_gating=torch.randn((c, c), generator=gen, dtype=torch.float32) * 0.25,
    )


def _make_triattn_weights(c: int = 32, heads: int = 4, dim: int = 16, seed: int = 1072) -> TriangleAttentionWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hd = heads * dim
    return TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, heads), generator=gen) * 0.2).to(torch.bfloat16),
        q=(torch.randn((c, hd), generator=gen) * 0.2).to(torch.bfloat16),
        k=(torch.randn((c, hd), generator=gen) * 0.2).to(torch.bfloat16),
        v=(torch.randn((c, hd), generator=gen) * 0.2).to(torch.bfloat16),
        gate=(torch.randn((c, hd), generator=gen) * 0.2).to(torch.bfloat16),
        output=(torch.randn((hd, c), generator=gen) * 0.2).to(torch.bfloat16),
        num_heads=heads,
    )


@pytest.mark.parametrize("m", [2, 5, 12])
@pytest.mark.parametrize("outgoing", [True, False])
def test_pre_butterfly_fp32_parity_and_masked_padding(m: int, outgoing: bool) -> None:
    cc, unit_len, valid_len, band_w = 4, 29, 23, 4  # tail non-multiple of 16 with masked padding
    a_raw, b_raw, valid_1d = _make_spiked_operands(
        cc=cc, m=m, unit_len=unit_len, band_w=band_w, spike_scale=40.0, seed=1070 + m, valid_len=valid_len,
    )
    assert valid_1d is not None
    # Inject large non-zero garbage in masked padding to verify masked entries stay strictly zeroed.
    a_noisy = a_raw.clone()
    b_noisy = b_raw.clone()
    a_noisy[:, :, valid_len:, :] = 999.0
    a_noisy[:, :, :, valid_len:] = -777.0
    b_noisy[:, :, valid_len:, :] = -888.0
    b_noisy[:, :, :, valid_len:] = 555.0

    # Verify split_h0_covalent_band does not mutate caller tensors and preserves exact sum on valid pairs.
    a_snap = a_noisy.clone()
    a_bulk, d_a = g107.split_h0_covalent_band(a_noisy, band_w=band_w, valid_mask=valid_1d)
    assert torch.equal(a_noisy, a_snap)
    valid2d = valid_1d[:, None] & valid_1d[None, :]
    assert torch.equal(a_bulk[:, 0] + d_a, torch.where(valid2d, a_noisy[:, 0], 0.0))
    assert float(a_bulk[:, :, valid_len:, :].abs().max().item()) == 0.0
    assert float(d_a[:, valid_len:, :].abs().max().item()) == 0.0

    a_clean = torch.where(valid2d, a_raw, 0.0)
    b_clean = torch.where(valid2d, b_raw, 0.0)
    ref = g103._contract_orbit_chunk_real(
        a_clean, b_clean, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32,
    )
    got = g107.pre_butterfly_covalent_split_trimul(
        a_noisy, b_noisy, outgoing=outgoing, mode="fp32_ref", band_w=band_w,
        out_dtype=torch.float32, valid_mask=valid_1d,
    )
    # Also verify mode="bf16_ref" with explicit gemm_dtype=torch.float32 matches identically.
    got_alt = g107.pre_butterfly_covalent_split_trimul(
        a_noisy, b_noisy, outgoing=outgoing, mode="bf16_ref", band_w=band_w,
        gemm_dtype=torch.float32, out_dtype=torch.float32, valid_mask=valid_1d,
    )
    rel_err = float((got - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
    rel_err_alt = float((got_alt - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
    assert rel_err <= 1e-5
    assert rel_err_alt <= 1e-5
    # Masked padding positions must remain strictly zero.
    assert float(got[:, :, valid_len:, :].abs().max().item()) == 0.0
    assert float(got[:, :, :, valid_len:].abs().max().item()) == 0.0


@pytest.mark.parametrize("m", [2, 5, 12])
@pytest.mark.parametrize("outgoing", [True, False])
def test_peak_collapse_and_pre_butterfly_beats_naive_nvfp4(m: int, outgoing: bool) -> None:
    cc, unit_len, band_w = 4, 32, 4
    a, b, _ = _make_spiked_operands(cc=cc, m=m, unit_len=unit_len, band_w=band_w, spike_scale=40.0, seed=2070 + m)
    pk = g107.measure_mode_peak_collapse(a, band_w=band_w)
    assert pk["peak_drop_ratio"] >= 20.0
    assert pk["coupled_modes_min_drop"] >= 20.0
    assert pk["freq_band_min_drop"] >= 20.0

    ref = g103._contract_orbit_chunk_real(a, b, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32)
    ref_norm = max(float(ref.norm().item()), 1e-12)

    o_naive = g107.pre_butterfly_covalent_split_trimul(a, b, outgoing=outgoing, mode="naive_freq_nvfp4", band_w=band_w)
    o_allk = g107.pre_butterfly_covalent_split_trimul(a, b, outgoing=outgoing, mode="all_k", band_w=band_w)
    o_dc = g107.pre_butterfly_covalent_split_trimul(a, b, outgoing=outgoing, mode="dc_bf16", band_w=band_w)

    rmse_naive = float((o_naive - ref).norm().item() / ref_norm)
    rmse_allk = float((o_allk - ref).norm().item() / ref_norm)
    rmse_dc = float((o_dc - ref).norm().item() / ref_norm)

    assert rmse_allk < rmse_naive
    assert rmse_dc < rmse_naive
    assert rmse_dc <= rmse_allk * 1.05


def test_deliberate_broken_epilogue_positive_control_fails_a1_gate() -> None:
    """Dropping d_a @ d_b^T or swapping -h -> +h MUST be caught and rejected by evaluate_a1_gate."""
    cc, m, unit_len, band_w = 4, 5, 32, 4
    a, b, _ = _make_spiked_operands(cc=cc, m=m, unit_len=unit_len, band_w=band_w, spike_scale=40.0, seed=3070)
    a_bulk, d_a = g107.split_h0_covalent_band(a, band_w=band_w)
    b_bulk, d_b = g107.split_h0_covalent_band(b, band_w=band_w)

    ref_out = g103._contract_orbit_chunk_real(a, b, outgoing=True, gemm_dt=torch.float32, out_dt=torch.float32)
    ref_norm = float(ref_out.norm().item())
    bulk_out = g103._contract_orbit_chunk_real(a_bulk, b_bulk, outgoing=True, gemm_dt=torch.float32, out_dt=torch.float32)
    exact_epi = g107.spatial_covalent_epilogue(a_bulk, b_bulk, d_a, d_b, "outgoing", out_dtype=torch.float32)

    # 1) Exact epilogue produces a passing Check A1 row.
    exact_rel = float((bulk_out + exact_epi - ref_out).norm().item() / ref_norm)
    assert exact_rel <= 1e-5
    good_row = {
        "model": "af3",
        "case": "8k_8vb4",
        "m_copies": m,
        "fp32_epilogue_rel_rmse": exact_rel,
        "bf16_ref_rel_rmse": 0.0040,
        "peak_drop_ratio": 36.5,
        "naive_freq_nvfp4": {"rel_rmse": 0.0850, "cos": 0.960},
        "all_k": {"rel_rmse": 0.0090, "cos": 0.9985},
        "dc_bf16": {"rel_rmse": 0.0065, "cos": 0.9992},
    }
    ok_res = g107.evaluate_a1_gate([good_row])
    assert ok_res["pass"] is True
    assert ok_res["unlock_a2_and_b"] is True
    # 0.0090 > 1.15 * 0.0065 = 0.007475 -> deterministic selection picks dc_bf16!
    assert ok_res["selected_mode_policy"] == "dc_bf16"
    assert ok_res["margin_origin"] == "gate107_a1_l1_l2_calibrated_against_bf16_floor"

    # 2) Broken epilogue #1: drop delta_{h,0} d_a @ d_b^T term -> MUST FAIL evaluate_a1_gate!
    broken_no_diag = exact_epi.clone()
    broken_no_diag[:, 0].sub_(torch.bmm(d_a, d_b.transpose(1, 2)))
    rel_no_diag = float((bulk_out + broken_no_diag - ref_out).norm().item() / ref_norm)
    assert rel_no_diag > 0.1
    bad_res_1 = g107.evaluate_a1_gate([{**good_row, "fp32_epilogue_rel_rmse": rel_no_diag}])
    assert bad_res_1["pass"] is False
    assert bad_res_1["verdict"] == "STOP_FAIL"
    assert bad_res_1["unlock_a2_and_b"] is False
    assert bad_res_1["selected_mode_policy"] is None

    # 3) Broken epilogue #2: swap -h -> +h sign on b_bulk[h] for M=5 -> MUST FAIL evaluate_a1_gate!
    broken_wrong_sign = torch.empty_like(exact_epi)
    for h in range(m):
        term = torch.bmm(d_a, b_bulk[:, h].transpose(1, 2)) + torch.bmm(a_bulk[:, h], d_b.transpose(1, 2))
        if h == 0:
            term = term + torch.bmm(d_a, d_b.transpose(1, 2))
        broken_wrong_sign[:, h] = term
    rel_wrong_sign = float((bulk_out + broken_wrong_sign - ref_out).norm().item() / ref_norm)
    assert rel_wrong_sign > 1e-2
    bad_res_2 = g107.evaluate_a1_gate([{**good_row, "fp32_epilogue_rel_rmse": rel_wrong_sign}])
    assert bad_res_2["pass"] is False
    assert bad_res_2["verdict"] == "STOP_FAIL"

    # 4) Mode selection picks all_k when within 1.15x of dc_bf16 on all cases, and stops on peak < 20x or cos < 0.99.
    close_row = {**good_row, "all_k": {"rel_rmse": 0.0070, "cos": 0.9990}}
    assert g107.evaluate_a1_gate([close_row])["selected_mode_policy"] == "all_k"
    assert g107.evaluate_a1_gate([{**good_row, "peak_drop_ratio": 15.0}])["pass"] is False
    assert g107.evaluate_a1_gate([{
        **good_row,
        "all_k": {"rel_rmse": 0.009, "cos": 0.985},
        "dc_bf16": {"rel_rmse": 0.009, "cos": 0.988},
    }])["pass"] is False


@pytest.mark.parametrize("transpose", [False, True])
def test_orbit_triattn_fp8_cpu_parity_and_strict_cuda_guard(transpose: bool) -> None:
    gen = torch.Generator(device="cpu").manual_seed(4070 + int(transpose))
    m, unit_len, c = 3, 12, 32
    w = _make_triattn_weights(c=c, heads=4, dim=16)
    z0 = (torch.randn((m, unit_len, unit_len, c), generator=gen) * 0.4).to(torch.bfloat16)

    pol_cpu = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8)
    z_ref = g102.orbit_triattn(w, z0.clone(), transpose=transpose, policy=pol_cpu, conventions=AF3_TRUNK_CONVENTIONS)
    z_fp8 = g107.orbit_triattn_fp8(w, z0.clone(), transpose=transpose, policy=pol_cpu, conventions=AF3_TRUNK_CONVENTIONS)

    rel = float((z_fp8.float() - z_ref.float()).norm().item() / max(float(z_ref.float().norm().item()), 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(z_fp8.float().flatten(), z_ref.float().flatten(), dim=0).item())
    assert rel < 0.08
    assert cos > 0.995

    # Requesting CUDA/CuTe/Triton FP8 on a CPU tensor MUST fail clearly (never fall back silently).
    pol_cute = FastPolicy(backend="cute", dtype=torch.bfloat16, band_rows=8)
    with pytest.raises(RuntimeError, match="CUDA"):
        g107.orbit_triattn_fp8(w, z0.clone(), transpose=transpose, policy=pol_cute, conventions=AF3_TRUNK_CONVENTIONS)
    pol_triton = FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=8)
    with pytest.raises(RuntimeError, match="CUDA"):
        g107.orbit_triattn_fp8(w, z0.clone(), transpose=transpose, policy=pol_triton, conventions=AF3_TRUNK_CONVENTIONS)


def test_quantize_l_orb_int4_emul_exact_roundtrip_and_m_gating() -> None:
    gen = torch.Generator(device="cpu").manual_seed(5070)
    # Use L=35 with aligned L_stride=40 (non-multiple of 32 + trailing padding!).
    l_rows, l_stride = 35, 40

    # M = 2 (K_orb = 3 unwrapped): MUST quantize via exact pack_int4_bias + unpack_int4_bias and zero padding.
    l_m2 = torch.randn((2, 4, 3, l_rows, l_stride), generator=gen, dtype=torch.bfloat16) * 1.5
    l_m2[:, :, :, :, l_rows:] = 12.0  # garbage in stride padding
    l_m2_orig = l_m2.clone()
    out_m2 = g107.quantize_l_orb_int4_emul(l_m2, group_size=32, m_copies=2, max_m=3, unit_len=l_rows)
    assert torch.equal(l_m2, l_m2_orig)  # non-mutating when inplace=False
    assert out_m2.dtype == torch.bfloat16
    assert float(out_m2[:, :, :, :, l_rows:].abs().max().item()) == 0.0
    for bi in range(2):
        for k in range(3):
            ref_dq = unpack_int4_bias(pack_int4_bias(l_m2[bi, :, k, :l_rows, :l_rows], backend="torch")).to(torch.bfloat16)
            assert torch.equal(out_m2[bi, :, k, :l_rows, :l_rows], ref_dq)
    assert not torch.equal(out_m2[:, :, :, :l_rows, :l_rows], l_m2[:, :, :, :l_rows, :l_rows])

    # M = 12 (M >= 4): MUST stay exact BF16 untouched!
    l_m12 = torch.randn((1, 4, 12, l_rows, l_stride), generator=gen, dtype=torch.bfloat16) * 1.5
    out_m12 = g107.quantize_l_orb_int4_emul(l_m12, group_size=32, m_copies=12, max_m=3, unit_len=l_rows)
    assert out_m12.dtype == torch.bfloat16
    assert torch.equal(out_m12, l_m12)

    with pytest.raises(ValueError, match="group_size"):
        g107.quantize_l_orb_int4_emul(l_m2, group_size=16, m_copies=2)


def test_resolve_virtualpair_plan_five_pro6000_archetypes_and_no_fake_offloads() -> None:
    """Verify O(1) planner across all 5 real 96 GB PRO 6000 archetypes from Concept 11 Table 1."""
    # 1) 4k_10fd (N=3802, M=2, L_A=1901): Unique GPU-Res Trunk (1.72 GiB), INT4 L Diff (1.45 GiB), Dense GPU-Res Conf
    p_4k = g107.resolve_virtualpair_plan(3802, 2, 0, 96.0, sm_arch=120, l2_mib=128.0, l_min_nvfp4=1024)
    assert p_4k["TRUNK"].rep == "Unique" and p_4k["TRUNK"].tier == "GPU-Res" and p_4k["TRUNK"].prec == "NVFP4+FP8"
    assert p_4k["TRUNK"].table_gib == pytest.approx(1.7232, abs=0.01)
    assert p_4k["DIFF"].rep == "Unique" and p_4k["DIFF"].tier == "GPU-Res" and p_4k["DIFF"].prec == "INT4_L"
    assert p_4k["DIFF"].table_gib == pytest.approx(1.454, abs=0.02)
    assert p_4k["CONF"].rep == "Dense" and p_4k["CONF"].tier == "GPU-Res"
    assert p_4k["CONF"].est_peak_gib == pytest.approx(5.84, abs=0.05)

    # 2) 8k_8vb4 (N=8256, M=12, L_A=688): Unique GPU-Res Trunk (1.35 GiB, BF16+FP8 since L_A<1024), BF16 L (4.06 GiB)
    p_8k = g107.resolve_virtualpair_plan(8256, 12, 0, 96.0, sm_arch=120, l2_mib=128.0, l_min_nvfp4=1024)
    assert p_8k["TRUNK"].rep == "Unique" and p_8k["TRUNK"].tier == "GPU-Res" and p_8k["TRUNK"].prec == "BF16+FP8"
    assert p_8k["TRUNK"].table_gib == pytest.approx(1.354, abs=0.01)
    assert p_8k["DIFF"].rep == "Unique" and p_8k["DIFF"].tier == "GPU-Res" and p_8k["DIFF"].prec == "BF16_L"
    assert p_8k["DIFF"].table_gib == pytest.approx(4.063, abs=0.02)
    assert p_8k["CONF"].rep == "Dense" and p_8k["CONF"].tier == "GPU-Res"
    assert p_8k["CONF"].est_peak_gib == pytest.approx(27.55, abs=0.1)

    # 3) 16k_8wht (N=15522, M=26, L_A=597): Unique GPU-Res Trunk (2.21 GiB), BF16 L (6.63 GiB), FORCED Host-BandStream Conf
    p_16k = g107.resolve_virtualpair_plan(15522, 26, 0, 96.0, sm_arch=120, l2_mib=128.0, l_min_nvfp4=1024)
    assert p_16k["TRUNK"].rep == "Unique" and p_16k["TRUNK"].tier == "GPU-Res" and p_16k["TRUNK"].prec == "BF16+FP8"
    assert p_16k["TRUNK"].table_gib == pytest.approx(2.209, abs=0.01)
    assert p_16k["DIFF"].rep == "Unique" and p_16k["DIFF"].tier == "GPU-Res" and p_16k["DIFF"].prec == "BF16_L"
    assert p_16k["DIFF"].table_gib == pytest.approx(6.628, abs=0.02)
    assert p_16k["CONF"].rep == "Dense" and p_16k["CONF"].tier == "Host-BandStream"
    assert p_16k["CONF"].est_peak_gib > 0.90 * 96.0

    # 4) 16k M=2 dimer (N=16384, M=2, L_A=8192): GPU-Res Trunk (32 GiB), INT4 L (27 GiB), Host-BandStream Conf
    p_16k_m2 = g107.resolve_virtualpair_plan(16384, 2, 0, 96.0, sm_arch=120, l2_mib=128.0, l_min_nvfp4=1024)
    assert p_16k_m2["TRUNK"].rep == "Unique" and p_16k_m2["TRUNK"].tier == "GPU-Res" and p_16k_m2["TRUNK"].prec == "NVFP4+FP8"
    assert p_16k_m2["DIFF"].rep == "Unique" and p_16k_m2["DIFF"].tier == "GPU-Res" and p_16k_m2["DIFF"].prec == "INT4_L"
    assert p_16k_m2["DIFF"].table_gib == pytest.approx(27.0, abs=0.05)
    assert p_16k_m2["CONF"].tier == "Host-BandStream"

    # 5) 16k M=1 ribosome (N=16384, M=1): FORCED Host-BandStream Trunk, INT4 L GPU-Res (54 GiB), Host-BandStream Conf
    p_16k_m1 = g107.resolve_virtualpair_plan(16384, 1, 0, 96.0, sm_arch=120, l2_mib=128.0, l_min_nvfp4=1024)
    assert p_16k_m1["TRUNK"].rep == "Dense" and p_16k_m1["TRUNK"].tier == "Host-BandStream"
    assert p_16k_m1["DIFF"].rep == "Dense" and p_16k_m1["DIFF"].tier == "GPU-Res" and p_16k_m1["DIFF"].prec == "INT4_L"
    assert p_16k_m1["DIFF"].table_gib == pytest.approx(54.0, abs=0.05)
    assert p_16k_m1["CONF"].tier == "Host-BandStream"

    # Also verify H100 (sm_arch=90) disables SM120 NVFP4 TriMul and A_m + B_1 (l_b > 0) computes cleanly.
    p_h100 = g107.resolve_virtualpair_plan(4096, 4, 256, 80.0, sm_arch=90)
    assert p_h100["TRUNK"].prec == "BF16+FP8"
    assert p_h100["TRUNK"].rep == "Unique" and p_h100["TRUNK"].tier == "GPU-Res"


def test_a2_fast_fail_and_verdict_boundaries_4k_and_8k() -> None:
    # 4k_10fd PASS
    ok_4k = {
        "af3": {
            "coords_finite": True, "geometry_status": "ok",
            "dTM": -0.010, "dlDDT": -0.012, "bonds": 1, "angles": 8, "ctrl_angles": 2,
            "clashes": 110, "ctrl_clashes": 83,  # cap: 1.25*83+10 = 113.75
        },
        "boltz2": {
            "coords_finite": True, "geometry_status": "ok",
            "dTM": -0.015, "dlDDT": -0.015, "bonds": 32, "angles": 15, "ctrl_angles": 5,
            "clashes": 271, "ctrl_clashes": 209,  # cap: 1.25*209+10 = 271.25
        },
    }
    ff_ok = g107.evaluate_a2_fast_fail(ok_4k)
    assert ff_ok["fast_fail"] is False and ff_ok["cancel_8k"] is False
    assert ff_ok["margin_origin"] == "gate_chosen_screening_margin_single_seed"

    v_4k_pass = g107.evaluate_a2_verdict(ok_4k, "4k_10fd")
    assert v_4k_pass["pass"] is True and v_4k_pass["verdict"] == "PASS"
    assert v_4k_pass["margin_origin"] == "gate_chosen_screening_margin_single_seed"

    # 4k_10fd UNRESOLVED (between pass bar and fast-fail bar: dTM=-0.020, AF3 bonds=2)
    unres_4k = {
        "af3": {**ok_4k["af3"], "dTM": -0.020, "bonds": 2},
        "boltz2": ok_4k["boltz2"],
    }
    assert g107.evaluate_a2_fast_fail(unres_4k)["fast_fail"] is False
    v_4k_unres = g107.evaluate_a2_verdict(unres_4k, "4k_10fd")
    assert v_4k_unres["pass"] is False and v_4k_unres["verdict"] == "UNRESOLVED" and v_4k_unres["cancel_8k"] is False

    # 4k_10fd HARD FAST-FAIL cases
    assert g107.evaluate_a2_verdict({**ok_4k, "af3": {**ok_4k["af3"], "dTM": -0.031}}, "4k_10fd")["verdict"] == "FAST_FAIL"
    assert g107.evaluate_a2_verdict({**ok_4k, "boltz2": {**ok_4k["boltz2"], "dlDDT": -0.026}}, "4k_10fd")["verdict"] == "FAST_FAIL"
    assert g107.evaluate_a2_verdict({**ok_4k, "af3": {**ok_4k["af3"], "bonds": 3}}, "4k_10fd")["verdict"] == "FAST_FAIL"
    assert g107.evaluate_a2_verdict({**ok_4k, "boltz2": {**ok_4k["boltz2"], "bonds": 46}}, "4k_10fd")["verdict"] == "FAST_FAIL"
    assert g107.evaluate_a2_verdict({**ok_4k, "af3": {**ok_4k["af3"], "clashes": 146}}, "4k_10fd")["verdict"] == "FAST_FAIL"
    assert g107.evaluate_a2_verdict({**ok_4k, "af3": {**ok_4k["af3"], "dTM": math.nan}}, "4k_10fd")["verdict"] == "FAST_FAIL"
    assert g107.evaluate_a2_verdict({**ok_4k, "af3": {**ok_4k["af3"], "geometry_status": "failed"}}, "4k_10fd")["verdict"] == "FAST_FAIL"

    # 8k_8vb4 PASS against measured 5-seed PRO 6000 bands + H100 45311
    ok_8k = {
        "af3": {"coords_finite": True, "geometry_status": "ok", "tm": 0.9250, "lddt": 0.7450, "bonds": 0, "clashes": 155},
        "boltz2": {"coords_finite": True, "geometry_status": "ok", "tm": 0.8712, "lddt": 0.6430, "bonds": 707, "clashes": 710},
    }
    v_8k_pass = g107.evaluate_a2_verdict(ok_8k, "8k_8vb4")
    assert v_8k_pass["pass"] is True and v_8k_pass["verdict"] == "PASS"
    assert v_8k_pass["margin_origin"] == "measured_5seed_pro6000_control_band_and_h100_45311"

    # 8k_8vb4 Boltz-2 -0.015 screen (0.8585 <= tm < 0.8704) passes, while tm < 0.8585 fails/unresolved.
    assert g107.evaluate_a2_verdict({**ok_8k, "boltz2": {**ok_8k["boltz2"], "tm": 0.8600}}, "8k_8vb4")["pass"] is True
    v_8k_unres = g107.evaluate_a2_verdict({**ok_8k, "af3": {**ok_8k["af3"], "bonds": 2}}, "8k_8vb4")
    assert v_8k_unres["pass"] is False and v_8k_unres["verdict"] == "UNRESOLVED"
    v_8k_fail = g107.evaluate_a2_verdict({**ok_8k, "af3": {**ok_8k["af3"], "bonds": 5, "clashes": 300}}, "8k_8vb4")
    assert v_8k_fail["pass"] is False and v_8k_fail["verdict"] == "FAIL"


def test_probe_trimul_cell_l2_and_mode_policy_resolution(tmp_path: Path) -> None:
    gen = torch.Generator(device="cpu").manual_seed(6070)
    m, unit_len, c, bw = 4, 24, 16, 4
    w = _make_trimul_weights(c=c)
    z_orb = torch.randn((m, unit_len, unit_len, c), generator=gen, dtype=torch.float32) * 0.4
    idx = torch.arange(unit_len)
    band = (idx[:, None] - idx[None, :]).abs() <= bw
    z_orb[0] = torch.where(band.unsqueeze(-1), z_orb[0] * 30.0, z_orb[0])

    row = g107.probe_trimul_cell_l2(
        w, z_orb.to(torch.bfloat16), outgoing=True, fast_variance=True, band_w=bw, channel_chunk=8,
        model_name="af3", case_name="8k_8vb4", pass_idx=0, block_idx=0,
    )
    assert row["fp32_epilogue_rel_rmse"] <= 1e-5
    assert row["all_k"]["rel_rmse"] < row["naive_freq_nvfp4"]["rel_rmse"]
    assert row["dc_bf16"]["rel_rmse"] < row["naive_freq_nvfp4"]["rel_rmse"]

    # Mode policy resolution from Check A1 summary JSON + M >= 4 dc_bf16 lock.
    a1_ok = tmp_path / "a1_ok.json"
    a1_ok.write_text(json.dumps({"selected_mode_policy": "all_k"}), encoding="utf-8")
    assert g107.resolve_trimul_mode_policy("auto", 2, a1_summary_path=a1_ok) == "all_k"
    assert g107.resolve_trimul_mode_policy("auto", 12, a1_summary_path=a1_ok) == "dc_bf16"
    assert g107.resolve_trimul_mode_policy("all_k", 12) == "dc_bf16"

    a1_stop = tmp_path / "a1_stop.json"
    a1_stop.write_text(json.dumps({"selected_mode_policy": None}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to unlock"):
        g107.resolve_trimul_mode_policy("auto", 2, a1_summary_path=a1_stop)


def test_cli_parsing_and_stage_check_smoke(tmp_path: Path) -> None:
    ns = g107.parse_args([
        "--stage", "l3_fold",
        "--models", "af3+boltz2",
        "--cases", "4k_10fd+8k_8vb4",
        "--seeds", "1+2",
        "--out-dir", str(tmp_path),
        "--ctrl-dir", str(tmp_path),
        "--prepared-dir", "/home/tae/protein-sequence-input-data",
        "--mode-policy", "auto",
        "--a1-summary", str(tmp_path / "a1.json"),
        "--l-orb-int4-max-m", "3",
        "--skip-existing",
    ])
    assert ns.stage == "l3_fold"
    assert g107._split_items(ns.models) == ["af3", "boltz2"]
    assert g107._split_items(ns.cases) == ["4k_10fd", "8k_8vb4"]
    assert [int(s) for s in g107._split_items(ns.seeds)] == [1, 2]
    assert ns.l_orb_int4_max_m == 3 and ns.skip_existing is True

    # Also verify comma-delimited inputs parse identically.
    ns_csv = g107.parse_args(["--models", "af3,boltz2", "--cases", "4k_10fd,8k_8vb4", "--seeds", "1,3"])
    assert g107._split_items(ns_csv.models) == ["af3", "boltz2"]
    assert g107._split_items(ns_csv.cases) == ["4k_10fd", "8k_8vb4"]
    assert [int(s) for s in g107._split_items(ns_csv.seeds)] == [1, 3]

    proc = subprocess.run(
        [sys.executable, str(Path(g107.__file__).resolve()), "--stage", "check", "--device", "cpu"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["l_orb_int4_gating_ok"] is True
    assert payload["planner_ok"] is True


def test_orbit_trimul_pre_butterfly_full_op_parity_and_patcher_restore() -> None:
    """Verify full-op orbit_trimul_pre_butterfly matches gate103.orbit_trimul_fft_fast and patcher restores hooks."""
    from benchmarks.accuracy import gate104_symfold_whole_bench as g104

    gen = torch.Generator(device="cpu").manual_seed(7070)
    m, unit_len, c = 5, 16, 16
    w = _make_trimul_weights(c=c)
    z0 = torch.randn((m, unit_len, unit_len, c), generator=gen, dtype=torch.float32) * 0.3

    for outgoing in (True, False):
        z_ref = g103.orbit_trimul_fft_fast(
            w, z0.clone(), outgoing=outgoing, fast_variance=True, bmm_dtype=torch.float32, channel_chunk=8, backend="torch",
        )
        z_got = g107.orbit_trimul_pre_butterfly(
            w, z0.clone(), outgoing=outgoing, fast_variance=True, mode="fp32_ref", band_w=4,
            bmm_dtype=torch.float32, channel_chunk=8, backend="torch",
        )
        rel = float((z_got - z_ref).norm().item() / max(float(z_ref.norm().item()), 1e-12))
        assert rel <= 1e-5

    # Verify patch_gate107_virtualpair_runtime attaches hooks and restores originals cleanly on exit.
    asym = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 8)
    ent = torch.zeros(16, dtype=torch.long)
    sym = asym + 1
    layout = g104.build_orbit_layout(asym, ent, sym, torch.arange(16), 16, device=torch.device("cpu"), use_cyclic_relsym=False)
    assert layout is not None
    orig_pf = g103.orbit_pairformer_stack_fast
    orig_af3_st = g104.af3_diffusion_static_orbit
    orig_b2_cd = g104.boltz2_diffusion_conditioning_orbit
    with g107.patch_gate107_virtualpair_runtime("af3", layout=layout, mode_policy="all_k") as hooks:
        assert g103.orbit_pairformer_stack_fast is not orig_pf
        assert g104.af3_diffusion_static_orbit is not orig_af3_st
        assert hooks["mode_policy"] == "all_k"
        assert hooks["m_copies"] == 2
    assert g103.orbit_pairformer_stack_fast is orig_pf
    assert g104.af3_diffusion_static_orbit is orig_af3_st
    assert g104.boltz2_diffusion_conditioning_orbit is orig_b2_cd


def test_sm120_channel_chunk_and_32gb_peak_precheck() -> None:
    """Verify SM120 channel-chunk routing and 32 GB RTX 5090 peak VRAM audit across all 4 Gate 107 shapes."""
    for length_small in (597, 688, 1901, 2047):
        assert g107_sm120.select_channel_chunk(length_small) == 32
    for length_large in (2048, 4096):
        assert g107_sm120.select_channel_chunk(length_large) == 16

    shapes = (
        ("4k_10fd", 3802, 2, 1901, 32, True),
        ("8k_8vb4", 8256, 12, 688, 32, False),
        ("8k_dimer", 8192, 2, 4096, 16, False),
        ("16k_8wht", 15522, 26, 597, 32, False),
    )
    for name, n_tok, m_copies, length_l, exp_cc, exp_dense_fit in shapes:
        est = g107_sm120.estimate_sm120_trimul_peak_gib(n_tok, m_copies, length_l)
        assert est["cc"] == exp_cc, name
        assert est["bf16_butterfly_gib"] <= 23.0, (name, est)
        assert est["prebutterfly_nvfp4_gib"] <= 23.0, (name, est)
        assert est["fits_32gb_butterfly"] is True, (name, est)
        assert est["fits_32gb_dense"] is exp_dense_fit, (name, est)
        if exp_dense_fit:
            assert est["dense_bf16_gib"] <= 31.36, (name, est)
        else:
            assert est["dense_bf16_gib"] > 31.36, (name, est)

    # Unchunked cc=32 on 8k_dimer (L=4096) MUST exceed 31.36 GiB usable VRAM and flag fits_32gb_butterfly=False.
    est_8k_cc32 = g107_sm120.estimate_sm120_trimul_peak_gib(8192, 2, 4096, cc=32)
    assert est_8k_cc32["bf16_butterfly_gib"] > 31.36
    assert est_8k_cc32["prebutterfly_nvfp4_gib"] > 31.36
    assert est_8k_cc32["fits_32gb_butterfly"] is False


def test_gate107_virtualpair_job_script_syntax_allowlist_and_guard_conflict() -> None:
    """Verify job script syntax, login-node allowlist hygiene, and conflicting card-guard rejection."""
    job_script = Path(__file__).resolve().parents[2] / "benchmarks" / "cluster" / "gate107_virtualpair_job.sh"
    assert job_script.is_file()

    syntax = subprocess.run(["bash", "-n", str(job_script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    text = job_script.read_text(encoding="utf-8")
    assert "bash -s" not in text
    assert "StrictHostKeyChecking=no" not in text

    conflict_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "STAGE": "check",
        "SF_NODE": "fuse2",
        "SF_CARD": "h100",
        "SF_REQUIRE_PCI_BUS": "98:00.0",
    }
    proc = subprocess.run(
        ["bash", str(job_script)],
        env=conflict_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "conflict" in proc.stderr.lower()


def test_missing_a1_summary_raises_file_not_found(tmp_path: Path) -> None:
    """Missing --a1-summary path MUST raise FileNotFoundError instead of falling back silently."""
    missing = tmp_path / "does_not_exist_a1.json"
    with pytest.raises(FileNotFoundError, match="not found"):
        g107.resolve_trimul_mode_policy("auto", 2, a1_summary_path=missing)
    with pytest.raises(FileNotFoundError, match="not found"):
        g107.resolve_trimul_mode_policy("dc_bf16", 12, a1_summary_path=missing)


def test_strict_none_coords_and_geometry_status_fail_and_never_fabricate_ok() -> None:
    """Missing/None coords_finite or geometry_status MUST fail evaluators and never become 'ok' in aggregation."""
    ok_4k = {
        "af3": {
            "coords_finite": True, "geometry_status": "ok",
            "dTM": -0.005, "dlDDT": -0.005, "bonds": 0, "angles": 4, "ctrl_angles": 2,
            "clashes": 90, "ctrl_clashes": 83,
        },
        "boltz2": {
            "coords_finite": True, "geometry_status": "ok",
            "dTM": -0.005, "dlDDT": -0.005, "bonds": 20, "angles": 10, "ctrl_angles": 5,
            "clashes": 210, "ctrl_clashes": 209,
        },
    }
    ok_8k = {
        "af3": {"coords_finite": True, "geometry_status": "ok", "tm": 0.925, "lddt": 0.745, "bonds": 0, "clashes": 150},
        "boltz2": {"coords_finite": True, "geometry_status": "ok", "tm": 0.872, "lddt": 0.644, "bonds": 700, "clashes": 710},
    }

    for bad_patch in (
        {"geometry_status": None},
        {"coords_finite": None},
    ):
        bad_4k = {"af3": {**ok_4k["af3"], **bad_patch}, "boltz2": ok_4k["boltz2"]}
        assert g107.evaluate_a2_fast_fail(bad_4k)["fast_fail"] is True
        v4 = g107.evaluate_a2_verdict(bad_4k, "4k_10fd")
        assert v4["pass"] is False and v4["verdict"] == "FAST_FAIL"

        bad_8k = {"af3": {**ok_8k["af3"], **bad_patch}, "boltz2": ok_8k["boltz2"]}
        v8 = g107.evaluate_a2_verdict(bad_8k, "8k_8vb4")
        assert v8["pass"] is False and v8["verdict"] == "FAIL"

    # Also check omitted keys (neither coords_finite nor geometry_status present).
    omitted_af3 = {k: v for k, v in ok_4k["af3"].items() if k not in ("coords_finite", "geometry_status")}
    assert g107.evaluate_a2_fast_fail({"af3": omitted_af3, "boltz2": ok_4k["boltz2"]})["fast_fail"] is True
    assert g107.evaluate_a2_verdict({"af3": omitted_af3, "boltz2": ok_4k["boltz2"]}, "4k_10fd")["verdict"] == "FAST_FAIL"

    # aggregate_case_model_metrics must NEVER fabricate geometry_status='ok' from None or coords_finite=True from missing.
    by_key = {
        ("af3", g107.ARM_NAME, "4k_10fd", 1): {
            "status": "fit",
            "coords_finite": None,
            "geometry_status": None,
            "tm_score": 0.82,
            "lddt": 0.78,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
            "clashes_top": 80,
        },
        ("af3", "control_bf16", "4k_10fd", 1): {
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.82,
            "lddt": 0.78,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
            "clashes_top": 83,
        },
    }
    meds = g107.aggregate_case_model_metrics(by_key, case_name="4k_10fd", models=["af3"], seeds=[1])
    assert meds["af3"]["geometry_status"] == "missing"
    assert meds["af3"]["coords_finite"] is False
    assert g107.evaluate_a2_fast_fail(meds, required_models=["af3"])["fast_fail"] is True


def test_patch_gate107_virtualpair_runtime_populates_l_orb_gib_after_exit() -> None:
    """Verify hooks['l_orb_gib'] is non-None and > 0 after exiting patch_gate107_virtualpair_runtime."""
    from benchmarks.accuracy import gate104_symfold_whole_bench as g104
    from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs
    from src.models.af3 import diffusion as af3_dm

    asym = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 32)
    ent = torch.zeros(64, dtype=torch.long)
    sym = asym + 1
    layout = g104.build_orbit_layout(asym, ent, sym, torch.arange(64), 64, device=torch.device("cpu"), use_cyclic_relsym=False)
    assert layout is not None

    fake_l_orb = torch.randn((4, 16, layout.k_orb, 32, 32), dtype=torch.bfloat16)

    def _fake_af3_static_orb(*_a, **_kw):
        return af3_dm.DiffusionStatic(
            pair_cond=None,
            atoms=None,  # type: ignore[arg-type]
            token_pair_logits=g104.OrbitTokenLogits(l_orb=fake_l_orb.clone(), layout=layout),  # type: ignore[arg-type]
            token_pair_act=None,
        )

    with _patched_attrs([(g104, "af3_diffusion_static_orbit", _fake_af3_static_orb)]):
        with g107.patch_gate107_virtualpair_runtime("af3", layout=layout, mode_policy="all_k") as hooks:
            out_static = g104.af3_diffusion_static_orbit()
            assert isinstance(out_static.token_pair_logits, g104.OrbitTokenLogits)
            assert hooks["l_orb_int4_applied"] is True
            assert hooks["l_orb_int4_calls"] == 1
        assert hooks["l_orb_gib"] is not None
        assert hooks["l_orb_gib"] > 0.0
        expected_gib = round(float(fake_l_orb.numel() * fake_l_orb.element_size()) / g107.GIB, 6)
        assert hooks["l_orb_gib"] == pytest.approx(expected_gib, abs=1e-6)


def test_check_packer_46_parity_accepts_reciprocal_ulp_and_rejects_faults() -> None:
    """Verify 4-invariant packer parity passes 1-ULP reciprocal tie-breaks and rejects swizzle/tail/pad bugs."""
    from benchmarks.kernels import _gate72_cublaslt_nvfp4 as g72

    gen = torch.Generator(device="cpu").manual_seed(10701)
    cc, length_l = 16, 193
    x_bll = torch.randn((cc, length_l, length_l), generator=gen, dtype=torch.bfloat16)
    g_sc = (x_bll.abs().amax(dim=(-2, -1)).float() / (g72.E2M1_MAX * g72.E4M3_MAX)).contiguous()
    q_ref, s_ref = g107_sm120.pack_swizzle_46_bulk_torch(x_bll, g_sc)
    k_pad = g72.round_up(length_l, 32)
    l_pad, _kb_pad = g72.nvfp4_scale_shape(length_l, k_pad)

    # 1) Exact Torch output passes with 0 error and 100% byte match.
    st_exact = g107_sm120.check_packer_46_parity(
        x_bll, g_sc, q_ref, s_ref, q_ref, s_ref, length_l=length_l, l_pad=l_pad, k_pad=k_pad,
    )
    assert st_exact["pack_rel_rmse"] == 0.0
    assert st_exact["scale_byte_match_frac"] == 1.0
    assert st_exact["pad_max_abs"] == 0.0

    # 2) Reciprocal-multiply 1-ULP simulation (exact Triton math) passes cleanly.
    x_pad = torch.zeros((cc, l_pad, k_pad), dtype=torch.float32)
    x_pad[:, :length_l, :length_l] = x_bll.float()
    grp = x_pad.unflatten(-1, (k_pad // 16, 16))
    amax = grp.abs().amax(dim=-1)
    gsv = g_sc.view(cc, 1, 1)
    s6 = (amax * (1.0 / (6.0 * gsv))).clamp(0.0, g72.E4M3_MAX).to(torch.float8_e4m3fn)
    eff6 = gsv * s6.float()
    c6 = g72.encode_e2m1_codes(grp * (1.0 / eff6.clamp_min(1e-30)).unsqueeze(-1))
    dq6 = g72.dequantize_nvfp4_packed_torch(
        g72.pack_e2m1_nibbles(c6.reshape(cc, l_pad, k_pad)),
        g72.swizzle_nvfp4_scales(s6.view(torch.uint8)),
        g_sc, l_pad, k_pad,
    ).unflatten(-1, (k_pad // 16, 16))
    s4 = (amax * (1.0 / (4.0 * gsv))).clamp(0.0, g72.E4M3_MAX).to(torch.float8_e4m3fn)
    eff4 = gsv * s4.float()
    c4 = g72.encode_e2m1_codes(grp * (1.0 / eff4.clamp_min(1e-30)).unsqueeze(-1))
    dq4 = g72.dequantize_nvfp4_packed_torch(
        g72.pack_e2m1_nibbles(c4.reshape(cc, l_pad, k_pad)),
        g72.swizzle_nvfp4_scales(s4.view(torch.uint8)),
        g_sc, l_pad, k_pad,
    ).unflatten(-1, (k_pad // 16, 16))
    pick4 = (grp - dq4).pow(2).sum(dim=-1) < (grp - dq6).pow(2).sum(dim=-1)
    nz = amax > 0.0
    codes = torch.where(nz.unsqueeze(-1), torch.where(pick4.unsqueeze(-1), c4, c6), torch.zeros_like(c6))
    sc = torch.where(nz, torch.where(pick4, s4.view(torch.uint8), s6.view(torch.uint8)), torch.zeros_like(s6.view(torch.uint8)))
    q_sim = g72.pack_e2m1_nibbles(codes.reshape(cc, l_pad, k_pad))
    s_sim = g72.swizzle_nvfp4_scales(sc)
    st_sim = g107_sm120.check_packer_46_parity(
        x_bll, g_sc, q_ref, s_ref, q_sim, s_sim, length_l=length_l, l_pad=l_pad, k_pad=k_pad,
    )
    assert st_sim["pack_rel_rmse"] <= 1e-2
    assert st_sim["quant_err_delta"] <= 5e-4
    assert st_sim["scale_byte_match_frac"] >= 0.99
    assert st_sim["pad_max_abs"] == 0.0

    # 3) Planted faults MUST fail: (a) scale swizzle corruption, (b) padding leak, (c) tail-column zeroing.
    s_bad_swiz = s_ref.flip(-1).contiguous()
    with pytest.raises(RuntimeError, match="packer parity failed"):
        g107_sm120.check_packer_46_parity(
            x_bll, g_sc, q_ref, s_ref, q_ref, s_bad_swiz, length_l=length_l, l_pad=l_pad, k_pad=k_pad,
        )

    q_pad_leak = q_ref.clone()
    s_pad_leak = g72.unswizzle_nvfp4_scales(s_ref, l_pad, k_pad // 16).clone()
    q_pad_leak[:, length_l:, :] = 0x77
    s_pad_leak[:, length_l:, :] = 0x38  # 1.0 in fp8_e4m3fn
    with pytest.raises(RuntimeError, match="pad_max_abs"):
        g107_sm120.check_packer_46_parity(
            x_bll, g_sc, q_ref, s_ref, q_pad_leak, g72.swizzle_nvfp4_scales(s_pad_leak),
            length_l=length_l, l_pad=l_pad, k_pad=k_pad,
        )

    q_tail_bad = q_ref.clone()
    q_tail_bad[:, :length_l, (length_l - 1) // 2] = 0
    with pytest.raises(RuntimeError, match="packer parity failed"):
        g107_sm120.check_packer_46_parity(
            x_bll, g_sc, q_ref, s_ref, q_tail_bad, s_ref, length_l=length_l, l_pad=l_pad, k_pad=k_pad,
        )


def _write_fake_usalign_script(tmp_path: Path, argv_log: Path) -> Path:
    script = tmp_path / "fake_usalign"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "pred, ref = sys.argv[1], sys.argv[2]\n"
        "if '-ter' in sys.argv:\n"
        "    p_tag, r_tag = f'{pred}:1,A:1,B', f'{ref}:1,A:1,B'\n"
        "else:\n"
        "    p_tag, r_tag = f'{pred}:A', f'{ref}:A'\n"
        "print('#PDBchain1\\tPDBchain2\\tTM1\\tTM2\\tRMSD\\tID1\\tID2\\tIDali\\tL1\\tL2\\tLali')\n"
        "print(f'{p_tag}\\t{r_tag}\\t0.95\\t0.96\\t0.42\\t1.0\\t1.0\\t1.0\\t4\\t4\\t4')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_usalign_fast_option_default_and_opt_in(tmp_path: Path) -> None:
    """Verify score_structures.usalign keeps default args unchanged and appends -fast only on opt-in."""
    from benchmarks.accuracy import score_structures

    argv_log = tmp_path / "argv.json"
    fake_bin = _write_fake_usalign_script(tmp_path, argv_log)
    pred = tmp_path / "pred.cif"
    ref = tmp_path / "ref.cif"
    pred.write_text("data_pred\n", encoding="utf-8")
    ref.write_text("data_ref\n", encoding="utf-8")

    res_mc_default = score_structures.usalign(str(fake_bin), pred, ref, multichain=True)
    assert json.loads(argv_log.read_text(encoding="utf-8")) == [
        str(pred), str(ref), "-outfmt", "2", "-mm", "1", "-ter", "0",
    ]
    assert res_mc_default["options"] == "-mm 1 -ter 0"

    res_mc_fast = score_structures.usalign(str(fake_bin), pred, ref, multichain=True, fast=True)
    assert json.loads(argv_log.read_text(encoding="utf-8")) == [
        str(pred), str(ref), "-outfmt", "2", "-mm", "1", "-ter", "0", "-fast",
    ]
    assert res_mc_fast["options"] == "-mm 1 -ter 0 -fast"

    res_mono_default = score_structures.usalign(str(fake_bin), pred, ref, multichain=False)
    assert json.loads(argv_log.read_text(encoding="utf-8")) == [str(pred), str(ref), "-outfmt", "2"]
    assert res_mono_default["options"] == "(default)"

    res_mono_fast = score_structures.usalign(str(fake_bin), pred, ref, multichain=False, fast=True)
    assert json.loads(argv_log.read_text(encoding="utf-8")) == [str(pred), str(ref), "-outfmt", "2", "-fast"]
    assert res_mono_fast["options"] == "-fast"


def test_score_baseline_usalign_fast_opt_in_and_options_recording(tmp_path: Path) -> None:
    """Verify score_baseline CLI --usalign-fast and _score_tm_lddt option forwarding and provenance."""
    from tools.official_baseline import score_baseline

    ns_default = score_baseline.parse_args(["--baseline-root", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    assert ns_default.usalign_fast is False
    ns_fast = score_baseline.parse_args([
        "--baseline-root", str(tmp_path), "--out-dir", str(tmp_path / "out"), "--usalign-fast",
    ])
    assert ns_fast.usalign_fast is True

    cif_text = "\n".join([
        "data_dimer",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
        "ATOM CA ALA A 1 0.0 0.0 0.0 1",
        "ATOM CA GLY A 2 3.8 0.0 0.0 1",
        "ATOM CA ALA B 1 0.0 5.0 0.0 1",
        "ATOM CA GLY B 2 3.8 5.0 0.0 1",
        "#",
    ]) + "\n"
    sroot = tmp_path / "fold"
    sample_dir = sroot / "seed-1_sample-0"
    sample_dir.mkdir(parents=True)
    (sroot / "demo_ranking_scores.csv").write_text("seed,sample,ranking_score\n1,0,0.91\n", encoding="utf-8")
    (sample_dir / "demo_seed-1_sample-0_model.cif").write_text(cif_text, encoding="utf-8")
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")

    argv_log = tmp_path / "baseline_argv.json"
    fake_bin = _write_fake_usalign_script(tmp_path, argv_log)

    top_default, samples_default = score_baseline._score_tm_lddt(
        sroot, 1, ref_cif, str(fake_bin), "align", "label", 0.05, all_samples=False,
    )
    assert top_default["usalign_options"] == "-mm 1 -ter 0"
    assert samples_default[0]["usalign_options"] == "-mm 1 -ter 0"
    assert "-fast" not in json.loads(argv_log.read_text(encoding="utf-8"))

    top_fast, samples_fast = score_baseline._score_tm_lddt(
        sroot, 1, ref_cif, str(fake_bin), "align", "label", 0.05, all_samples=False, usalign_fast=True,
    )
    assert top_fast["usalign_options"] == "-mm 1 -ter 0 -fast"
    assert samples_fast[0]["usalign_options"] == "-mm 1 -ter 0 -fast"
    assert json.loads(argv_log.read_text(encoding="utf-8"))[-5:] == ["-mm", "1", "-ter", "0", "-fast"]


def test_gate107_and_gate105_usalign_fast_cli_scoring_and_job_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --usalign-fast parsing, score propagation/provenance, and USALIGN_FAST job forwarding."""
    from benchmarks.accuracy import gate105_whole_trunk_bench as g105
    from benchmarks.run import resfold_benchmark as bench_driver

    # 1) CLI parsing defaults to False and opt-in sets True in both Gate 107 and Gate 105.
    assert g107.parse_args([]).usalign_fast is False
    assert g107.parse_args(["--stage", "score", "--usalign-fast"]).usalign_fast is True
    assert g105.parse_args(["--stage", "score_l3"]).usalign_fast is False
    assert g105.parse_args(["--stage", "score_l3", "--usalign-fast"]).usalign_fast is True

    # 2) run_stage_score (Gate 107) and run_stage_score_l3 (Gate 105) forward usalign_fast and keep usalign_options.
    g107_out = tmp_path / "g107_out"
    cand_dir = g107_out / "l3_folds" / "af3" / g107.ARM_NAME / "8k_8vb4" / "seed-1"
    cand_dir.mkdir(parents=True)
    (cand_dir / "record.json").write_text(json.dumps({"status": "fit", "coords_finite": True}), encoding="utf-8")

    seen_fast: list[bool] = []

    def _fake_score_agg(**kw):
        fast_flag = bool(kw.get("usalign_fast", False))
        seen_fast.append(fast_flag)
        opts = "-mm 1 -ter 0 -fast" if fast_flag else "-mm 1 -ter 0"
        return {
            "rows": [
                {
                    "model": "af3",
                    "arm": kw["arms"][-1],
                    "case": kw["cases"][0].name,
                    "seed": int(kw["seeds"][0]),
                    "status": "fit",
                    "tm_score": 0.92,
                    "lddt": 0.75,
                    "usalign_options": opts,
                    "geometry_status": "ok",
                    "bond_outliers_top": 0,
                    "angle_outliers_top": 2,
                    "clashes_top": 140,
                    "record_path": str(cand_dir / "record.json"),
                }
            ]
        }

    monkeypatch.setattr(bench_driver, "_score_and_aggregate", _fake_score_agg)
    case_spec = bench_driver.CaseSpec(
        name="8k_8vb4", pdb_id="8VB4", tokens=8256,
        case_dir=None, fold_input=None, reference_cif=None,
        af3_batch=None, boltz2_batch=None, openfold3_batch=None,
    )
    args_107 = g107.parse_args([
        "--stage", "score",
        "--out-dir", str(g107_out),
        "--ctrl-dir", str(tmp_path / "no_ctrl"),
        "--usalign-fast",
    ])
    doc_107 = g107.run_stage_score(args_107, models=["af3"], cases=[case_spec], seeds=[1])
    assert seen_fast == [True]
    assert doc_107["usalign_fast"] is True
    assert doc_107["usalign_options"] == ["-mm 1 -ter 0 -fast"]
    assert doc_107["rows"][0]["usalign_options"] == "-mm 1 -ter 0 -fast"
    saved_107 = json.loads((g107_out / "gate107_score_summary.json").read_text(encoding="utf-8"))
    assert saved_107["usalign_fast"] is True
    assert saved_107["rows"][0]["usalign_options"] == "-mm 1 -ter 0 -fast"

    g105_out = tmp_path / "g105_out"
    g105_fold = g105_out / "l4_folds" / "af3" / "stage2_whole_trunk_cyclic" / "16k_8wht" / "seed-1"
    g105_fold.mkdir(parents=True)
    (g105_fold / "record.json").write_text(
        json.dumps({"status": "fit", "gate105_arm": "stage2_whole_trunk_cyclic"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        g105.gate79,
        "discover_cases_multi_root",
        lambda *_a, **_kw: [bench_driver.CaseSpec(
            name="16k_8wht", pdb_id="8WHT", tokens=15522,
            case_dir=None, fold_input=None, reference_cif=None,
            af3_batch=None, boltz2_batch=None, openfold3_batch=None,
        )],
    )
    args_105 = g105.parse_args([
        "--stage", "score_l3",
        "--out", str(g105_out),
        "--ctrl-folds-dir", str(tmp_path / "no_ctrl"),
        "--cases", "16k_8wht",
        "--models", "af3",
        "--arms", "stage2_whole_trunk_cyclic",
        "--usalign-fast",
    ])
    doc_105 = g105.run_stage_score_l3(args_105)
    assert seen_fast == [True, True]
    assert doc_105["usalign_fast"] is True
    assert doc_105["l3_rows"][0]["usalign_options"] == "-mm 1 -ter 0 -fast"
    saved_105 = json.loads((g105_out / "gate105_summary.json").read_text(encoding="utf-8"))
    assert saved_105["usalign_fast"] is True
    assert saved_105["l3_rows"][0]["usalign_options"] == "-mm 1 -ter 0 -fast"

    # 3) gate107_virtualpair_job.sh forwards --usalign-fast iff USALIGN_FAST=1 on both a2 and c_16k score routes.
    job_script = Path(__file__).resolve().parents[2] / "benchmarks" / "cluster" / "gate107_virtualpair_job.sh"
    echo_py = tmp_path / "echo_py.sh"
    echo_py.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    echo_py.chmod(0o755)
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "SF_REPO": str(Path(__file__).resolve().parents[2]),
        "SF_DATA": str(tmp_path / "sf_data"),
        "STAGE": "score",
        "SCORE_PY": str(echo_py),
        "MODELS": "af3",
        "SEEDS": "1",
        "OUT_DIR": str(tmp_path / "sf_data" / "run_score"),
    }
    for target, cases_str, script_name in (
        ("a2", "8k_8vb4", "gate107_virtualpair_probe.py"),
        ("c_16k", "16k_8wht", "gate105_whole_trunk_bench.py"),
    ):
        for fast_val, expect_flag in (("0", False), ("1", True)):
            proc = subprocess.run(
                ["bash", str(job_script)],
                env={
                    **base_env,
                    "SCORE_TARGET": target,
                    "CASES": cases_str,
                    "USALIGN_FAST": fast_val,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
            lines = proc.stdout.splitlines()
            assert any(script_name in line for line in lines)
            assert ("--usalign-fast" in lines) is expect_flag
