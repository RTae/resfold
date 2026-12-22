"""Unit tests for Gate 95 Fast Fused Bias-LSE Multipole Attention, MXFP8 Z_hi (P3) & Hybrid Diffusion."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate95_fast_multipole_gate as gate95


def test_smem_budget_all_configs_within_rtx4090() -> None:
    for qb, kb, dim, dt in (
        (64, 32, 32, torch.bfloat16),
        (32, 32, 32, torch.bfloat16),
        (32, 16, 48, torch.bfloat16),
        (32, 16, 48, torch.float32),
        (16, 16, 48, torch.float32),
        (32, 16, 64, torch.bfloat16),
        (32, 16, 64, torch.float32),
    ):
        est = gate95.estimate_fast_multipole_smem_bytes(q_block=qb, k_block=kb, head_dim=dim, dtype=dt)
        assert est <= gate95.RTX_4090_SMEM_BYTES, f"({qb},{kb},{dim},{dt}) exceeded SMEM: {est}"


def test_row_anchor_zero_double_counting_and_exact_piecewise() -> None:
    gen = torch.Generator().manual_seed(951)
    b_cnt, h_cnt, n_len, dim, qb, kb = 3, 2, 77, 32, 64, 32
    m_cnt = math.ceil(n_len / kb)
    q = torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.4
    k_blks = torch.randn((b_cnt, h_cnt, m_cnt, dim), generator=gen) * 0.4
    v_blks = torch.randn((b_cnt, h_cnt, m_cnt, dim), generator=gen) * 0.8
    k = k_blks.repeat_interleave(kb, dim=2)[:, :, :n_len, :].clone()
    v = v_blks.repeat_interleave(kb, dim=2)[:, :, :n_len, :].clone()
    # Non-constant spike inside block 1 for batch 0 (covered by row anchor, NOT in shared fine!).
    k[0, :, 32:64, :] = torch.randn((h_cnt, 32, dim), generator=gen) * 5.0
    v[0, :, 32:64, :] = torch.randn((h_cnt, 32, dim), generator=gen) * 9.0
    bias = torch.randn((h_cnt, n_len, n_len), generator=gen) * 1.5
    km = torch.ones((b_cnt, n_len), dtype=torch.bool)
    km[:, 72:] = False
    km[2, :] = False  # fully masked row

    k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(k, v, km, block_size=kb)
    lse_b = gate95.compute_block_lse_fast(bias, valid_k=km[0], block_size=kb)
    lq = gate95.compute_qblk_lse_fast(lse_b, q_block_size=qb)
    vm = torch.tensor([True, True, True], dtype=torch.bool)
    fi, fc, cm, _, _ = gate95.route_lse_only_shared(
        lq, vm, q_len=n_len, k_len=n_len, q_block_size=qb, k_block_size=kb, fine_frac=0.33, anchor_w=0
    )
    alo = torch.tensor([1, 0, 2], dtype=torch.int32)
    ahi = torch.tensor([1, 1, 2], dtype=torch.int32)

    o_mp = gate95.fast_multipole_flash_attention_ref(
        q, k, v, bias, k_bar, v_bar, lse_b, fi, fc, cm, km,
        scale=dim**-0.5, q_block_size=qb, k_block_size=kb, drop_cold=False,
        row_anchor_lo=alo, row_anchor_hi=ahi,
    )
    # Exact dense reference for batch 0 (which has its only non-constant block pinned by alo=ahi=1).
    s0 = (torch.einsum("hqd,hkd->hqk", q[0], k[0]) * (dim**-0.5) + bias).masked_fill(~km[0][None, None, :], float("-inf"))
    o0_ex = torch.einsum("hqk,hkd->hqd", torch.softmax(s0, dim=-1), v[0])
    err0 = float((o_mp[0] - o0_ex).norm().item() / max(float(o0_ex.norm().item()), 1e-12))
    assert err0 < 1e-5
    assert bool(torch.all(o_mp[2] == 0.0).item())


def test_drop_and_multipole_use_identical_fine_blocks_with_anchor() -> None:
    gen = torch.Generator().manual_seed(952)
    b_cnt, h_cnt, n_len, dim, qb, kb = 2, 2, 64, 32, 64, 32
    q = torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.3
    k = torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.3
    v = torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.5
    bias = torch.randn((h_cnt, n_len, n_len), generator=gen)
    km = torch.ones((b_cnt, n_len), dtype=torch.bool)
    lse_b = gate95.compute_block_lse_fast(bias, valid_k=km[0], block_size=kb)
    lq = gate95.compute_qblk_lse_fast(lse_b, q_block_size=qb)
    fi, fc, cm, _, _ = gate95.route_lse_only_shared(
        lq, torch.ones((2,), dtype=torch.bool), q_len=n_len, k_len=n_len,
        q_block_size=qb, k_block_size=kb, fine_frac=0.5, anchor_w=0,
    )
    # Pin ALL blocks [0, 1] via row_anchor -> drop_cold=True and drop_cold=False MUST match exact dense attention!
    alo = torch.zeros((b_cnt,), dtype=torch.int32)
    ahi = torch.ones((b_cnt,), dtype=torch.int32)
    k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(k, v, km, block_size=kb)
    o_dr = gate95.fast_multipole_flash_attention_ref(
        q, k, v, bias, None, None, None, fi, fc, cm, km,
        scale=dim**-0.5, q_block_size=qb, k_block_size=kb, drop_cold=True, row_anchor_lo=alo, row_anchor_hi=ahi,
    )
    o_mp = gate95.fast_multipole_flash_attention_ref(
        q, k, v, bias, k_bar, v_bar, lse_b, fi, fc, cm, km,
        scale=dim**-0.5, q_block_size=qb, k_block_size=kb, drop_cold=False, row_anchor_lo=alo, row_anchor_hi=ahi,
    )
    assert torch.allclose(o_dr, o_mp, atol=1e-5, rtol=1e-5)


def test_diffusion_hybrid_cache_and_3d_qblk_mask() -> None:
    gen = torch.Generator().manual_seed(953)
    h_cnt, n_len = 4, 77
    bias = torch.randn((h_cnt, n_len, n_len), generator=gen) * 2.0
    vk = torch.ones((n_len,), dtype=torch.bool)
    vk[73:] = False
    cache = gate95.DiffusionHybridU2LseCache(q_block_size=32, k_block_size=16, static_frac=0.20)
    cache.add_block(0, bias, valid_k=vk)
    assert cache.lse_l[0].shape == (1, h_cnt, n_len, math.ceil(n_len / 16))
    assert cache.static_fine_mask[0].shape == (h_cnt, math.ceil(n_len / 32), math.ceil(n_len / 16))
    # Every self-overlapping diagonal block must be pinned in static_fine_mask.
    assert bool(cache.static_fine_mask[0][:, 0, 0].all().item())
    assert bool(cache.static_fine_mask[0][:, 0, 1].all().item())

    # Tiered INT4 heads + O(N) LocalBandResidual(band_tiles=1) must pin adjacent covalent blocks across 32-token seams
    # and strictly reduce bias reconstruction error on the covalent diagonal and sensitive heads.
    bias_spiky = bias.clone()
    bias_spiky[2] *= 8.0
    for idx in range(n_len - 1):
        bias_spiky[:, idx, idx + 1] += 12.0
        bias_spiky[:, idx + 1, idx] += 12.0
    c_u2 = gate95.DiffusionHybridU2LseCache(q_block_size=32, k_block_size=16, static_frac=0.20)
    c_u2.add_block(0, bias_spiky, valid_k=vk)
    c_tiered = gate95.DiffusionHybridU2LseCache(
        q_block_size=32, k_block_size=16, static_frac=0.20, local_band_tiles=1, tier_int4_frac=0.25
    )
    c_tiered.add_block(0, bias_spiky, valid_k=vk)
    # Q-block 1 covers [32..63] -> must pin adjacent key block 1 ([16..31]) and block 4 ([64..76]) across block seams!
    assert bool(c_tiered.static_fine_mask[0][:, 1, 1].all().item())
    assert bool(c_tiered.static_fine_mask[0][:, 1, 4].all().item())
    err_u2 = float((c_u2.l_u2[0].float()[:, :, :73] - bias_spiky[:, :, :73]).abs().mean().item())
    err_tiered = float((c_tiered.l_u2[0].float()[:, :, :73] - bias_spiky[:, :, :73]).abs().mean().item())
    assert err_tiered < 0.6 * err_u2

    cent = torch.randn((2, n_len, 3), generator=gen) * 30.0
    qmask = gate95.compute_3d_contact_qblk_mask(cent, vk, q_block_size=32, k_block_size=16, r_cut=12.0)
    assert qmask.shape == (2, math.ceil(n_len / 32), math.ceil(n_len / 16))
    assert bool(qmask[:, 0, 0].all().item())


def test_arm_validation_and_telemetry_enforcement() -> None:
    assert gate95.validate_arms(["control_bf16", "multipole_e2e_unified_15"]) == ["ctrl_bf16", "multipole_e2e_unified_15"]
    with pytest.raises(ValueError):
        gate95.validate_arms(["unknown_arm"])

    tel = gate95.new_gate95_telemetry()
    with pytest.raises(RuntimeError):
        gate95.verify_gate95_telemetry("multipole_triattn_lse15_mxfp8", tel)
    tel["triattn_multipole_calls"] = 4
    with pytest.raises(RuntimeError):  # missing mxfp8_z_hi calls!
        gate95.verify_gate95_telemetry("multipole_triattn_lse15_mxfp8", tel)
    tel["triattn_mxfp8_z_hi_calls"] = 4
    gate95.verify_gate95_telemetry("multipole_triattn_lse15_mxfp8", tel)


def test_run_stage_check_cpu(tmp_path: Path) -> None:
    res = gate95.run_stage_check(device_str="cpu", out_dir=tmp_path)
    assert res["passed"] is True
    assert (tmp_path / "gate95_check_summary.json").is_file()
    assert res["smem_budget"]["passed"] is True
    assert res["piecewise_constant_anchor_exactness"]["passed"] is True
    assert all(res["trunk_hooks_c128_mxfp8"].values())
