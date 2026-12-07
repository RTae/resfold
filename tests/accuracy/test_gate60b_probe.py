"""CPU unit tests for Gate 60b (Block-Hadamard TriMul & Exact Centered CS TriAttn Pruning)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as g60
from benchmarks.accuracy import gate60b_hadamard_trimul_and_exact_triattn_probe as g60b


def test_block_hadamard_exact_orthogonality_and_kurtosis_cut() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    a = torch.randn((4, 12, 70), generator=gen, dtype=torch.float32) * 0.2
    b = torch.randn((4, 18, 70), generator=gen, dtype=torch.float32) * 0.2
    # Inject extreme diagonal spikes (high kurtosis)
    a[:, :, 0] += 25.0
    b[:, :, 0] += 25.0
    a[:, :, 65] -= 18.0
    b[:, :, 65] -= 18.0

    raw_mm = torch.bmm(a, b.transpose(1, 2))
    ah = g60b.block_hadamard(a, 64)
    bh = g60b.block_hadamard(b, 64)
    assert ah.shape[-1] == 128
    rot_mm = torch.bmm(ah, bh.transpose(1, 2))
    rel_err = (raw_mm - rot_mm).abs().max().item() / raw_mm.abs().max().item()
    assert rel_err < 1e-5

    assert g60._kurtosis(ah) < g60._kurtosis(a) / 3.0


def test_per_channel_nvfp4_and_exact_int4_nibble_split() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    # 1e8x dynamic range imbalance pushes global NVFP4 below E4M3 2^-9 scale floor on channel 1
    ch0 = torch.randn((1, 8, 64), generator=gen) * 1000.0
    ch1 = torch.randn((1, 8, 64), generator=gen) * 1e-5
    x = torch.cat([ch0, ch1], dim=0)

    err_global = (g60.quant_nvfp4(x, 16)[1] - x[1]).pow(2).sum().sqrt().item()
    err_per_ch = (g60b.quant_nvfp4_per_channel(x, 16)[1] - x[1]).pow(2).sum().sqrt().item()
    assert err_per_ch * 10.0 < err_global

    # Bit-exact signed INT4+INT4 nibble split over 1x32 groups
    grid_vals = torch.linspace(-1.0, 1.0, 256).reshape(2, 2, 64)
    hi, lo = g60b.quant_int4_int4_split(grid_vals, group_size=32)
    grp = grid_vals.unflatten(-1, (-1, 32))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 119.0).clamp_min(1e-30)
    expected = (torch.clamp(torch.round(grp / scale), -119.0, 119.0) * scale).flatten(-2)
    assert ((hi + lo) - expected).abs().max().item() < 1e-6

    # 2-term INT4+INT4 beats hi*hi strongly
    w = torch.randn((2, 8, 64), generator=gen)
    y = torch.randn((2, 10, 64), generator=gen)
    w_h, w_l = g60b.quant_int4_int4_split(w, 32)
    y_h, y_l = g60b.quant_int4_int4_split(y, 32)
    ref = torch.bmm(w, y.transpose(1, 2))
    err_hi = (torch.bmm(w_h, y_h.transpose(1, 2)) - ref).norm().item()
    err_2t = (
        torch.bmm(w_h, y_h.transpose(1, 2))
        + torch.bmm(w_h, y_l.transpose(1, 2))
        + torch.bmm(w_l, y_h.transpose(1, 2))
        - ref
    ).norm().item()
    assert err_2t * 10.0 < err_hi


def test_centered_cs_bound_soundness_and_online_flash_parity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(23)
    r, h, n_v, d = 4, 2, 130, 32
    bq, bk = 16, 64

    # Clustered keys with negative off-cluster bias so sorting packs high-bias keys in tile 0
    q = torch.randn((r, h, n_v, d), generator=gen) * 0.5
    k = torch.randn((r, h, n_v, d), generator=gen) * 0.15
    v = torch.randn((r, h, n_v, d), generator=gen)
    bias = torch.full((h, n_v, n_v), -13.0)
    bias[:, :, :32] = 5.0
    km = torch.ones((r, n_v), dtype=torch.bool)
    km[:, -4:] = False

    # 1. Online tile simulator ("all" arm) must match _fp32_attn identically in both mask modes
    for mmode in ("where", "additive"):
        ref = g60._fp32_attn(q, k, v, bias, km, mask_mode=mmode)
        sim, _ = g60b._run_online_tile_suite(
            q, k, v, bias, km,
            mask_mode=mmode, bq=bq, bk=bk, sorted_by_bias=True,
            arm_specs=(("all", "all", 99.0),),
        )
        assert (sim["all"]["out"] - ref).abs().max().item() < 2e-5
        assert sim["all"]["skip_frac"] == 0.0

    # 2. Rigorous mathematical soundness of compute_centered_cs_tile_bound (zero violations)
    q_blk = q[:, :, :bq, :]
    q_norm = q_blk.norm(dim=-1)
    k_tile = k[:, :, :bk, :]
    valid_k = km[:, None, :bk].expand(r, h, bk)
    b_tile_j = bias[:, :bq, :bk].amax(dim=-1)[None].expand(r, h, bq)
    ub, cratio = g60b.compute_centered_cs_tile_bound(q_blk, q_norm, k_tile, valid_k, b_tile_j, d**-0.5)
    exact_logits = torch.matmul(q_blk, k_tile.transpose(-1, -2)) * (d**-0.5) + bias[:, :bq, :bk].unsqueeze(0)
    exact_max = exact_logits.masked_fill(~valid_k.unsqueeze(2), float("-inf")).amax(dim=-1)
    assert float((ub + 1e-4 - exact_max).min().item()) >= 0.0
    assert 0.0 < float(cratio.mean().item()) < 1.5

    # 3. Verify sorted cs_kcent_d12 skips >= 40% tiles with near-zero error
    # Scatter high-bias keys to tail positions to confirm sorting helps over unsorted
    perm_scatter = torch.randperm(n_v, generator=gen)
    k_scat = k[:, :, perm_scatter, :]
    v_scat = v[:, :, perm_scatter, :]
    bias_scat = bias[:, :, perm_scatter]
    km_scat = km[:, perm_scatter]
    ref_scat = g60._fp32_attn(q, k_scat, v_scat, bias_scat, km_scat, mask_mode="where")

    sorted_res, _ = g60b._run_online_tile_suite(
        q, k_scat, v_scat, bias_scat, km_scat,
        mask_mode="where", bq=16, bk=64, sorted_by_bias=True,
        arm_specs=(("s_d12", "cs_kcent", 12.0),),
    )
    unsorted_res, _ = g60b._run_online_tile_suite(
        q, k_scat, v_scat, bias_scat, km_scat,
        mask_mode="where", bq=16, bk=64, sorted_by_bias=False,
        arm_specs=(("u_d12", "cs_kcent", 12.0),),
    )
    assert sorted_res["s_d12"]["skip_frac"] >= 0.40
    assert sorted_res["s_d12"]["skip_frac"] > unsorted_res["u_d12"]["skip_frac"]
    assert (sorted_res["s_d12"]["out"] - ref_scat).abs().max().item() < 1e-4


def test_gate60b_cli_dry_run_writes_valid_json(tmp_path: Path) -> None:
    out_path = tmp_path / "gate60b_dry.json"
    rc = g60b.main(["--dry", "--device", "cpu", "--out", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["gate"] == "gate60b"
    assert data["passed"] is True
    dry = data["models"]["synthetic_dry"]
    assert "h64_nvfp4" in dry["trimul_summary"]
    assert "h64_mxfp8_1x32" in dry["trimul_summary"]
    assert "int8_per_row" in dry["trimul_summary"]
    assert "full_elem_d12" in dry["triattn_summary"]["elem"]
    assert "sorted_bq16_cs_kcent_d14" in dry["triattn_summary"]["tile"]
