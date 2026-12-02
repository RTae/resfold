"""Unit and dry-run tests for Gate 44 Probe 1 (H1 custom FP/MXINT, H2 N:M sparsity, H4 2D symmetry)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import triop_xray_probe as probe


def test_custom_fp_grids_e2m3_e3m2_e2m5_e3m4_ufp6_and_max():
    # Exact OCP MXFP6 E2M3 values (bias=1, emax=2, max=7.5)
    assert probe.custom_fp_max(2, 3, finite_all=True) == 7.5
    assert probe.custom_fp_max(3, 2, finite_all=True) == 28.0
    assert probe.custom_fp_max(2, 5, finite_all=True) == 7.875
    assert probe.custom_fp_max(3, 4, finite_all=True) == 31.0
    assert probe.custom_fp_max(2, 4, finite_all=True) == 7.75
    assert probe.custom_fp_max(3, 3, finite_all=True) == 30.0

    e2m3_exact = torch.tensor(
        [-7.5, -4.0, -3.75, -2.0, -1.875, -1.0, -0.875, -0.125, 0.0, 0.125, 0.875, 1.0, 1.875, 2.0, 3.75, 7.5]
    )
    assert torch.equal(probe.round_custom_fp(e2m3_exact, 2, 3), e2m3_exact)
    assert torch.equal(
        probe.round_custom_fp(torch.tensor([-100.0, 100.0]), 2, 3),
        torch.tensor([-7.5, 7.5]),
    )
    assert torch.equal(
        probe.round_custom_fp(torch.tensor([-100.0, 100.0]), 3, 2),
        torch.tensor([-28.0, 28.0]),
    )
    # Unsigned UFP6 clamps negatives to zero and represents [0, 7.75]
    u_vals = torch.tensor([-2.0, 0.0, 0.0625, 1.0625, 7.75, 20.0])
    assert torch.equal(
        probe.round_custom_fp(u_vals, 2, 4, unsigned=True),
        torch.tensor([0.0, 0.0, 0.0625, 1.0625, 7.75, 7.75]),
    )


def test_mxint_beats_mxfp8_on_flat_gaussian_distribution_h1():
    # On flat zero-mean Gaussian tensors, 6-bit integer/mantissa allocation (INT6, 5 mag bits) beats or rivals
    # 8-bit MXFP8 (3 mantissa bits + coarse UE8M0 power-of-2 scale)
    g = torch.Generator().manual_seed(13)
    x = torch.randn((16, 128), generator=g) * 0.3
    q_mxfp8 = probe.quant_mx_custom(x, "mxfp8_e4m3_1x32", 32)
    q_int6 = probe.quant_mx_custom(x, "int6_1x32", 32)
    q_mxint6 = probe.quant_mx_custom(x, "mxint6_1x32", 32)
    q_mxint8 = probe.quant_mx_custom(x, "mxint8_1x32", 32)

    err_mxfp8 = float((q_mxfp8 - x).pow(2).mean().sqrt().item())
    err_int6 = float((q_int6 - x).pow(2).mean().sqrt().item())
    err_mxint6 = float((q_mxint6 - x).pow(2).mean().sqrt().item())
    err_mxint8 = float((q_mxint8 - x).pow(2).mean().sqrt().item())

    assert err_int6 < err_mxfp8
    assert err_mxint8 < err_mxfp8
    assert torch.isfinite(q_mxint6).all() and err_mxint6 > 0.0

    # Peak-anchored bias quantizers obey valid mask & UE8M0 non-clipping property
    b = (torch.randn((2, 48), generator=g) * 0.4 - 8.0)
    b[:, 40:] = 1e4
    valid = (torch.arange(48) < 40)[None, :].expand(2, 48)
    for bfmt in ("bias_uint6_peak", "bias_mxuint6_peak", "bias_ufp6_e2m4_peak", "bias_mxfp6_e2m3_peak"):
        bq = probe.encode_bias_peak_custom(b, valid, bfmt, 32)
        assert float((bq[:, :40] - b[:, :40]).abs().max()) < 0.5
        assert torch.equal(bq[:, 40:], b[:, 40:])


def test_prune_nm_last_exact_counts_tail_and_masks():
    g = torch.Generator().manual_seed(29)
    # Use length 35 (non-multiple of 8) with valid prefix 30 to test padding & masking
    x = torch.randn((3, 35), generator=g)
    x[:, 30:] = 1e3
    valid = (torch.arange(35) < 30)[None, :].expand(3, 35)

    for nk, mg in ((2, 4), (4, 8), (1, 4), (2, 8)):
        p = probe.prune_nm_last(x, nk, mg, valid)
        assert float(p[:, 30:].abs().max()) == 0.0
        # Every full group in valid region [0:24] has at most nk nonzeros
        full_n = (30 // mg) * mg
        nz = (p[:, :full_n].unflatten(-1, (-1, mg)) != 0).sum(dim=-1)
        assert int(nz.max().item()) <= nk
        assert int(nz.min().item()) == nk

    u = probe.prune_unstructured_last(x, 0.5, valid)
    assert float(u[:, 30:].abs().max()) == 0.0
    assert int((u[:, :30] != 0).sum(dim=-1).unique().item()) == 15


def test_symmetry_stats_2d_exact_orthogonality_and_far32():
    g = torch.Generator().manual_seed(37)
    n, v_n, c = 64, 52, 8
    raw = torch.randn((c, n, n), generator=g)
    sym = 0.5 * (raw + raw.transpose(-1, -2))
    anti = 0.5 * (raw - raw.transpose(-1, -2))
    valid_idx = torch.arange(v_n)

    s_sym = probe.symmetry_stats_2d(sym, valid_idx, channels_last=False, diag_half_width=16)
    s_anti = probe.symmetry_stats_2d(anti, valid_idx, channels_last=False, diag_half_width=16)
    s_raw = probe.symmetry_stats_2d(raw, valid_idx, channels_last=False, diag_half_width=16)

    assert abs(s_sym["sym_energy_share"] - 1.0) < 1e-4
    assert abs(s_anti["sym_energy_share"] - 0.0) < 1e-4
    assert abs(s_raw["sym_energy_share"] + s_raw["anti_energy_share"] - 1.0) < 1e-4
    # Channels-last layout agrees identically with channels-first
    s_raw_cl = probe.symmetry_stats_2d(raw.permute(1, 2, 0), valid_idx, channels_last=True, diag_half_width=16)
    assert s_raw_cl["sym_energy_share"] == s_raw["sym_energy_share"]
    assert s_raw_cl["far16_sym_share"] == s_raw["far16_sym_share"]


def test_triop_xray_cli_dry_run_schema(tmp_path: Path):
    out_json = tmp_path / "p1_dry.json"
    rc = probe.main(["--dry-run", "--out", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate44-probe1-triop-xray"
    ta = blob["dry_cell"]["triattn"]
    tm = blob["dry_cell"]["trimul"]
    for key in ("h1_bias_arms", "h1_qk_arms", "h1_pv_arms", "h4_symmetry", "h4_bias_split_arms"):
        assert key in ta
    assert "mxint6_1x32" in ta["h1_qk_arms"] and "mxfp6_e2m3_1x32" in ta["h1_qk_arms"]
    assert "sym_bf16__anti_drop_0bit" in ta["h4_bias_split_arms"]
    assert "nm_2_4_right__bf16" in tm["h2_nm_arms"]
    assert "nm_2_4_keep_diag32_right__int8" in tm["h2_nm_arms"]
