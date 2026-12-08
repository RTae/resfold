"""CPU unit tests for Gate 62 (Low-rank + local-band + residual pair bias ablation)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate62_low_rank_bias_probe as g62
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model


def test_split_local_band_exact_identity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(3)
    b = torch.randn((4, 32, 32), generator=gen, dtype=torch.float32)
    idx = torch.arange(32)
    for w in (0, 1, 8, 32):
        b_band, b_off = g62.split_local_band(b, w)
        assert torch.equal(b_band + b_off, b)
        if w == 0:
            assert torch.count_nonzero(b_band) == 0
            assert torch.equal(b_off, b)
        else:
            in_band = (idx[:, None] - idx[None, :]).abs() <= w
            assert torch.count_nonzero(b_band[:, ~in_band]) == 0
            assert torch.count_nonzero(b_off[:, in_band]) == 0


def test_band_peeling_collapses_rank_on_band_plus_low_rank() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    h, n, w = 4, 64, 4
    idx = torch.arange(n)
    in_band = (idx[:, None] - idx[None, :]).abs() <= w
    b_band_full_rank = torch.where(in_band, torch.randn((h, n, n), generator=gen) * 15.0, torch.zeros((h, n, n)))

    # Plant an exact rank-4 long-range contact coupling outside the band (disjoint sequence blocks)
    u = torch.zeros((h, n, 4), dtype=torch.float32)
    v = torch.zeros((h, n, 4), dtype=torch.float32)
    u[:, :24, :] = torch.randn((h, 24, 4), generator=gen) * 1.5
    v[:, 40:, :] = torch.randn((h, 24, 4), generator=gen) * 1.5
    b_long = torch.matmul(u, v.transpose(-1, -2))
    b = b_band_full_rank + b_long

    raw_stats = g62.svd_spectrum_stats(b)
    _, b_off = g62.split_local_band(b, w)
    off_stats = g62.svd_spectrum_stats(b_off)

    assert raw_stats["r_95_max"] > 12
    assert off_stats["r_95_max"] <= 4
    assert off_stats["r_99_max"] <= 4


def test_randomized_low_rank_uv_recovers_low_rank_matrix() -> None:
    gen = torch.Generator(device="cpu").manual_seed(19)
    h, n, r = 4, 64, 8
    u_true = torch.randn((h, n, r), generator=gen, dtype=torch.float32)
    v_true = torch.randn((h, n, r), generator=gen, dtype=torch.float32)
    mat = torch.matmul(u_true, v_true.transpose(-1, -2))

    u_hat, v_hat, s_top = g62.randomized_low_rank_uv(mat, r, n_iter=1, oversample=8, seed=7)
    rec = torch.matmul(u_hat, v_hat.transpose(-1, -2))
    rel_err = float((rec - mat).norm().item()) / float(mat.norm().item())
    assert rel_err < 1e-4

    s_exact = torch.stack([torch.linalg.svdvals(mat[i])[:r] for i in range(h)])
    sv_rel = float((s_top - s_exact).abs().max().item()) / float(s_exact.max().item())
    assert sv_rel < 1e-4


def test_rotate_rank_hadamard_preserves_inner_product_and_flattens_outliers() -> None:
    gen = torch.Generator(device="cpu").manual_seed(29)
    h, n, r = 4, 64, 32
    u_base = torch.randn((h, n, r), generator=gen, dtype=torch.float32) * 0.1
    v_base = torch.randn((h, n, r), generator=gen, dtype=torch.float32) * 0.1

    # Regime 1: extreme channel-0 spike (50x): orthogonality, kurtosis drop, and per-col > per-row
    u_50 = u_base.clone()
    v_50 = v_base.clone()
    u_50[:, :, 0] *= 50.0
    v_50[:, :, 0] *= 50.0
    u_rot, v_rot = g62.rotate_rank_hadamard(u_50, v_50, seed=42)
    ref_50 = torch.matmul(u_50, v_50.transpose(-1, -2))
    rot_50 = torch.matmul(u_rot, v_rot.transpose(-1, -2))
    assert float((rot_50 - ref_50).norm().item()) / float(ref_50.norm().item()) < 1e-5
    assert g62.channel_kurtosis(u_rot) < 0.25 * g62.channel_kurtosis(u_50)

    err_tail_row = float((g62.quant_int4_per_row(u_50)[:, :, 1:] - u_50[:, :, 1:]).norm().item())
    err_tail_col = float((g62.quant_int4_per_col(u_50)[:, :, 1:] - u_50[:, :, 1:]).norm().item())
    assert err_tail_col < 0.25 * err_tail_row

    # Regime 2: moderate channel-0 spike (8x, ~67% energy vs 33% tail): Hadamard beats plain per-row INT4
    u_mod = u_base.clone()
    v_mod = v_base.clone()
    u_mod[:, :, 0] *= 8.0
    v_mod[:, :, 0] *= 8.0
    u_mod_rot, v_mod_rot = g62.rotate_rank_hadamard(u_mod, v_mod, seed=42)
    ref_mod = torch.matmul(u_mod, v_mod.transpose(-1, -2))
    err_plain_mod = float(
        (torch.matmul(g62.quant_int4_per_row(u_mod), g62.quant_int4_per_row(v_mod).transpose(-1, -2)) - ref_mod).norm().item()
    )
    err_rot_mod = float(
        (
            torch.matmul(g62.quant_int4_per_row(u_mod_rot), g62.quant_int4_per_row(v_mod_rot).transpose(-1, -2))
            - ref_mod
        ).norm().item()
    )
    assert err_rot_mod < err_plain_mod


def test_exact_residual_closure_is_lossless() -> None:
    gen = torch.Generator(device="cpu").manual_seed(37)
    r_cnt, h, n, d = 6, 4, 64, 32
    q = torch.randn((r_cnt, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    k = torch.randn((r_cnt, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    v = torch.randn((r_cnt, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    km = torch.ones((r_cnt, n), dtype=torch.bool)
    km[:, 56:] = False
    bias = g62._make_synthetic_bias(n, h, torch.device("cpu"), gen)

    res = g62.evaluate_bias_low_rank_ablation(q, k, v, bias, km, mask_mode="where", seed=1)
    exact_arm = res["residual_closure_arms"]["w32_r32_plain_int8__exact_lossless"]
    assert exact_arm["vs_bias_null"]["worst"] < 1e-6
    assert exact_arm["vs_bias_null"]["pass_ruleB"]
    assert exact_arm["vs_bias_null"]["pass_rule7"]


def test_dry_cli_roundtrip_and_schema(tmp_path: Path) -> None:
    out_path = tmp_path / "gate62_dry.json"
    rc = g62.main(["--dry", "--device", "cpu", "--out", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["gate"] == "gate62"
    assert payload["mode"] == "dry"
    assert payload["passed"] is True
    dry_m = payload["models"]["synthetic_dry"]
    assert dry_m["cost_projection"]["entries"]
    for sec in ("triattn_summary", "diffusion_summary"):
        assert sec in dry_m
        assert dry_m[sec]["spectrum_by_band"]
        assert dry_m[sec]["factor_quant_summary"]
        assert dry_m[sec]["residual_closure_summary"]


def test_boltz2_probe_offload_parses_valid_residency() -> None:
    offload = g62._boltz2_probe_offload()
    residency = boltz2_model.residency_from_offload(offload)
    assert residency.pinned("pair", "diffusion")
    assert residency.pinned("pair", "confidence")


def test_boltz2_probe_sampling_steps_accepted_by_schedule() -> None:
    sigmas = boltz2_dm.sample_schedule(
        g62.BOLTZ2_PROBE_SAMPLING_STEPS,
        boltz2_model.Boltz2Config(),
        device=torch.device("cpu"),
    )
    assert sigmas.shape == (g62.BOLTZ2_PROBE_SAMPLING_STEPS + 1,)
    assert bool(torch.isfinite(sigmas).all().item())
