"""CPU unit tests for Gate 63 (channel-basis low-rank + selective tail residual probe)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate63_channel_basis_bias_probe as g63
from src.models.boltz2 import model as boltz2_model


def test_channel_bases_level1_exact_identity_and_rank_deficiency() -> None:
    """Verify full-rank and rank-deficient cases match FP32 attention output at r = C."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    n, c, h, d, n_blocks = 20, 24, 4, 12, 2
    h_tot = n_blocks * h

    # Construct rank-deficient activations (rank 12 inside C=24) with strong per-row shifts.
    z_lat = torch.randn((n, n, 12), generator=gen, dtype=torch.float32)
    m_mix = torch.randn((12, c), generator=gen, dtype=torch.float32)
    z_act = z_lat @ m_mix + torch.randn((n, 1, c), generator=gen, dtype=torch.float32) * 5.0
    w_all = torch.randn((c, h_tot), generator=gen, dtype=torch.float32)

    bases = g63.compute_channel_bases(z_act, w_all, num_heads=h, row_chunk=7)
    q = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    k = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    v = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.4

    cols = slice(0, h)
    bias_ref = (z_act @ w_all[:, cols]).permute(2, 0, 1)
    ref_out = g63._fp32_attn(q, k, v, bias_ref, None, mask_mode="additive")

    for name in g63.BASIS_ORDER:
        basis = bases[name]
        assert basis.identity_rel_frob_err < 1e-5, f"{name} identity err {basis.identity_rel_frob_err}"
        z_prime = g63._compute_z_prime(z_act, basis, torch.device("cpu"), row_chunk=7)
        bias_rec = g63._project_bias_layer(z_prime, basis.w_dec[:, cols], row_chunk=7)
        rec_out = g63._fp32_attn(q, k, v, bias_rec, None, mask_mode="additive")
        rel_out = float((rec_out - ref_out).norm().item()) / max(float(ref_out.norm().item()), 1e-12)
        assert rel_out < 1e-5, f"{name} attention output err {rel_out}"


def test_channel_bases_handle_c_gt_h_tot_without_error() -> None:
    """Verify full SVD shape construction handles C > H_tot cleanly."""
    gen = torch.Generator(device="cpu").manual_seed(13)
    z_act = torch.randn((16, 16, 20), generator=gen, dtype=torch.float32)
    w_all = torch.randn((20, 12), generator=gen, dtype=torch.float32)
    bases = g63.compute_channel_bases(z_act, w_all, num_heads=4)
    for name, basis in bases.items():
        assert tuple(basis.t_enc.shape) == (20, 20), name
        assert tuple(basis.w_dec.shape) == (20, 12), name
        assert basis.identity_rel_frob_err < 1e-5, name


def test_channel_concentration_and_rc_row_shift_suppression() -> None:
    """Verify synthetic rank-8 W+Z concentrates in <= 8 channels and beats raw_channels."""
    gen = torch.Generator(device="cpu").manual_seed(21)
    n, c, h, n_blocks = 32, 32, 8, 4
    h_tot = n_blocks * h

    # True signal lives in an 8D orthogonal subspace; add dense mixing and huge row-mean drift.
    q_orth, _ = torch.linalg.qr(torch.randn((c, c), generator=gen, dtype=torch.float64))
    sub = q_orth[:, :8].float()  # [C, 8]
    u_lat = torch.randn((n, n, 8), generator=gen, dtype=torch.float32)
    row_shift_dir = q_orth[:, 8].float()  # orthogonal 9th dir carrying massive row mean
    row_shifts = torch.randn((n, 1, 1), generator=gen, dtype=torch.float32) * 50.0 * row_shift_dir.view(1, 1, c)
    z_act = u_lat @ sub.t() + row_shifts

    w_lat = torch.randn((8, h_tot), generator=gen, dtype=torch.float32)
    w_row = row_shift_dir[:, None] @ torch.randn((1, h_tot), generator=gen, dtype=torch.float32) * 2.0
    w_all = sub @ w_lat + w_row

    bases = g63.compute_channel_bases(z_act, w_all, num_heads=h)
    assert bases["rc_cov_svd"].energy_stats["rc_r_95"] <= 8
    assert bases["weight_svd"].energy_stats["rc_r_95"] <= 9
    assert bases["raw_channels"].energy_stats["rc_r_95"] > 12
    # act_cov_svd sees the huge row-shift direction in raw Gram, while rc_cov_svd ignores it.
    assert bases["rc_cov_svd"].energy_stats["rc_cum_energy"]["r_8"] >= bases["act_cov_svd"].energy_stats["rc_cum_energy"]["r_8"] - 1e-4


def test_quantizers_and_hadamard_roundtrip() -> None:
    """Verify u2_max exact peak preservation, channel quantizers, and padded Hadamard inverse."""
    gen = torch.Generator(device="cpu").manual_seed(29)
    for width in (16, 32, 48, 64):
        x = torch.randn((8, 12, width), generator=gen, dtype=torch.float32)
        if width >= 32:
            q2 = g63.quant_u2_max_anchored(x, group_size=32)
            # Every full 32-entry group preserves its exact maximum.
            assert torch.allclose(q2[..., :32].amax(dim=-1), x[..., :32].amax(dim=-1), atol=1e-6)
        for fmt in ("fp32", "bf16", "int8_g32", "int4_g32", "had_int4_g32"):
            q = g63.quant_z_channels(x, fmt, seed=5, row_chunk=4)
            assert q.shape == x.shape
            assert bool(torch.isfinite(q).all().item())

        # Verify unquantized Hadamard inverse exactness on arbitrary rank width (16, 48, ...).
        rot = g63.rand_block_hadamard(x, block=32, seed=5)
        h_mat = g63.hadamard_matrix(32, x.device)
        signs = g63._hadamard_signs(rot.shape[-1], 5, x.device)
        inv = ((rot.unflatten(-1, (-1, 32)) @ h_mat).flatten(-2) * signs)[..., :width]
        assert float((inv - x).abs().max().item()) < 1e-5


def test_evaluate_ablation_and_selective_residuals_on_non_tile_aligned_n() -> None:
    """Verify full ablation pipeline including non-multiple-of-16 N and residual monotonic improvement."""
    gen = torch.Generator(device="cpu").manual_seed(43)
    n, c, h, d, n_blocks = 20, 32, 4, 16, 3
    h_tot = n_blocks * h

    # 8 dominant shared modes + 8 sparse head-concentrated tail modes + tiny noise.
    z_act = torch.randn((n, n, c), generator=gen, dtype=torch.float32)
    w_all = torch.zeros((c, h_tot), dtype=torch.float32)
    w_all[:8, :] = torch.randn((8, h_tot), generator=gen, dtype=torch.float32) * 1.5
    w_all[8:20, :4] = torch.randn((12, 4), generator=gen, dtype=torch.float32) * 0.8
    w_all[8:, 4:] = torch.randn((c - 8, h_tot - 4), generator=gen, dtype=torch.float32) * 0.05

    captures = [
        {
            "layer": b,
            "q": torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.5,
            "k": torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.5,
            "v": torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.5,
        }
        for b in range(n_blocks)
    ]

    res = g63.evaluate_channel_basis_ablation(
        z_act, w_all, captures, num_heads=h,
        eval_ranks=(8, 16, 32), q2_ranks=(8, 16, 32), q3_ranks=(8,),
        q3_blk_topk=(4, 12), q3_head_topk=(0.35,), q3_peak_tile_topk=(0.25,), seed=1,
    )
    arms = res["arms_summary"]

    # Full-rank r=32 FP32 passes Rule B for every basis (Level-1 identity on real attention).
    for bname in g63.BASIS_ORDER:
        full_arm = arms[f"q1__{bname}__r32__fp32"]
        assert full_arm["bias_ruleB_pass"] == n_blocks, (bname, full_arm)
        assert full_arm["bias_worst_ratio_max"] < 1e-2

    # Residual closure (blk_topk, head_topk, peak_tile_topk) improves over base-only INT8 at r=8.
    base_key = "q2__rc_cov_svd__r8__int8_g32"
    base_worst = arms[base_key]["bias_worst_ratio_max"]
    assert arms["q3__rc_cov_svd__r8__int8_g32__blk_topk_12"]["bias_worst_ratio_max"] < base_worst
    assert arms["q3__rc_cov_svd__r8__int8_g32__head_topk_35"]["bias_worst_ratio_max"] <= base_worst
    assert arms["q3__rc_cov_svd__r8__int8_g32__peak_tile_25"]["bias_worst_ratio_max"] <= base_worst


def test_cost_projection_and_dry_cli_schema(tmp_path: Path) -> None:
    """Verify M=1/M=5 analytical cost projection and --dry CLI JSON schema."""
    rc = g63.main(["--dry", "--device", "cpu", "--out-dir", str(tmp_path)])
    assert rc == 0
    out_file = tmp_path / "gate63_results.json"
    assert out_file.is_file()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["gate"] == 63
    assert payload["mode"] == "dry"
    dry_m = payload["models"]["synthetic_dry"]
    for bname in g63.BASIS_ORDER:
        assert bname in dry_m["bases"]
        assert "block_tail_concentration" in dry_m["bases"][bname]
    assert dry_m["arms_summary"]
    assert dry_m["per_layer_arms"]

    entries = dry_m["cost_projection"]["entries"]
    assert {(e["tokens"], e["samples_M"]) for e in entries} == {
        (n, m) for n in (2048, 4096, 8192, 10000, 16384) for m in (1, 5)
    }
    # Check FLOP ratio scales cleanly inversely with M=5 vs M=1.
    e_m1 = next(e for e in entries if e["tokens"] == 8192 and e["samples_M"] == 1)
    e_m5 = next(e for e in entries if e["tokens"] == 8192 and e["samples_M"] == 5)
    f1 = next(f for f in e_m1["formats"] if f["format"] == "chan_z_int4_g32_r32")
    f5 = next(f for f in e_m5["formats"] if f["format"] == "chan_z_int4_g32_r32")
    assert abs(f1["extra_proj_qk_flop_ratio"] - 5.0 * f5["extra_proj_qk_flop_ratio"]) < 1e-3

    # Also verify full AF3/Boltz-2 (24x16=384 heads) cost projection delivers >= 7x VRAM cut at r=32 INT4.
    full_proj = g63.build_cost_projection()
    full_m1 = next(e for e in full_proj["entries"] if e["tokens"] == 8192 and e["samples_M"] == 1)
    full_r32_i4 = next(f for f in full_m1["formats"] if f["format"] == "chan_z_int4_g32_r32")
    assert full_r32_i4["vram_vs_u2max_L"] >= 7.0


def test_boltz2_probe_offload_parses_valid_residency() -> None:
    offload = g63._boltz2_probe_offload()
    residency = boltz2_model.residency_from_offload(offload)
    assert residency.pinned("pair", "diffusion")
    assert residency.pinned("pair", "confidence")


def test_capture_hook_symbols_and_projection_shapes() -> None:
    """Verify exact AF3 & Boltz-2 hook helpers exist and produce [1, H, N_v, D] projections."""
    assert callable(g63.linear)
    assert callable(g63.af3_blocks.adaptive_layernorm)
    assert callable(g63.boltz2_atom_attn.adaln)
    assert callable(g63.boltz2_atom_attn._linear)

    class _MockScope:
        def __init__(self, table: dict, prefix: str = "") -> None:
            self._table = table
            self._prefix = prefix

        def child(self, name: str) -> _MockScope:
            return _MockScope(self._table, f"{self._prefix}{name}.")

        def get(self, sub: str, leaf: str | None = None):
            key = f"{self._prefix}{sub}" if leaf is None else (f"{self._prefix}{sub}", leaf)
            return self._table[key]

    gen = torch.Generator(device="cpu").manual_seed(63)
    n, n_v, c_x, c_s, h, d = 10, 7, 16, 12, 4, 4
    valid_idx = torch.arange(n_v)

    af3_tbl = {
        ("single_cond_layer_norm", "scale"): torch.ones(c_s),
        ("single_cond_scale", "weights"): torch.randn((c_s, c_x), generator=gen),
        ("single_cond_scale", "bias"): torch.zeros(c_x),
        ("single_cond_bias", "weights"): torch.randn((c_s, c_x), generator=gen),
        ("q_projection", "weights"): torch.randn((c_x, h, d), generator=gen),
        ("q_projection", "bias"): torch.zeros((h, d)),
        ("k_projection", "weights"): torch.randn((c_x, h, d), generator=gen),
        ("v_projection", "weights"): torch.randn((c_x, h, d), generator=gen),
    }
    x_af3 = torch.randn((n, c_x), generator=gen)
    sc_af3 = torch.randn((n, c_s), generator=gen)
    x_n = g63.af3_blocks.adaptive_layernorm(_MockScope(af3_tbl), x_af3, sc_af3, name="")
    q_af3 = g63.linear(x_n, af3_tbl[("q_projection", "weights")], af3_tbl[("q_projection", "bias")]).float()
    assert tuple(q_af3[valid_idx].permute(1, 0, 2).unsqueeze(0).shape) == (1, h, n_v, d)

    b2_tbl = {
        "adaln.s_norm.weight": torch.ones(c_x),
        "adaln.s_scale.weight": torch.randn((c_x, c_x), generator=gen),
        "adaln.s_scale.bias": torch.zeros(c_x),
        "adaln.s_bias.weight": torch.randn((c_x, c_x), generator=gen),
        "pair_bias_attn.proj_q.weight": torch.randn((h * d, c_x), generator=gen),
        "pair_bias_attn.proj_q.bias": torch.zeros(h * d),
    }
    a_b2 = torch.randn((1, n, c_x), generator=gen)
    s_b2 = torch.randn((1, n, c_x), generator=gen)
    b2_scope = _MockScope(b2_tbl)
    b_in = g63.boltz2_atom_attn.adaln(b2_scope.child("adaln"), a_b2, s_b2)
    q_b2 = g63.boltz2_atom_attn._linear(b2_scope.child("pair_bias_attn"), "proj_q", b_in, bias=True).view(-1, h, d).float()
    assert tuple(q_b2[valid_idx].permute(1, 0, 2).unsqueeze(0).shape) == (1, h, n_v, d)
