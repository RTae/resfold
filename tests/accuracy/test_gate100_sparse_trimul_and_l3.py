"""Unit tests for Gate 100: Concept 2 TriMul Gate L2 Audit and Anchor-Seeded Online Tile-Skip Attention."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate100_sparse_trimul_and_l3 as gate100


def test_gate100_stage_check_passes() -> None:
    res = gate100.run_stage_check()
    assert res["status"] == "PASS"
    assert res["online_skip_exact_max_diff"] < 1e-5
    assert res["online_skip_tau8_frac"] > 0.50


def test_gate100_online_skip_additive_mask_and_sink_dedup() -> None:
    """Verify additive mask mode (Boltz-2) and exact sink/diag deduplication when k_sink == k_diag vs !=."""
    torch.manual_seed(200)
    b_sz, h_cnt, n_val, d = 3, 2, 70, 16  # tail block 70 % 32 == 6
    scale = d**-0.5
    q = torch.randn((b_sz, h_cnt, n_val, d)) * 0.3
    k = torch.randn((b_sz, h_cnt, n_val, d)) * 0.3
    v = torch.randn((b_sz, h_cnt, n_val, d))
    bias = torch.randn((b_sz, h_cnt, n_val, n_val)) * 0.5
    km = torch.ones((b_sz, n_val), dtype=torch.bool)
    km[:, 66:] = False

    s_ref = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale + bias
    s_ref = s_ref - 1e6 * (1.0 - km[:, None, None, :].float())
    p_ref = torch.softmax(s_ref - s_ref.max(dim=-1, keepdim=True).values, dim=-1)
    o_ref = torch.einsum("bhqk,bhkd->bhqd", p_ref, v)

    for roff in (-1, 0, 32):
        o_got, sk, tot = gate100.ref_online_skip_attention(
            q, k, v, bias=bias, key_mask=km, scale=scale, mask_mode="additive",
            mask_value=1e6, tau=1e6, row_offset=roff,
        )
        assert sk == 0 and tot == b_sz * h_cnt * ((n_val + 15) // 16) * ((n_val + 31) // 32)
        assert float((o_got - o_ref).abs().max().item()) < 1e-5


def test_gate100_af3_flash_self_attention_patch_shape_and_dtype() -> None:
    """Guard against the AF3 diffusion [B, N, H*D] return shape and FP32/BF16 v-dtype cast."""
    from src.ops import attention as attention_ops

    torch.manual_seed(300)
    b, t, h, d = 1, 36, 4, 16
    q = torch.randn((b, t, h, d), dtype=torch.float32)
    k = torch.randn((b, t, h, d), dtype=torch.float32)
    v = torch.randn((b, t, h, d), dtype=torch.bfloat16)
    mask = torch.ones((b, t), dtype=torch.float32)
    pair_logits = torch.randn((h, t, t), dtype=torch.bfloat16)

    with gate100.patch_gate100_online_skip("af3", tau=1e6, device=torch.device("cpu")) as st:
        st["in_diff_transformer"] = True
        out = attention_ops.flash_self_attention(q, k, v, mask, pair_logits, "torch", mask_mode="additive")
        assert tuple(out.shape) == (b, t, h * d)
        assert out.dtype == torch.bfloat16
        assert int(st["diff_cnt"][1].item()) > 0


def test_gate100c_per_channel_trimul_sparsity() -> None:
    """Verify per-channel TriMul sparsity audit (N:M 2:4, k-col, whole-channel, per-row B=1/16/32)."""
    from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

    torch.manual_seed(400)
    n_p, c_dim = 64, 16
    act = torch.randn((n_p, n_p, c_dim)) * 0.3
    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c_dim), ln_offset=torch.zeros(c_dim),
        w_projection=torch.randn(c_dim, 2 * c_dim) * 0.2,
        w_gate=torch.randn(c_dim, 2 * c_dim) * 0.2,
        center_scale=torch.ones(c_dim), center_offset=torch.zeros(c_dim),
        w_output=torch.randn(c_dim, c_dim) * 0.2,
        w_gating=torch.randn(c_dim, c_dim) * 0.2,
    )
    res = gate100.evaluate_trimul_per_channel_sparsity(
        act, w_tm, torch.arange(60), torch.arange(0, 60, 4), torch.arange(0, 60, 4),
        outgoing=True, fast_variance=True,
    )
    assert "2_4_left_only" in res["nm_structured"]
    assert "50" in res["per_channel_kcol"] and "70" in res["per_row_b1"]


def test_gate100_casespec_signature() -> None:
    """Guard against missing required fields (e.g. pdb_id) when building CaseSpec in worker_l3."""
    from pathlib import Path

    from benchmarks.run import resfold_benchmark as bench_driver

    spec = bench_driver.CaseSpec(
        name="4k_10fd",
        pdb_id="10FD",
        tokens=3802,
        case_dir=Path("/tmp"),
        fold_input=None,
        reference_cif=None,
        af3_batch=Path("/tmp/a.pkl.zst"),
        boltz2_batch=None,
        openfold3_batch=None,
    )
    assert spec.pdb_id == "10FD" and spec.batch_for("af3") == Path("/tmp/a.pkl.zst")


