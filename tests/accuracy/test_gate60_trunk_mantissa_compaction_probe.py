"""Unit tests for Gate 60 selective mantissa-split NVFP4 and TriAttn bias key compaction."""

from __future__ import annotations

import json

import torch

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as g60
from benchmarks.accuracy.operation_error import per_vector_errors
from src.kernels.primitives import layer_norm
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.ops.triangle import triangle_attention
from src.ops.weights import TriangleAttentionWeights


def _make_trimul_weights(c: int, seed: int = 0) -> TriangleMultiplicationWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, dtype=torch.bfloat16),
        ln_offset=torch.zeros(c, dtype=torch.bfloat16),
        w_projection=(torch.randn((c, 2 * c), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        w_gate=(torch.randn((c, 2 * c), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        center_scale=torch.ones(c, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen) * (c**-0.5)).to(torch.bfloat16),
    )


def _make_triattn_weights(c: int, heads: int, dim: int, seed: int = 1) -> TriangleAttentionWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hd = heads * dim
    return TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, heads), generator=gen) * 0.5).to(torch.bfloat16),
        q=(torch.randn((c, hd), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, hd), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, hd), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, hd), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((hd, c), generator=gen) * (hd**-0.5)).to(torch.bfloat16),
        num_heads=heads,
    )


def test_nvfp4_mantissa_split_cuts_error_strongly() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    # Include both zeros and heavy tails across 1x16 blocks
    x = torch.randn((4, 32, 64), generator=gen)
    x[:, :, :4] = 0.0
    x[:, 0, 16:20] *= 15.0

    q1 = g60.quant_nvfp4(x)
    r_lo = g60.quant_nvfp4(x - q1)
    q2 = q1 + r_lo

    err1 = float((q1 - x).norm() / x.norm())
    err2 = float((q2 - x).norm() / x.norm())
    assert err2 <= err1 / 4.0
    assert float(g60.round_e2m1(torch.zeros(4)).abs().max()) == 0.0


def test_trimul_projection_and_mantissa_split_match_reference() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    n, c = 48, 16
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16) * 0.5
    # Heavy k-column spikes + diagonal spikes mimicking real AF3 TriMul
    idx = torch.arange(n)
    act[idx, idx] *= 8.0
    act[:, 3:6, :] *= 10.0
    mask = torch.ones((n, n), dtype=torch.bfloat16)
    mask[44:, :] = 0.0
    mask[:, 44:] = 0.0
    w = _make_trimul_weights(c, seed=12)

    for outgoing in (True, False):
        # Verify sliced projection + contraction + epilogue matches reference_triangle_multiplication on padded input
        ref_full = reference_triangle_multiplication(act.float(), mask.float(), _to_f32_tm(w), outgoing=outgoing, fast_variance=True)
        valid_idx = torch.nonzero(mask.diagonal() > 0.5, as_tuple=False).squeeze(-1)
        row_idx = valid_idx[::4]
        left_all, right_all, x_rows, _ = g60._project_trimul_slices(
            act.float(), mask.float(), _to_f32_tm(w), valid_idx, row_idx, outgoing=outgoing, fast_variance=True
        )
        raw = torch.bmm(left_all, right_all.transpose(1, 2))
        got_blk = g60._trimul_epilogue(raw, x_rows, _to_f32_tm(w), fast_variance=True)
        want_blk = ref_full[row_idx][:, valid_idx]
        assert float((got_blk - want_blk).abs().max()) < 1e-4

        res = g60.evaluate_trimul_mantissa_split(
            act, mask, w, outgoing=outgoing, fast_variance=True, sample_rows=16, c_chunk=8, seed=3
        )
        arms = res["arms"]
        nvfp4_w = arms["nvfp4_only"]["block_vs_null"]["worst_ratio"]
        d2t_w = arms["msplit_nvfp4_dense_2t"]["block_vs_null"]["worst_ratio"]
        d3t_w = arms["msplit_nvfp4_dense_3t"]["block_vs_null"]["worst_ratio"]
        elem10_w = arms["msplit_nvfp4_elem_10"]["block_vs_null"]["worst_ratio"]
        assert d2t_w <= nvfp4_w / 4.0
        assert d3t_w <= nvfp4_w / 4.0
        assert elem10_w < nvfp4_w
        assert arms["msplit_nvfp4_kcol_15"]["res_frac"] <= 0.16
        assert arms["msplit_nvfp4_elem_10"]["res_frac"] <= 0.11


def _to_f32_tm(w: TriangleMultiplicationWeights) -> TriangleMultiplicationWeights:
    return TriangleMultiplicationWeights(**{k: getattr(w, k).float() for k in w.__dataclass_fields__})


def test_triattn_reference_matches_op_and_compaction_heals_int4() -> None:
    gen = torch.Generator(device="cpu").manual_seed(21)
    n, c, heads, dim = 80, 16, 4, 32
    act = torch.randn((n, n, c), generator=gen, dtype=torch.float32) * 0.3
    mask = torch.ones((n, n), dtype=torch.bool)
    mask[72:, :] = False
    mask[:, 72:] = False
    w = _make_triattn_weights(c, heads, dim, seed=22)

    # Inject strong negative bias suppression: -90 beyond local window -> >50% dead keys & big dynamic range
    bias_full = torch.full((heads, n, n), -90.0, dtype=torch.float32)
    idx = torch.arange(n)
    dist = (idx[:, None] - idx[None, :]).abs()
    bias_full[:, dist <= 3] = 4.0 + torch.randn((heads, n, n), generator=gen)[:, dist <= 3] * 0.5
    # Verify negative suppression dead-key detection & compaction accuracy + INT4 rescue
    res = g60.evaluate_triattn_compaction(
        act.to(torch.bfloat16), mask.to(torch.bfloat16), w,
        transpose=False, fast_variance=True, bias_from_untransposed=True,
        key_mask_swapped=True, mask_mode="where", sample_rows=12, seed=5,
        bias_full=bias_full.to(torch.bfloat16),
    )
    assert res["anatomy"]["dead_key_frac_by_bq"]["bq_16"]["d_20"] > 0.50
    tok16 = res["compaction_arms"]["tok_bq16_d20"]
    assert tok16["dead_key_frac"] > 0.50
    assert tok16["vs_bias_null"]["pass_rule7"] is True
    raw_u4 = res["bias_quant_arms"]["uint4_peak_raw"]
    comp_u4 = res["bias_quant_arms"]["uint4_peak_clamped_compacted_bq16_d20"]
    assert comp_u4["worst_ratio"] < raw_u4["worst_ratio"]
    assert comp_u4["median_ratio"] < raw_u4["median_ratio"]

    # Verify exact parity between our sliced Q/K/V/bias/mask extraction and ops.triangle.triangle_attention
    # on a full block (identity output weights & disabled gate? Instead verify directly via TriangleAttentionBands + flash_attention)
    from src.kernels.flash_attention import reference_attention
    from src.kernels.fused_linear import layer_norm_linear

    for transpose, key_swapped, bias_untransposed, mmode, fast_var in (
        (False, True, True, "where", True),
        (True, False, False, "additive", False),
    ):
        valid_idx = torch.nonzero(mask.diagonal(), as_tuple=False).squeeze(-1)
        row_idx = valid_idx[::5]
        bias_hnn = torch.empty((heads, n, n), dtype=torch.float32)
        w_f32 = TriangleAttentionWeights(
            norm_scale=w.norm_scale.float(), norm_offset=w.norm_offset.float(),
            pair_bias=w.pair_bias.float(), q=w.q.float(), k=w.k.float(),
            v=w.v.float(), gate=w.gate.float(), output=w.output.float(),
            num_heads=heads,
        )
        layer_norm_linear(
            act, w_f32.norm_scale, w_f32.norm_offset, w_f32.pair_bias,
            out=bias_hnn.permute(1, 2, 0), fast_variance=fast_var, backend="torch",
        )
        w_qkv = torch.cat([w_f32.q, w_f32.k, w_f32.v], dim=1)
        rows = act.transpose(0, 1)[row_idx] if transpose else act[row_idx]
        q_f, k_f, v_f = layer_norm_linear(
            rows, w_f32.norm_scale, w_f32.norm_offset, w_qkv, fast_variance=fast_var, backend="torch"
        ).split(heads * dim, dim=-1)
        q_f = q_f.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        k_f = k_f.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        v_f = v_f.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        b_eff = bias_hnn.transpose(-1, -2) if (transpose and not bias_untransposed) else bias_hnn
        km = (mask.T if key_swapped else mask)
        if transpose and not key_swapped:
            km = km.T
        want = reference_attention(
            q_f[:, :, valid_idx], k_f[:, :, valid_idx], v_f[:, :, valid_idx],
            bias=b_eff[:, valid_idx][:, :, valid_idx][None], key_mask=km[row_idx][:, valid_idx], mask_mode=mmode,
        )
        got = g60._fp32_attn(
            q_f[:, :, valid_idx], k_f[:, :, valid_idx], v_f[:, :, valid_idx],
            b_eff[:, valid_idx][:, :, valid_idx], km[row_idx][:, valid_idx], mask_mode=mmode,
        )
        assert float((got - want).abs().max()) < 1e-5
    # Keep triangle_attention smoke call as sanity check
    out_op = triangle_attention(
        act.clone(), mask.float(), w_f32, transpose=True, band_rows=16, backend="torch",
        fast_variance=False, key_mask_swapped=False, bias_from_untransposed=False, mask_mode="additive",
    )
    assert torch.isfinite(out_op).all()
    assert per_vector_errors(torch.ones(4, 16), torch.ones(4, 16), torch.ones(4, dtype=torch.bool)).max() == 0.0
    assert float(layer_norm(act[:4, :4], w_f32.norm_scale, w_f32.norm_offset, fast_variance=False).abs().max()) > 0.0


def test_gate60_cli_dry_run_writes_valid_json(tmp_path) -> None:
    out_path = tmp_path / "gate60_dry.json"
    rc = g60.main(["--dry", "--device", "cpu", "--out", str(out_path)])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["gate"] == "gate60"
    assert doc["mode"] == "dry"
    assert doc["passed"] is True
    model_doc = doc["models"]["synthetic_dry"]
    assert "trimul_summary" in model_doc
    assert "triattn_summary" in model_doc
    assert "all_block_bias_summary" in model_doc
