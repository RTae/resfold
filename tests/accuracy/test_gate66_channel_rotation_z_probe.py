"""CPU unit tests for Gate 66 (channel-axis orthogonal rotation on trunk pair state Z)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.accuracy import gate66_channel_rotation_z_probe as g66
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import hadamard_matrix
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.ops.weights import (
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
)
from src.runtime.policy import FastPolicy
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights


@pytest.mark.parametrize("size", [32, 128])
def test_randomized_hadamard_orthonormal_and_dc_free(size: int) -> None:
    mat = g66.randomized_hadamard(size, seed=0, device="cpu")
    eye = torch.eye(size, dtype=torch.float32)
    assert float((mat @ mat.t() - eye).abs().max().item()) < 1e-5
    assert float((mat.t() @ mat - eye).abs().max().item()) < 1e-5
    # Verify signs contain both +1 and -1 rather than matching bare Sylvester all-+1 first row.
    first_col = hadamard_matrix(size, torch.device("cpu"))[:, 0]
    signs = mat[:, 0] / first_col
    assert torch.all(signs.abs() == 1.0)
    assert float(signs.sum().abs().item()) < size


@pytest.mark.parametrize("spatial", [(2, 3), (17, 19)])
def test_r128_noq_exact_roundtrip_on_small_and_tail_shapes(spatial: tuple[int, int]) -> None:
    gen = torch.Generator().manual_seed(3)
    d0, d1 = spatial
    x = torch.randn((d0, d1, 128), generator=gen, dtype=torch.float32) * 2.5
    rec = g66.quantize_pair_arm(x, "r128_noq", seed=0)
    assert rec.shape == x.shape
    assert float((rec - x).abs().max().item()) < 1e-5


def test_wire_byte_budgets_match_gate66_specification() -> None:
    assert tuple(g66.RESIDUAL_PAIR_BYTE_BUDGETS.keys()) == g66.ARM_NAMES
    expected_totals = {0, 72, 80, 132, 144, 204, 208}
    for arm, (gpu_b, host_b, total_b) in g66.RESIDUAL_PAIR_BYTE_BUDGETS.items():
        assert gpu_b + host_b == total_b, arm
        assert total_b in expected_totals, (arm, total_b)
    assert g66.RESIDUAL_PAIR_BYTE_BUDGETS["r128_nf4_g32_0lo"] == (72, 0, 72)
    assert g66.RESIDUAL_PAIR_BYTE_BUDGETS["r128_fp4_g16_0lo"] == (72, 0, 72)
    assert g66.RESIDUAL_PAIR_BYTE_BUDGETS["r128_nf4_i4lo"] == (72, 72, 144)
    assert g66.RESIDUAL_PAIR_BYTE_BUDGETS["int4_i8lo_full"] == (72, 136, 208)


def test_dc_free_rotation_flattens_heavy_tailed_channel_spikes() -> None:
    gen = torch.Generator().manual_seed(17)
    x = torch.randn((16, 16, 128), generator=gen, dtype=torch.float32) * 0.3 + 1.0
    # Inject same-sign biased heavy-tailed outliers into two channels so bare H piles DC energy at idx 0.
    x[..., 5] += 20.0 + torch.randn((16, 16), generator=gen) * 4.0
    x[..., 77] += 18.0 + torch.randn((16, 16), generator=gen) * 4.0

    raw_stats = g66._channel_stats_for_pairs(x.reshape(-1, 128))
    h128 = hadamard_matrix(128, torch.device("cpu"))
    r128 = g66.randomized_hadamard(128, seed=0, device="cpu")
    bare_stats = g66._channel_stats_for_pairs(g66.apply_channel_rotation(x, h128).reshape(-1, 128))
    rot_stats = g66._channel_stats_for_pairs(g66.apply_channel_rotation(x, r128).reshape(-1, 128))

    assert rot_stats["pair_kurt_med"] * 5.0 < raw_stats["pair_kurt_med"]
    assert rot_stats["pair_kurt_med"] < bare_stats["pair_kurt_med"]
    assert rot_stats["global_kurt"] < bare_stats["global_kurt"]

    e_raw_4b = g66._rel_rmse(g66.quantize_pair_arm(x, "raw_int4_g32_0lo"), x)
    e_rot_int4 = g66._rel_rmse(g66.quantize_pair_arm(x, "r128_int4_g32_0lo"), x)
    e_rot_nf4 = g66._rel_rmse(g66.quantize_pair_arm(x, "r128_nf4_g32_0lo"), x)
    e_raw_4b4b = g66._rel_rmse(g66.quantize_pair_arm(x, "raw_int4_i4lo"), x)
    e_rot_int4_4b4b = g66._rel_rmse(g66.quantize_pair_arm(x, "r128_int4_i4lo"), x)
    e_rot_4b4b = g66._rel_rmse(g66.quantize_pair_arm(x, "r128_nf4_i4lo"), x)

    assert e_rot_int4 < 0.5 * e_raw_4b
    assert e_rot_nf4 < 0.5 * e_raw_4b
    assert e_rot_int4_4b4b < 0.5 * e_raw_4b4b
    assert e_rot_4b4b < 0.75 * e_raw_4b4b


def test_quantizers_zero_safety_and_two_stage_error_monotonicity() -> None:
    zeros = torch.zeros((4, 5, 128), dtype=torch.float32)
    for fn in (
        lambda t: g66.quant_int4_g(t, group_size=32),
        g66.quant_int8_g32,
        g66.quant_nf4_g32,
        g66.quant_fp4_e2m1_g16,
        g66.quant_mxfp8_g32,
    ):
        out = fn(zeros)
        assert torch.isfinite(out).all()
        assert float(out.abs().max().item()) == 0.0

    gen = torch.Generator().manual_seed(29)
    x = torch.randn((12, 16, 128), generator=gen, dtype=torch.float32) * 1.8
    e_0lo = g66._rel_rmse(g66.quantize_pair_arm(x, "r128_int4_g32_0lo"), x)
    e_4b4b = g66._rel_rmse(g66.quantize_pair_arm(x, "r128_int4_i4lo"), x)
    e_4b8b = g66._rel_rmse(g66.quantize_pair_arm(x, "int4_i8lo_full"), x)
    assert e_4b4b < e_0lo
    assert e_4b8b < e_4b4b

    chunked = g66.quantize_pair_arm_chunked(x, "r128_nf4_i4lo", chunk_rows=5, out_dtype=torch.float32)
    whole = g66.quantize_pair_arm(x, "r128_nf4_i4lo")
    assert float((chunked - whole).abs().max().item()) < 1e-6


def _make_synthetic_block(c: int = 128, s_dim: int = 32, *, seed: int = 0) -> PairformerBlockWeights:
    gen = torch.Generator().manual_seed(seed)
    scale = 0.08

    def _w(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.bfloat16) * scale).contiguous()

    def _ones(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.ones(shape, dtype=torch.bfloat16)

    def _zeros(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.bfloat16)

    def _tm_w() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=_ones((c,)),
            ln_offset=_zeros((c,)),
            w_projection=_w((c, 2 * c)),
            w_gate=_w((c, 2 * c)),
            center_scale=_ones((c,)),
            center_offset=_zeros((c,)),
            w_output=_w((c, c)),
            w_gating=_w((c, c)),
        )

    def _ta_w() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=_ones((c,)),
            norm_offset=_zeros((c,)),
            pair_bias=_w((c, 4)),
            q=_w((c, 64)),
            k=_w((c, 64)),
            v=_w((c, 64)),
            gate=_w((c, 64)),
            output=_w((64, c)),
            num_heads=4,
        )

    return PairformerBlockWeights(
        pair=PairUpdateWeights(
            triangle_multiplication_outgoing=_tm_w(),
            triangle_multiplication_incoming=_tm_w(),
            triangle_attention_starting=_ta_w(),
            triangle_attention_ending=_ta_w(),
            pair_transition=TransitionWeights(
                norm_scale=_ones((c,)),
                norm_offset=_zeros((c,)),
                glu=_w((c, 2, 2 * c)),
                output=_w((2 * c, c)),
            ),
        ),
        single_pair_logits=PairLogitsWeights(
            norm_scale=_ones((c,)),
            norm_offset=_zeros((c,)),
            projection=_w((c, 4)),
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=_ones((s_dim,)),
            norm_offset=_zeros((s_dim,)),
            q=_w((s_dim, 64)),
            q_bias=_zeros((64,)),
            k=_w((s_dim, 64)),
            v=_w((s_dim, 64)),
            gate=_w((s_dim, 64)),
            output=_w((64, s_dim)),
            num_heads=4,
        ),
        single_transition=TransitionWeights(
            norm_scale=_ones((s_dim,)),
            norm_offset=_zeros((s_dim,)),
            glu=_w((s_dim, 2, 2 * s_dim)),
            output=_w((2 * s_dim, s_dim)),
        ),
    )


def test_q1_q2_q3_and_verdict_synthetic_cpu_stack() -> None:
    n = 16
    blk0 = _make_synthetic_block(seed=101)
    blk1 = _make_synthetic_block(seed=202)
    gen = torch.Generator().manual_seed(77)
    pair_in = (torch.randn((n, n, 128), generator=gen, dtype=torch.bfloat16) * 0.5).contiguous()
    pair_in_orig = pair_in.clone()
    single_in = (torch.randn((n, 32), generator=gen, dtype=torch.bfloat16) * 0.5).contiguous()
    pair_mask = torch.ones((n, n), dtype=torch.bool)
    pair_mask[:, 14:] = False
    pair_mask[14:, :] = False
    seq_mask = torch.ones((n,), dtype=torch.bool)
    seq_mask[14:] = False

    anat = g66.channel_outlier_anatomy(pair_in[:14, :14], diag_half_width=4, seed=0)
    assert anat["diag_pairs"] > 0 and anat["off_pairs"] > 0
    assert anat["all"]["r128"]["pair_kurt_med"] > 0

    q2 = g66.evaluate_z_storage_and_projections(
        pair_in[:4, :14],
        ta_w=blk0.pair.triangle_attention_starting,
        spl_w=blk0.single_pair_logits,
        tr_w=blk0.pair.pair_transition,
        seed=1,
    )
    assert q2["arms"]["r128_noq"]["z_rel_rmse"] < 1e-5
    assert "triattn_bias" in q2["arms"]["r128_nf4_i4lo"]
    assert "single_pair_logits" in q2["arms"]["r128_nf4_i4lo"]
    assert "pair_transition" in q2["arms"]["r128_nf4_i4lo"]

    conv = TrunkConventions(
        triangle_attention_fast_variance=False,
        triangle_multiplication_fast_variance=False,
        transition_fast_variance=False,
        single_logits_fast_variance=False,
        single_attention_fast_variance=False,
        msa_attention_fast_variance=False,
        outer_product_mean_fast_variance=False,
        outer_product_mean_normalization="bias_then_divide",
        triangle_mask_mode="where",
        msa_mask_mode="where",
        single_attention_mask_mode="additive",
        bias_from_untransposed=True,
        key_mask_swapped=True,
        skip_last_msa_update=False,
        msa_block_order="opm_first",
        msa_transition_masked=False,
    )
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    schedules = {
        "noq": ("r128_noq", "r128_noq", False),
        "int4_i8lo_full": ("int4_i8lo_full", "raw_int4_g32_0lo", False),
        "r128_nf4_0lo": ("r128_nf4_g32_0lo", "r128_nf4_g32_0lo", False),
        "r128_nf4_i4lo": ("r128_nf4_i4lo", "r128_nf4_g32_0lo", False),
        "r128_nf4_i4lo_ro_bypass": ("r128_nf4_i4lo", "r128_nf4_g32_0lo", True),
    }
    q3 = g66.replay_pairformer_stack_error_feedback(
        [blk0, blk1],
        pair_in,
        single_in,
        pair_mask,
        seq_mask,
        policy=policy,
        conventions=conv,
        schedules=schedules,
        chunk_rows=8,
    )
    assert torch.equal(pair_in, pair_in_orig)
    assert q3["noq"]["pair_rel_rmse"] < 1e-4
    assert (q3["noq"]["single_rel_rmse"] or 0.0) < 1e-4
    assert q3["r128_nf4_i4lo"]["pair_rel_rmse"] <= q3["r128_nf4_0lo"]["pair_rel_rmse"] + 1e-4
    assert "0" in q3["r128_nf4_i4lo_ro_bypass"]["block_rel_rmse"]


def test_evaluate_gate66_verdict_go1_go2_and_stop_rule() -> None:
    def _q2_block(pass_r7: int, arm_err_map: dict[str, float]) -> dict:
        summary = {}
        for arm in g66.ARM_NAMES:
            summary[arm] = {
                "total": 5,
                "z_rel_rmse_median": arm_err_map.get(arm, 0.02),
                "z_vs_null": {"rule7_pass": pass_r7, "ruleB_pass": 0},
                "triattn_bias": {"rule7_pass": pass_r7, "ruleB_pass": 0},
                "single_pair_logits": {"rule7_pass": pass_r7, "ruleB_pass": 0},
                "pair_transition": {"rule7_pass": pass_r7, "ruleB_pass": 0},
            }
        return summary

    def _model_payload(go1_err: float, go2_err: float, ctrl_err: float, pass_r7: int) -> dict:
        errs = {"raw_int4_g32_0lo": 0.12, "r128_int4_g32_0lo": 0.05, "r128_nf4_g32_0lo": 0.04, "r128_fp4_g16_0lo": 0.06}
        return {
            "q1_anatomy": [{"all": {"raw": {"pair_kurt_med": 12.0}, "r128": {"pair_kurt_med": 3.0}}}],
            "q2_summary": _q2_block(pass_r7, errs),
            "q3_replay": {
                "int4_i8lo_full": {"pair_rel_rmse": ctrl_err, "single_rel_rmse": ctrl_err},
                "r128_int4_0lo": {"pair_rel_rmse": go1_err, "single_rel_rmse": go1_err},
                "r128_nf4_0lo": {"pair_rel_rmse": go1_err, "single_rel_rmse": go1_err},
                "r128_int4_i4lo": {"pair_rel_rmse": go2_err, "single_rel_rmse": go2_err},
                "r128_int4_i4lo_ro_bypass": {"pair_rel_rmse": go2_err, "single_rel_rmse": go2_err},
                "r128_nf4_i4lo": {"pair_rel_rmse": go2_err, "single_rel_rmse": go2_err},
                "r128_nf4_i4lo_ro_bypass": {"pair_rel_rmse": go2_err, "single_rel_rmse": go2_err},
            },
        }

    v_go1 = g66.evaluate_gate66_verdict({"af3": _model_payload(0.01, 0.008, 0.02, 5), "boltz2": _model_payload(0.01, 0.008, 0.02, 5)})
    assert v_go1["go1_pass"] and not v_go1["stop_rule"]

    v_go2 = g66.evaluate_gate66_verdict({"af3": _model_payload(0.09, 0.015, 0.02, 4), "boltz2": _model_payload(0.09, 0.015, 0.02, 4)})
    assert not v_go2["go1_pass"] and v_go2["go2_pass"] and not v_go2["stop_rule"]

    v_stop = g66.evaluate_gate66_verdict({"af3": _model_payload(0.09, 0.08, 0.02, 5), "boltz2": _model_payload(0.09, 0.08, 0.02, 5)})
    assert not v_stop["go1_pass"] and not v_stop["go2_pass"] and v_stop["stop_rule"]
