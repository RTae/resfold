"""CPU unit tests for Gate 106 Covalent-Graph + Bias-LSE probe, L3 gate, DP, and CLI."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate106_covgraph_biaslse_probe as g106
from src.ops.triangle import TriangleAttentionWeights


def _make_triattn_weights(c: int = 32, heads: int = 4, dim: int = 16, seed: int = 106) -> TriangleAttentionWeights:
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


def test_epilogue_capture_bit_identity_and_conservation() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1061)
    n, n_val, c = 37, 31, 64  # non-multiple of 16 tail
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_val] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)
    valid2d = m1d[:, None] & m1d[None, :]
    z0 = (torch.randn((n, n, c), generator=gen) * 0.5 * pm.unsqueeze(-1)).to(torch.bfloat16)

    mgr = g106.EpilogueCaptureFeedbackManager(
        z0, pm, band_w=4, lag=1, select_mode="top_p", select_param=0.20,
        host_bits=32, tile_size=16, use_triton=False, c_chunk=16, d2h_mode="dense",
    )
    cap = torch.empty_like(z0)
    z_ref = z0.float().clone()
    for _ in range(6):
        delta = (torch.randn((n, n, c), generator=gen) * 0.04 * pm.unsqueeze(-1)).to(torch.bfloat16)
        exp = mgr.z_fwd_nnc.float().clone() + torch.where(valid2d.unsqueeze(-1), delta.float(), 0.0)
        arr = mgr.inflight_queue[0]
        if arr is not None:
            corr = torch.zeros((n, n, c), dtype=mgr.host_dtype)
            mgr._apply_packet_to_nnc(corr, arr)
            exp = exp + corr.float()
        mgr.integrate_delta(delta, capture_clean_out=cap)
        assert torch.equal(cap, exp.to(torch.bfloat16))
        z_ref = z_ref + torch.where(valid2d.unsqueeze(-1), delta.float(), 0.0)

    rec = torch.empty((n, n, c), dtype=torch.float32)
    mgr.reconstruct_total_conserved_into(rec)
    drift = float((rec[valid2d] - z_ref[valid2d]).norm().item() / z_ref[valid2d].norm().item())
    mgr.close()
    assert drift < 1e-6


@pytest.mark.parametrize("transpose", [False, True])
def test_fp8_multipole_triattn_100pct_parity_and_min_blocks_clamp(transpose: bool) -> None:
    gen = torch.Generator(device="cpu").manual_seed(1062 + int(transpose))
    n, c = 40, 32  # m_cnt = ceil(40/32) = 2 < 24 -> exercises safe min_fine_blocks clamping
    pm = torch.ones((n, n), dtype=torch.float32)
    act = (torch.randn((n, n, c), generator=gen) * 0.4).to(torch.bfloat16)
    w = _make_triattn_weights(c=c, heads=4, dim=16)

    tel: dict[str, object] = {}
    out_fp8 = g106.fp8_multipole_triangle_attention(
        act, pm, w, bias_act=act, transpose=transpose, band_rows=16, backend="torch",
        fast_variance=False, key_mask_swapped=False, bias_from_untransposed=True, mask_mode="where",
        fine_frac=1.0, min_fine_blocks=24, q_block_size=32, k_block_size=32, anchor_w=0,
        drop_cold=False, fp8_qkvp=True, residual=False, telemetry=tel,
    )
    out_ref = g106.fp8_multipole_triangle_attention(
        act, pm, w, bias_act=act, transpose=transpose, band_rows=16, backend="torch",
        fast_variance=False, key_mask_swapped=False, bias_from_untransposed=True, mask_mode="where",
        fine_frac=1.0, min_fine_blocks=24, q_block_size=32, k_block_size=32, anchor_w=0,
        drop_cold=False, fp8_qkvp=False, residual=False,
    )
    rel = float((out_fp8.float() - out_ref.float()).norm().item() / max(float(out_ref.float().norm().item()), 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(out_fp8.float().flatten(), out_ref.float().flatten(), dim=0).item())
    assert tel["triattn_calls"] == 1
    assert rel < 0.08
    assert cos > 0.995
    # Verify explicit 2k (N=2048 -> 64 blocks) vs small (N=40 -> 2 blocks) clamping.
    assert g106.clamp_min_fine_frac(0.20, 24, 64) == pytest.approx(24.0 / 64.0)
    assert g106.clamp_min_fine_frac(0.20, 24, 2) == pytest.approx(1.0)
    assert g106.clamp_min_fine_frac(0.20, 24, 258) == pytest.approx(0.20)


def test_uniform_int4_lse_cache_bf16_vs_fp32_and_3d_union() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1063)
    h, n = 4, 72  # m_cnt = 3 blocks of 32
    bias = torch.randn((h, n, n), generator=gen, dtype=torch.bfloat16) * 0.6
    vk = torch.ones((n,), dtype=torch.bool)
    vk[-4:] = False

    c_bf = g106.UniformInt4LseCache(block_size=32, static_frac=0.20, min_fine_blocks=24, lse_dtype="bf16", use_3d_union=False)
    c_fp = g106.UniformInt4LseCache(block_size=32, static_frac=0.20, min_fine_blocks=1, lse_dtype="fp32", use_3d_union=True)
    c_bf.add_block(0, bias, valid_k=vk)
    c_fp.add_block(0, bias, valid_k=vk)

    assert c_bf.lse_l[0].dtype == torch.bfloat16
    assert c_fp.lse_l[0].dtype == torch.float32
    rel = float((c_bf.lse_l[0].float() - c_fp.lse_l[0].float()).norm().item() / c_fp.lse_l[0].float().norm().item())
    assert rel < 1e-2
    assert c_bf.static_fine_frac[0] == pytest.approx(1.0)  # clamped min(24, 3) == 3

    c3d = torch.ones((1, 3, 3), dtype=torch.bool)
    fi_hi, fc_hi, _, ff_hi = c_fp.routing_for_block(0, step_3d_qmask=c3d, high_noise=True)
    fi_lo, fc_lo, _, ff_lo = c_fp.routing_for_block(0, step_3d_qmask=c3d, high_noise=False)
    assert ff_lo >= ff_hi and ff_lo == pytest.approx(1.0)
    assert fi_hi.dtype == torch.int32 and fc_hi.dtype == torch.int32 and fi_lo.dtype == torch.int32 and fc_lo.dtype == torch.int32


def test_solve_knapsack_dp_exact_vs_bruteforce_and_8k_floor() -> None:
    grid = (0.06, 0.10, 0.15, 0.20, 0.35)
    errs = [
        [0.095, 0.065, 0.042, 0.030, 0.012],
        [0.018, 0.014, 0.010, 0.008, 0.004],
        [0.088, 0.055, 0.034, 0.022, 0.010],
        [0.016, 0.011, 0.008, 0.006, 0.003],
        [0.072, 0.046, 0.031, 0.021, 0.009],
    ]
    a, b = 0.613, 7.25
    target = sum(row[3] ** 2 for row in errs)  # flat-20% squared error budget

    # Brute-force optimum over 5^5 = 3125 schedules.
    bf_cost = float("inf")
    for combo in itertools.product(range(len(grid)), repeat=len(errs)):
        e2 = sum(errs[li][g] ** 2 for li, g in enumerate(combo))
        if e2 <= target + 1e-12:
            c_tot = sum(a + b * grid[g] for g in combo)
            if c_tot < bf_cost:
                bf_cost = c_tot

    dp = g106.solve_knapsack_dp(errs, grid, target, min_frac=0.0, latency_a=a, latency_b=b, n_bins=2000)
    assert dp["feasible"] is True
    assert dp["total_err_sq"] <= target + 1e-9
    assert dp["t_dp_ms"] == pytest.approx(bf_cost, rel=1e-5, abs=1e-5)
    assert dp["keep_dp"] == ((dp["speedup_vs_flat20"] >= 1.15) and (dp["speedup_vs_flat15"] >= 1.05))

    dp_8k = g106.solve_knapsack_dp(errs, grid, target, min_frac=g106.EIGHT_K_MIN_FRAC, latency_a=a, latency_b=b)
    assert all(f >= g106.EIGHT_K_MIN_FRAC - 1e-9 for f in dp_8k["optimal_fracs"])
    assert dp_8k["t_dp_ms"] >= dp["t_dp_ms"] - 1e-6


def test_fast_fail_and_multiseed_verdict_edge_cases() -> None:
    ok_af3 = {"dTM": -0.010, "dlDDT": -0.010, "bonds": 1, "angles": 10, "ctrl_angles": 2, "clashes": 22, "ctrl_clashes": 10}
    ok_b2 = {"dTM": -0.015, "dlDDT": -0.015, "bonds": 32, "angles": 20, "ctrl_angles": 10, "clashes": 22.5, "ctrl_clashes": 10}
    assert g106.evaluate_fast_fail(ok_af3, "af3")["fast_fail"] is False
    assert g106.evaluate_fast_fail({**ok_af3, "dTM": -0.031}, "af3")["fast_fail"] is True
    assert g106.evaluate_fast_fail({**ok_af3, "dlDDT": -0.026}, "af3")["fast_fail"] is True
    assert g106.evaluate_fast_fail({**ok_af3, "bonds": 3}, "af3")["fast_fail"] is True
    assert g106.evaluate_fast_fail({**ok_b2, "bonds": 46}, "boltz2")["fast_fail"] is True
    assert g106.evaluate_fast_fail({**ok_af3, "clashes": 36, "ctrl_clashes": 10}, "af3")["fast_fail"] is True
    assert g106.evaluate_fast_fail({**ok_af3, "dTM": math.nan}, "af3")["fast_fail"] is True

    assert g106.evaluate_multiseed_verdict({"af3": ok_af3, "boltz2": ok_b2})["pass"] is True
    assert g106.evaluate_multiseed_verdict({"af3": {**ok_af3, "bonds": 2}, "boltz2": ok_b2})["pass"] is False
    assert g106.evaluate_multiseed_verdict({"af3": ok_af3, "boltz2": {**ok_b2, "bonds": 33}})["pass"] is False
    assert g106.evaluate_multiseed_verdict({"af3": {**ok_af3, "angles": 13}, "boltz2": ok_b2})["pass"] is False
    assert g106.evaluate_multiseed_verdict({"af3": ok_af3, "boltz2": {**ok_b2, "clashes": 23}})["pass"] is False
    assert g106.evaluate_multiseed_verdict({"af3": ok_af3})["pass"] is False


def test_cli_flags_match_job_scripts_and_check_stage_smoke(tmp_path: Path) -> None:
    k_json = tmp_path / "k.json"
    k_json.write_text(json.dumps({"af3": [0.15, 0.20]}), encoding="utf-8")
    assert g106.load_per_layer_k_schedule(k_json, "af3", 2, 0.20) == [0.15, 0.20]

    # Exact flag set passed by gate106_covgraph_biaslse_job.sh
    ns1 = g106.parse_args([
        "--stage", "l3_fold", "--models", "af3,boltz2", "--case", "4k_10fd", "--seeds", "1,2,3",
        "--out-dir", str(tmp_path), "--ctrl-dir", str(tmp_path), "--lse-dtype", "bf16",
        "--fine-frac", "0.20", "--min-fine-blocks", "24", "--per-layer-k-json", str(k_json), "--diff-3d-union",
    ])
    assert ns1.stage == "l3_fold" and ns1.diff_3d_union is True and ns1.min_fine_blocks == 24

    # Exact flag set passed by gate106_ncu_triattn_job.sh + worker flags
    ns2 = g106.parse_args(["--stage", "ncu_bench", "--ncu-kernel", "biaslse_20", "--ncu-n", "3802"])
    assert ns2.stage == "ncu_bench" and ns2.ncu_kernel == "biaslse_20" and ns2.ncu_n == 3802
    ns3 = g106.parse_args([
        "--worker", "--worker-model", "boltz2", "--worker-case", "8k_8vb4", "--worker-seed", "2",
        "--worker-batch", "/tmp/b.pkl", "--worker-ref-cif", "/tmp/r.cif", "--worker-fold-input", "/tmp/f.json",
    ])
    assert ns3.worker is True and ns3.worker_model == "boltz2" and ns3.worker_seed == 2

    # End-to-end --stage check CLI smoke test.
    proc = subprocess.run(
        [sys.executable, str(Path(g106.__file__).resolve()), "--stage", "check", "--device", "cpu"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True


def test_eval_triattn_multipole_variant_anchor_w16_and_budget() -> None:
    """Verify ``_eval_triattn_multipole_variant(anchor_w=16)`` avoids TypeError and counts anchors inside k_target."""
    gen = torch.Generator(device="cpu").manual_seed(1064)
    r, h, n_v, dim = 2, 4, 320, 32  # m_cnt = 10 blocks of kb=32
    q_pos = torch.arange(96, 160, dtype=torch.long)  # offset slice: 2 q-blocks of qb=32
    r_pos = torch.tensor([16, 200], dtype=torch.long)
    q_s = torch.randn((r, h, int(q_pos.numel()), dim), generator=gen, dtype=torch.bfloat16)
    k_s = torch.randn((r, h, n_v, dim), generator=gen, dtype=torch.bfloat16)
    v_s = torch.randn((r, h, n_v, dim), generator=gen, dtype=torch.bfloat16)
    b_s = torch.randn((h, int(q_pos.numel()), n_v), generator=gen, dtype=torch.bfloat16) * 0.5
    km_s = torch.ones((r, n_v), dtype=torch.bool)
    o_ref = g106._exact_fp32_attn(q_s, k_s, v_s, b_s, km_s, scale=dim**-0.5)

    # f=0.40 on m_cnt=10 -> k_target=4; local |k-j|<=16 spans <=3 blocks so count must stay EXACTLY 4 (not inflated!).
    met, fm = g106._eval_triattn_multipole_variant(
        q_s, k_s, v_s, b_s, b_s, km_s, r_pos, q_pos, o_ref,
        fine_frac=0.40, min_fine_blocks=1, qb=32, kb=32, anchor_w=16,
    )
    assert math.isfinite(met["rel_rmse"]) and met["cos"] > 0.5
    assert bool((fm.sum(dim=-1) == 4).all().item())
    # Local blocks for q_pos[0:32]=[96..127] with w=16 are keys [80..143] -> blocks [2, 3, 4].
    assert bool(fm[:, 0, 2:5].all().item())
    assert met["fine_frac"] == pytest.approx(0.40)


def test_uniform_int4_packed_bit_identity_and_af3_dense_release() -> None:
    """Verify nibble-packed INT4 unpacks bit-identically and releases AF3 dense token_pair_logits."""
    from benchmarks.accuracy import gate95_fast_multipole_gate as g95

    gen = torch.Generator(device="cpu").manual_seed(1065)
    sb0 = torch.randn((2, 4, 40, 40), generator=gen, dtype=torch.bfloat16) * 0.5
    vk = torch.ones((40,), dtype=torch.bool)
    vk[-3:] = False

    class _FakeStatic:
        def __init__(self, t: torch.Tensor) -> None:
            self.token_pair_logits: list[object] = [t]

    fake = _FakeStatic(sb0)
    ref0 = g95._quantize_sym_int4_1x32(sb0[0], valid_k=vk).to(torch.bfloat16)
    cache = g106.UniformInt4LseCache(block_size=32, static_frac=0.20, min_fine_blocks=1, lse_dtype="bf16")
    cache.precompute_from_af3_static(fake, valid_k=vk, release_dense=True)

    assert len(cache.l_int4_packed) == 2
    assert torch.equal(cache.unpack_block_bias(0), ref0)
    assert fake.token_pair_logits == [[g106._USE_CACHED_INT4_BIAS, g106._USE_CACHED_INT4_BIAS]]


def test_aggregate_model_seed_metrics_fails_on_missing_or_nonfinite_seed() -> None:
    """Verify scoring never silently drops missing or failed/non-finite seeds."""
    def _row(tm: float | None, ld: float = 0.85, bonds: int = 0, ang: int = 5, cl: int = 10, st: str = "fit") -> dict[str, object]:
        return {
            "status": st, "coords_finite": st == "fit", "tm_score": tm, "lddt": ld,
            "bond_outliers_top": bonds, "angle_outliers_top": ang, "clashes_top": cl,
        }

    by_key: dict[tuple[str, str, int], dict[str, object]] = {}
    for m in ("af3", "boltz2"):
        for s in (1, 2, 3):
            by_key[(m, "control_bf16", s)] = _row(0.80)
            by_key[(m, g106.ARM_NAME, s)] = _row(0.80)

    meds_ok, _ = g106.aggregate_model_seed_metrics(by_key, ("af3", "boltz2"), (1, 2, 3))
    assert g106.evaluate_multiseed_verdict(meds_ok)["pass"] is True

    # Drop seed 3 from boltz2 -> must FAIL (never silently take median over seeds 1, 2).
    by_missing = {k: v for k, v in by_key.items() if k != ("boltz2", g106.ARM_NAME, 3)}
    meds_miss, _ = g106.aggregate_model_seed_metrics(by_missing, ("af3", "boltz2"), (1, 2, 3))
    assert meds_miss["boltz2"]["missing_seeds"] == [3]
    assert meds_miss["boltz2"]["dTM"] is None
    assert g106.evaluate_multiseed_verdict(meds_miss)["pass"] is False

    # Mark seed 2 non-finite/None tm_score -> must FAIL (never silently average seeds 1, 3).
    by_nan = dict(by_key)
    by_nan[("af3", g106.ARM_NAME, 2)] = _row(None, st="error")
    meds_nan, _ = g106.aggregate_model_seed_metrics(by_nan, ("af3", "boltz2"), (1, 2, 3))
    assert meds_nan["af3"]["dTM"] is None and meds_nan["af3"]["coords_finite"] is False
    assert g106.evaluate_multiseed_verdict(meds_nan)["pass"] is False
