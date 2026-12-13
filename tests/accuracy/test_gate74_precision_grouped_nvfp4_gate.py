"""CPU unit tests for Gate 74 (Precision-Grouped NVFP4 Compute & Tiered Pair Storage Gate)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.accuracy import gate73_nvfp4_codesign_proof as g73
from benchmarks.accuracy import gate74_precision_grouped_nvfp4_gate as g74
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _fp32_attn
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from tests.accuracy.test_gate70_diag_excised_l3_e2e_gate import _conventions, _make_d32_block


def test_canonical_arm_registries_complete() -> None:
    assert len(g74.T1_ARMS) == 18
    assert set(g74.T1_ARMS) == set(g74.T1_ARM_SPECS)
    assert len(g74.T3A_ARMS) == 8
    assert len(g74.T3B_ARMS) == 6
    assert len(g74.T2_ARMS) == 5


@pytest.mark.parametrize("bq,bk,strict_eq", [(64, 64, False), (128, 64, False), (64, 64, True)])
def test_triattn_diagtile_mask_and_boundary_straddling(bq: int, bk: int, strict_eq: bool) -> None:
    n = 195  # non-multiple tail
    rp = torch.tensor([0, 63, 64, 190], dtype=torch.long)
    mask = g74.build_triattn_diagtile_mask(n, rp, bq=bq, bk=bk, width=4, strict_tile_eq=strict_eq)
    assert mask.shape == (4, math.ceil(n / bq), math.ceil(n / bk))
    if not strict_eq:
        # Every |q - k| <= 4, |row_pos - k| <= 4, and |row_pos - q| <= 4 pair must sit inside a True tile.
        for r_i, ri in enumerate(rp.tolist()):
            for q in range(n):
                tq = q // bq
                for k in range(n):
                    if abs(q - k) <= 4 or abs(ri - k) <= 4 or abs(ri - q) <= 4:
                        assert bool(mask[r_i, tq, k // bk]), f"missed ({r_i}, q={q}, k={k})"
    else:
        # Strict tk == tq leaves q=63, k=64 outside DiagTile on row r_i=3 (rp=190, boundary bleed check).
        assert not bool(mask[3, 0, 1])


@pytest.mark.parametrize("selector", ["none", "oracle_mass", "bias_max", "coarse_qk_plus_b", "random_tiles"])
def test_precision_grouped_triattn_exact_parity_and_unmasked_selection(selector: str) -> None:
    torch.manual_seed(7401)
    r_cnt, heads, n, dim = 4, 2, 133, 32
    q = torch.randn(r_cnt, heads, n, dim)
    k = torch.randn(r_cnt, heads, n, dim)
    v = torch.randn(r_cnt, heads, n, dim)
    b = torch.randn(heads, n, n)
    km = torch.ones(r_cnt, n, dtype=torch.bool)
    km[:, -20:] = False  # whole tail K-tile masked out
    # Plant massive garbage on masked keys to ensure selectors never pick masked tiles.
    b[:, :, -20:] = 1e6
    rp = torch.tensor([0, 33, 70, 110], dtype=torch.long)

    ref = _fp32_attn(q, k, v, b, km, mask_mode="where")
    out, st = g74.precision_grouped_triattn_lse(
        q, k, v, b, rp, km, q_h=q, k_h=k, v_h=v, q_l=q, k_l=k, v_l=v,
        bq=32, bk=32, width=4, group_h_prec="exact", group_l_mode="exact",
        selector=selector, top_k_frac=0.20, seed=7, row_chunk=2,
    )
    assert out.isfinite().all()
    assert float((out - ref).abs().max().item()) < 1e-4
    assert st["group_h_tile_frac"] + st["group_l_tile_frac"] == pytest.approx(1.0, abs=1e-5)
    if selector != "none":
        assert st["selected_tile_frac"] > 0.0
    else:
        assert st["selected_tile_frac"] == 0.0


def test_t1_arms_eval_and_verdict_logic() -> None:
    torch.manual_seed(7402)
    r_cnt, heads, n, dim = 3, 2, 130, 32
    q = torch.randn(r_cnt, heads, n, dim, dtype=torch.bfloat16)
    k = torch.randn(r_cnt, heads, n, dim, dtype=torch.bfloat16)
    v = torch.randn(r_cnt, heads, n, dim, dtype=torch.bfloat16)
    b = torch.randn(heads, n, n, dtype=torch.bfloat16)
    km = torch.ones(r_cnt, n, dtype=torch.bool)
    km[:, -4:] = False
    rp = torch.tensor([0, 64, 120], dtype=torch.long)

    cell = g74.evaluate_t1_arms_on_tensors(q, k, v, b, km, rp, seed=1)
    assert set(cell["arms"]) == set(g74.T1_ARMS)
    for rec in cell["arms"].values():
        assert "vs_null_qkv_worst" in rec
        assert "group_h_tile_frac" in rec
        assert "desk_blended_mma_rate_sm120" in rec

    cell["case"] = "2k_30gd"
    cell["model"] = "af3"
    v_real = g74.evaluate_t1_verdict([cell])
    assert v_real["total_cells"] == 1
    assert set(v_real["summary"]) == set(g74.T1_ARMS)

    # Synthetic verdict guard test: passing ctrl + failing pos_ctrl + winning coarse_k15 beating random -> GO.
    def _mk_cell(pass_coarse: bool, pass_pos: bool, pass_rand: bool) -> dict[str, Any]:
        arms = {}
        for aname in g74.T1_ARMS:
            wr = 5.0
            gh = 0.18
            if aname == "pos_ctrl_nvfp4_diag_only_w4":
                wr = 4.0 if pass_pos else 22.0
                gh = 0.02
            elif aname == "pg_nvfp4_bf16_random_k20":
                wr = 4.0 if pass_rand else 18.0
                gh = 0.22
            elif aname == "pg_nvfp4_bf16_coarse_k15":
                wr = 6.5 if pass_coarse else 14.0
                gh = 0.17
            elif aname in g74.T1_NON_ORACLE_CANDIDATES:
                wr = 15.0
                gh = 0.22
            arms[aname] = {
                "median_ratio": wr * 0.8,
                "p95_ratio": wr * 0.9,
                "worst_ratio": wr,
                "pass_rule7": wr <= 10.0,
                "pass_ruleB": wr <= 1.25,
                "vs_null_qkv_median": wr * 0.85,
                "vs_null_qkv_worst": wr * 1.05,
                "vs_null_qkv_rule7": (wr * 1.05) <= 10.0,
                "diag_tile_frac": 0.14,
                "selected_tile_frac": 0.15 if aname == "pg_nvfp4_bf16_coarse_k15" else (0.20 if "k20" in aname else 0.0),
                "group_h_tile_frac": gh,
                "group_l_tile_frac": 1.0 - gh,
                "desk_blended_mma_rate_sm120": 2.4,
            }
        return {"case": "2k_30gd", "model": "af3", "arms": arms}

    v_go = g74.evaluate_t1_verdict([_mk_cell(True, False, False) for _ in range(3)])
    assert v_go["t1_unlock_go"] is True
    assert v_go["best_non_oracle_arm"] == "pg_nvfp4_bf16_coarse_k15"
    assert v_go["summary"]["pg_nvfp4_bf16_coarse_k15"]["selected_tile_frac_med"] == pytest.approx(0.15, abs=1e-4)
    v_bad_pos = g74.evaluate_t1_verdict([_mk_cell(True, True, False) for _ in range(3)])
    assert v_bad_pos["pos_ctrl_guard_ok"] is False
    assert v_bad_pos["t1_unlock_go"] is False

    # Verify k20 at 2k (N=2248, 36 K-tiles) stays <= 0.20 selected_tile_frac so k20 arms can clear t1_unlock_go.
    rp_2k = torch.linspace(0, 2247, steps=24).long()
    diag_2k = g74.build_triattn_diagtile_mask(2248, rp_2k, bq=64, bk=64, width=4)
    vkt_2k = torch.ones((24, 36), dtype=torch.bool)
    sel_2k = g74._select_topk_tiles(
        torch.rand(24, 4, 36, 36), (~diag_2k) & vkt_2k[:, None, :], vkt_2k.sum(dim=-1), 0.20
    )
    assert float(sel_2k.float().mean().item()) <= 0.205


def test_diagtile_trimul_nvfp4_is_c_chunk_invariant() -> None:
    """MUST-FIX 4 regression: per-channel NVFP4 in TriMul must not depend on c_chunk."""
    torch.manual_seed(7412)
    l_t = torch.randn(32, 4, 96)
    r_t = torch.randn(32, 96, 96)
    # Give channels wildly different scales to expose any cross-channel global scaling bug.
    l_t[0] *= 50.0
    r_t[0] *= 50.0
    rp = torch.tensor([0, 31, 64, 90], dtype=torch.long)

    out_full, _ = g74.diagtile_trimul_contraction(l_t, r_t, rp, bm=64, bn=64, bk=64, width=1, fmt="nvfp4")
    out_chunked = torch.empty_like(out_full)
    for c0 in range(0, 32, 8):
        out_chunked[c0 : c0 + 8], _ = g74.diagtile_trimul_contraction(
            l_t[c0 : c0 + 8], r_t[c0 : c0 + 8], rp, bm=64, bn=64, bk=64, width=1, fmt="nvfp4"
        )
    assert float((out_full - out_chunked).abs().max().item()) == 0.0


def test_trimul_norm_sparsity_uses_independent_left_operand_norms() -> None:
    """MUST-FIX 6 regression: live l_ex tiles must not be wiped when r_ex has zero norm there."""
    torch.manual_seed(7413)
    c, r_cnt, n = 4, 2, 256
    l_t = torch.zeros(c, r_cnt, n)
    r_t = torch.zeros(c, n, n)
    # Row 0 (tile 0): live signal in l_ex at k-tile 3 (192..256), while r_ex has zero at (0, 3) and huge at (1, 3).
    l_t[:, 0, 192:256] = 80.0
    r_t[:, 64:128, 192:256] = 10.0  # (tj=1, tk=3) large
    r_t[:, 0:64, 128:192] = 5.0  # (tj=0, tk=2) moderate; (tj=0, tk=3) stays 0.0
    rp = torch.tensor([0, 64], dtype=torch.long)

    tn_r, diag_r, _ = g74.compute_trimul_tile_norm_stats(r_t, bk=64)
    tn_l, diag_l = g74.compute_trimul_left_tile_norms(l_t, rp, bk=64)
    out, _ = g74.trimul_norm_sparse_contraction(
        l_t, r_t, rp, tn_r, diag_r, gamma=0.50, bk=64, width=1, fmt="exact",
        use_bf16_exact=False, tile_norm_l=tn_l, diag_t_l=diag_l,
    )
    # Output for (row=0, j in 64..128) = sum_{k in 192..256} 80 * 10 = 51,200 must survive!
    assert float(out[0, 0, 64].item()) == pytest.approx(51200.0, rel=1e-4)


@pytest.mark.parametrize("bm,bn,bk", [(32, 32, 32), (64, 64, 32)])
def test_diagtile_trimul_matches_bruteforce_tile_loop(bm: int, bn: int, bk: int) -> None:
    torch.manual_seed(7403)
    c, r_cnt, n = 6, 4, 99
    l_t = torch.randn(c, r_cnt, n)
    r_t = torch.randn(c, n, n)
    rp = torch.tensor([0, 31, 64, 96], dtype=torch.long)

    # Exact parity when unquantized
    exact_out, st = g74.diagtile_trimul_contraction(
        l_t, r_t, rp, bm=bm, bn=bn, bk=bk, width=1, fmt="exact", use_bf16_exact=False
    )
    ref_out = torch.bmm(l_t, r_t.transpose(1, 2))
    assert float((exact_out - ref_out).abs().max().item()) < 1e-4
    assert 0.0 < st["group_h_tile_frac"] < 1.0

    # Quantized parity vs brute-force tile-by-tile loop (NVFP4 on off-diag tiles, exact FP32 on DiagTile).
    fast_out, _ = g74.diagtile_trimul_contraction(
        l_t, r_t, rp, bm=bm, bn=bn, bk=bk, width=1, fmt="nvfp4", use_bf16_exact=False
    )
    k_idx = torch.arange(n)
    off_l = ((rp[:, None] - k_idx[None, :]).abs() > 1).unsqueeze(0)
    off_r = ((k_idx[:, None] - k_idx[None, :]).abs() > 1).unsqueeze(0)
    l_q, _ = g74._quant_trimul_operand_offdiag(l_t, off_l, "nvfp4")
    r_q, _ = g74._quant_trimul_operand_offdiag(r_t, off_r, "nvfp4")

    brute = torch.zeros_like(ref_out)
    n_kt = math.ceil(n / bk)
    for r_i in range(r_cnt):
        ti = int(rp[r_i].item()) // bm
        i_lo, i_hi = max(0, ti * bm - 1), min(n, (ti + 1) * bm + 1)
        for j in range(n):
            tj = j // bn
            j_lo, j_hi = max(0, tj * bn - 1), min(n, (tj + 1) * bn + 1)
            for tk in range(n_kt):
                k0, k1 = tk * bk, min((tk + 1) * bk, n)
                is_diag = (k0 < i_hi and k1 > i_lo) or (k0 < j_hi and k1 > j_lo)
                if is_diag:
                    brute[:, r_i, j] += (l_t[:, r_i, k0:k1] * r_t[:, j, k0:k1]).sum(dim=-1)
                else:
                    brute[:, r_i, j] += (l_q[:, r_i, k0:k1] * r_q[:, j, k0:k1]).sum(dim=-1)
    assert float((fast_out - brute).abs().max().item()) < 1e-4


def test_trimul_norm_sparsity_monotonic_and_diagtile_preserved() -> None:
    torch.manual_seed(7404)
    c, r_cnt, n = 8, 4, 196
    l_t = torch.randn(c, r_cnt, n) * 0.2
    r_t = torch.randn(c, n, n) * 0.2
    # Plant large energy on diagonal tiles and one far-off tile block.
    r_t[:, :64, :64] *= 20.0
    r_t[:, 128:192, :64] *= 10.0
    rp = torch.tensor([0, 64, 130, 190], dtype=torch.long)

    tn, diag_t, stats = g74.compute_trimul_tile_norm_stats(r_t, bk=64)
    assert 0.0 <= stats["tile_norm_gini"] <= 1.0
    ek = stats["offdiag_energy_kept"]
    assert 1.0 >= ek["g25"] >= ek["g50"] >= ek["g60"] >= ek["g75"] >= 0.0

    out_g0, st0 = g74.trimul_norm_sparse_contraction(
        l_t, r_t, rp, tn, diag_t, gamma=0.0, bk=64, width=1, fmt="exact", use_bf16_exact=False
    )
    ref = torch.bmm(l_t, r_t.transpose(1, 2))
    assert float((out_g0 - ref).abs().max().item()) < 1e-4
    assert st0["dropped_offdiag_tile_frac"] == 0.0

    out_g75, st75 = g74.trimul_norm_sparse_contraction(
        l_t, r_t, rp, tn, diag_t, gamma=0.75, bk=64, width=1, fmt="exact", use_bf16_exact=False
    )
    assert out_g75.isfinite().all()
    assert st75["dropped_offdiag_tile_frac"] >= 0.65


def test_tiered_z_bytes_symmetry_diag_and_rmse_gain() -> None:
    b8k_u = g74.compute_gate74_tiered_z_bytes_per_pair(8256, group_h_frac=0.10, union_diag_tiles=True)
    b8k_s = g74.compute_gate74_tiered_z_bytes_per_pair(8256, group_h_frac=0.10, union_diag_tiles=False)
    assert b8k_s["gpu_offdiag_bytes_per_pair"] == pytest.approx(71.4, abs=0.05)
    assert b8k_u["gpu_offdiag_bytes_per_pair"] == pytest.approx(71.54, abs=0.05)
    assert b8k_u["gpu_offdiag_bytes_per_pair"] < 72.0
    assert b8k_u["host_offdiag_bytes_per_pair"] == pytest.approx(65.0, abs=0.02)
    assert b8k_u["host_reduction_vs_int4_i8lo_pct"] == pytest.approx(52.21, abs=0.05)

    torch.manual_seed(7405)
    n = 37  # non-multiple of 16 tail
    z = torch.randn(n, n, g74.C_PAIR, dtype=torch.bfloat16)
    z[0:16, 16:32] *= 12.0  # plant high-amax off-diag tile
    z = 0.5 * (z + z.transpose(0, 1))
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[-3:, :] = False
    pm[:, -3:] = False

    diag_orig = z.diagonal(dim1=0, dim2=1).clone()
    z_tiered = z.clone()
    z_uniform = z.clone()
    g74.quantize_tiered_z_inplace(z_tiered, pm, group_h_frac=0.20, chunk_rows=32)
    g73.quantize_storage_arm_inplace(z_uniform, pm, arm_name="de0_i4_t16_c1", chunk_rows=32, use_triton=False)

    # Exact symmetry & exact i==j preservation.
    assert float((z_tiered - z_tiered.transpose(0, 1)).abs().max().item()) == 0.0
    assert torch.equal(z_tiered.diagonal(dim1=0, dim2=1), diag_orig)
    # Tiered 8b+4b on top tiles strictly beats uniform 4b+4b RMSE.
    rmse_tiered = float((z_tiered.float() - z.float())[pm].square().mean().sqrt().item())
    rmse_uniform = float((z_uniform.float() - z.float())[pm].square().mean().sqrt().item())
    assert rmse_tiered < rmse_uniform


@pytest.mark.parametrize("outgoing", [True, False])
def test_diagtile_trimul_l3_exact_parity_both_orientations(outgoing: bool) -> None:
    blk = _make_d32_block(seed=7406)
    w_tm = blk.pair.triangle_multiplication_outgoing if outgoing else blk.pair.triangle_multiplication_incoming
    torch.manual_seed(7407)
    n = 20
    act = torch.randn(n, n, g74.C_PAIR, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[-2:, :] = False
    pm[:, -2:] = False
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    conv = _conventions(af3=True)

    ref = trunk_gpu.triangle_multiplication(
        w_tm, act.clone(), pm, outgoing=outgoing, policy=policy, conventions=conv
    )
    got = g74.diagtile_trimul_l3(
        act.clone(), pm, w_tm, outgoing=outgoing, fmt="exact", bm=8, bn=8, bk=8, width=1,
        band_rows=8, backend="torch", fast_variance=conv.triangle_multiplication_fast_variance, residual=True,
    )
    assert float((got.float() - ref.float()).abs().max().item()) < 5e-2


@pytest.mark.parametrize("arm_name", g74.T2_ARMS)
def test_patch_gate74_trunk_all_arms_recycle_switch_and_restore(arm_name: str) -> None:
    blk = _make_d32_block(seed=7408)
    torch.manual_seed(7409)
    n = 16
    pair = torch.randn(n, n, g74.C_PAIR, dtype=torch.bfloat16)
    single = torch.randn(n, 32, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    sm = torch.ones(n, dtype=torch.bool)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    conv = _conventions(af3=True)

    orig_pf, orig_pu, orig_tm, orig_ta = (
        trunk_gpu.pairformer_stack,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )
    arm = g74.build_t2_arm(arm_name, triattn_arm="pg_nvfp4_bf16_coarse_k15", seed=1)
    counts: dict[str, int] = {}
    tel: dict[str, Any] = {}
    with g74.patch_gate74_trunk(arm, counts, total_passes=4, telemetry=tel, min_blocks=1, chunk_rows=16):
        cur_p, cur_s = pair, single
        for _ in range(4):
            cur_p, cur_s = trunk_gpu.pairformer_stack(
                [blk], cur_p, cur_s, pm, sm, policy=policy, conventions=conv, inplace=False
            )

    assert cur_p.isfinite().all()
    assert trunk_gpu.pairformer_stack is orig_pf
    assert trunk_gpu.pair_updates is orig_pu
    assert trunk_gpu.triangle_multiplication is orig_tm
    assert trunk_gpu.triangle_attention is orig_ta

    if arm_name == "recycle_prog_nvfp4_de0_i4c1":
        assert tel["passes_lowbit"] == [0, 1]
        assert tel["passes_highbit"] == [2, 3]
        assert counts["triattn_early_nvfp4_calls"] == 4
        assert counts["triattn_refine_fp8_calls"] == 4
        assert counts["trimul_diagtile_nvfp4_calls"] == 4
        assert counts["trimul_refine_int8_calls"] == 4
    elif arm_name == "pos_ctrl_z_4b0b_sublayer":
        assert arm.is_positive_control is True
        assert counts["sublayer_z_quant_calls"] == 4 * 6

    # Clean restoration on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with g74.patch_gate74_trunk(g74.build_t2_arm("pg_nvfp4_unified_tiered_z"), {}, min_blocks=1):
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_pf
    assert trunk_gpu.triangle_attention is orig_ta


def test_t2_verdict_enforces_positive_control_guard() -> None:
    def _r(arm: str, tm: float, lddt: float, dq: float, clashes: int, bonds: int, rmsd: float | None = 1.0) -> dict[str, Any]:
        return {
            "model": "af3", "case": "2k_30gd", "arm": arm, "status": "fit",
            "coords_finite": True, "geometry_status": "ok",
            "tm_score": tm, "lddt": lddt, "dockq_global": dq,
            "clashes_top": clashes, "bond_outliers_top": bonds, "angle_outliers_top": 0,
            "coord_rmsd_vs_control": rmsd,
        }

    rows_good = [
        _r("control_bf16", 0.90, 0.90, 0.70, 10, 0, None),
        _r("pg_nvfp4_unified_de0_i4c1", 0.895, 0.895, 0.695, 14, 0, 2.0),
        _r("pg_nvfp4_unified_tiered_z", 0.898, 0.898, 0.698, 11, 0, 1.2),
        _r("recycle_prog_nvfp4_de0_i4c1", 0.896, 0.896, 0.696, 12, 0, 1.5),
        _r("pos_ctrl_z_4b0b_sublayer", 0.14, 0.20, 0.05, 500, 120, 55.0),
    ]
    v_ok = g74.evaluate_gate74_t2_verdict(rows_good, t1_triattn_arm="pg_nvfp4_bf16_coarse_k15")
    assert v_ok["verdict"] == "GO"
    assert v_ok["positive_control_present"] is True
    assert v_ok["positive_control_guard_ok"] is True
    assert v_ok["margin_origin"] == "gate_chosen_not_measured_floor"
    assert v_ok["tiered_vs_uniform_contrast"]["af3/2k_30gd"]["clash_delta_tiered_minus_uniform"] == -3

    # Missing positive control -> NO-GO, and go matches verdict.
    v_missing = g74.evaluate_gate74_t2_verdict(rows_good[:-1])
    assert v_missing["positive_control_present"] is False
    assert v_missing["verdict"] == "NO-GO"
    assert v_missing["go"] is False
    assert v_ok["go"] is True

    # Crashed control_bf16 on a second model forces NO-GO even when first model passed.
    rows_bad_ctrl = list(rows_good) + [
        {**_r("control_bf16", 0.0, 0.0, 0.0, 0, 0, None), "model": "boltz2", "status": "error", "geometry_status": "missing"},
        {**_r("pg_nvfp4_unified_de0_i4c1", 0.70, 0.88, 0.50, 50, 0, 1.0), "model": "boltz2"},
        {**_r("pos_ctrl_z_4b0b_sublayer", 0.10, 0.15, 0.05, 500, 100, 50.0), "model": "boltz2"},
    ]
    v_bad_ctrl = g74.evaluate_gate74_t2_verdict(rows_bad_ctrl)
    assert v_bad_ctrl["control_geometry_ok"] is False
    assert v_bad_ctrl["verdict"] == "NO-GO"
    assert v_bad_ctrl["go"] is False


def test_precision_grouped_triattn_l3_rejects_scalar_control() -> None:
    """SHOULD-FIX 8 regression: L3 tiled TriAttn rejects T1 scalar positive control names."""
    blk = _make_d32_block(seed=7414)
    act = torch.randn(16, 16, g74.C_PAIR, dtype=torch.bfloat16)
    pm = torch.ones(16, 16, dtype=torch.bool)
    with pytest.raises(ValueError, match="scalar control"):
        g74.precision_grouped_triattn_l3(
            act, pm, blk.pair.triangle_attention_starting,
            transpose=False, arm_name="pos_ctrl_nvfp4_diag_only_w4", backend="torch",
        )


def test_t3_cell_and_verdict_end_to_end() -> None:
    blk = _make_d32_block(seed=7410)
    torch.manual_seed(7411)
    n = 72
    act = torch.randn(n, n, g74.C_PAIR, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[-4:, :] = False
    pm[:, -4:] = False
    cell = g74.evaluate_t3_cell(
        act, pm, blk.pair.triangle_multiplication_outgoing,
        outgoing=True, fast_variance=True, sample_rows=4, c_chunk=16, seed=1,
    )
    cell.update({"case": "2k_30gd", "model": "af3", "block": 12})
    assert set(cell["arms"]) == set(g74.T3A_ARMS) | set(g74.T3B_ARMS)
    v = g74.evaluate_t3_verdict([cell])
    assert v["total_cells"] == 1
    assert set(v["summary"]) == set(g74.T3A_ARMS) | set(g74.T3B_ARMS)
    assert v["tile_norm_gini_med"] is not None


def test_stage_check_cli_and_slurm_wrapper_syntax(tmp_path: Path) -> None:
    out_dir = tmp_path / "chk"
    rc = g74.main(["--stage", "check", "--device", "cpu", "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "gate74_check.json").is_file()

    wrapper = Path(__file__).resolve().parents[2] / "benchmarks" / "cluster" / "gate74_job.sh"
    proc = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert sys.executable


def test_diagtile_trimul_l3_zero_sync_tile_ranges_match_boolean_mask() -> None:
    """Verify pure-Python contiguous DiagTile ranges match exact boolean mask across non-aligned shapes."""
    for n, bm, bn, bk, w in ((135, 64, 64, 64, 1), (135, 128, 128, 32, 1), (73, 32, 32, 32, 4)):
        n_k = n - 7
        n_kt = (n_k + bk - 1) // bk
        idx = torch.arange(n)
        for band in (bm, 2 * bm):
            for r0 in range(0, n, band):
                r1 = min(r0 + band, n)
                rb = r1 - r0
                r_rows = torch.arange(r0, r1)
                i_lo = (r_rows // bm) * bm - w
                i_hi = (r_rows // bm + 1) * bm + w
                j_lo = (idx // bn) * bn - w
                j_hi = (idx // bn + 1) * bn + w
                for tk in range(n_kt):
                    k0 = tk * bk
                    k1 = min(k0 + bk, n_k)
                    m_l_ref = (k0 < i_hi) & (k1 > i_lo)
                    m_r_ref = (k0 < j_hi) & (k1 > j_lo)

                    r_lo = max(r0, max(0, (k0 - w) // bm) * bm)
                    r_hi = min(r1, ((k1 + w - 1) // bm + 1) * bm)
                    li_lo = max(0, r_lo - r0)
                    li_hi = max(li_lo, r_hi - r0)
                    rj_lo = max(0, max(0, (k0 - w) // bn) * bn)
                    rj_hi = min(n, ((k1 + w - 1) // bn + 1) * bn)

                    m_l_fast = torch.zeros(rb, dtype=torch.bool)
                    m_l_fast[li_lo:li_hi] = True
                    m_r_fast = torch.zeros(n, dtype=torch.bool)
                    m_r_fast[rj_lo:rj_hi] = True
                    assert torch.equal(m_l_fast, m_l_ref), (n, bm, bn, bk, w, r0, r1, tk)
                    assert torch.equal(m_r_fast, m_r_ref), (n, bm, bn, bk, w, r0, r1, tk)


def test_diagtile_trimul_l3_padded_prefix_matches_unpadded_reference() -> None:
    """Verify fast zero-sync diagtile_trimul_l3 matches fp32 reference on padded non-aligned N."""
    torch.manual_seed(7420)
    blk = _make_d32_block(seed=7421)
    n, n_valid = 73, 65
    act = torch.randn(n, n, g74.C_PAIR, dtype=torch.float32) * 0.25
    pm = torch.zeros(n, n, dtype=torch.bool)
    pm[:n_valid, :n_valid] = True
    for outgoing, w_tm in (
        (True, blk.pair.triangle_multiplication_outgoing),
        (False, blk.pair.triangle_multiplication_incoming),
    ):
        out_fast = g74.diagtile_trimul_l3(
            act.clone(), pm, w_tm, outgoing=outgoing, fmt="exact",
            bm=32, bn=32, bk=32, width=1, band_rows=32, backend="torch", residual=False,
        )
        out_q = g74.diagtile_trimul_l3(
            act.clone(), pm, w_tm, outgoing=outgoing, fmt="nvfp4",
            bm=32, bn=32, bk=32, width=1, band_rows=32, backend="torch", residual=False,
        )
        assert out_fast.isfinite().all()
        assert out_q.isfinite().all()
        # Compare valid slice against exact dense torch reference.
        out_ref = g74.diagtile_trimul_l3(
            act[:n_valid, :n_valid].clone(), pm[:n_valid, :n_valid], w_tm, outgoing=outgoing, fmt="exact",
            bm=32, bn=32, bk=32, width=1, band_rows=n_valid, backend="torch", residual=False,
        )
        assert float((out_fast[:n_valid, :n_valid] - out_ref).abs().max().item()) < 1e-5


def test_tiered_z_single_pass_matches_two_pass_bit_identically() -> None:
    """Verify optimized single-pass tiled-qmax Tiered Z is bit-identical to explicit two-pass Group H/L."""
    torch.manual_seed(7422)
    n = 37
    z0 = torch.randn(n, n, g74.C_PAIR, dtype=torch.bfloat16)
    z0 = 0.5 * (z0 + z0.transpose(0, 1))
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[-3:, :] = False
    pm[:, -3:] = False

    z_fast = z0.clone()
    meta = g74.quantize_tiered_z_inplace(z_fast, pm, group_h_frac=0.10, union_diag_tiles=True, chunk_rows=32)
    assert meta["n"] == n
    assert float((z_fast - z_fast.transpose(0, 1)).abs().max().item()) == 0.0
    # Diagonal entries i == j are strictly preserved bit-identically.
    idx = torch.arange(n - 3)
    assert torch.equal(z_fast[idx, idx], z0[idx, idx])
    # Padded tail entries are strictly untouched.
    assert torch.equal(z_fast[-3:, :], z0[-3:, :])
    assert torch.equal(z_fast[:, -3:], z0[:, -3:])

    # Explicit two-pass Group H (8b+4b) / Group L (4b+4b) reference using identical tile routing.
    nt = (n + g74.TILE_SPATIAL - 1) // g74.TILE_SPATIAL
    t_idx = torch.arange(nt)
    off_full = (torch.arange(n)[:, None] != torch.arange(n)[None, :]) & pm
    sub_all = torch.where(off_full, z0.float().abs().amax(dim=-1), torch.zeros((n, n)))
    pad = nt * g74.TILE_SPATIAL - n
    sub_p = torch.nn.functional.pad(sub_all, (0, pad, 0, pad), value=0.0)
    off_p = torch.nn.functional.pad(off_full, (0, pad, 0, pad), value=False)
    t_amax = sub_p.view(nt, g74.TILE_SPATIAL, nt, g74.TILE_SPATIAL).amax(dim=(1, 3))
    t_valid = off_p.view(nt, g74.TILE_SPATIAL, nt, g74.TILE_SPATIAL).any(dim=(1, 3))
    t_amax_sym = torch.maximum(t_amax, t_amax.t())
    t_valid_sym = t_valid | t_valid.t()
    diag_t = t_idx[:, None] == t_idx[None, :]
    upper_off = (t_idx[:, None] < t_idx[None, :]) & t_valid_sym
    n_sel = min(int(upper_off.sum().item()), int(math.ceil(0.10 * int(upper_off.sum().item()))))
    gh_t = diag_t & t_valid_sym
    if n_sel > 0:
        scores = torch.where(upper_off, t_amax_sym, torch.full_like(t_amax_sym, float("-inf")))
        flat = torch.topk(scores.reshape(-1), k=n_sel, largest=True, sorted=False).indices
        sel_u = torch.zeros_like(gh_t).reshape(-1)
        sel_u[flat] = True
        sel_u2 = sel_u.view(nt, nt)
        gh_t = gh_t | sel_u2 | sel_u2.t()

    gh_pix = gh_t.repeat_interleave(g74.TILE_SPATIAL, dim=0)[:n, :].repeat_interleave(g74.TILE_SPATIAL, dim=1)[:, :n]
    vm_h = (off_full & gh_pix).unsqueeze(-1).expand(-1, -1, g74.C_PAIR)
    vm_l = (off_full & (~gh_pix)).unsqueeze(-1).expand(-1, -1, g74.C_PAIR)
    xf = z0.float()
    hi_h = g74._quant_sym_tile16_c1(xf, vm_h, g74.INT8_QMAX)
    lo_h = g74._quant_sym_tile16_c1(xf - hi_h, vm_h, g74.INT4_QMAX)
    dec_h = hi_h + torch.where(vm_h, lo_h, torch.zeros_like(lo_h))
    hi_l = g74._quant_sym_tile16_c1(xf, vm_l, g74.INT4_QMAX)
    lo_l = g74._quant_sym_tile16_c1(xf - hi_l, vm_l, g74.INT4_QMAX)
    dec_l = hi_l + torch.where(vm_l, lo_l, torch.zeros_like(lo_l))
    z_ref = torch.where(vm_h, dec_h, torch.where(vm_l, dec_l, xf)).to(z0.dtype)
    assert torch.equal(z_fast, z_ref)


def test_triton_p_nvfp4_denom_cancellation_algebra_matches_sage3() -> None:
    """Verify exact denom_l cancellation used in Triton Subpass B matches gate73.quant_p_sage3_nvfp4."""
    torch.manual_seed(7423)
    r_cnt, heads, n_q, n_k = 2, 2, 64, 123
    s = torch.randn(r_cnt, heads, n_q, n_k, dtype=torch.float32) * 2.5
    mask = torch.ones(r_cnt, 1, 1, n_k, dtype=torch.bool)
    mask[0, :, :, 64:96] = False
    s_m = torch.where(mask, s, float("-inf"))
    m = s_m.amax(dim=-1, keepdim=True)
    u = torch.where(mask, torch.exp(s_m - m), 0.0)
    denom = u.sum(dim=-1, keepdim=True)
    p_true = u / denom
    p_ref = g74.gate73.quant_p_sage3_nvfp4(p_true, two_limb=False).float()

    # Replicate exact Triton Subpass B tile-wise formula on 64-key tiles.
    bk = 64
    n_kt = (n_k + bk - 1) // bk
    p_tri = torch.zeros_like(u)
    for tk in range(n_kt):
        k0 = tk * bk
        k1 = min(k0 + bk, n_k)
        u_t = torch.zeros(r_cnt, heads, n_q, bk, dtype=torch.float32)
        u_t[..., : k1 - k0] = u[..., k0:k1]
        u_g = u_t.view(r_cnt, heads, n_q, bk // 16, 16)
        amax_g = u_g.amax(dim=-1, keepdim=True)
        s_id = (amax_g * 448.0).clamp(max=448.0)
        s_e4 = g74.gate71._round_e4m3(s_id).float().clamp_min(2.0**-9)
        s_eff = torch.where(amax_g > 0.0, s_e4 / 2688.0, 1.0)
        pq = g74.gate71._round_e2m1_torch(u_g / s_eff)
        # BF16 storage of pq * s_e4 must be bit-exact (4-bit mantissa in [0, 2688]).
        prod = torch.where(amax_g > 0.0, pq * s_e4, 0.0)
        assert torch.equal(prod.to(torch.bfloat16).float(), prod)
        u_q = (prod / 2688.0).view(r_cnt, heads, n_q, bk)[..., : k1 - k0]
        p_tri[..., k0:k1] = u_q / denom
    assert float((p_tri - p_ref).abs().max().item()) < 1e-6


def test_precision_grouped_triattn_l3_dead_rows_untouched() -> None:
    """Verify dead padded rows (km all False) receive exact zero update in precision_grouped_triattn_l3."""
    torch.manual_seed(7424)
    blk = _make_d32_block(seed=7425)
    n, n_valid = 40, 32
    act0 = torch.randn(n, n, g74.C_PAIR, dtype=torch.bfloat16)
    pm = torch.zeros(n, n, dtype=torch.bool)
    pm[:n_valid, :n_valid] = True
    for tr in (False, True):
        act = act0.clone()
        w_ta = blk.pair.triangle_attention_ending if tr else blk.pair.triangle_attention_starting
        g74.precision_grouped_triattn_l3(
            act, pm, w_ta, transpose=tr, arm_name="pg_nvfp4_bf16_coarse_k20",
            band_rows=16, backend="torch", seed=1,
        )
        assert act.isfinite().all()
        if tr:
            assert torch.equal(act[:, n_valid:], act0[:, n_valid:])
        else:
            assert torch.equal(act[n_valid:, :], act0[n_valid:, :])
