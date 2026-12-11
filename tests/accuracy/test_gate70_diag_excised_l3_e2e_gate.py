"""CPU unit tests for Gate 70 (Level-3 E2E DiagExcised trunk compute + closed-loop control)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.accuracy import gate68_diag_compute_and_chain_probe as g68
from benchmarks.accuracy import gate69_sm120_rate_and_closed_loop_probe as g69
from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as g70
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import quant_int8_sym
from benchmarks.accuracy.gate66_channel_rotation_z_probe import apply_channel_rotation, randomized_hadamard
from src.models.boltz2 import trunk as boltz2_trunk
from src.ops.weights import TriangleAttentionWeights
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from src.stacks.conventions import TrunkConventions
from tests.accuracy.test_gate66_channel_rotation_z_probe import _make_synthetic_block


def _make_d32_block(*, seed: int = 0):
    """Build a synthetic Pairformer block with real AF3/Boltz-2 head_dim=32 (4 heads x 32 = 128)."""
    blk = _make_synthetic_block(c=128, s_dim=32, seed=seed)
    gen = torch.Generator().manual_seed(seed + 777)

    def _ta_d32() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=torch.ones(128, dtype=torch.bfloat16),
            norm_offset=torch.zeros(128, dtype=torch.bfloat16),
            pair_bias=(torch.randn(128, 4, generator=gen, dtype=torch.bfloat16) * 0.08).contiguous(),
            q=(torch.randn(128, 128, generator=gen, dtype=torch.bfloat16) * 0.08).contiguous(),
            k=(torch.randn(128, 128, generator=gen, dtype=torch.bfloat16) * 0.08).contiguous(),
            v=(torch.randn(128, 128, generator=gen, dtype=torch.bfloat16) * 0.08).contiguous(),
            gate=(torch.randn(128, 128, generator=gen, dtype=torch.bfloat16) * 0.08).contiguous(),
            output=(torch.randn(128, 128, generator=gen, dtype=torch.bfloat16) * 0.08).contiguous(),
            num_heads=4,
        )

    return replace(
        blk,
        pair=replace(
            blk.pair,
            triangle_attention_starting=_ta_d32(),
            triangle_attention_ending=_ta_d32(),
        ),
    )


def _conventions(*, af3: bool = True) -> TrunkConventions:
    return TrunkConventions(
        triangle_attention_fast_variance=af3,
        triangle_multiplication_fast_variance=af3,
        transition_fast_variance=af3,
        single_logits_fast_variance=af3,
        single_attention_fast_variance=af3,
        msa_attention_fast_variance=af3,
        outer_product_mean_fast_variance=af3,
        outer_product_mean_normalization="bias_then_divide" if af3 else "divide_then_bias",
        triangle_mask_mode="where" if af3 else "additive",
        msa_mask_mode="where" if af3 else "pair_additive",
        single_attention_mask_mode="additive",
        bias_from_untransposed=af3,
        key_mask_swapped=af3,
        skip_last_msa_update=False,
        msa_block_order="opm_first" if af3 else "opm_after_msa",
        msa_transition_masked=False,
    )


def test_gate70_arm_registry_and_positive_control() -> None:
    for name in g70.DEFAULT_GATE70_ARMS:
        assert name in g70.L3_GATE70_ARMS
    assert g70.L3_GATE70_ARMS["pos_ctrl_nvfp4_no_diag"].is_positive_control is True
    assert g70.L3_GATE70_ARMS["diag_compute_fp8"].triattn_r32_qk is True
    assert g70.L3_GATE70_ARMS["diag_compute_fp8"].triattn_width == 4
    assert g70.L3_GATE70_ARMS["diag_compute_fp8"].trimul_width == 1
    assert g70.L3_GATE70_ARMS["diag_compute_int8"].triattn_r32_qk is False
    assert g70.L3_GATE70_ARMS["full_gate70_combo"].adaptive_prec is True
    assert g70.L3_GATE70_ARMS["full_gate70_combo"].early_stop is True


@pytest.mark.parametrize("outgoing", [True, False])
def test_trimul_diag_excised_matches_gate68_algebraic_identity(outgoing: bool) -> None:
    """``(a_q + a_band)(b_q + b_band)^T`` must match Gate 68's 4-term ``diag_excised_trimul_contraction``."""
    torch.manual_seed(17 if outgoing else 29)
    c, n = 16, 80  # non-multiple of 64 to exercise tail group padding
    a_full = torch.randn(c, n, n, dtype=torch.float32)
    b_full = torch.randn(c, n, n, dtype=torch.float32)
    # Inject a realistic 35x Dirac diagonal spike at |i - j| <= 1.
    idx = torch.arange(n)
    d1 = (idx[:, None] - idx[None, :]).abs() <= 1
    a_full[:, d1] *= 35.0
    b_full[:, d1] *= 35.0

    r0, r1 = 16, 40
    row_pos = torch.arange(r0, r1, dtype=torch.long)

    if outgoing:
        l_ref = a_full[:, r0:r1, :]
        r_ref = b_full
        ref_out = g68.diag_excised_trimul_contraction(l_ref, r_ref, row_pos, width=1, fmt="int8_1x64")

        a_hat = g70.quantize_trimul_operand_diag_excised(
            a_full[:, r0:r1, :], fmt="int8_1x64", width=1, axis_k=2, row_offset=r0, c_chunk=8
        )
        b_hat = g70.quantize_trimul_operand_diag_excised(
            b_full, fmt="int8_1x64", width=1, axis_k=2, row_offset=0, c_chunk=8
        )
        got_out = torch.bmm(a_hat, b_hat.transpose(1, 2))
    else:
        # Incoming: out[c, i, j] = sum_k b[c, k, i] * a[c, k, j] for band j in [r0, r1).
        l_ref = a_full[:, :, r0:r1].transpose(1, 2).contiguous()  # [C, R, K]
        r_ref = b_full.transpose(1, 2).contiguous()  # [C, N, K]
        ref_out = g68.diag_excised_trimul_contraction(l_ref, r_ref, row_pos, width=1, fmt="int8_1x64").transpose(1, 2)

        a_hat = g70.quantize_trimul_operand_diag_excised(
            a_full[:, :, r0:r1], fmt="int8_1x64", width=1, axis_k=1, row_offset=r0, c_chunk=8
        )
        b_hat = g70.quantize_trimul_operand_diag_excised(
            b_full, fmt="int8_1x64", width=1, axis_k=1, row_offset=0, c_chunk=8
        )
        got_out = torch.bmm(b_hat.transpose(1, 2), a_hat)

    rel_diff = float((got_out - ref_out).norm().item() / ref_out.norm().clamp_min(1e-8).item())
    assert rel_diff < 1e-5, f"outgoing={outgoing}: rel_diff={rel_diff}"

    # Verify padded mask entries cannot pollute off-diagonal scales.
    mask_2d = torch.ones(n, n, dtype=torch.bool)
    mask_2d[:, 68:] = False
    mask_2d[68:, :] = False
    a_polluted = a_full.clone()
    a_polluted[:, :, 68:] = 1e4  # huge garbage in masked region
    q_masked = g70.quantize_trimul_operand_diag_excised(
        a_polluted, fmt="int8_1x64", width=1, axis_k=2, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    a_clean = a_full.clone()
    a_clean[:, :, 68:] = 0.0
    a_clean[:, 68:, :] = 0.0
    q_clean = g70.quantize_trimul_operand_diag_excised(
        a_clean, fmt="int8_1x64", width=1, axis_k=2, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    assert torch.equal(q_masked, q_clean)


@pytest.mark.parametrize(
    ("fmt", "r32_qk"),
    [
        ("fp8s", True),
        ("int8", False),
        ("fp8_tile64", True),
    ],
)
def test_triattn_diag_excised_band_matches_gate68_69_lse(fmt: str, r32_qk: bool) -> None:
    """Fast split bulk + O(w) gathered salient LSE merge must match Gate 68/69 ``diag_excised_triattn_lse``."""
    torch.manual_seed(41)
    n, heads, dim = 37, 4, 32
    r0, band = 9, 6
    q = torch.randn(band, heads, n, dim, dtype=torch.float32)
    k = torch.randn(band, heads, n, dim, dtype=torch.float32)
    v = torch.randn(band, heads, n, dim, dtype=torch.float32)
    bias = torch.randn(heads, n, n, dtype=torch.float32)
    # Inject strong diagonal bias + self-key spike.
    idx = torch.arange(n)
    bias[:, idx, idx] += 12.0
    for b in range(band):
        k[b, :, r0 + b, :] *= 8.0
        v[b, :, r0 + b, :] *= 5.0

    # Include partial masking on the last 4 keys AND one all-masked padded row to verify zero NaNs.
    km = torch.ones(band, n, dtype=torch.bool)
    km[:, -4:] = False
    km[-1, :] = False

    got = g70.diag_excised_triattn_band(
        q,
        k,
        v,
        bias,
        km,
        row_start=r0,
        fmt=fmt,
        r32_qk=r32_qk,
        width=4,
        mask_mode="where",
        backend="torch",
    )
    assert got.isfinite().all()
    assert torch.all(got[-1] == 0.0)

    # Compare non-all-masked rows against Gate 68/69 reference diag_excised_triattn_lse.
    q_src, k_src, v_src = q[:-1], k[:-1], v[:-1]
    if r32_qk:
        r32 = randomized_hadamard(dim, seed=0, device=q.device)
        q_rot = apply_channel_rotation(q_src, r32, inverse=False)
        k_rot = apply_channel_rotation(k_src, r32, inverse=False)
    else:
        q_rot, k_rot = q_src, k_src

    if fmt == "fp8s":
        q_bg = g69.quant_fp8_fp32scale_last(q_rot)
        k_bg = g69.quant_fp8_fp32scale_last(k_rot)
        v_bg = g69.quant_fp8_fp32scale_last(v_src)
    elif fmt == "int8":
        q_bg = quant_int8_sym(q_rot, dim)
        k_bg = quant_int8_sym(k_rot, dim)
        v_bg = quant_int8_sym(v_src, dim)
    else:
        q_bg = g69.quant_fp8_tile_token(q_rot, g69.DEFAULT_TILE_K)
        k_bg = g69.quant_fp8_tile_token(k_rot, g69.DEFAULT_TILE_K)
        v_bg = g69.quant_fp8_tile_token(v_src, g69.DEFAULT_TILE_K)

    row_pos = torch.arange(r0, r0 + band - 1, dtype=torch.long)
    ref = g68.diag_excised_triattn_lse(
        q_src, k_src, v_src, bias, q_bg, k_bg, v_bg, bias, row_pos, width=4, key_mask_sub=km[:-1]
    )
    max_diff = float((got[:-1] - ref).abs().max().item())
    assert max_diff < 1e-5, f"fmt={fmt} r32_qk={r32_qk}: max_diff={max_diff}"


@pytest.mark.parametrize("af3", [True, False])
def test_diag_excised_ops_run_on_synthetic_pairformer_block(af3: bool) -> None:
    """Drop-in TriMul + TriAttn wrappers must run cleanly for both AF3 and Boltz-2 conventions."""
    blk = _make_d32_block(seed=101 if af3 else 202)
    blk_d16 = _make_synthetic_block(seed=303)
    torch.manual_seed(5)
    n = 16
    pair = torch.randn(n, n, 128, dtype=torch.bfloat16)
    single = torch.randn(n, 32, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    sm = torch.ones(n, dtype=torch.bool)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    conv = _conventions(af3=af3)

    counts: dict[str, int] = {}
    with g70.patch_gate70_trunk(g70.L3_GATE70_ARMS["diag_compute_fp8"], counts, min_blocks=1):
        out_p, out_s = trunk_gpu.pairformer_stack(
            [blk], pair.clone(), single.clone(), pm, sm, policy=policy, conventions=conv
        )
        # Head dim=16 (template-sized) must pass through untouched rather than firing DiagExcised TriAttn.
        out_p16, _ = trunk_gpu.pairformer_stack(
            [blk_d16], pair.clone(), single.clone(), pm, sm, policy=policy, conventions=conv
        )
    assert out_p.isfinite().all() and out_s is not None and out_s.isfinite().all()
    assert out_p16.isfinite().all()
    assert counts["trimul_diag_calls"] == 4
    assert counts["triattn_diag_calls"] == 2
    assert counts["triattn_passthrough"] == 2
    assert counts["pf_calls"] == 2


def test_closed_loop_controller_two_step_early_stop_gate69_trajectories() -> None:
    """2-consecutive-pass rule must catch 4k pass-7 dip, save 45.5% on 2k AF3, and never stop Boltz-2 early."""
    # Real Gate 69 4k_10fd AF3 pass trajectory (passes 1..10)
    traj_4k = [
        (1, 0.3536, 0.2023, 0.4797, 0.9419, 0.4341),
        (2, 0.1465, 0.0909, 0.1557, 0.9827, 0.9015),
        (3, 0.0845, 0.0655, 0.0915, 0.9906, 0.9634),
        (4, 0.0697, 0.0575, 0.0756, 0.9908, 0.9729),
        (5, 0.0637, 0.0509, 0.0676, 0.9924, 0.9654),
        (6, 0.0638, 0.0535, 0.0690, 0.9903, 0.9513),  # j50_inter < 0.960 resets streak!
        (7, 0.0633, 0.0488, 0.0658, 0.9907, 0.9288),  # late docking rearrangement caught!
        (8, 0.0587, 0.0493, 0.0625, 0.9917, 0.9786),  # streak = 1
        (9, 0.0539, 0.0467, 0.0580, 0.9940, 0.9800),  # streak = 2 -> stop at pass 9!
        (10, 0.0544, 0.0473, 0.0583, 0.9918, 0.9814),
    ]
    c4k = g70.ClosedLoopController(adaptive_prec=False, early_stop=True, total_passes=11)
    stopped_at = None
    for p_idx, da, di, dact, ja, ji in traj_4k:
        c4k.pass_idx = p_idx
        if c4k.update_from_pass_metrics(
            p_idx=p_idx, d_all=da, d_intra=di, d_active_inter=dact, j50_all=ja, j50_inter=ji
        ):
            stopped_at = p_idx
            break
    assert stopped_at == 9
    assert c4k.early_stopped is True

    # Real Gate 69 2k_30gd AF3 pass trajectory -> stops at pass 5 (6/11 passes = 45.5% saved)
    traj_2k = [
        (1, 0.2374, 0.1084, 0.3284, 0.9646, 0.7296),
        (2, 0.1437, 0.0644, 0.1828, 0.9835, 0.8867),
        (3, 0.1030, 0.0528, 0.1253, 0.9914, 0.9488),
        (4, 0.0556, 0.0398, 0.0616, 0.9940, 0.9771),  # streak = 1
        (5, 0.0504, 0.0366, 0.0549, 0.9944, 0.9813),  # streak = 2 -> stop!
    ]
    c2k = g70.ClosedLoopController(adaptive_prec=False, early_stop=True, total_passes=11)
    for p_idx, da, di, dact, ja, ji in traj_2k:
        c2k.pass_idx = p_idx
        if c2k.update_from_pass_metrics(
            p_idx=p_idx, d_all=da, d_intra=di, d_active_inter=dact, j50_all=ja, j50_inter=ji
        ):
            break
    assert c2k.stopped_at_pass == 5
    assert c2k.summary()["passes_run"] == 6
    assert c2k.summary()["compute_saved_frac"] == pytest.approx(5 / 11, abs=1e-4)

    # Real Gate 69 2k_30gd Boltz-2 4-pass trajectory -> never fires prematurely
    traj_b2 = [
        (1, 0.2334, 0.1880, 0.2519, 0.9557, 0.7226),
        (2, 0.0991, 0.0777, 0.1031, 0.9861, 0.9216),
        (3, 0.0834, 0.0575, 0.0906, 0.9887, 0.9266),
    ]
    cb2 = g70.ClosedLoopController(adaptive_prec=False, early_stop=True, total_passes=4)
    for p_idx, da, di, dact, ja, ji in traj_b2:
        cb2.pass_idx = p_idx
        assert not cb2.update_from_pass_metrics(
            p_idx=p_idx, d_all=da, d_intra=di, d_active_inter=dact, j50_all=ja, j50_inter=ji
        )
    assert cb2.early_stopped is False


def test_patch_restores_all_hooks_on_exception_and_boltz2_early_stop() -> None:
    orig_pf = trunk_gpu.pairformer_stack
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention
    orig_b2 = boltz2_trunk.trunk

    ctrl = g70.ClosedLoopController(adaptive_prec=True, early_stop=True, total_passes=4)
    counts: dict[str, int] = {}
    with pytest.raises(RuntimeError, match="boom"):
        with g70.patch_gate70_trunk(
            g70.L3_GATE70_ARMS["full_gate70_combo"], counts, controller=ctrl, boltz2_early_stop=True
        ):
            assert trunk_gpu.pairformer_stack is not orig_pf
            assert trunk_gpu.triangle_multiplication is not orig_tm
            assert trunk_gpu.triangle_attention is not orig_ta
            assert boltz2_trunk.trunk is not orig_b2
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_pf
    assert trunk_gpu.triangle_multiplication is orig_tm
    assert trunk_gpu.triangle_attention is orig_ta
    assert boltz2_trunk.trunk is orig_b2


def test_closed_loop_multi_pass_on_stack_entry_exit_and_boltz2_unwind(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end synthetic multi-pass check of adaptive_prec + 2-step early stop + Boltz-2 trunk unwind."""
    torch.manual_seed(99)
    n = 32
    asym = torch.cat([torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.long)])
    pm = torch.ones(n, n, dtype=torch.bool)
    sm = torch.ones(n, dtype=torch.bool)
    pair0 = torch.randn(n, n, 128, dtype=torch.bfloat16)
    single0 = torch.randn(n, 32, dtype=torch.bfloat16)

    # Constant synthetic contact map with inter-chain contacts -> identical consecutive passes trigger 2-step stop.
    contact_fixed = torch.zeros(n, n, dtype=torch.float32)
    contact_fixed[2:6, 18:22] = 0.85
    contact_fixed[18:22, 2:6] = 0.85

    def _fake_contact(_pair_t, _seq_mask_t, _v_idx):
        return contact_fixed.clone()

    # Identity pairformer stack so consecutive passes have d_all == 0, j50_all == 1, j50_inter == 1.
    monkeypatch.setattr(
        trunk_gpu,
        "pairformer_stack",
        lambda blocks, pair, single, pair_mask, seq_mask, **kw: (pair.clone(), single.clone()),
    )

    def _fake_b2_trunk(*_args, **_kwargs):
        p, s = pair0.clone(), single0.clone()
        for _ in range(5):
            p, s = trunk_gpu.pairformer_stack(
                [object()], p, s, pm, sm, policy=None, conventions=None, inplace=True
            )
        return s[None].float(), p[None].float()

    monkeypatch.setattr(boltz2_trunk, "trunk", _fake_b2_trunk)

    ctrl = g70.ClosedLoopController(
        adaptive_prec=True,
        early_stop=True,
        total_passes=5,
        asym_full=asym,
        contact_fn=_fake_contact,
        chunk_rows=16,
    )
    counts: dict[str, int] = {}
    with g70.patch_gate70_trunk(
        g70.L3_GATE70_ARMS["closed_loop_ctrl"], counts, controller=ctrl, boltz2_early_stop=True, min_blocks=1
    ):
        out_s, out_p = boltz2_trunk.trunk()

    assert out_s.shape == (1, n, 32) and out_s.dtype == torch.float32
    assert out_p.shape == (1, n, n, 128) and out_p.dtype == torch.float32
    assert out_p.isfinite().all()
    # Pass 0 sets baseline; Pass 1 streak=1; Pass 2 streak=2 -> stops at pass 2 (3/5 passes)!
    assert ctrl.early_stopped is True
    assert ctrl.stopped_at_pass == 2
    assert counts["pf_calls"] == 3
    summ = ctrl.summary()
    assert summ["passes_run"] == 3
    assert summ["passes_total"] == 5
    assert summ["tier_area_frac"] is not None
    assert summ["tier_area_frac"]["zero_host_total"] >= 0.0


def test_gate70_dry_cli_and_worker_cmd_roundtrip(tmp_path: Path) -> None:
    rc = g70.main(["--dry", "--out", str(tmp_path), "--device", "cpu", "--backend", "torch"])
    assert rc == 0
    doc = json.loads((tmp_path / "dry_summary.json").read_text(encoding="utf-8"))
    assert doc["gate"] == "gate70_l3"
    assert doc["passed"] is True

    # Verify allow_abbrev=False rejects shortened flags.
    with pytest.raises(SystemExit):
        g70.build_parser().parse_args(["--dev", "cpu", "--out", str(tmp_path)])

    # Verify _build_worker_cmd round-trips cleanly through build_parser().
    parent_args = g70.build_parser().parse_args(["--out", str(tmp_path), "--device", "cpu", "--backend", "torch"])
    fake_case = SimpleNamespace(
        name="2k_30gd",
        pdb_id="30gd",
        tokens=1984,
        fold_input=tmp_path / "in.json",
        reference_cif=tmp_path / "ref.cif",
        batch_for=lambda _m: tmp_path / "batch.pt",
    )
    wl = {"recycles": 10, "steps": 200, "samples": 5}
    cmd = g70._build_worker_cmd(parent_args, "af3", "full_gate70_combo", fake_case, wl, tmp_path / "cell")
    parsed: argparse.Namespace = g70.build_parser().parse_args(cmd[2:])
    assert parsed.worker is True
    assert parsed.worker_arm == "full_gate70_combo"
    assert parsed.out == tmp_path
    assert parsed.early_stop_consec == g70.DEFAULT_EARLY_STOP_CONSEC


def test_evaluate_gate70_verdict_requires_candidates_and_positive_control_guard() -> None:
    """Verdict uses _score_and_aggregate row shape (no synthetic coords_finite required) and enforces pos-ctrl."""

    def _row(
        model: str,
        arm: str,
        tm: float,
        lddt: float,
        dq: float,
        clashes: int,
        bonds: int,
        angles: int,
        case: str = "2k_30gd",
    ) -> dict:
        return {
            "model": model,
            "case": case,
            "arm": arm,
            "status": "fit",
            "geometry_status": "ok",
            "tm_score": tm,
            "lddt": lddt,
            "dockq_status": "ok",
            "dockq_global": dq,
            "clashes_top": clashes,
            "bond_outliers_top": bonds,
            "angle_outliers_top": angles,
        }

    rows_go = [
        _row("af3", "control_bf16", 0.990, 0.935, 0.880, 8, 0, 2),
        _row("af3", "diag_compute_fp8", 0.989, 0.934, 0.875, 9, 0, 3),
        _row("af3", "full_gate70_combo", 0.987, 0.931, 0.868, 10, 1, 4),
        _row("af3", "pos_ctrl_nvfp4_no_diag", 0.620, 0.540, 0.110, 120, 45, 90),
    ]
    v_go = g70.evaluate_gate70_verdict(rows_go)
    assert v_go["go"] is True and v_go["verdict"] == "GO"
    assert v_go["margin_origin"] == "gate_chosen_not_measured_floor"
    assert v_go["positive_control_guard_ok"] is True

    # Candidate DockQ regression -> NO-GO even if TM/lDDT/geometry pass.
    rows_bad_dq = [
        (r if r["arm"] != "full_gate70_combo" else {**r, "dockq_global": 0.810}) for r in rows_go
    ]
    v_dq = g70.evaluate_gate70_verdict(rows_bad_dq)
    assert v_dq["go"] is False
    assert v_dq["cells"]["af3/2k_30gd"]["arms"]["full_gate70_combo"]["dockq_ok"] is False

    # Candidate CCP4 angle outlier regression -> NO-GO.
    rows_bad_ang = [
        (r if r["arm"] != "diag_compute_fp8" else {**r, "angle_outliers_top": 25}) for r in rows_go
    ]
    v_ang = g70.evaluate_gate70_verdict(rows_bad_ang)
    assert v_ang["go"] is False
    assert v_ang["cells"]["af3/2k_30gd"]["arms"]["diag_compute_fp8"]["geom_ok"] is False

    # Positive control passing the guard -> NO-GO (guard failed to catch known-bad precision!).
    rows_weak_guard = [
        (r if r["arm"] != "pos_ctrl_nvfp4_no_diag" else _row("af3", "pos_ctrl_nvfp4_no_diag", 0.989, 0.934, 0.878, 9, 0, 3))
        for r in rows_go
    ]
    v_wg = g70.evaluate_gate70_verdict(rows_weak_guard)
    assert v_wg["go"] is False
    assert v_wg["positive_control_guard_ok"] is False


@pytest.mark.parametrize(
    ("arm_name", "expected_z_calls", "expected_op_calls"),
    [
        ("z_de4b4b_bf16_compute", 6, 0),
        ("z_de4b4b_diag_compute_fp8", 6, 2),
        ("z_i4i8_diag_compute_fp8", 6, 2),
        ("z_de4b4b_diag_compute_int8", 6, 2),
        ("full_resfold_de4b4b_cl_fp8", 5, 2),
    ],
)
def test_sublayer_4b_gpu_4b_or_8b_host_arms_compose_with_diag_compute(
    arm_name: str, expected_z_calls: int, expected_op_calls: int
) -> None:
    """Per-sublayer 4b GPU + {0b, 4b, 8b} host Z storage composes cleanly with DiagExcised compute and restores hooks."""
    blk = _make_d32_block(seed=404)
    torch.manual_seed(13)
    n = 32
    pair = torch.randn(n, n, 128, dtype=torch.bfloat16)
    pair[torch.arange(n), torch.arange(n)] *= 20.0
    single = torch.randn(n, 32, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[28:, :] = False
    pm[:, 28:] = False
    sm = torch.ones(n, dtype=torch.bool)
    sm[28:] = False
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=16, trimul_band_rows=16)
    conv = _conventions(af3=True)

    arm = g70.L3_GATE70_ARMS[arm_name]
    ctrl = None
    if arm.adaptive_prec or arm.early_stop:
        asym = torch.cat([torch.zeros(14, dtype=torch.long), torch.ones(14, dtype=torch.long), torch.zeros(4, dtype=torch.long)])
        ctrl = g70.ClosedLoopController(
            adaptive_prec=arm.adaptive_prec,
            early_stop=arm.early_stop,
            total_passes=4,
            asym_full=asym,
            contact_fn=lambda _p, _sm, v: torch.full((int(v.numel()), int(v.numel())), 0.5),
            chunk_rows=16,
        )

    orig_pu = trunk_gpu.pair_updates
    pair_before = pair.clone()
    counts: dict[str, int] = {}
    with g70.patch_gate70_trunk(arm, counts, controller=ctrl, min_blocks=1, chunk_rows=16):
        assert trunk_gpu.pair_updates is not orig_pu
        out_p, out_s = trunk_gpu.pairformer_stack(
            [blk], pair, single.clone(), pm, sm, policy=policy, conventions=conv, inplace=False
        )
    assert trunk_gpu.pair_updates is orig_pu
    assert torch.equal(pair, pair_before)  # inplace=False must not mutate caller tensor
    assert out_p.isfinite().all() and out_s is not None and out_s.isfinite().all()
    assert counts["sublayer_z_quant_calls"] == expected_z_calls
    assert counts.get("trimul_diag_calls", 0) == expected_op_calls
    assert counts.get("triattn_diag_calls", 0) == expected_op_calls
    # Padded entries remain strictly zero after sublayer quantization (for fixed 4b+4b / 4b+8b masks).
    if arm.sublayer_z_fmt in ("de0_t16_i4_i4lo", "int4_i8lo_full"):
        assert float(out_p[28:, :].abs().max().item()) == 0.0
        assert float(out_p[:, 28:].abs().max().item()) == 0.0


def test_config_sig_preserves_backward_compatibility_for_running_arms(tmp_path: Path) -> None:
    args = g70.build_parser().parse_args(["--out", str(tmp_path), "--recycles", "10", "--steps", "200", "--samples", "5"])
    sig_base = g70._config_sig(args, "af3", g70.L3_GATE70_ARMS["diag_compute_fp8"], "2k_30gd", 2248, 1)
    sig_4b4b = g70._config_sig(args, "af3", g70.L3_GATE70_ARMS["z_de4b4b_diag_compute_fp8"], "2k_30gd", 2248, 1)
    assert "sublayer_z_fmt" not in sig_base
    assert sig_4b4b["sublayer_z_fmt"] == "de0_t16_i4_i4lo"
