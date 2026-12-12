"""CPU unit tests for Gate 71 (Blackwell sm_120 FP4/FP6 rate probe + Level-3 NVFP4/MXFP4 co-design gate)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.accuracy import gate68_diag_compute_and_chain_probe as g68
from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as g70
from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as g71
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import quant_nvfp4
from src.models.boltz2 import trunk as boltz2_trunk
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from tests.accuracy.test_gate70_diag_excised_l3_e2e_gate import _conventions, _make_d32_block


def test_gate71_arm_registry_and_defaults() -> None:
    assert len(g71.L3_GATE71_ARMS) == 11
    assert len(g71.DEFAULT_GATE71_ARMS) == 8
    for name in g71.DEFAULT_GATE71_ARMS:
        assert name in g71.L3_GATE71_ARMS
    assert g71.L3_GATE71_ARMS["pos_ctrl_z_4b0b_sublayer"].is_positive_control is True
    assert g71.L3_GATE71_ARMS["pos_ctrl_z_4b0b_sublayer"].sublayer_z_fmt == "pos_ctrl_4b0b"
    assert g71.L3_GATE71_ARMS["z_de4b4b_diag_fp8_pass_cl"].sublayer_z_fmt == "de0_t16_i4_i4lo"
    assert g71.L3_GATE71_ARMS["z_de4b4b_diag_fp8_pass_cl"].adaptive_prec is True
    assert g71.L3_GATE71_ARMS["z_de4b4b_diag_fp8_pass_cl"].early_stop is True
    assert g71.L3_GATE71_ARMS["z_nvfp4_4b4b_diag_nvfp4_pass_cl"].sublayer_z_fmt == "de0_t16_nvfp4_4b4b"
    assert g71.L3_GATE71_ARMS["z_nvfp4_4b4b_diag_nvfp4_pass_cl"].adaptive_prec is True
    assert g71.L3_GATE71_ARMS["diag_compute_nvfp4_2limb"].trimul_fmt == "nvfp4_2limb_3gemm"
    assert g71.L3_GATE71_ARMS["diag_compute_nvfp4_2limb"].triattn_fmt == "nvfp4_2limb"


def test_quant_mxfp4_and_per_channel_mask_and_power_of_two_scale() -> None:
    torch.manual_seed(7)
    # Tail length 75 (not divisible by 32) exercises padding path.
    x = torch.randn(4, 12, 75, dtype=torch.float32)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[..., 60:] = False

    x_polluted = x.clone()
    x_polluted[..., 60:] = 1.0e5  # huge garbage in masked region must NOT pollute scales or get overwritten

    q_poll = g71.quant_mxfp4(x_polluted, group_size=32, valid=valid)
    q_clean = g71.quant_mxfp4(x, group_size=32, valid=valid)
    # Valid entries must match identically regardless of masked garbage; masked entries preserved verbatim.
    assert torch.equal(q_poll[valid], q_clean[valid])
    assert torch.equal(q_poll[~valid], x_polluted[~valid])

    # Check exact power-of-two UE8M0 quantization on a known 32-element block: max=6.0 -> scale=1.0 -> exact E2M1 grid.
    exact_grid = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0] * 2,
        dtype=torch.float32,
    )
    assert torch.equal(g71.quant_mxfp4(exact_grid, group_size=32), exact_grid)

    # Zero tensor stays exact zero with no NaNs.
    z = torch.zeros(2, 40, dtype=torch.float32)
    assert torch.equal(g71.quant_mxfp4(z, group_size=32), z)

    # Per-channel independence: scaling channel 0 by 1e4 must not perturb channel 1.
    y = torch.randn(3, 8, 64, dtype=torch.float32)
    y_scaled = y.clone()
    y_scaled[0] *= 1.0e4
    q1 = g71.quant_mxfp4_per_channel(y, group_size=32)
    q2 = g71.quant_mxfp4_per_channel(y_scaled, group_size=32)
    assert torch.equal(q1[1:], q2[1:])


@pytest.mark.parametrize("per_channel", [False, True])
def test_quant_nvfp4_2limb_and_4b8b_error_reduction(per_channel: bool) -> None:
    """2-limb NVFP4 must achieve >= 4x RMSE reduction vs 1-limb NVFP4, and 4b+8b must beat 4b+4b."""
    torch.manual_seed(19)
    x = torch.randn(8, 32, 80, dtype=torch.float32)  # non-multiple of 16 on dim=-1? 80 is mult of 16; test tail below
    x_tail = torch.randn(6, 16, 53, dtype=torch.float32)

    q1 = quant_nvfp4(x, 16) if not per_channel else g71.quant_nvfp4_per_channel(x, 16)
    hi, lo = g71.quant_nvfp4_2limb_split(x, group_size=16, per_channel=per_channel)
    rmse_1 = float((x - q1).square().mean().sqrt().item())
    rmse_2 = float((x - (hi + lo)).square().mean().sqrt().item())
    assert rmse_1 / max(rmse_2, 1e-12) >= 4.0, f"per_channel={per_channel}: rmse_1={rmse_1}, rmse_2={rmse_2}"

    # Verify masked entries preserved and isolated from huge masked garbage on tail shape.
    valid = torch.ones_like(x_tail, dtype=torch.bool)
    valid[..., 41:] = False
    x_bad = x_tail.clone()
    x_bad[..., 41:] = 5.0e4
    hi_b, lo_b = g71.quant_nvfp4_2limb_split(x_bad, group_size=16, per_channel=per_channel, valid=valid)
    hi_c, lo_c = g71.quant_nvfp4_2limb_split(x_tail, group_size=16, per_channel=per_channel, valid=valid)
    assert torch.equal(hi_b[valid], hi_c[valid])
    assert torch.equal(lo_b[valid], lo_c[valid])
    assert torch.equal((hi_b + lo_b)[~valid], x_bad[~valid])

    if not per_channel:
        hi48, lo48 = g71.quant_nvfp4_4b8b_split(x, group_size=16)
        rmse_48 = float((x - (hi48 + lo48)).square().mean().sqrt().item())
        assert rmse_2 / max(rmse_48, 1e-12) >= 5.0

        # Also check 2-limb MXFP4 >= 4x error reduction vs 1-limb MXFP4.
        mx1 = g71.quant_mxfp4(x, group_size=32)
        mx2 = mx1 + g71.quant_mxfp4(x - mx1, group_size=32)
        rmse_mx1 = float((x - mx1).square().mean().sqrt().item())
        rmse_mx2 = float((x - mx2).square().mean().sqrt().item())
        assert rmse_mx1 / max(rmse_mx2, 1e-12) >= 4.0


@pytest.mark.parametrize("outgoing", [True, False])
def test_trimul_mxfp4_and_nvfp4_2limb_3gemm_accuracy_and_band_preservation(outgoing: bool) -> None:
    """TriMul mxfp4 and nvfp4_2limb_3gemm preserve exact |i-j|<=1 band and 2-limb beats 1-limb NVFP4."""
    torch.manual_seed(31 if outgoing else 37)
    c, n = 16, 44  # non-multiple of 32/16
    a = torch.randn(c, n, n, dtype=torch.float32)
    b = torch.randn(c, n, n, dtype=torch.float32)
    idx = torch.arange(n)
    d1 = (idx[:, None] - idx[None, :]).abs() <= 1
    a[:, d1] *= 30.0
    b[:, d1] *= 30.0
    mask_2d = torch.ones(n, n, dtype=torch.bool)
    mask_2d[38:, :] = False
    mask_2d[:, 38:] = False
    a[:, ~mask_2d] = 0.0
    b[:, ~mask_2d] = 0.0

    axis_k = 2 if outgoing else 1
    eq = "cik,cjk->cij" if outgoing else "ckj,cki->cij"
    ref = torch.einsum(eq, a, b)

    # 1. Exact 1st-order 3-GEMM algebraic identity: drops ONLY a_lo @ b_lo^T.
    a_hi, a_lo = g71.split_trimul_operand_nvfp4_2limb_diag_excised(
        a, width=1, axis_k=axis_k, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    b_hi, b_lo = g71.split_trimul_operand_nvfp4_2limb_diag_excised(
        b, width=1, axis_k=axis_k, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    # Exact band preserved verbatim in hi_eff and strictly zero in lo.
    assert torch.equal(a_hi[:, d1 & mask_2d], a[:, d1 & mask_2d])
    assert float(a_lo[:, d1].abs().max().item()) == 0.0
    assert float(a_hi[:, ~mask_2d].abs().max().item()) == 0.0
    assert float(a_lo[:, ~mask_2d].abs().max().item()) == 0.0

    out_3gemm = (
        torch.einsum(eq, a_hi, b_hi) + torch.einsum(eq, a_hi, b_lo) + torch.einsum(eq, a_lo, b_hi)
    )
    out_4gemm = torch.einsum(eq, a_hi + a_lo, b_hi + b_lo)
    lo_lo = torch.einsum(eq, a_lo, b_lo)
    rel_alg = float((out_4gemm - out_3gemm - lo_lo).norm().item() / out_4gemm.norm().clamp_min(1e-8).item())
    assert rel_alg < 1e-6, f"outgoing={outgoing}: rel_alg={rel_alg}"
    # Verify exact algebraic identity in float64 as well.
    a_hi64, a_lo64, b_hi64, b_lo64 = a_hi.double(), a_lo.double(), b_hi.double(), b_lo.double()
    diff64 = (
        torch.einsum(eq, a_hi64 + a_lo64, b_hi64 + b_lo64)
        - (
            torch.einsum(eq, a_hi64, b_hi64)
            + torch.einsum(eq, a_hi64, b_lo64)
            + torch.einsum(eq, a_lo64, b_hi64)
            + torch.einsum(eq, a_lo64, b_lo64)
        )
    )
    assert float(diff64.abs().max().item()) < 1e-10

    # 2. 2-limb 3-GEMM achieves substantial accuracy lift over 1-limb DiagExcised NVFP4.
    a_1l = g70.quantize_trimul_operand_diag_excised(
        a, fmt="nvfp4", width=1, axis_k=axis_k, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    b_1l = g70.quantize_trimul_operand_diag_excised(
        b, fmt="nvfp4", width=1, axis_k=axis_k, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    out_1l = torch.einsum(eq, a_1l, b_1l)
    err_1l = float((out_1l - ref).norm().item() / ref.norm().item())
    err_2l = float((out_3gemm - ref).norm().item() / ref.norm().item())
    assert err_1l / max(err_2l, 1e-12) >= 3.0, f"outgoing={outgoing}: err_1l={err_1l}, err_2l={err_2l}"

    # 3. MXFP4 preserves exact diagonal band and ignores masked garbage.
    a_poll = a.clone()
    a_poll[:, ~mask_2d] = 9.0e3
    q_mx_poll = g71.quantize_trimul_operand_mxfp4_diag_excised(
        a_poll, width=1, axis_k=axis_k, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    q_mx_clean = g71.quantize_trimul_operand_mxfp4_diag_excised(
        a, width=1, axis_k=axis_k, row_offset=0, mask_2d=mask_2d, c_chunk=8
    )
    assert torch.equal(q_mx_poll, q_mx_clean)
    assert torch.equal(q_mx_clean[:, d1 & mask_2d], a[:, d1 & mask_2d])

    # 4. Full drop-in diag_excised_trimul_gate71 runs on real TriangleMultiplicationWeights for all formats.
    blk = _make_d32_block(seed=55)
    w_tm = blk.pair.triangle_multiplication_outgoing if outgoing else blk.pair.triangle_multiplication_incoming
    act = torch.randn(16, 16, 128, dtype=torch.bfloat16)
    pm = torch.ones(16, 16, dtype=torch.bool)
    for fmt in ("int8_1x64", "nvfp4", "mxfp4", "nvfp4_2limb_3gemm"):
        res = g71.diag_excised_trimul_gate71(
            act.clone(),
            pm,
            w_tm,
            outgoing=outgoing,
            fmt=fmt,
            width=1,
            band_rows=8,
            contraction="triton",
            backend="torch",
            fast_variance=True,
            residual=True,
        )
        assert res.shape == act.shape and res.dtype == act.dtype and res.isfinite().all()


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4_2limb"])
def test_triattn_mxfp4_and_nvfp4_2limb_matches_lse_reference_and_runs_both_orientations(fmt: str) -> None:
    """TriAttn mxfp4 and nvfp4_2limb match Gate 68 LSE merge, handle all-masked rows, and run both orientations."""
    torch.manual_seed(61)
    n, heads, dim = 37, 4, 32
    r0, band = 7, 5
    q = torch.randn(band, heads, n, dim, dtype=torch.float32)
    k = torch.randn(band, heads, n, dim, dtype=torch.float32)
    v = torch.randn(band, heads, n, dim, dtype=torch.float32)
    bias = torch.randn(heads, n, n, dtype=torch.float32)
    idx = torch.arange(n)
    bias[:, idx, idx] += 10.0

    km = torch.ones(band, n, dtype=torch.bool)
    km[:, -3:] = False
    km[-1, :] = False  # all-masked padded row -> must produce finite zeros

    got = g71.diag_excised_triattn_band_gate71(
        q, k, v, bias, km, row_start=r0, fmt=fmt, r32_qk=False, width=4, mask_mode="where", backend="torch"
    )
    assert got.isfinite().all()
    assert torch.all(got[-1] == 0.0)

    q_s, k_s, v_s = q[:-1], k[:-1], v[:-1]
    if fmt == "mxfp4":
        q_bg = g71.quant_mxfp4(q_s, 32)
        k_bg = g71.quant_mxfp4(k_s, 32)
        v_bg = g71.quant_mxfp4(v_s, 32)
    else:
        qh, ql = g71.quant_nvfp4_2limb_split(q_s, 16)
        kh, kl = g71.quant_nvfp4_2limb_split(k_s, 16)
        vh, vl = g71.quant_nvfp4_2limb_split(v_s, 16)
        q_bg, k_bg, v_bg = qh + ql, kh + kl, vh + vl

    row_pos = torch.arange(r0, r0 + band - 1, dtype=torch.long)
    ref = g68.diag_excised_triattn_lse(
        q_s, k_s, v_s, bias, q_bg, k_bg, v_bg, bias, row_pos, width=4, key_mask_sub=km[:-1]
    )
    assert float((got[:-1] - ref).abs().max().item()) < 1e-5

    # Verify nvfp4_2limb improves over 1-limb nvfp4 against exact FP32 attention.
    if fmt == "nvfp4_2limb":
        got_1l = g71.diag_excised_triattn_band_gate71(
            q, k, v, bias, km, row_start=r0, fmt="nvfp4", r32_qk=False, width=4, mask_mode="where", backend="torch"
        )
        exact = g68.diag_excised_triattn_lse(
            q_s, k_s, v_s, bias, q_s, k_s, v_s, bias, row_pos, width=4, key_mask_sub=km[:-1]
        )
        err_1l = float((got_1l[:-1] - exact).norm().item())
        err_2l = float((got[:-1] - exact).norm().item())
        assert err_1l / max(err_2l, 1e-12) >= 3.0

    # Full drop-in TriAttn on head_dim=32 block in both transpose=False and transpose=True orientations.
    blk = _make_d32_block(seed=73)
    act = torch.randn(16, 16, 128, dtype=torch.bfloat16)
    pm = torch.ones(16, 16, dtype=torch.bool)
    conv = _conventions(af3=True)
    for transpose in (False, True):
        w_ta = blk.pair.triangle_attention_ending if transpose else blk.pair.triangle_attention_starting
        out = g71.diag_excised_triattn_gate71(
            act.clone(),
            pm,
            w_ta,
            transpose=transpose,
            fmt=fmt,
            r32_qk=False,
            width=4,
            band_rows=8,
            backend="torch",
            **conv.triangle_attention(),
        )
        assert out.shape == act.shape and out.dtype == act.dtype and out.isfinite().all()


@pytest.mark.parametrize(
    "fmt",
    [
        "de0_t16_i4_i4lo",
        "de0_t16_nvfp4_4b4b",
        "de0_t16_nvfp4_4b8b",
        "de0_t32_mxfp4_4b4b",
        "pos_ctrl_4b0b",
        "int4_i8lo_full",
    ],
)
def test_sublayer_z_formats_preserve_diagonal_and_zero_padded(fmt: str) -> None:
    """All Gate 71 sublayer Z formats zero padded entries and (except int4_i8lo_full) preserve i==j exact."""
    torch.manual_seed(83)
    n, c = 36, 128
    z = torch.randn(n, n, c, dtype=torch.bfloat16)
    idx = torch.arange(n)
    z[idx, idx] *= 40.0  # strong diagonal spike
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[30:, :] = False
    pm[:, 30:] = False
    z_orig = z.clone()

    out = g71.quantize_gate71_sublayer_pair_inplace(z, pm, fmt=fmt, chunk_rows=16)
    assert out is z
    assert out.isfinite().all()
    assert float(out[30:, :].abs().max().item()) == 0.0
    assert float(out[:, 30:].abs().max().item()) == 0.0

    valid_diag = idx[:30]
    if fmt != "int4_i8lo_full":
        assert torch.equal(out[valid_diag, valid_diag], z_orig[valid_diag, valid_diag])

    # Off-diagonal valid RMSE check against pos_ctrl_4b0b for 2-limb formats.
    if fmt in ("de0_t16_nvfp4_4b4b", "de0_t16_nvfp4_4b8b", "de0_t32_mxfp4_4b4b"):
        z_pos = z_orig.clone()
        g71.quantize_gate71_sublayer_pair_inplace(z_pos, pm, fmt="pos_ctrl_4b0b", chunk_rows=16)
        off_v = (idx[:, None] != idx[None, :]) & pm
        rmse_fmt = float((out[off_v].float() - z_orig[off_v].float()).square().mean().sqrt().item())
        rmse_pos = float((z_pos[off_v].float() - z_orig[off_v].float()).square().mean().sqrt().item())
        assert rmse_fmt < rmse_pos * 0.5, f"fmt={fmt}: rmse_fmt={rmse_fmt}, rmse_pos={rmse_pos}"


@pytest.mark.parametrize(
    ("arm_name", "expected_sublayer_fmt"),
    [
        ("z_de4b4b_diag_fp8_pass_cl", "de0_t16_i4_i4lo"),
        ("z_nvfp4_4b4b_diag_nvfp4_pass_cl", "de0_t16_nvfp4_4b4b"),
    ],
)
def test_pass_boundary_closed_loop_strictly_separated_from_sublayer_z(
    monkeypatch: pytest.MonkeyPatch, arm_name: str, expected_sublayer_fmt: str
) -> None:
    """adaptive_prec runs ONLY at pass boundaries (entry/exit), NEVER inside patched_pair_updates."""
    blk = _make_d32_block(seed=91)
    torch.manual_seed(23)
    n = 32
    pair = torch.randn(n, n, 128, dtype=torch.bfloat16)
    pair_before = pair.clone()
    single = torch.randn(n, 32, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    sm = torch.ones(n, dtype=torch.bool)
    asym = torch.cat([torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.long)])
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=16, trimul_band_rows=16)
    conv = _conventions(af3=True)

    cl_calls: list[str] = []
    sublayer_fmts: list[str] = []
    orig_apply_cl = g70.apply_closed_loop_precision_chunked
    orig_sub_q = g71.quantize_gate71_sublayer_pair_inplace

    def _spy_cl(*args, **kwargs):
        cl_calls.append("cl_boundary")
        return orig_apply_cl(*args, **kwargs)

    def _spy_sub(act, pair_mask, *, fmt, chunk_rows=g71.DEFAULT_CHUNK_ROWS):
        sublayer_fmts.append(fmt)
        return orig_sub_q(act, pair_mask, fmt=fmt, chunk_rows=chunk_rows)

    monkeypatch.setattr(g70, "apply_closed_loop_precision_chunked", _spy_cl)
    monkeypatch.setattr(g71, "quantize_gate71_sublayer_pair_inplace", _spy_sub)

    ctrl = g70.ClosedLoopController(
        adaptive_prec=True,
        early_stop=True,
        total_passes=4,
        asym_full=asym,
        contact_fn=lambda _p, _sm, v: torch.full((int(v.numel()), int(v.numel())), 0.8),
        chunk_rows=16,
    )
    # Force tier_mat to all tier-0 (4b_0lo) on pass 1 to verify sublayers still use fixed 4b+4b!
    counts: dict[str, int] = {}
    arm = g71.L3_GATE71_ARMS[arm_name]
    with g71.patch_gate71_trunk(arm, counts, controller=ctrl, min_blocks=1, chunk_rows=16):
        out_p, out_s = trunk_gpu.pairformer_stack(
            [blk], pair, single.clone(), pm, sm, policy=policy, conventions=conv, inplace=False
        )
        ctrl.tier_mat = torch.zeros_like(ctrl.tier_mat)
        out_p2, _ = trunk_gpu.pairformer_stack(
            [blk], out_p, out_s, pm, sm, policy=policy, conventions=conv, inplace=False
        )

    assert torch.equal(pair, pair_before)  # inplace=False never mutates caller
    assert out_p2.isfinite().all()
    # 2 passes -> exactly 2 entry + 2 exit closed-loop boundary calls, ZERO inside sublayers!
    assert len(cl_calls) == 4
    assert counts["pass_boundary_cl_entry_calls"] == 2
    assert counts["pass_boundary_cl_exit_calls"] == 2
    # 2 passes x (1 entry + 5 sublayers) = 12 sublayer_z calls, EVERY SINGLE ONE using expected_sublayer_fmt!
    assert len(sublayer_fmts) == 12
    assert all(f == expected_sublayer_fmt for f in sublayer_fmts)
    assert counts["sublayer_z_quant_calls"] == 12
    assert counts[f"sublayer_z_fmt:{expected_sublayer_fmt}"] == 12
    assert counts["trimul_diag_calls"] == 4
    assert counts["triattn_diag_calls"] == 4


def test_patch_gate71_restores_all_hooks_on_exception() -> None:
    orig_pf = trunk_gpu.pairformer_stack
    orig_pu = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention
    orig_b2 = boltz2_trunk.trunk

    ctrl = g70.ClosedLoopController(adaptive_prec=True, early_stop=True, total_passes=4)
    counts: dict[str, int] = {}
    with pytest.raises(RuntimeError, match="boom"):
        with g71.patch_gate71_trunk(
            g71.L3_GATE71_ARMS["z_nvfp4_4b4b_diag_nvfp4_pass_cl"],
            counts,
            controller=ctrl,
            boltz2_early_stop=True,
        ):
            assert trunk_gpu.pairformer_stack is not orig_pf
            assert trunk_gpu.pair_updates is not orig_pu
            assert trunk_gpu.triangle_multiplication is not orig_tm
            assert trunk_gpu.triangle_attention is not orig_ta
            assert boltz2_trunk.trunk is not orig_b2
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_pf
    assert trunk_gpu.pair_updates is orig_pu
    assert trunk_gpu.triangle_multiplication is orig_tm
    assert trunk_gpu.triangle_attention is orig_ta
    assert boltz2_trunk.trunk is orig_b2


def test_evaluate_gate71_verdict_positive_control_and_markdown() -> None:
    def _row(arm: str, tm: float, lddt: float, dq: float, clashes: int, bonds: int, angles: int) -> dict:
        return {
            "model": "af3",
            "case": "2k_30gd",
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
        _row("control_bf16", 0.990, 0.935, 0.880, 8, 0, 2),
        _row("z_nvfp4_4b4b_bf16", 0.989, 0.934, 0.876, 9, 0, 3),
        _row("z_nvfp4_4b4b_diag_nvfp4", 0.986, 0.931, 0.869, 10, 1, 4),
        # Deliberately omit is_positive_control to verify evaluate_gate71_verdict resolves it from L3_GATE71_ARMS.
        _row("pos_ctrl_z_4b0b_sublayer", 0.610, 0.520, 0.140, 110, 42, 85),
    ]
    v_go = g71.evaluate_gate71_verdict(rows_go)
    assert v_go["gate"] == "gate71_l3"
    assert v_go["go"] is True and v_go["verdict"] == "GO"
    assert v_go["positive_control_present"] is True
    assert v_go["positive_control_guard_ok"] is True

    # If known-failing 4b+0b positive control passes the bar, guard MUST return NO-GO.
    rows_weak = [
        (r if r["arm"] != "pos_ctrl_z_4b0b_sublayer" else _row("pos_ctrl_z_4b0b_sublayer", 0.989, 0.934, 0.877, 9, 0, 3))
        for r in rows_go
    ]
    v_weak = g71.evaluate_gate71_verdict(rows_weak)
    assert v_weak["gate"] == "gate71_l3"
    assert v_weak["go"] is False
    assert v_weak["positive_control_guard_ok"] is False

    # Candidate regression triggers NO-GO.
    rows_bad = [
        (r if r["arm"] != "z_nvfp4_4b4b_diag_nvfp4" else {**r, "tm_score": 0.950}) for r in rows_go
    ]
    assert g71.evaluate_gate71_verdict(rows_bad)["go"] is False

    md = g71._render_gate71_markdown(rows_go, v_go)
    assert "Gate 71 Level-3" in md
    assert "pos_ctrl_z_4b0b_sublayer" in md


def test_rate_probe_helpers_dry_cli_worker_roundtrip_and_job_script_syntax(tmp_path: Path) -> None:
    # 1. Scale buffer padding and E2M3 packing helpers.
    assert g71._block_scale_buf_elems(256, 256, 16) == 256 * 16
    assert g71._block_scale_buf_elems(130, 48, 16) == 256 * 4
    assert g71._block_scale_buf_elems(256, 256, 32) == 256 * 8
    packed = g71._pack_e2m3_ones_bytes(8)
    assert len(packed) == 6 and packed == bytes((0x08, 0x82, 0x20, 0x08, 0x82, 0x20))

    # 2. C++ source syntax check passes cleanly on CPU.
    cpp_chk = g71.check_cublaslt_cpp_syntax()
    assert cpp_chk["passed"] is True, f"cpp_chk failed: {cpp_chk}"

    # 3. --dry CLI checks patch/restore, all 11 arms, and C++ syntax.
    rc = g71.main(["--dry", "--out", str(tmp_path), "--device", "cpu", "--backend", "torch"])
    assert rc == 0
    doc = json.loads((tmp_path / "dry_summary.json").read_text(encoding="utf-8"))
    assert doc["gate"] == "gate71_l3"
    assert doc["passed"] is True
    assert doc["arms_valid"] is True
    assert len(doc["all_registered_arms"]) == 11
    assert doc["cpp_syntax_check"]["passed"] is True

    # 4. allow_abbrev=False rejects shortened flags and worker cmd round-trips cleanly.
    with pytest.raises(SystemExit):
        g71.build_parser().parse_args(["--dev", "cpu", "--out", str(tmp_path)])

    parent_args = g71.build_parser().parse_args(["--out", str(tmp_path), "--device", "cpu", "--backend", "torch"])
    fake_case = SimpleNamespace(
        name="2k_30gd",
        pdb_id="30gd",
        tokens=1984,
        fold_input=tmp_path / "in.json",
        reference_cif=tmp_path / "ref.cif",
        batch_for=lambda _m: tmp_path / "batch.pt",
    )
    wl = {"recycles": 10, "steps": 200, "samples": 5}
    cmd = g71._build_worker_cmd(parent_args, "af3", "z_nvfp4_4b4b_diag_nvfp4_2limb", fake_case, wl, tmp_path / "cell")
    parsed: argparse.Namespace = g71.build_parser().parse_args(cmd[2:])
    assert parsed.worker is True
    assert parsed.worker_arm == "z_nvfp4_4b4b_diag_nvfp4_2limb"
    assert parsed.out == tmp_path

    # 5. Slurm wrapper syntax check via bash -n.
    job_sh = Path(__file__).resolve().parents[2] / "benchmarks" / "cluster" / "gate71_job.sh"
    assert job_sh.is_file()
    proc = subprocess.run(["bash", "-n", str(job_sh)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"


def test_fast_sync_free_quantizers_bit_identical_to_gate60_and_gate70_references() -> None:
    """Fast sync-free NVFP4, per-channel NVFP4, 2-limb, 4b+8b, sublayer Z, and TriMul match references bit-for-bit."""
    from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as g60
    from benchmarks.accuracy import gate60b_hadamard_trimul_and_exact_triattn_probe as g60b

    torch.manual_seed(101)
    # Cover exact E2M1 tie-break boundaries, tail lengths (non-multiple of 16/32), zeros, spikes, and masks.
    edges = torch.tensor(
        [0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 6.0],
        dtype=torch.float32,
    )
    assert torch.equal(g71._round_e2m1_torch(edges), g60.round_e2m1(edges))

    x = torch.randn(4, 9, 53, dtype=torch.float32)
    x[0, 0, :16] = edges
    x[1] = 0.0
    x[2, 3, 7] = 90.0
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[..., 41:] = False
    x_poll = x.clone()
    x_poll[..., 41:] = 1.0e5

    # 1. Global NVFP4 (with and without mask, and all-zero tensor)
    assert torch.equal(g71.quant_nvfp4_fast(x, 16), g60.quant_nvfp4(x, 16))
    assert torch.equal(g71.quant_nvfp4_fast(x_poll, 16, valid=valid), g60.quant_nvfp4(x_poll, 16, valid=valid))
    assert torch.equal(g71.quant_nvfp4_fast(torch.zeros_like(x), 16), torch.zeros_like(x))

    # 2. Per-channel NVFP4
    assert torch.equal(g71.quant_nvfp4_per_channel_fast(x, 16), g60b.quant_nvfp4_per_channel(x, 16))

    # 3. Symmetric INT8
    assert torch.equal(g71._quant_int8_sym_torch(x_poll, 16, valid=valid), g60.quant_int8_sym(x_poll, 16, valid=valid))

    # 4. Fast TriMul DiagExcised NVFP4 matches Gate 70 reference identically in both orientations
    c, n = 8, 37
    op = torch.randn(c, n, n, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[31:, :] = False
    pm[:, 31:] = False
    for axis_k in (1, 2):
        got = g71.quantize_trimul_operand_nvfp4_diag_excised(op, width=1, axis_k=axis_k, mask_2d=pm, c_chunk=4)
        ref = g70.quantize_trimul_operand_diag_excised(op, fmt="nvfp4", width=1, axis_k=axis_k, mask_2d=pm, c_chunk=4)
        assert torch.equal(got, ref), f"axis_k={axis_k} mismatch"

    # 5. Fast TriAttn NVFP4 band matches Gate 70 reference identically
    q = torch.randn(4, 4, 24, 32, dtype=torch.bfloat16)
    k = torch.randn(4, 4, 24, 32, dtype=torch.bfloat16)
    v = torch.randn(4, 4, 24, 32, dtype=torch.bfloat16)
    bias = torch.randn(4, 24, 24, dtype=torch.bfloat16)
    km = torch.ones(4, 24, dtype=torch.bool)
    km[:, -2:] = False
    got_ta = g71.diag_excised_triattn_band_gate71(
        q, k, v, bias, km, row_start=4, fmt="nvfp4", width=4, backend="torch"
    )
    ref_ta = g70.diag_excised_triattn_band(
        q, k, v, bias, km, row_start=4, fmt="nvfp4", r32_qk=False, width=4, mask_mode="where", backend="torch"
    )
    assert torch.equal(got_ta, ref_ta)

    # 6. Sublayer Z fast sum helpers match explicit 2-limb split sums
    z = torch.randn(20, 20, 128, dtype=torch.bfloat16)
    z_idx = torch.arange(20)
    z[z_idx, z_idx] *= 50.0
    pm2 = torch.ones(20, 20, dtype=torch.bool)
    pm2[17:, :] = False
    pm2[:, 17:] = False
    for fmt in ("de0_t16_nvfp4_4b4b", "de0_t16_nvfp4_4b8b", "de0_t32_mxfp4_4b4b"):
        z_got = g71.quantize_gate71_sublayer_pair_inplace(z.clone(), pm2, fmt=fmt, chunk_rows=8)
        # Explicit reference on first chunk [0:8]
        sub = z[:8].float().clone()
        ii = torch.arange(8)[:, None]
        jj = torch.arange(20)[None, :]
        valid_off = ((ii != jj) & pm2[:8]).unsqueeze(-1)
        diag_v = ((ii == jj) & pm2[:8]).unsqueeze(-1)
        sub_off = sub.masked_fill(~valid_off, 0.0)
        if fmt == "de0_t16_nvfp4_4b4b":
            h_r = g60.quant_nvfp4(sub_off, 16, valid=valid_off).float()
            l_r = g60.quant_nvfp4(sub_off - h_r, 16, valid=valid_off).float()
        elif fmt == "de0_t16_nvfp4_4b8b":
            h_r = g60.quant_nvfp4(sub_off, 16, valid=valid_off).float()
            l_r = g60.quant_int8_sym(sub_off - h_r, 16, valid=valid_off).float()
        else:
            h_r = g71._quant_mxfp4_torch(sub_off, 32, valid=valid_off).float()
            l_r = g71._quant_mxfp4_torch(sub_off - h_r, 32, valid=valid_off).float()
        exp_sub = torch.where(diag_v, sub, torch.where(valid_off, h_r + l_r, 0.0)).to(torch.bfloat16)
        assert torch.equal(z_got[:8], exp_sub), f"sublayer Z mismatch for {fmt}"


def test_direct_cxx_fallback_invoked_when_ninja_absent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """When ninja is absent, _load_cublaslt_fp4_extension compiles via direct g++ and loads the shared library."""
    captured_cmds: list[list[str]] = []

    orig_which = g71.shutil.which

    def _fake_which(name: str):
        if name == "ninja":
            return None
        if name in ("g++", "clang++", "c++"):
            return "/usr/bin/g++"
        return orig_which(name)

    def _fake_run(cmd, **_kwargs):
        captured_cmds.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"fake-so")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class _FakeLoader:
        def exec_module(self, mod):
            mod.probe_capabilities = lambda: {"cublaslt_version": 120900, "has_cuda_r_4f_e2m1": True}

    monkeypatch.setattr(g71.shutil, "which", _fake_which)
    monkeypatch.setattr(g71.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        g71.importlib.util,
        "spec_from_file_location",
        lambda name, _path: SimpleNamespace(name=name, loader=_FakeLoader()),
    )
    monkeypatch.setattr(g71.importlib.util, "module_from_spec", lambda _spec: SimpleNamespace())

    ext, meta = g71._load_cublaslt_fp4_extension(build_dir=tmp_path)
    assert meta["build_method"] == "direct_cxx"
    assert meta["capabilities"]["has_cuda_r_4f_e2m1"] is True
    assert hasattr(ext, "probe_capabilities")
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "-shared" in cmd and "-fPIC" in cmd and "-std=c++20" in cmd and "-lcublasLt" in cmd and "-ltorch_python" in cmd
    assert any(tok.startswith("-D_GLIBCXX_USE_CXX11_ABI=") for tok in cmd)
    assert (tmp_path / "resfold_gate71_cublaslt_fp4.cpp").is_file()


def test_verify_cublaslt_mode_uses_tensor_nbytes_property(monkeypatch: pytest.MonkeyPatch) -> None:
    """_verify_cublaslt_mode passes workspace.nbytes (int property, not callable) and checks exact parity."""
    seen_ws: list[int] = []

    class _FakeExt:
        def create_plan(self, mode, m, n, k, out_dt, sa, sb, ws_bytes):
            seen_ws.append(ws_bytes)
            return 7

        def run_plan(self, plan_id, lt_a, lt_b, d_out, workspace):
            assert plan_id == 7
            # Detect asymmetric rows (bottom half 0x44 = 2.0) vs all-ones (0x22 = 1.0)
            m, n = d_out.shape
            k = 256
            if int(lt_b.view(m, k // 2)[-1, 0].item()) == 0x44:
                d_out[: m // 2, :].fill_(float(k))
                d_out[m // 2 :, :].fill_(float(2 * k))
            else:
                d_out.fill_(float(k))

        def destroy_plan(self, plan_id):
            assert plan_id == 7

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    ws = torch.empty(1024, dtype=torch.uint8)
    rec = g71._verify_cublaslt_mode(_FakeExt(), "mxfp4", torch.device("cpu"), ws)
    assert seen_ws == [1024]
    assert rec["numeric_verified"] is True
    assert rec["max_abs_err"] == 0.0
    assert rec["status"] == "verified"
