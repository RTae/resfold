"""Unit tests for Gate 52 unified Trunk Split-Mantissa Z Error-Feedback + Diffusion INT2/INT3 probe."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate49_blackwell_mx_probe as g49
from benchmarks.accuracy import gate52_split_mantissa_probe as g52


def test_u_max_anchored_8bit_matches_gate49_bit_for_bit_and_scales_down_to_2bit():
    g = torch.Generator().manual_seed(5201)
    bias = torch.randn((4, 35, 70), generator=g, dtype=torch.bfloat16) * 3.0
    valid_k = torch.arange(70) < 58
    bias[:, :, 58:] = 5000.0  # masked garbage must never skew valid-key group scales

    ref8 = g49.quant_u8_max_anchored_1x32(bias, valid_k=valid_k)
    got8 = g52.quant_u_max_anchored_1x32(bias, bits=8, valid_k=valid_k)
    assert torch.equal(got8, ref8)

    # Monotone error decrease across 2 -> 3 -> 4 -> 8 bits, exact peak preservation on valid tokens
    errs = []
    denom = float(bias.float()[:, :, :58].norm().item())
    for bits in (2, 3, 4, 8):
        q = g52.quant_u_max_anchored_1x32(bias, bits=bits, valid_k=valid_k)
        assert q.dtype == torch.bfloat16 and torch.isfinite(q).all()
        assert torch.equal(q[:, :, 58:], bias[:, :, 58:])
        errs.append(float((q.float()[:, :, :58] - bias.float()[:, :, :58]).norm().item()) / denom)
    assert errs[0] > errs[1] > errs[2] > errs[3]
    # 2-bit uniform over ~4.2 sigma Gaussian has theoretical RMS ~0.40; 4-bit < 0.08
    assert errs[0] < 0.45 and errs[2] < 0.08
    # Exact peak preservation on every valid 32-key group (first 32 keys)
    q2 = g52.quant_u_max_anchored_1x32(bias, bits=2, valid_k=valid_k)
    assert torch.equal(q2[:, :, :32].amax(dim=-1), bias[:, :, :32].amax(dim=-1))


def test_split_mantissa_error_feedback_eliminates_sub_ulp_drift():
    """Repeated tiny sub-ULP updates vanish without error feedback but accumulate exactly with Z_lo."""
    g = torch.Generator().manual_seed(5202)
    n, n_valid, c = 40, 34, 128
    z0 = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 2.0
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    # Put huge garbage in padded tokens to confirm padding isolation
    z0[~v2] = 1000.0

    # Tiny constant exact-binary drift delta (2^-4 = 0.0625 < 0.5 INT4 ULP ~0.25) added 40 times
    delta = torch.full((n, n, c), 0.0625, dtype=torch.bfloat16) * v2[:, :, None].to(torch.bfloat16)
    z_exact_ref = z0.float() + 40.0 * delta.float()

    # Path 1: NO error feedback -> sub-ULP deltas get swallowed at every step
    z_noef, _, _, _ = g52.split_mantissa_update_z(
        z0.clone(), None, z_fmt="int4_1x32", valid_2d=v2, error_feedback=False, row_chunk=16
    )
    for _ in range(40):
        z_noef = (z_noef + delta).to(torch.bfloat16)
        z_noef, _, _, _ = g52.split_mantissa_update_z(
            z_noef, None, z_fmt="int4_1x32", valid_2d=v2, error_feedback=False, row_chunk=16
        )

    # Path 2: WITH CPU mantissa error feedback Z_lo -> sub-ULP deltas accumulate and carry into Z_hi!
    z_hi, z_lo, _, _ = g52.split_mantissa_update_z(
        z0.clone(), None, z_fmt="int4_1x32", valid_2d=v2, error_feedback=True, row_chunk=16
    )
    assert z_lo is not None
    for _ in range(40):
        z_hi = (z_hi + delta).to(torch.bfloat16)
        z_hi, z_lo, _, _ = g52.split_mantissa_update_z(
            z_hi, z_lo, z_fmt="int4_1x32", valid_2d=v2, error_feedback=True, row_chunk=16
        )
    assert z_lo is not None
    z_ef_restored = z_hi.float() + z_lo

    err_noef = float((z_noef.float()[v2] - z_exact_ref[v2]).norm().item() / z_exact_ref[v2].norm().item())
    err_ef_hi = float((z_hi.float()[v2] - z_exact_ref[v2]).norm().item() / z_exact_ref[v2].norm().item())
    err_ef_rest = float((z_ef_restored[v2] - z_exact_ref[v2]).norm().item() / z_exact_ref[v2].norm().item())

    z_ref_1shot, _, _, _ = g52.split_mantissa_update_z(
        z_exact_ref.to(torch.bfloat16), None, z_fmt="int4_1x32", valid_2d=v2, error_feedback=False, row_chunk=16
    )
    err_1shot = float((z_ref_1shot.float()[v2] - z_exact_ref[v2]).norm().item() / z_exact_ref[v2].norm().item())

    # Without error feedback, 40 x 0.0625 = 2.5 drift is largely lost; with error feedback, Z_hi matches 1-shot INT4 floor!
    assert err_noef > 0.30, f"expected large no-EF drift, got {err_noef}"
    assert err_ef_hi < err_noef * 0.35 and abs(err_ef_hi - err_1shot) < 0.02, (
        f"expected Z_hi with EF ({err_ef_hi}) to match 1-shot INT4 floor ({err_1shot})"
    )
    assert err_ef_rest < 0.005, f"expected restored Z_hi+Z_lo to match exact reference, got {err_ef_rest}"
    # Padded tokens stay untouched
    assert torch.equal(z_hi[~v2], z0[~v2])


def test_split_mantissa_mxfp8_row_chunk_invariance():
    g = torch.Generator().manual_seed(5203)
    n, c = 48, 128
    z = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16)
    v2 = (torch.arange(n) < 42)[:, None] & (torch.arange(n) < 42)[None, :]
    hi1, lo1, _, _ = g52.split_mantissa_update_z(z, None, z_fmt="mxfp8_e4m3_1x32", valid_2d=v2, error_feedback=True, row_chunk=16)
    hi2, lo2, _, _ = g52.split_mantissa_update_z(z, None, z_fmt="mxfp8_e4m3_1x32", valid_2d=v2, error_feedback=True, row_chunk=64)
    assert lo1 is not None and lo2 is not None
    assert torch.equal(hi1, hi2)
    assert torch.equal(lo1, lo2)


def test_quant_bias_triangle_attention_both_orientations():
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
    from src.ops.weights import TriangleAttentionWeights
    from src.runtime.policy import FastPolicy
    from src.stacks import gpu

    g = torch.Generator().manual_seed(5204)
    n, c, h, d = 40, 16, 4, 32
    hd = h * d
    w = TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=torch.randn((c, h), generator=g, dtype=torch.bfloat16) * 0.2,
        q=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        k=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        v=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        gate=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        output=torch.randn((hd, c), generator=g, dtype=torch.bfloat16) * 0.1,
        num_heads=h,
    )
    seq_mask = torch.arange(n) < 34
    valid_2d = seq_mask[:, None] & seq_mask[None, :]
    pair_mask = valid_2d.to(torch.float32)
    pol = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16)

    for transpose in (False, True):
        act0 = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 0.3
        ref = gpu.triangle_attention(w, act0.clone(), pair_mask, transpose=transpose, policy=pol, conventions=AF3_TRUNK_CONVENTIONS)
        for bfmt in ("int4_1x32", "u4_max_1x32"):
            got = g52.quant_bias_triangle_attention(
                act0.clone(),
                pair_mask,
                w,
                transpose=transpose,
                policy=pol,
                conventions=AF3_TRUNK_CONVENTIONS,
                bias_fmt=bfmt,
                seq_mask=seq_mask,
                valid_2d=valid_2d,
            )
            assert got.shape == ref.shape and torch.isfinite(got).all()
            rel = float((got[:34, :34].float() - ref[:34, :34].float()).norm().item() / ref[:34, :34].float().norm().item())
            assert rel < 0.03, f"bias_fmt={bfmt} transpose={transpose} drifted: rel={rel}"


def test_part_b_u2max_and_int3_splits_reduce_error_with_int4_residual():
    g = torch.Generator().manual_seed(5205)
    h, n, n_valid = 4, 70, 58
    logits = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    logits_dirty = logits.clone()
    logits_dirty[:, ~v2] = 5000.0
    ref = logits.float()[:, v2]
    denom = float(ref.norm().item())

    for bfmt in ("u2_max_1x32", "int3_1x32", "u4_max_1x32"):
        b_c, r_c = g52.quant_block_decdec_split_g52(logits, v2, base_fmt=bfmt, res_fmt="int4_1x32")
        b_d, r_d = g52.quant_block_decdec_split_g52(logits_dirty, v2, base_fmt=bfmt, res_fmt="int4_1x32")
        assert r_c is not None and r_d is not None
        assert torch.equal(b_c[:, v2], b_d[:, v2])
        assert torch.equal(r_c[:, v2], r_d[:, v2])
        err_b = float((b_c.float()[:, v2] - ref).norm().item()) / denom
        err_r = float((r_c.float()[:, v2] - ref).norm().item()) / denom
        assert err_r < err_b * 0.25, f"{bfmt} residual failed to slash error: {err_b} -> {err_r}"


def test_gate52_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g52_dry.json"
    rc = g52.main(["--part", "dry-run", "--out-dir", str(tmp_path / "work"), "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate52_split_mantissa"
    assert len(blob["part_a_arms"]) == len(g52.PART_A_ARMS)
    assert len(blob["part_b_arms"]) == len(g52.PART_B_ARMS)
    assert blob["dry"]["u2max_plus_int4_res_rel_l2"] < blob["dry"]["u2max_base_rel_l2"] * 0.25
