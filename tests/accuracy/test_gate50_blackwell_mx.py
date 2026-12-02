"""Unit tests for Gate 50 Blackwell SM120 MXFP8 TriAttn kernel helpers and 4-target full-MX harness."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate45_level3_folds as g45
from benchmarks.accuracy import gate49_blackwell_mx_probe as g49
from benchmarks.accuracy import gate50_full_blackwell_mx_probe as g50b
from benchmarks.kernels import gate50_sm120_mx_triattn as g50a


def test_ue8m0_bit_trick_exact_against_ceil_log2():
    # Cover zero, exact powers of 2, slightly above/below powers of 2, tiny subnormals, and large magnitudes
    vals = torch.tensor(
        [0.0, 1e-30, 448.0 * 0.25, 448.0 * 0.5, 448.0 * 0.5001, 448.0, 448.0 * 1.0001, 448.0 * 2.0, 1e4],
        dtype=torch.float32,
    )
    ue, inv_s = g50a.amax_to_ue8m0_and_inv_scale_ref(vals)
    scale = g50a.ue8m0_to_f32_ref(ue)

    # Exact inverse relationship: scale * inv_scale == 1.0 for every entry
    assert torch.equal(scale * inv_s, torch.ones_like(scale))

    # Compare against Gate 45 canonical ceil(log2(amax / 448.0))
    nz = vals > 0.0
    exp_ref = torch.ceil(torch.log2((vals / 448.0).clamp_min(2.0**-126))).to(torch.int32)
    scale_ref = torch.where(nz, torch.ldexp(torch.ones_like(vals), exp_ref), torch.ones_like(vals))
    assert torch.equal(scale, scale_ref)


def test_pack_bias_u8_max_matches_gate49_and_pruner_never_cheats_padding():
    g = torch.Generator().manual_seed(5001)
    b = torch.randn((4, 128, 128), generator=g, dtype=torch.bfloat16) * 2.0
    valid_k = torch.arange(128) < 96
    b[:, :, 96:] = 200.0  # huge padding garbage must never distort valid scales or win tile top-K!

    pb = g50a.pack_bias_u8_max_ref(b, valid_k=valid_k)
    rec_f32 = g50a.unpack_bias_u8_max_ref(pb, log2_scaled=False)
    ref_f32 = g49.quant_u8_max_anchored_1x32(b.float(), valid_k=valid_k)
    assert torch.allclose(rec_f32[:, :, :96], ref_f32[:, :, :96], atol=1e-5, rtol=1e-5)

    # Verify LOG2_E folding matches unpacked * LOG2_E to FP32 precision
    rec_l2 = g50a.unpack_bias_u8_max_ref(pb, log2_scaled=True)
    assert torch.allclose(rec_l2[:, :, :96], rec_f32[:, :, :96] * g50a.LOG2_E_VAL, atol=1e-5, rtol=1e-5)

    # Tile pruner from u8 hi_raw must NEVER pick padding tiles (tiles >= 2 are padding for n_valid=96? Wait: 96/64 = 1.5 -> nt_valid=2 -> tiles 0,1)
    ak, km = g50a.build_tile_mask_from_u8_bias(pb, n_valid=128, keep_frac=0.50, tile_size=64)
    assert ak.shape == (4, 2, 2)  # local_radius=1 keeps all 2 tiles at N=128

    # Larger N=512 (8 tiles), n_valid=384 (6 valid tiles; tiles 6,7 padding)
    b512 = torch.zeros((4, 512, 512), dtype=torch.bfloat16)
    b512[:, :, 384:] = 500.0
    b512[:, :64, 5 * 64 : 6 * 64] = 9.0
    pb512 = g50a.pack_bias_u8_max_ref(b512, valid_k=torch.arange(512) < 384)
    ak512, km512 = g50a.build_tile_mask_from_u8_bias(pb512, n_valid=384, keep_frac=0.50, tile_size=64)
    assert ak512.shape == (4, 8, 3)
    assert int(ak512.max().item()) < 6
    assert set(ak512[0, 0].tolist()) == {0, 1, 5}
    assert torch.all(km512.sum(dim=-1) == 3)


def test_pack_qkv_mxfp8_matches_gate45_canonical_mxfp8():
    g = torch.Generator().manual_seed(5002)
    b, h, n, d = 3, 4, 64, 32
    q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.7
    v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.7
    km = torch.arange(n)[None].expand(b, n) < 52
    v_dirty = v.clone()
    v_dirty[:, :, 52:, :] = 1e4  # masked keys must zero cleanly before V scaling

    q8, qs = g50a.pack_qk_mxfp8_ref(q)
    q_rec = q8.float() * g50a.ue8m0_to_f32_ref(qs)
    q_ref = g45.quant_last_dim_f32(q, "mxfp8_e4m3_1x32").float()
    assert torch.allclose(q_rec, q_ref, atol=1e-4, rtol=1e-4)

    v8, vs = g50a.pack_v_mxfp8_ref(v_dirty, key_mask=km)
    assert v8.shape == (b, h, 64, 32)
    assert vs.shape == (b, h, 32, 2)
    # Reconstruct V from v8 [B,H,64,32] and vs [B,H,32,2]
    v_sc_full = g50a.ue8m0_to_f32_ref(vs).permute(0, 1, 3, 2).unsqueeze(3)  # [B,H,2,1,32]
    v_rec = (v8.float().view(b, h, 2, 32, 32) * v_sc_full).view(b, h, 64, 32)
    v_masked = v_dirty.masked_fill(~km[:, None, :, None], 0.0)
    v_ref = g45.quant_axis_f32(v_masked, "mxfp8_e4m3_1x32", dim=-2).float()
    assert torch.allclose(v_rec, v_ref, atol=1e-4, rtol=1e-4)
    assert torch.all(v_rec[:, :, 52:, :] == 0.0)


def test_gate50_clis_dry_run_and_target_specs(tmp_path: Path):
    ja = tmp_path / "g50a_dry.json"
    jb = tmp_path / "g50b_dry.json"
    assert g50a.main(["--mode", "dry-run", "--out-json", str(ja)]) == 0
    assert g50b.main(["--mode", "dry-run", "--out-dir", str(tmp_path / "work"), "--out-json", str(jb)]) == 0

    ba = json.loads(ja.read_text())
    bb = json.loads(jb.read_text())
    assert ba["gate"] == "gate50a_sm120_mx_triattn"
    assert 0.0 < ba["dry"]["u8_bias_rel_err"] < 0.01
    assert bb["targets"] == ["7NU0", "R2", "L1", "L2"]
    assert bb["arms"] == ["control_bf16", "trunk_mx_only", "full_blackwell_mx_dense", "full_blackwell_mx_prune50"]
    # Verify Diffusion NVFP4 cutoff wiring
    assert g50b.GATE50_ARMS["full_blackwell_mx_dense"].as_diff_arm().diff_fmt_for_sigma(20.0) == "nvfp4_1x16"
    assert g50b.GATE50_ARMS["full_blackwell_mx_dense"].as_diff_arm().diff_fmt_for_sigma(15.0) is None
