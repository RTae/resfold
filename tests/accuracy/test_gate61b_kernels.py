"""CPU tests for Gate 61b transforms, bitwise 4b+4b split, fused Stage-1 reference, R_32 folding, and CLIs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.accuracy import gate61b_l3_e2e_int8_trunk_verify as gate61b_l3
from benchmarks.kernels import gate61b_fused_int8_trunk_kernels as gate61b_l4
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.ops.weights import TriangleAttentionWeights


def _make_inputs(n: int, c: int, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, TriangleMultiplicationWeights]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    act = (torch.randn((n, n, c), generator=gen, dtype=torch.float32) * 0.4 + 0.1).to(torch.bfloat16)
    idx = torch.arange(n)
    act[idx, idx] *= 6.0
    mask = torch.ones((n, n), dtype=torch.bfloat16)
    mask[n - 6:, :] = 0.0
    mask[:, n - 6:] = 0.0
    s = c**-0.5
    w = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, dtype=torch.bfloat16),
        ln_offset=torch.zeros(c, dtype=torch.bfloat16),
        w_projection=(torch.randn((c, 2 * c), generator=gen) * s).to(torch.bfloat16),
        w_gate=(torch.randn((c, 2 * c), generator=gen) * s).to(torch.bfloat16),
        center_scale=torch.ones(c, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen) * s).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen) * s).to(torch.bfloat16),
    )
    return act, mask, w


def test_rhadamard_orthonormal_and_dc_suppressed():
    for block in (32, 64):
        r = gate61b_l4.make_rhadamard_matrix(block, seed=42)
        ident = torch.eye(block, dtype=torch.float32)
        assert float((r.t() @ r - ident).abs().max().item()) < 1e-5
        assert float((r @ r.t() - ident).abs().max().item()) < 1e-5
        ones = torch.ones((block,), dtype=torch.float32)
        dc_rot = (r @ ones).abs()
        assert float(dc_rot.max().item()) < 4.0 * math.sqrt(float(block)) * 0.25 + 1.5


def test_i4split_pack_unpack_exact_full_range():
    vals = torch.arange(-127, 128, dtype=torch.int8)
    q = torch.cat([vals, vals[-1:]], dim=0).view(4, 64)
    hi, lo = gate61b_l4.pack_int8_to_i4split(q)
    rec = gate61b_l4.unpack_i4split_to_int8(hi, lo)
    assert torch.equal(rec, q)


@pytest.mark.parametrize("n", [64, 72])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("block_k", [64, 128, 256])
@pytest.mark.parametrize("fast_variance", [True, False])
def test_ref_project_r64_int8_contraction_equivalence(n: int, outgoing: bool, block_k: int, fast_variance: bool):
    act, mask, w = _make_inputs(n, 32, seed=11)
    glu_a = torch.stack([w.w_gate[:, 0::2], w.w_projection[:, 0::2]], dim=1).to(act.dtype).contiguous()
    glu_b = torch.stack([w.w_gate[:, 1::2], w.w_projection[:, 1::2]], dim=1).to(act.dtype).contiguous()
    # Build exact FP32 reference contraction before center_norm via unquantized Stage-1 primitives.
    from src.kernels.primitives import gated_linear_unit, layer_norm

    x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
    pa = (gated_linear_unit(x, glu_a, "sigmoid") * mask[..., None]).to(act.dtype).float()
    pb = (gated_linear_unit(x, glu_b, "sigmoid") * mask[..., None]).to(act.dtype).float()
    eq = "ikc,jkc->cij" if outgoing else "kjc,kic->cij"
    ref_cij = torch.einsum(eq, pa, pb)

    aq, a_s = gate61b_l4.ref_project_r64_int8(
        act, mask, w.ln_scale, w.ln_offset, glu_a,
        outgoing=outgoing, fast_variance=fast_variance, block_k=block_k, use_r64=True,
    )
    bq, b_s = gate61b_l4.ref_project_r64_int8(
        act, mask, w.ln_scale, w.ln_offset, glu_b,
        outgoing=outgoing, fast_variance=fast_variance, block_k=block_k, use_r64=True,
    )
    if outgoing:
        cand_cij = gate61b_l4.ref_contract_int8(aq, a_s, bq, b_s, block_k=block_k, dtype=torch.float32)
    else:
        cand_cij = gate61b_l4.ref_contract_int8(bq, b_s, aq, a_s, block_k=block_k, dtype=torch.float32)
    rel = float((cand_cij - ref_cij).norm().item() / max(float(ref_cij.norm().item()), 1e-12))
    assert rel < 0.025


def test_fold_triattn_r32_weights_preserves_logits():
    c, h, d = 64, 4, 32
    hd = h * d
    gen = torch.Generator(device="cpu").manual_seed(19)
    w = TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.float32),
        norm_offset=torch.zeros(c, dtype=torch.float32),
        pair_bias=torch.randn((c, h), generator=gen, dtype=torch.float32),
        q=torch.randn((c, hd), generator=gen, dtype=torch.float32) * (c**-0.5),
        k=torch.randn((c, hd), generator=gen, dtype=torch.float32) * (c**-0.5),
        v=torch.randn((c, hd), generator=gen, dtype=torch.float32) * (c**-0.5),
        gate=torch.randn((c, hd), generator=gen, dtype=torch.float32) * (c**-0.5),
        output=torch.randn((hd, c), generator=gen, dtype=torch.float32) * (hd**-0.5),
        num_heads=h,
    )
    x = torch.randn((2, 16, c), generator=gen, dtype=torch.float32)
    w_rot = gate61b_l4.fold_triattn_r32_weights(w, dtype=torch.float32)
    qr, kr, vr, gr = w_rot.split(hd, dim=-1)
    q0 = (x @ w.q).unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    k0 = (x @ w.k).unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    q1 = (x @ qr).unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    k1 = (x @ kr).unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    s0 = torch.einsum("bhqd,bhkd->bhqk", q0, k0) * (d**-0.5)
    s1 = torch.einsum("bhqd,bhkd->bhqk", q1, k1) * (d**-0.5)
    rel = float((s1 - s0).norm().item() / max(float(s0.norm().item()), 1e-12))
    assert rel < 1e-5
    assert float((s1 - s0).abs().max().item()) < 1e-4
    assert torch.equal(vr, w.v)
    assert torch.equal(gr, w.gate)


def test_gate61b_dry_clis(tmp_path: Path):
    l4_out = tmp_path / "l4_dry.json"
    assert gate61b_l4.main(["--dry", "--device", "cpu", "--out", str(l4_out)]) == 0
    l4_doc = json.loads(l4_out.read_text(encoding="utf-8"))
    assert l4_doc["passed"] is True and l4_doc["i4split_bit_exact"] is True

    l3_out = tmp_path / "l3_dry"
    assert gate61b_l3.main(["--dry", "--device", "cpu", "--out", str(l3_out)]) == 0
    l3_doc = json.loads((l3_out / "dry_summary.json").read_text(encoding="utf-8"))
    assert l3_doc["passed"] is True and l3_doc["patched_ok"] is True


def test_default_int8_tiles_avoid_dual_acc_spill_and_l3_arms():
    for scale_k, cfg in gate61b_l4.DEFAULT_INT8_TILES.items():
        assert cfg["block_m"] * cfg["block_n"] <= 128 * 128
        assert cfg["block_k"] * cfg["sub_steps"] == scale_k
    assert "trunk_r64_i8_128_triattn_qk_i8_r32" in gate61b_l3.L3_ARMS
    assert gate61b_l3.L3_ARMS["trunk_r64_i8_128_triattn_qk_i8_r32"].trimul_block_k == 128


def test_l3_worker_cmd_parses_cleanly(tmp_path: Path):
    args = argparse.Namespace(
        seed=1,
        band_rows=64,
        trimul_band=256,
        device="cpu",
        backend="triton",
        out=tmp_path,
        weights=None,
        resume=True,
    )
    case = SimpleNamespace(
        name="2k_30gd",
        pdb_id="30gd",
        tokens=2248,
        batch_for=lambda _m: tmp_path / "batch.pkl.zst",
        fold_input=tmp_path / "input.json",
        reference_cif=tmp_path / "ref.cif",
    )
    cmd = gate61b_l3._build_worker_cmd(
        args,
        "boltz2",
        "trunk_r64_i8_64_triattn_qk_i8_r32",
        case,
        {"recycles": 3, "steps": 200, "samples": 5},
        tmp_path / "cell",
    )
    parsed = gate61b_l3.build_parser().parse_args(cmd[2:])
    assert parsed.worker is True
    assert parsed.out == tmp_path
    assert parsed.worker_arm == "trunk_r64_i8_64_triattn_qk_i8_r32"


def test_select_int8_tile_orientation_and_length_dispatch():
    t64_out = gate61b_l4.select_int8_tile(64, 256, 4096, 4096)
    t64_in = gate61b_l4.select_int8_tile(64, 4096, 256, 4096)
    assert (t64_out["block_m"], t64_out["block_n"], t64_out["num_warps"]) == (128, 64, 4)
    assert (t64_in["block_m"], t64_in["block_n"], t64_in["num_warps"]) == (64, 128, 4)

    t128_2k = gate61b_l4.select_int8_tile(128, 256, 2048, 2048)
    t128_4k = gate61b_l4.select_int8_tile(128, 256, 4096, 4096)
    assert (t128_2k["block_m"], t128_2k["block_n"], t128_2k["block_k"], t128_2k["sub_steps"], t128_2k["num_warps"]) == (
        64, 128, 64, 2, 4
    )
    assert (t128_4k["block_m"], t128_4k["block_n"], t128_4k["block_k"], t128_4k["sub_steps"], t128_4k["num_warps"]) == (
        128, 128, 128, 1, 8
    )

    t256_2k_out = gate61b_l4.select_int8_tile(256, 256, 2048, 2048)
    t256_2k_in = gate61b_l4.select_int8_tile(256, 2048, 256, 2048)
    t256_4k_out = gate61b_l4.select_int8_tile(256, 256, 4096, 4096)
    t256_4k_in = gate61b_l4.select_int8_tile(256, 4096, 256, 4096)
    assert (t256_2k_out["block_m"], t256_2k_out["block_n"], t256_2k_out["sub_steps"], t256_2k_out["num_warps"]) == (
        128, 64, 4, 4
    )
    assert (t256_2k_in["block_m"], t256_2k_in["block_n"], t256_2k_in["sub_steps"], t256_2k_in["num_warps"]) == (
        64, 128, 4, 4
    )
    assert (t256_4k_out["block_m"], t256_4k_out["block_n"], t256_4k_out["sub_steps"], t256_4k_out["num_warps"]) == (
        128, 128, 4, 8
    )
    assert t256_4k_in == t256_4k_out

    for scale_k, m, n, k in (
        (64, 256, 2048, 2048),
        (64, 4096, 256, 4096),
        (128, 256, 2048, 2048),
        (128, 256, 4096, 4096),
        (256, 256, 2048, 2048),
        (256, 2048, 256, 2048),
        (256, 256, 4096, 4096),
        (256, 4096, 256, 4096),
    ):
        cfg = gate61b_l4.select_int8_tile(scale_k, m, n, k)
        assert cfg["block_m"] * cfg["block_n"] <= 128 * 128
        assert cfg["block_k"] * cfg["sub_steps"] == scale_k
        smem_est = (cfg["block_m"] + cfg["block_n"]) * cfg["block_k"] * cfg["num_stages"]
        assert smem_est <= 101_376

    with pytest.raises(ValueError, match="block_k"):
        gate61b_l4.select_int8_tile(32, 256, 2048, 2048)


def test_perrow_and_block256_quant_tail_equivalence_and_tile():
    from torch.nn import functional as F

    gen = torch.Generator(device="cpu").manual_seed(23)
    for n_len in (256, 264):
        x = (torch.randn((4, 8, n_len), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16)
        q256, s256 = gate61b_l4.quant_int8_block_ref(x, block=256)
        dq256 = gate61b_l4.dequant_int8_block_ref(q256, s256, block=256)
        rel256 = float((dq256[:, :, :n_len] - x.float()).norm().item() / float(x.float().norm().item()))
        assert rel256 < 0.015

        k_pad = math.ceil(n_len / 64) * 64
        xp = F.pad(x.float(), (0, k_pad - n_len))
        q_pr, s_pr = gate61b_l4.quant_int8_block_ref(xp, block=k_pad)
        dq_pr = gate61b_l4.dequant_int8_block_ref(q_pr, s_pr, block=k_pad)
        rel_pr = float((dq_pr[:, :, :n_len] - x.float()).norm().item() / float(x.float().norm().item()))
        assert rel_pr < 0.02

    pr_tile = gate61b_l4.select_perrow_int8_tile(256, 4096, 4096)
    assert pr_tile == gate61b_l4.DEFAULT_PERROW_INT8_TILE
    assert pr_tile["block_m"] * pr_tile["block_n"] <= 128 * 128


def test_gate61f_l3_arms_and_config_sig_backwards_compatibility():
    expected_new = (
        "trimul_nor64_int8_1x128",
        "trunk_r64_i8_256_triattn_qk_i8_r32",
        "trunk_r64_i8_perrow_triattn_qk_i8_r32",
        "trunk_nor64_i8_perrow_triattn_qk_i8_r32",
    )
    for arm_name in expected_new:
        assert arm_name in gate61b_l3.L3_ARMS

    args = argparse.Namespace(backend="triton", recycles=3, steps=200, samples=5, band_rows=64, trimul_band=256)
    sig_legacy = gate61b_l3._config_sig(args, "boltz2", "trunk_r64_i8_128_triattn_qk_i8_r32", "2k_30gd", 2248, 1)
    assert "trimul_perrow" not in sig_legacy
    assert "trimul_use_r64" not in sig_legacy
    assert sig_legacy["trimul_tile"] == dict(gate61b_l4.DEFAULT_INT8_TILES[128])

    sig_pr = gate61b_l3._config_sig(args, "af3", "trunk_nor64_i8_perrow_triattn_qk_i8_r32", "2k_30gd", 2560, 1)
    assert sig_pr["trimul_perrow"] is True
    assert sig_pr["trimul_use_r64"] is False
    assert sig_pr["trimul_tile"] == dict(gate61b_l4.DEFAULT_PERROW_INT8_TILE)

    sig_256 = gate61b_l3._config_sig(args, "boltz2", "trunk_r64_i8_256_triattn_qk_i8_r32", "2k_30gd", 2248, 1)
    assert "trimul_perrow" not in sig_256
    assert "trimul_use_r64" not in sig_256
    assert sig_256["trimul_tile"] == dict(gate61b_l4.DEFAULT_INT8_TILES[256])


def test_flat_prefix_banded_rotation_view_contiguity_on_tail():
    from torch.nn import functional as F

    c, n_len, band = 16, 264, 128
    k_pad = math.ceil(n_len / 64) * 64
    gen = torch.Generator(device="cpu").manual_seed(31)
    cmk_full = (torch.randn((c, n_len, n_len), generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    r64_t = gate61b_l4.make_rhadamard_matrix(64, seed=gate61b_l4.TRIMUL_R64_SEED, dtype=torch.bfloat16).t().contiguous()
    rot_pad = torch.empty((c * band * k_pad,), dtype=torch.bfloat16)
    rot_out = torch.empty((c * band * k_pad,), dtype=torch.bfloat16)
    rot_out.fill_(float("nan"))

    for r0 in range(0, n_len, band):
        rb = min(band, n_len - r0)
        cmk = cmk_full[:, r0:r0 + rb, :]
        in_view = rot_pad[:c * rb * k_pad].view(c, rb, k_pad)
        in_view[:, :, :n_len].copy_(cmk)
        in_view[:, :, n_len:].zero_()
        out_view = rot_out[:c * rb * k_pad].view(c, rb, k_pad)
        assert out_view.is_contiguous()
        assert out_view.data_ptr() == rot_out.data_ptr()
        torch.mm(in_view.view(-1, 64), r64_t, out=out_view.view(-1, 64))
        assert bool(torch.isfinite(out_view).all().item())
        ref = (F.pad(cmk, (0, k_pad - n_len)).view(-1, 64) @ r64_t).view(c, rb, k_pad)
        assert torch.equal(out_view, ref)
