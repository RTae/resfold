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
