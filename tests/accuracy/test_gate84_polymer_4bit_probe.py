"""Offline CPU unit tests for Gate 84 (Probe A: Polymer-Physics L+B+Q4(R) + 4/6 + Spatial RHT-16)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84
from benchmarks.run import resfold_benchmark as bench_driver
from benchmarks.run import resfold_e2e as e2e_driver
from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import reference_triangle_multiplication
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.stacks import gpu as trunk_gpu


def test_gate84_stage_check_passes() -> None:
    res = gate84.run_stage_check()
    assert res["passed"] is True
    assert all(v < 1e-5 for v in res["identity_max_rel"].values())
    assert res["rht16_orth_err"] < 1e-6
    assert res["gaussian_mse_6_vs_46"][1] <= res["gaussian_mse_6_vs_46"][0]
    assert res["gaussian_picked_4_frac"] > 0.0
    assert res["synthetic_polymer_rel_rmse_raw_vs_lbr"][1] < res["synthetic_polymer_rel_rmse_raw_vs_lbr"][0] * 0.2


@pytest.mark.parametrize("outgoing", [True, False])
def test_project_and_bilinear_matches_reference_trimul(outgoing: bool) -> None:
    """Confirm project_trimul_operands + exact polymer bilinear split matches official TriMul in both orientations."""
    gen = torch.Generator(device="cpu").manual_seed(8411 if outgoing else 8412)
    n, n_valid, c = 21, 17, 128
    block = gate80._make_synthetic_pf_block(c_pair=c, c_single=64, heads=4, seed=8410)
    w = block.pair.triangle_multiplication_outgoing if outgoing else block.pair.triangle_multiplication_incoming

    act = torch.randn((n, n, c), generator=gen, dtype=torch.float32) * 0.5
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)

    ref_full = reference_triangle_multiplication(act, pm, w, outgoing=outgoing, fast_variance=True)

    a_cnn, b_cnn = gate84.project_trimul_operands(act, pm, w, outgoing=outgoing, fast_variance=True, row_chunk=8)
    oc, _ = gate84.polymer_bilinear_contract_chunk(
        a_cnn,
        b_cnn,
        m1d,
        use_rc=True,
        band_w=4,
        quantize_far=False,
        per_channel=True,
        a_global_amax=1.0,
        b_global_amax=1.0,
        four_over_six=False,
        rht16=None,
    )
    x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=True)
    cn = layer_norm(oc.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=True)
    got_full = linear(cn, w.w_output) * torch.sigmoid(linear(x, w.w_gating))

    valid2d = m1d[:, None] & m1d[None, :]
    rel_err = (got_full[valid2d] - ref_full[valid2d]).norm() / ref_full[valid2d].norm().clamp(min=1e-6)
    # BF16 storage of Stage-1 (a_cnn, b_cnn) introduces ~0.005 relative error vs FP32 reference.
    assert float(rel_err.item()) < 0.02


def test_analyze_z_and_trimul_and_report_synthetic_polymer() -> None:
    """End-to-end CPU check of Z analysis, 9-way TriMul ablation, verdict evaluator, and markdown report."""
    gen = torch.Generator(device="cpu").manual_seed(8420)
    n, n_valid, c = 40, 36, 128
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)
    idx = torch.arange(n)
    dist = (idx[:, None] - idx[None, :]).abs()

    # Construct Z with realistic 30x diagonal spike + covalent band + DC shift.
    z = torch.randn((n, n, c), generator=gen, dtype=torch.float32) * 0.5
    z = z + torch.randn((1, 1, c), generator=gen) * 4.0
    z = torch.where((dist <= 2).unsqueeze(-1), z + torch.randn((n, n, c), generator=gen) * 20.0, z)
    z = (z * pm.unsqueeze(-1)).to(torch.bfloat16)

    block = gate80._make_synthetic_pf_block(c_pair=c, c_single=64, heads=4, seed=8421)
    rht16 = gate84.make_rht16_matrix(device=torch.device("cpu"), seed=8401)

    z_rec = gate84.analyze_pair_z_polymer(z, pm, backend="torch", c_chunk=32)
    assert set(z_rec["schemes"]) == set(gate84.Z_SCHEMES)
    # Local band W=16 keeps cov12 (|i-j| in {1,2}) exact to BF16 precision (dramatically below c1a W=0).
    assert z_rec["schemes"]["z_lbr_w16_46"]["rel_rmse_cov12"] < 0.005
    assert z_rec["schemes"]["z_lbr_w16_46"]["rel_rmse_cov12"] < z_rec["schemes"]["z_c1a_w0_int4"]["rel_rmse_cov12"]

    tm_rec = gate84.analyze_trimul_polymer(
        z,
        pm,
        block.pair.triangle_multiplication_outgoing,
        outgoing=True,
        fast_variance=True,
        rht16=rht16,
        c_chunk=32,
    )
    assert set(tm_rec["ablations"]) == {nm for nm, _ in gate84.TRIMUL_ABLATIONS}
    for v in tm_rec["ablations"].values():
        assert v["rel_rmse_cnorm"] >= 0.0

    cells = {"af3/synth": {"blocks": [{"block_idx": 0, "pair_z": z_rec, "trimul_out": tm_rec, "trimul_in": None}]}}
    verdict = gate84.evaluate_gate84_verdict(cells)
    assert verdict["verdict"] in ("GO_L3_POLYMER_4B", "KILL_OR_REFINE_POLYMER_4B")
    md = gate84.render_gate84_report({"commit": "test", "hostname": "cpu", "gpu_name": "cpu", "cells": cells, "verdict": verdict})
    assert "Gate 84 (Probe A)" in md
    assert "z_lbr_w16_46" in md


def test_gate84_all_external_module_attributes_exist() -> None:
    """Guard against misspelled helper references across benchmark and model modules."""
    mods = {
        "gate70": gate70,
        "gate79": gate79,
        "gate80": gate80,
        "bench_driver": bench_driver,
        "e2e_driver": e2e_driver,
        "trunk_gpu": trunk_gpu,
        "boltz2_model": boltz2_model,
        "boltz2_dm": boltz2_dm,
    }
    tree = ast.parse(Path(gate84.__file__).read_text(encoding="utf-8"))
    missing: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
            if not hasattr(mods[node.value.id], node.attr):
                missing.append((node.lineno, node.value.id, node.attr))
    assert missing == [], f"missing referenced attributes: {missing}"
