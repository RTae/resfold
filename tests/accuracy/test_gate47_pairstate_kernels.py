"""Unit tests for Gate 47 PairState real-GPU kernel PoC (E2M1 quantize-pack & SWIZZLE_32_4_4 bijection)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.kernels import gate47_pairstate_real_gpu_poc as g47


def test_e2m1_exact_representable_values_and_pack_unpack():
    # Exact FP4 E2M1 positive + negative representable values scaled by 1.0 (amax=6.0 -> scale=1.0)
    exact_row = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    ).unsqueeze(0)
    pk, sc = g47.quant_e2m1_nibbles_ref(exact_row)
    assert pk.shape == (1, 8) and pk.dtype == torch.uint8
    assert sc.shape == (1, 1) and sc.dtype == torch.float8_e4m3fn
    rec = g47.dequant_e2m1_nibbles_ref(pk, sc)
    assert torch.allclose(rec, exact_row, atol=1e-5)


def test_swizzle_32_4_4_bijection_matches_triton_formula():
    m, ks = 256, 16
    vals = torch.arange(m * ks, dtype=torch.int32).view(m, ks)
    swz = g47.swizzle_32_4_4_ref(vals)
    # Check element-wise equality against the exact linear index formula used in _fused_quant_nvfp4_swz_kernel
    rm = torch.arange(m)[:, None]
    rg = torch.arange(ks)[None, :]
    r_outer = rm // 128
    r_inner = rm % 128
    r_4 = r_inner // 32
    r_32 = r_inner % 32
    c_outer = rg // 4
    c_4 = rg % 4
    ks4 = ks // 4
    swz_idx = (((r_outer * ks4 + c_outer) * 32 + r_32) * 4 + r_4) * 4 + c_4

    flat = torch.empty(m * ks, dtype=torch.int32)
    flat[swz_idx.reshape(-1)] = vals.reshape(-1)
    assert torch.equal(flat.view(m, ks), swz)


def test_gate47_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g47_dry.json"
    rc = g47.main(["--dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate47_pairstate_real_gpu_poc"
    assert blob["dry"]["e2m1_roundtrip_rel_err"] < 0.20
    assert blob["dry"]["swizzle_shape"] == [128, 4]
