"""Unit tests for Gate 55 Trunk fused Triton u4_max Triangle Attention kernel."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate52_split_mantissa_probe as g52
from benchmarks.kernels import gate55_triattn_u4max_kernel as g55


def test_pack_unpack_u4max_matches_gate52_exact_values_and_compression():
    g = torch.Generator().manual_seed(5501)
    h, n, n_valid = 4, 70, 58  # non-multiple-of-32 tail
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
    valid_k = torch.arange(n) < n_valid
    bias[:, :, n_valid:] = 5000.0  # padding must not pollute valid-key scales

    pb = g55.pack_u4_max_1x32(bias, valid_k=valid_k)
    rec = g55.unpack_u4_max_1x32(pb)
    ref = g52.quant_u_max_anchored_1x32(bias, bits=4, valid_k=valid_k).float()

    assert rec.shape == bias.shape and torch.isfinite(rec).all()
    assert torch.allclose(rec[:, :, :n_valid], ref[:, :, :n_valid], atol=1e-2, rtol=1e-2)
    # 5.0 b/entry at aligned N=256 is exact 3.20x compression vs BF16 (16.0 b/entry)
    pb_aligned = g55.pack_u4_max_1x32(torch.randn((4, 256, 256), dtype=torch.bfloat16))
    assert abs((4 * 256 * 256 * 2) / pb_aligned.nbytes - (16.0 / 5.0)) < 1e-3


def test_triattn_u4max_torch_path_and_cpu_refusal():
    g = torch.Generator().manual_seed(5502)
    b, h, n, d = 6, 4, 64, 32
    q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    k = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.0
    pb = g55.pack_u4_max_1x32(bias)
    o = g55.triattn_u4max_attention(q, k, v, pb, rows=3, backend="torch")
    assert o.shape == q.shape and torch.isfinite(o).all()

    with pytest.raises(RuntimeError, match="no silent fallback"):
        g55.pack_u4_max_1x32_triton(bias)
    with pytest.raises(RuntimeError, match="no silent fallback"):
        g55.triattn_u4max_attention(q, k, v, pb, rows=3, backend="triton")
    with pytest.raises(ValueError, match="rows must be"):
        g55.triattn_u4max_attention(q, k, v, pb, rows=4, backend="torch")


def test_gate55_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g55_dry.json"
    rc = g55.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate55_triattn_u4max_kernel"
    assert blob["finite"] is True
    assert blob["u4_bytes"] < blob["bf16_bytes"]


def test_bf16_ceil_bitcast_algebra_matches_reference():
    """Verify exact (bits + 0xFFFF) & 0xFFFF0000 ceiling matches _bf16_ceil across random positive values."""
    from benchmarks.accuracy.gate49_blackwell_mx_probe import _bf16_ceil

    g = torch.Generator().manual_seed(5509)
    x = torch.cat([
        torch.tensor([1.0, 1.0001, 1.9921875, 1.9999, 2.0, 1e-6, 123.456], dtype=torch.float32),
        torch.rand((1024,), generator=g, dtype=torch.float32).clamp_min(1e-6) * 20.0,
    ])
    bits = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ceil_bits = ((bits + 0x0000FFFF) & 0xFFFF0000).to(torch.int32)
    got = ceil_bits.view(torch.float32)
    ref = _bf16_ceil(x)
    assert torch.equal(got, ref)
