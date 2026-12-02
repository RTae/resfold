"""Unit & CLI tests for Gate 42 2D pair-grid outlier, microscaling, and Blackwell probes."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import pair_outlier_precision_probe as probe
from benchmarks.kernels import blackwell_mx_probe as mx_probe
from src.kernels.triattn_sm90_mp import reference_mp_attention
from src.ops.weights import TriangleAttentionWeights


def test_round_e2m1_values_and_ties_to_even():
    # Every finite magnitude + exact tie-to-even midpoint + saturation > 6
    x = torch.tensor([0.0, 0.25, 0.26, 0.5, 0.74, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.01, 100.0])
    want = torch.tensor([0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0])
    assert torch.equal(probe.round_e2m1(x), want)
    assert torch.equal(probe.round_e2m1(-x), -want)


@pytest.mark.parametrize("fn", [probe.quant_mxfp8, probe.quant_fp8_1x32, probe.quant_mxfp4, probe.quant_nvfp4,
                                probe.quant_int8_sym])
def test_quantizers_exclude_masked_padding_and_handle_zeros(fn):
    g = torch.Generator().manual_seed(7)
    x = torch.randn((4, 32), generator=g) * 0.5
    valid = torch.ones((4, 32), dtype=torch.bool)
    valid[:, 21:] = False
    x_corrupt = x.clone()
    x_corrupt[~valid] = 1e4  # must NOT stretch scales for valid [0..20] elements!
    x_zero = x.clone()
    x_zero[~valid] = 0.0

    q1 = fn(x_corrupt, valid=valid)
    q2 = fn(x_zero, valid=valid)
    assert torch.isfinite(q1[valid]).all()
    assert torch.equal(q1[valid], q2[valid])

    # All-zero valid block must decode cleanly without NaN/Inf
    z = torch.zeros((2, 32))
    qz = fn(z, valid=torch.ones_like(z, dtype=torch.bool))
    assert torch.equal(qz, z)


def test_apply_sparse_residual_edges_and_modes():
    g = torch.Generator().manual_seed(11)
    orig = torch.randn((4, 48, 48), generator=g)
    valid = torch.zeros((48, 48), dtype=torch.bool)
    valid[:40, :40] = True
    quant = probe.quant_nvfp4(orig, 16, valid[None])

    out0, f0 = probe.apply_sparse_residual(orig, quant, valid[None], 0.0, "oracle_err", 16)
    out1, f1 = probe.apply_sparse_residual(orig, quant, valid[None], 1.0, "oracle_err", 16)
    assert f0 == 0.0 and torch.equal(out0, quant)
    assert f1 == 1.0 and torch.equal(out1, orig)

    for mode in ("oracle_err", "row_peak", "group_range", "abs_mag"):
        out, af = probe.apply_sparse_residual(orig, quant, valid[None], 0.05, mode, 16)
        assert 0.0 < af < 0.2
        diff_mask = out != quant
        assert not bool(diff_mask[:, ~valid].any())
        assert torch.equal(out[diff_mask], orig[diff_mask])


def test_m2_p_flex_matches_reference_mp_attention_bit_for_bit():
    g = torch.Generator().manual_seed(23)
    band, heads, n, dim, valid_n = 4, 4, 65, 32, 53
    scale = dim ** -0.5
    q = torch.randn((band, heads, n, dim), generator=g, dtype=torch.bfloat16)
    k = torch.randn((band, heads, n, dim), generator=g, dtype=torch.bfloat16)
    v = torch.randn((band, heads, n, dim), generator=g, dtype=torch.bfloat16)
    bias_div = (torch.randn((heads, n, n), generator=g, dtype=torch.float32) / scale)
    seq_valid = torch.arange(n) < valid_n
    km = seq_valid[None].expand(band, n).clone()
    km[-1, valid_n - 3:] = False

    ref = reference_mp_attention(q, k, v, bias_div, km, scale=scale, key_chunk=32)
    got = probe.m2_p_flex(q, k, v, bias_div, km, scale=scale, key_chunk=32, p_mode="bf16", rows_per_step=2)
    assert torch.equal(got, ref)


def test_planted_outlier_recovery_and_spatial_enrichment():
    g = torch.Generator().manual_seed(31)
    n, valid_n = 96, 90
    valid = (torch.arange(n) < valid_n)[:, None] & (torch.arange(n) < valid_n)[None, :]
    idx = torch.arange(n)
    diag = (idx[:, None] - idx[None, :]).abs() <= 1
    bias = torch.randn((4, n, n), generator=g) * 0.05
    spikes = torch.rand((4, n, n), generator=g) * 25.0 + 15.0
    bias[:, diag & valid] += spikes[:, diag & valid]

    quant = probe.quant_nvfp4(bias, 16, valid[None])
    err_uniform = float((bias[:, valid] - quant[:, valid]).abs().max().item())
    mixed, _ = probe.apply_sparse_residual(bias, quant, valid[None], 0.08, "row_peak", 16)
    err_mixed = float((bias[:, valid] - mixed[:, valid]).abs().max().item())
    assert err_mixed < 0.25 * err_uniform

    mask, _ = probe.select_salient_mask(bias, None, valid[None], 0.05, "row_peak")
    sp = probe.spatial_structure_metrics(mask, valid, bands=(4, 32))
    assert sp["diag_w4_enrichment"] > 3.0
    assert sp["diag_w32_enrichment"] > 1.25
    assert sp["tiles"]["tile_32"]["empty_frac"] >= 0.0


def test_evaluate_pair_projection_and_cached_cell_both_orientations(tmp_path: Path):
    g = torch.Generator().manual_seed(41)
    n, valid_n, c, heads, dim = 64, 58, 128, 4, 32
    hd = heads * dim
    act = (torch.randn((n, n, c), generator=g) * 0.25).bfloat16()
    seq = torch.arange(n) < valid_n
    pair_mask = seq[:, None] & seq[None, :]
    weights = {
        "norm_scale": torch.ones((c,), dtype=torch.bfloat16),
        "norm_offset": torch.zeros((c,), dtype=torch.bfloat16),
        "pair_bias": (torch.randn((c, heads), generator=g) * 0.1).bfloat16(),
        "q": (torch.randn((c, hd), generator=g) * 0.1).bfloat16(),
        "k": (torch.randn((c, hd), generator=g) * 0.1).bfloat16(),
        "v": (torch.randn((c, hd), generator=g) * 0.1).bfloat16(),
        "gate": (torch.randn((c, hd), generator=g) * 0.1).bfloat16(),
        "output": (torch.randn((hd, c), generator=g) * 0.1).bfloat16(),
        "num_heads": heads,
    }
    w = TriangleAttentionWeights(**weights)
    with pytest.raises(ValueError, match="act_rows leading shape"):
        probe.evaluate_pair_projection(act[:, :4], pair_mask[:4], w)

    for node in ("starting", "ending"):
        torch.save(
            {"record": {"tokens": valid_n, "run_bucket": n, "batch_sha256": "testsha"},
             "act_orig": act, "pair_mask": pair_mask, "weights": weights},
            tmp_path / f"SYN_{node}_nat1.pt",
        )
        res = probe.evaluate_cached_cell(tmp_path, "SYN", node, torch.device("cpu"), sample_rows=4)
        proj = res["projection_k128"]
        assert proj["bf16_op"]["median"] >= 0.0
        assert proj["arms"]["mxfp8_1x32"]["vs_bf16_op_med"] > 0.0
        assert res["bias_arms"]["int8_max_1x32"]["p999_ratio"] > 0.0
        assert res["qk_arms"]["qk_mxfp8_1x32"]["worst_ratio"] > 0.0
        assert res["pv_arms"]["pv_mxfp8"]["worst_ratio"] > 0.0


def test_cli_dry_runs(tmp_path: Path):
    repo = Path(__file__).resolve().parents[2]
    out_a = tmp_path / "gateA.json"
    out_b = tmp_path / "gateB.json"
    probe.main(["--dry-run", "--unclean", "--out", str(out_a)])
    mx_probe.main(["--dry-run", "--out", str(out_b)])
    assert out_a.is_file() and out_b.is_file()

    env = dict(os.environ, GATE42_DRY_RUN="1", GATE42_OUT=str(tmp_path / "job_out"), SF_REPO=str(repo))
    done = subprocess.run(["bash", str(repo / "benchmarks/accuracy/pair_outlier_job.sh"), "gpu"],
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "blackwell_mx_probe.py" in done.stdout
    assert "pair_outlier_precision_probe.py" in done.stdout
    assert "--device cuda" in done.stdout

    done_a = subprocess.run(["bash", str(repo / "benchmarks/accuracy/pair_outlier_job.sh"), "gpu-a"],
                            env=env, capture_output=True, text=True)
    assert done_a.returncode == 0, done_a.stderr
    assert "blackwell_mx_probe.py" not in done_a.stdout
    assert "pair_outlier_precision_probe.py" in done_a.stdout
    assert "--device cuda" in done_a.stdout

    done_cpu = subprocess.run(["bash", str(repo / "benchmarks/accuracy/pair_outlier_job.sh"), "cpu"],
                              env=env, capture_output=True, text=True)
    assert done_cpu.returncode == 0, done_cpu.stderr
    assert "--device cpu" in done_cpu.stdout
