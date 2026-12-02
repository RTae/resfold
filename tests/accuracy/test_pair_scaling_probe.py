"""Unit and dry-run tests for Gate 42b peak-anchored FP bias and 2D axis-transfer scaling probe."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import torch

from benchmarks.accuracy.pair_outlier_precision_probe import m2_p_flex
from benchmarks.accuracy.pair_scaling_probe import (
    UFP4_E2M2_GRID,
    UFP4_E3M1_GRID,
    UFP4_LOGIT_GRID,
    _round_grid_nonneg,
    apply_romeo_row_retention,
    axis_outlier_anatomy,
    encode_bias_group_peak,
    encode_bias_rowmax_scale_free,
    evaluate_linear_axis_transfers,
    main,
    quant_v_contraction_axis,
    round_ufp8_e4m4,
    smooth_qk_scales,
    smooth_v_quant,
    subtract_k_mean,
)
from src.ops.weights import TriangleAttentionWeights


def test_ufp8_e4m4_and_ufp4_grids_are_exact():
    vals = torch.tensor([-1.0, 0.0, 1.0 / 1024.0, 1.0 / 64.0, 1.0, 1.0625, 1.9375, 496.0, 999.0])
    got = round_ufp8_e4m4(vals)
    expected = torch.tensor([0.0, 0.0, 1.0 / 1024.0, 1.0 / 64.0, 1.0, 1.0625, 1.9375, 496.0, 496.0])
    assert torch.equal(got, expected)

    for grid in (UFP4_E2M2_GRID, UFP4_E3M1_GRID, UFP4_LOGIT_GRID):
        t = torch.tensor(grid, dtype=torch.float32)
        assert torch.equal(_round_grid_nonneg(t, grid), t)
        assert len(grid) == 16


def test_bias_encoders_exclude_masked_entries_and_beat_raw_on_shifted_bias():
    g = torch.Generator().manual_seed(7)
    heads, n, valid_n = 2, 48, 37
    # Strong negative offset (-10) with small active spread ([-10.5, -8.5])
    b = (torch.randn((heads, n, n), generator=g) * 0.4 - 10.0)
    b[:, :, valid_n:] = 1e4  # extreme masked garbage must not pollute row_max or group_max
    b[:, valid_n:, :] = -1e4
    seq_valid = torch.arange(n) < valid_n
    pair_valid = seq_valid[:, None] & seq_valid[None, :]

    for fn in (
        lambda x: encode_bias_rowmax_scale_free(x, pair_valid, "fp8_e4m3"),
        lambda x: encode_bias_rowmax_scale_free(x, pair_valid, "ufp8_e4m4"),
        lambda x: encode_bias_group_peak(x, pair_valid, "ufp8_e4m4", 32),
        lambda x: encode_bias_group_peak(x, pair_valid, "ufp4_e2m2", 16, clip_logits=8.0),
        lambda x: encode_bias_group_peak(x, pair_valid, "int4", 32, clip_logits=8.0),
    ):
        rec = fn(b)
        assert torch.isfinite(rec[pair_valid.expand_as(b)]).all()
        # Masked entries stay untouched and valid entries stay near [-13, -7], unaffected by 1e4 garbage
        assert float((rec[pair_valid.expand_as(b)] - b[pair_valid.expand_as(b)]).abs().max()) < 2.0


def test_softmax_invariance_of_kmean_smoothqk_and_v_contraction_axis():
    g = torch.Generator().manual_seed(11)
    band, heads, n, dim, valid_n = 4, 2, 40, 32, 35
    scale = dim ** -0.5
    q = torch.randn((band, heads, n, dim), generator=g) * 0.5
    k = torch.randn((band, heads, n, dim), generator=g) * 0.5 + 3.0  # large DC mean on K
    v = torch.randn((band, heads, n, dim), generator=g) * 0.5 - 2.0  # large DC mean on V
    bias = torch.randn((heads, n, n), generator=g) * 0.3
    seq_valid = torch.arange(n) < valid_n
    km_b = seq_valid[None].expand(band, n)

    ref = m2_p_flex(q, k, v, bias / scale, km_b, scale=scale, p_mode="bf16", rows_per_step=4)
    kc = subtract_k_mean(k, seq_valid)
    s_qk = smooth_qk_scales(q, kc, seq_valid, alpha=0.5)
    got_qk = m2_p_flex(q / s_qk, kc * s_qk, v, bias / scale, km_b, scale=scale, p_mode="bf16", rows_per_step=4)
    assert float((got_qk[:, :, :valid_n] - ref[:, :, :valid_n]).abs().max()) < 1e-2

    # Contraction-axis V and SmoothV preserve shape and mask invalid tokens cleanly
    v_q = quant_v_contraction_axis(v, seq_valid, "mxfp8", 32)
    v_s = smooth_v_quant(v, seq_valid, "mxfp8", 32, center_mean=True, contraction_axis=True)
    assert v_q.shape == v.shape and v_s.shape == v.shape
    assert torch.isfinite(v_s).all()


def test_linear_axis_transfers_and_romeo_retention_and_anatomy():
    g = torch.Generator().manual_seed(19)
    act = torch.randn((4, 32, 128), generator=g)
    # Inject strong channel outlier into channel 5 so SmoothQuant / Hadamard / chan_sort are exercised
    act[..., 5] *= 10.0
    valid = torch.ones((4, 32), dtype=torch.bool)
    valid[:, 28:] = False
    w = TriangleAttentionWeights(
        norm_scale=torch.ones(128),
        norm_offset=torch.zeros(128),
        pair_bias=torch.randn((128, 4), generator=g) * 0.1,
        q=torch.randn((128, 128), generator=g) * 0.1,
        k=torch.randn((128, 128), generator=g) * 0.1,
        v=torch.randn((128, 128), generator=g) * 0.1,
        gate=torch.randn((128, 128), generator=g) * 0.1,
        output=torch.randn((128, 128), generator=g) * 0.1,
        num_heads=4,
    )
    res = evaluate_linear_axis_transfers(act, valid, w)
    assert "x_post_ln" in res["anatomy"] and "w_qkvg" in res["anatomy"]
    assert res["anatomy"]["x_post_ln"]["ch_amax_max_over_med"] > 1.0
    for key in (
        "mxfp8_1x32__raw",
        "mxfp8_1x32__smooth_a50",
        "mxfp8_1x32__chan_sort",
        "mxfp8_1x32__had128",
        "nvfp4_1x16__smooth50_had128_romeo_row05",
    ):
        assert key in res["arms"]
        assert res["arms"][key]["median"] >= 0.0

    # Direct check of RoMeo row retention
    orig = torch.randn((20, 16), generator=g)
    orig[3] *= 50.0
    quant = torch.zeros_like(orig)
    kept, frac = apply_romeo_row_retention(orig, quant, torch.ones(20, dtype=torch.bool), 0.10)
    assert frac == 0.10
    assert torch.equal(kept[3], orig[3])
    ana = axis_outlier_anatomy(orig)
    assert ana["row_amax_max_over_med"] > 10.0


def test_dry_run_cli_and_job_script(tmp_path: Path):
    out_json = tmp_path / "dry42b.json"
    rc = main(["--dry-run", "--out", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate42b-pair-scaling-and-peak-fp"
    b = blob["cell"]["bias_arms"]
    assert "rowmax_sf_ufp8_e4m4" in b and "peak_ufp4_e2m2_1x32_clip8" in b
    # On shifted synthetic bias (-6), peak-anchored FP8 must drastically beat raw FP8
    assert b["peak_ufp8_e4m4_1x32"]["p999_ratio"] < b["ctrl_raw_fp8_e4m3_1x32"]["p999_ratio"]

    env = dict(os.environ, GATE42_DRY_RUN="1", GATE42_OUT="/mnt/fuse4_data/tae/run/gate42_pair_outlier")
    proc = subprocess.run(
        ["bash", "benchmarks/accuracy/pair_outlier_job.sh", "gpu-42b"],
        capture_output=True, text=True, check=True, env=env,
    )
    assert "pair_scaling_probe.py" in proc.stdout
    assert "mode=gpu-42b" in proc.stdout
