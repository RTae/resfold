"""CPU unit tests for pair_zl_outlier_probe.py and pair_zl_outlier_job.sh."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate52_split_mantissa_probe as g52
from benchmarks.accuracy import gate58_trunk_probe as g58t
from benchmarks.accuracy import pair_zl_outlier_probe as probe

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SH = REPO_ROOT / "benchmarks/accuracy/pair_zl_outlier_job.sh"


def test_walsh_hadamard_h32_and_h128_orthogonality_and_lossless_roundtrip() -> None:
    for order in (32, 128):
        h = probe.walsh_hadamard_matrix(order)
        assert h.shape == (order, order)
        err = probe.assert_hadamard_orthonormal(h, atol=1e-5)
        assert err < 1e-5
        assert torch.allclose(h @ h.T, torch.eye(order), atol=1e-5)
        assert torch.allclose(h.T @ h, torch.eye(order), atol=1e-5)

    with pytest.raises(ValueError, match="power of 2"):
        probe.walsh_hadamard_matrix(48)

    # Lossless round-trip on Trunk Z [N, N, 128] without quantization, including extreme masked padding.
    g = torch.Generator().manual_seed(101)
    n, n_valid = 36, 30
    v2 = (torch.arange(n) < n_valid)[:, None] & (torch.arange(n) < n_valid)[None, :]
    z = torch.randn((n, n, 128), generator=g, dtype=torch.float32) * 3.0
    z[~v2] = 1e4
    z_rt, rel_l2 = probe.quant_hadamard_z(z, hi_fmt=None, valid_2d=v2)
    assert rel_l2 < 1e-5
    assert torch.allclose(z_rt[v2], z[v2], atol=1e-4, rtol=1e-5)
    assert torch.equal(z_rt[~v2], z[~v2])

    # Lossless round-trip on Diffusion L [H, N, N] along 1x32 groups, testing partial group (N_valid % 32 != 0).
    for n_blk, n_val in ((64, 64), (46, 42)):
        v2_l = (torch.arange(n_blk) < n_val)[:, None] & (torch.arange(n_blk) < n_val)[None, :]
        l_blk = torch.randn((4, n_blk, n_blk), generator=g, dtype=torch.float32) * 5.0
        l_blk[:, ~v2_l] = 1e4
        l_rt = probe.quant_hadamard_32_l_block(l_blk, v2_l, base_fmt=None)
        assert torch.allclose(l_rt[:, v2_l], l_blk[:, v2_l], atol=1e-4, rtol=1e-5)
        assert torch.equal(l_rt[:, ~v2_l], l_blk[:, ~v2_l])


def test_per_channel_scaling_and_padding_isolation() -> None:
    g = torch.Generator().manual_seed(102)
    n, n_valid, c = 32, 26, 128
    v2 = (torch.arange(n) < n_valid)[:, None] & (torch.arange(n) < n_valid)[None, :]
    z = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 0.5
    # Inject a huge constant-scale outlier channel (SmoothQuant-style wall) + extreme masked padding.
    z[:, :, 3] = (torch.randn((n, n), generator=g) * 40.0).to(torch.bfloat16)
    z[~v2] = 1e4

    z_fp8_pc, rel_fp8 = probe.quant_per_channel_z(z, hi_fmt="mxfp8_e4m3_1x32", valid_2d=v2)
    z_i4_pc, rel_i4 = probe.quant_per_channel_z(z, hi_fmt="int4_1x32", valid_2d=v2)
    z_i4_plain, _ = g58t.quant_sub_no_ef_z(z, hi_fmt="int4_1x32", valid_2d=v2)
    assert 0.0 < rel_fp8 < 0.05
    assert 0.0 < rel_i4 < 0.25
    assert rel_fp8 < rel_i4
    # Padding entries must remain untouched and must NOT blow up channel scales.
    assert torch.equal(z_fp8_pc[~v2], z[~v2])
    assert torch.equal(z_i4_pc[~v2], z[~v2])
    # Exact per-channel INT4 quantization bound on non-outlier channel 0: max_err <= 0.5 * amax/7 + bf16 ulp.
    ch0_amax = float(z[:, :, 0][v2].abs().float().amax().item())
    ch0_fp8_err = float((z_fp8_pc[:, :, 0][v2].float() - z[:, :, 0][v2].float()).abs().max().item())
    ch0_i4_pc_err = float((z_i4_pc[:, :, 0][v2].float() - z[:, :, 0][v2].float()).abs().max().item())
    ch0_i4_plain_err = float((z_i4_plain[:, :, 0][v2].float() - z[:, :, 0][v2].float()).abs().max().item())
    assert ch0_fp8_err < 0.15
    assert ch0_i4_pc_err <= 0.5 * (ch0_amax / 7.0) + 0.05
    # Per-channel scaling isolates channel 3's 80x spike from channel 0, beating grouped 1x32 INT4 dramatically.
    assert ch0_i4_pc_err < ch0_i4_plain_err * 0.35


def test_sparse_abs_exact_preservation_on_z_and_l(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(103)
    n, n_valid, c = 24, 20, 128
    v2 = (torch.arange(n) < n_valid)[:, None] & (torch.arange(n) < n_valid)[None, :]
    z = (torch.randn((n, n, c), generator=g) * 0.5).to(torch.bfloat16)
    # Inject known large outliers strictly inside valid_2d.
    outlier_coords = [(0, 1, 5), (3, 7, 17), (10, 12, 63), (18, 19, 120)]
    for i, j, ch in outlier_coords:
        z[i, j, ch] = torch.tensor(37.5 * (1.0 if ch % 2 else -1.0), dtype=torch.bfloat16)
    z[~v2] = 1e4

    # 1. Exact top-k path (small tensors).
    for fmt, frac in (("mxfp8_e4m3_1x32", 0.01), ("mxfp8_e4m3_1x32", 0.05), ("int4_1x32", 0.05)):
        z_q, rel, kept_f = probe.quant_sparse_abs_z(z, hi_fmt=fmt, keep_frac=frac, valid_2d=v2)
        assert kept_f == pytest.approx(frac, abs=1e-3)
        assert rel > 0.0
        assert torch.equal(z_q[~v2], z[~v2])
        # Every injected top-|Z| entry MUST be preserved bit-identically in BF16.
        for i, j, ch in outlier_coords:
            assert torch.equal(z_q[i, j, ch], z[i, j, ch])

    # 2. Fast GPU strided-threshold path (large tensors > MAX_EXACT_SPARSE_ELEMS).
    monkeypatch.setattr(probe, "MAX_EXACT_SPARSE_ELEMS", 1024)
    z_q_fast, rel_fast, kept_fast = probe.quant_sparse_abs_z(z, hi_fmt="mxfp8_e4m3_1x32", keep_frac=0.05, valid_2d=v2)
    assert kept_fast == pytest.approx(0.05, abs=0.015)
    assert rel_fast > 0.0
    assert torch.equal(z_q_fast[~v2], z[~v2])
    for i, j, ch in outlier_coords:
        assert torch.equal(z_q_fast[i, j, ch], z[i, j, ch])

    # Verify quant_u2_max_masked_1x32 matches g52.quant_u_max_anchored_1x32 bit-for-bit on 1D valid_k.
    l_blk = (torch.randn((4, 40, 40), generator=g) * 4.0).to(torch.bfloat16)
    valid_k = torch.arange(40) < 34
    v2_l = valid_k[:, None] & valid_k[None, :]
    l_blk[:, ~v2_l] = 1e4
    ref_u2 = g52.quant_u_max_anchored_1x32(l_blk, bits=2, valid_k=valid_k)
    got_u2 = probe.quant_u2_max_masked_1x32(l_blk, valid_k[None, None, :].expand_as(l_blk))
    assert torch.equal(got_u2, ref_u2)

    # Sparse top-|L| preservation on Diffusion L block (both MXFP4 and u2_max bases).
    l_blk[:, 2, 5] = torch.tensor(-42.0, dtype=torch.bfloat16)
    l_blk[:, 11, 19] = torch.tensor(35.0, dtype=torch.bfloat16)
    for base_fmt in ("mxfp4_1x32", "u2_max_1x32"):
        for frac in (0.01, 0.05):
            cand, af = probe.quant_sparse_abs_l_block(l_blk, v2_l, base_fmt=base_fmt, keep_frac=frac)
            assert af == pytest.approx(frac, abs=2e-3)
            assert torch.equal(cand[:, 2, 5], l_blk[:, 2, 5])
            assert torch.equal(cand[:, 11, 19], l_blk[:, 11, 19])
            assert torch.equal(cand[:, ~v2_l], l_blk[:, ~v2_l])


def test_z_outlier_anatomy_channel_vs_spatial_and_kurtosis() -> None:
    g = torch.Generator().manual_seed(104)
    n, n_valid, c = 36, 32, 128
    v2 = (torch.arange(n) < n_valid)[:, None] & (torch.arange(n) < n_valid)[None, :]
    z = torch.randn((n, n, c), generator=g, dtype=torch.float32)
    z[~v2] = 1e5

    anat = probe.compute_z_outlier_anatomy(z, v2, include_spatial_slice=True)
    assert len(anat["ch_amax"]) == 128  # type: ignore[arg-type]
    assert len(anat["ch_p99"]) == 128  # type: ignore[arg-type]
    assert len(anat["ch_rms"]) == 128  # type: ignore[arg-type]
    # Standard normal has raw kurtosis ~= 3.0 and mild channel spike ratio.
    assert 2.5 < float(anat["kurtosis_raw"]) < 3.6
    assert 0.8 < float(anat["ch_amax_max_over_med"]) < 2.2
    assert float(anat["within_ch_max_over_p50_med"]) > 2.5
    slice_2d = anat["spatial_slice_64x128"]
    assert isinstance(slice_2d, list)
    assert len(slice_2d) == 64
    assert len(slice_2d[0]) == 128
    assert anat["spatial_slice_meta"]["shape"] == [64, 128]  # type: ignore[index]

    # Spearman tie handling sanity check.
    assert probe.spearman_corr([1.0, 2.0, 2.0, 5.0], [10.0, 20.0, 20.0, 50.0]) == pytest.approx(1.0, abs=1e-6)
    assert probe.spearman_corr([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0, abs=1e-6)


def test_signed_l_histogram_and_abs_l_outlier_detector_on_skewed_3d_synthetic() -> None:
    """Synthetic skewed L: huge negative distant logits (-20..-10) vs positive 3D contact peaks (+2..+5).

    Verifies that:
      - Signed contact vs distant distributions cleanly separate (distant mean << 0 < contact mean),
      - 64-bin normalized histograms integrate to ~1.0,
      - LLM.int8()/KVQuant top-1% |L| detector selects overwhelmingly negative & distant entries with
        near-zero softmax mass, whereas positive L peaks & 3D contacts carry almost all softmax mass,
      - 3D residual restoration beats plain/sparse-|L|/Hadamard baselines in attention MSE.
    """
    g = torch.Generator().manual_seed(105)
    n, n_valid, h, d = 64, 56, 4, 16
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]

    # Place valid tokens along a helix/line spaced 4 A apart so nearby tokens (|i-j| <= 3) are <= 12 A contacts.
    idx = torch.arange(n, dtype=torch.float32)
    centroids = torch.stack([4.0 * idx, torch.zeros_like(idx), torch.zeros_like(idx)], dim=-1)
    _, contact_m, distant_m = probe._valid_pair_3d_masks(centroids, seq_mask, v2, radius_a=12.0)
    n_c = int(contact_m.sum().item())
    n_d = int(distant_m.sum().item())
    assert n_c > 0 and n_d > n_c

    raw_blocks = []
    qkv_list = []
    for _ in range(2):
        blk = torch.zeros((h, n, n), dtype=torch.float32)
        blk[:, distant_m] = -18.0 + torch.randn((h, n_d), generator=g) * 4.0
        blk[:, contact_m] = 3.5 + torch.randn((h, n_c), generator=g) * 1.2
        blk[:, ~v2] = 1e4
        raw_blocks.append(blk.to(torch.bfloat16))
        q_s = torch.randn((n, h, d), generator=g, dtype=torch.float32) * (0.25 * (d**-0.5))
        k_t = torch.randn((n, h, d), generator=g, dtype=torch.float32) * 0.25
        v_t = torch.randn((n, h, d), generator=g, dtype=torch.bfloat16)
        qkv_list.append((q_s, k_t, v_t))

    dist_res = probe.compute_l_signed_distribution(raw_blocks, centroids, seq_mask, v2)
    sq = dist_res["signed_quantiles"]
    assert float(sq["distant_12A"]["mean"]) < -15.0  # type: ignore[index]
    assert float(sq["contact_12A"]["mean"]) > 2.0  # type: ignore[index]
    assert float(sq["all"]["kurtosis_raw"]) > 1.0  # type: ignore[index]

    hist = dist_res["histogram"]
    assert len(hist["bin_edges"]) == 65  # type: ignore[arg-type]
    dx = float(hist["bin_width"])  # type: ignore[arg-type]
    # Exact per-head torch.histc counts must match exact in-range mask element counts (zero FP32 bin drift).
    min_b, max_b = float(hist["min_bin"]), float(hist["max_bin"])  # type: ignore[arg-type]
    cat_masks_chk = {"all": contact_m | distant_m, "contact_12A": contact_m, "distant_12A": distant_m}
    in_range_counts = hist["count_in_range"]  # type: ignore[index]
    for cat, m2d in cat_masks_chk.items():
        exp_tot = 2 * h * int(m2d.sum().item())
        exp_in_range = sum(
            int(((blk.float()[:, m2d] >= min_b) & (blk.float()[:, m2d] <= max_b)).sum().item())
            for blk in raw_blocks
        )
        assert int(sq[cat]["count"]) == exp_tot  # type: ignore[index]
        assert int(in_range_counts[cat]) == exp_in_range
        assert int(in_range_counts[cat]) >= int(round(0.999 * exp_tot))
    assert int(in_range_counts["contact_12A"]) + int(in_range_counts["distant_12A"]) == int(in_range_counts["all"])
    for key in ("hist_all", "hist_contact_12A", "hist_distant_12A"):
        arr = hist[key]  # type: ignore[index]
        assert len(arr) == 64
        area = sum(arr) * dx
        assert area == pytest.approx(1.0, abs=1e-3)

    # Shared 3-category [min_bin, max_bin]: even a tiny ~1.8% positive contact tail (+22.0) must NOT be clipped,
    # and when all entries fall in range, count_in_range equals exact total mask element count.
    wide_centroids = torch.stack([20.0 * idx, torch.zeros_like(idx), torch.zeros_like(idx)], dim=-1)
    _, c_tiny, d_huge = probe._valid_pair_3d_masks(wide_centroids, seq_mask, v2, radius_a=12.0)
    assert 0 < int(c_tiny.sum().item()) < int(d_huge.sum().item()) * 0.05
    blk_clip = torch.full((h, n, n), -10.0, dtype=torch.bfloat16)
    blk_clip[:, c_tiny] = 22.0
    blk_clip[:, ~v2] = 1e4
    clip_res = probe.compute_l_signed_distribution([blk_clip], wide_centroids, seq_mask, v2)
    clip_hist = clip_res["histogram"]
    assert float(clip_hist["max_bin"]) >= 22.0  # type: ignore[index]
    assert int(clip_hist["count_in_range"]["contact_12A"]) == h * int(c_tiny.sum().item())  # type: ignore[index]
    assert int(clip_hist["count_in_range"]["distant_12A"]) == h * int(d_huge.sum().item())  # type: ignore[index]
    assert int(clip_hist["count_in_range"]["all"]) == h * int((c_tiny | d_huge).sum().item())  # type: ignore[index]

    audit = probe.audit_l_abs_outlier_detector(raw_blocks, qkv_list, centroids, seq_mask, seq_mask)
    groups = audit["groups"]
    top1_abs = groups["top_1pct_abs_L"]  # type: ignore[index]
    top5_abs = groups["top_5pct_abs_L"]  # type: ignore[index]
    top1_pos = groups["top_1pct_positive_L"]  # type: ignore[index]
    c12 = groups["contact_12A"]  # type: ignore[index]
    d12 = groups["distant_12A"]  # type: ignore[index]

    # Killer proof on skewed logits: top-1% |L| is 100% negative, 100% distant, ~0% softmax mass!
    assert float(top1_abs["frac_negative"]) > 0.99
    assert float(top1_abs["frac_distant_gt12A"]) > 0.99
    assert float(top1_abs["share_of_total_softmax_mass"]) < 1e-4
    assert float(top5_abs["frac_negative"]) > 0.99
    assert float(top5_abs["frac_distant_gt12A"]) > 0.99
    assert float(top5_abs["share_of_total_softmax_mass"]) < 1e-4
    # Meanwhile positive L peaks & 3D contacts carry almost all attention mass!
    assert float(top1_pos["share_of_total_softmax_mass"]) > 0.15
    assert float(c12["share_of_total_softmax_mass"]) > 0.99
    assert float(c12["share_of_total_softmax_mass"]) + float(d12["share_of_total_softmax_mass"]) == pytest.approx(
        1.0, abs=1e-4
    )

    # Evaluate all 11 Diffusion baselines on CPU via torch backend.
    base_res = probe.evaluate_diffusion_l_baselines(
        raw_blocks=raw_blocks,
        qkv_per_block=qkv_list,
        centroids=centroids,
        tok_valid=seq_mask,
        seq_mask=seq_mask,
        backend="torch",
        seed=1,
    )
    bl = base_res["baselines"]
    assert set(bl.keys()) == set(probe.DIFFUSION_BASELINE_NAMES)  # type: ignore[union-attr]
    # u2_max + 25% 3D INT4 residual must crush plain u2_max AND u2_max + 5% |L| sparse outliers!
    mse_u2_plain = float(bl["u2_max_plain"]["mean_attn_mse"])  # type: ignore[index]
    mse_u2_s5 = float(bl["u2_max_sparse_abs_5pct"]["mean_attn_mse"])  # type: ignore[index]
    mse_u2_3d25 = float(bl["u2_max_3d_int4_25pct"]["mean_attn_mse"])  # type: ignore[index]
    assert mse_u2_3d25 < mse_u2_plain * 0.25
    assert mse_u2_3d25 < mse_u2_s5 * 0.25
    # Strict JSON check (no NaN/Inf).
    encoded = json.dumps({"dist": dist_res, "audit": audit, "base": base_res}, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_probe_dry_run_cli_and_run_requires_out_json(tmp_path: Path) -> None:
    out_json = tmp_path / "pair_zl_dry.json"
    rc = probe.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    raw = out_json.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["mode"] == "dry-run"
    assert data["targets_requested"] == ["7NU0", "R2", "L1"]
    assert data["drift_targets_requested"] == ["7NU0", "L1"]
    assert data["dry"]["h32_ortho_err"] < 1e-5
    assert data["dry"]["h128_ortho_err"] < 1e-5
    assert data["dry"]["h128_lossless_rel_l2"] < 1e-5
    assert data["dry"]["h32_lossless_max_err"] < 1e-4
    assert data["dry"]["z_anatomy_summary"]["slice_shape"] == [64, 128]
    assert data["dry"]["l_hist_bins"] == 64
    assert set(data["dry"]["trunk_baselines_1step"].keys()) == {a.name for a in probe.TRUNK_BASELINE_ARMS}
    assert set(data["dry"]["l_baselines_summary"].keys()) == set(probe.DIFFUSION_BASELINE_NAMES)
    assert math.isfinite(data["dry"]["z_anatomy_summary"]["kurtosis_raw"])
    json.dumps(data, allow_nan=False)

    # --mode run without --out-json must exit with argparse error (rc == 2).
    with pytest.raises(SystemExit) as exc:
        probe.parse_args(["--mode", "run"])
    assert exc.value.code == 2


def test_pair_zl_outlier_job_sh_syntax_dry_run_and_pin_selftest() -> None:
    # 1. bash -n syntax check + executable bit.
    assert os.access(JOB_SH, os.X_OK), f"{JOB_SH} must be executable (chmod +x)"
    chk = subprocess.run(["bash", "-n", str(JOB_SH)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    # 2. DRY_RUN=1 plan check (default full mode) and off-/home cache placement.
    env_dry = {**os.environ, "DRY_RUN": "1"}
    env_dry.pop("PAIR_ZL_SELFTEST_PIN", None)
    env_dry.pop("PAIR_ZL_MODE", None)
    env_dry.pop("PAIR_ZL_TARGETS", None)
    r_dry = subprocess.run(["bash", str(JOB_SH)], env=env_dry, capture_output=True, text=True, check=False)
    assert r_dry.returncode == 0, r_dry.stderr
    assert "benchmarks/accuracy/pair_zl_outlier_probe.py" in r_dry.stdout
    assert "--targets 7NU0,R2,L1" in r_dry.stdout
    assert "--drift-targets 7NU0,L1" in r_dry.stdout
    assert "--surfaces-only" not in r_dry.stdout
    assert "OPENBLAS_NUM_THREADS=1" in r_dry.stdout
    job_text = JOB_SH.read_text(encoding="utf-8")
    assert "--time=02:00:00" in job_text
    for var in ("TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert f"{var}=/mnt/fuse4_data/tae/run/gate59_outlier/.scratch/" in r_dry.stdout
        assert f"{var}=/home" not in r_dry.stdout

    # 2b. DRY_RUN=1 with PAIR_ZL_MODE=surfaces (default 7NU0,L1 + custom PAIR_ZL_TARGETS + invalid mode guard).
    r_surf = subprocess.run(
        ["bash", str(JOB_SH)],
        env={**env_dry, "PAIR_ZL_MODE": "surfaces"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_surf.returncode == 0, r_surf.stderr
    assert "--surfaces-only" in r_surf.stdout
    assert "--targets 7NU0,L1" in r_surf.stdout
    assert "--drift-targets" not in r_surf.stdout
    assert "pair_zl_surfaces_local.json" in r_surf.stdout

    r_surf_custom = subprocess.run(
        ["bash", str(JOB_SH)],
        env={**env_dry, "PAIR_ZL_MODE": "surfaces", "PAIR_ZL_TARGETS": "7NU0,R2,L1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_surf_custom.returncode == 0, r_surf_custom.stderr
    assert "--targets 7NU0,R2,L1" in r_surf_custom.stdout

    r_bad_mode = subprocess.run(
        ["bash", str(JOB_SH)],
        env={**env_dry, "PAIR_ZL_MODE": "bogus"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_bad_mode.returncode == 2

    # 3. PAIR_ZL_SELFTEST_PIN=1 explicit-bus pinning checks on fuse3.
    def _run_pin(mock_smi: str) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "PAIR_ZL_SELFTEST_PIN": "1",
            "PAIR_ZL_MOCK_NVIDIA_SMI": mock_smi,
        }
        return subprocess.run(["bash", str(JOB_SH)], env=env, capture_output=True, text=True, check=False)

    r16 = _run_pin("0, 00000000:16:00.0\n1, 00000000:49:00.0\n2, 00000000:5A:00.0\n")
    assert r16.returncode == 0, r16.stderr
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in r16.stdout
    assert "CUDA_VISIBLE_DEVICES=0" in r16.stdout
    assert "SF_CARD_BUS=00000000:16:00.0" in r16.stdout

    r38 = _run_pin("0, 00000000:49:00.0\n1, 00000000:38:00.0\n2, 00000000:5a:00.0\n")
    assert r38.returncode == 0, r38.stderr
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in r38.stdout
    assert "CUDA_VISIBLE_DEVICES=1" in r38.stdout
    assert "SF_CARD_BUS=00000000:38:00.0" in r38.stdout

    r_unmanaged = _run_pin("0, 00000000:49:00.0\n1, 00000000:5A:00.0\n")
    assert r_unmanaged.returncode == 2
    assert "found 0" in r_unmanaged.stderr

    r_both = _run_pin("0, 00000000:16:00.0\n1, 00000000:38:00.0\n2, 00000000:49:00.0\n")
    assert r_both.returncode == 2
    assert "found 2" in r_both.stderr


def test_extract_z_surfaces_shapes_peak_inclusion_and_mixed_ordering() -> None:
    g = torch.Generator().manual_seed(201)
    n, n_valid, c = 96, 84, 128
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    z = (torch.randn((n, n, c), generator=g) * 1.2).to(torch.bfloat16)
    # Inject a unique global |Z| peak near the right edge of valid tokens (tests window clamping).
    peak_r, peak_c, peak_ch = 17, n_valid - 2, 91
    z[peak_r, peak_c, peak_ch] = torch.tensor(-63.5, dtype=torch.bfloat16)
    # Extreme masked padding outside valid_2d must never be picked as the global peak.
    z[~v2] = 1e4

    # 1D line spaced 4 A apart: for row=42, |j-42| <= 3 gives 7 contacts <= 12 A and 77 distant > 12 A.
    idx = torch.arange(n, dtype=torch.float32)
    centroids = torch.stack([4.0 * idx, torch.zeros_like(idx), torch.zeros_like(idx)], dim=-1)

    surf = probe.extract_z_surfaces(z, centroids, seq_mask, v2)
    assert surf["valid_tokens"] == n_valid
    assert surf["n_channels"] == c

    # 1. z_mid_local_64x128: contiguous 64-col window centered at row = 84 // 2 = 42 -> cols [10..73].
    mid_loc = surf["z_mid_local_64x128"]
    assert mid_loc["row_idx"] == n_valid // 2  # type: ignore[index]
    assert mid_loc["col_indices"] == list(range(10, 74))  # type: ignore[index]
    assert len(mid_loc["abs_z"]) == 64 and len(mid_loc["abs_z"][0]) == 128  # type: ignore[index]
    assert len(mid_loc["col_dist_a"]) == 64 and len(mid_loc["contact_12a_mask"]) == 64  # type: ignore[index]
    assert sum(mid_loc["contact_12a_mask"]) == 7  # type: ignore[index]

    # 2. z_peak_local_64x128: centered on true peak (17, 82), clamped to [20..83], includes global_max.
    pk_loc = surf["z_peak_local_64x128"]
    assert pk_loc["row_idx"] == peak_r  # type: ignore[index]
    assert pk_loc["col_peak"] == peak_c  # type: ignore[index]
    assert pk_loc["peak_channel"] == peak_ch  # type: ignore[index]
    assert pk_loc["col_indices"] == list(range(n_valid - 64, n_valid))  # type: ignore[index]
    assert peak_c in pk_loc["col_indices"]  # type: ignore[index]
    assert float(pk_loc["global_max"]) == pytest.approx(63.5, abs=1e-2)  # type: ignore[index]
    peak_offset = pk_loc["col_indices"].index(peak_c)  # type: ignore[index]
    assert float(pk_loc["abs_z"][peak_offset][peak_ch]) == pytest.approx(63.5, abs=1e-2)  # type: ignore[index]
    assert len(pk_loc["abs_z"]) == 64 and len(pk_loc["abs_z"][0]) == 128  # type: ignore[index]

    # 3. z_mid_mixed_64x128: 32 closest sorted ascending by dist_a + 32 evenly strided distant (> 12 A).
    mid_mix = surf["z_mid_mixed_64x128"]
    assert mid_mix["row_idx"] == n_valid // 2  # type: ignore[index]
    assert len(mid_mix["abs_z"]) == 64 and len(mid_mix["abs_z"][0]) == 128  # type: ignore[index]
    cols_mix = mid_mix["col_indices"]  # type: ignore[index]
    dists_mix = mid_mix["col_dist_a"]  # type: ignore[index]
    assert len(cols_mix) == 64 and len(set(cols_mix)) == 64
    # First 32 columns sorted non-decreasing by 3D distance, with all 7 contacts grouped at indices 0..6.
    assert dists_mix[:32] == sorted(dists_mix[:32])
    assert all(d <= 12.0 for d in dists_mix[:7])
    # Last 32 columns are strictly distant (> 12 A) and monotonically increasing token indices.
    assert all(d > 12.0 for d in dists_mix[32:])
    assert cols_mix[32:] == sorted(cols_mix[32:])
    assert mid_mix["n_contacts_in_slice"] == 7  # type: ignore[index]

    # 4. z_ij_wide_64x64: 64x64 (i, j) pair matrix on exact 32 local + 32 global tokens.
    ij_wide = surf["z_ij_wide_64x64"]
    assert len(ij_wide["max_abs_z"]) == 64 and len(ij_wide["max_abs_z"][0]) == 64  # type: ignore[index]
    assert len(ij_wide["rms_z"]) == 64 and len(ij_wide["rms_z"][0]) == 64  # type: ignore[index]
    assert len(ij_wide["dist_a_64x64"]) == 64 and len(ij_wide["dist_a_64x64"][0]) == 64  # type: ignore[index]
    ij_toks = ij_wide["token_indices"]  # type: ignore[index]
    assert len(ij_toks) == 64 and len(set(ij_toks)) == 64
    assert ij_toks[:32] == list(range(26, 58))
    assert set(ij_toks[:32]).isdisjoint(set(ij_toks[32:]))
    ij_t = torch.tensor(ij_toks, dtype=torch.long)
    exp_max = z[ij_t][:, ij_t, :].abs().float().amax(dim=-1)
    exp_rms = torch.sqrt((z[ij_t][:, ij_t, :].float() ** 2).mean(dim=-1))
    assert torch.allclose(torch.tensor(ij_wide["max_abs_z"], dtype=torch.float32), exp_max, atol=2e-4)  # type: ignore[index]
    assert torch.allclose(torch.tensor(ij_wide["rms_z"], dtype=torch.float32), exp_rms, atol=2e-4)  # type: ignore[index]

    encoded = json.dumps(surf, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_extract_l_surfaces_head_selection_shapes_and_softmax_weights() -> None:
    g = torch.Generator().manual_seed(202)
    n, n_valid, num_blocks, num_heads, d = 96, 80, 2, 4, 16
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    idx = torch.arange(n, dtype=torch.float32)
    centroids = torch.stack([4.0 * idx, torch.zeros_like(idx), torch.zeros_like(idx)], dim=-1)
    _, contact_m, distant_m = probe._valid_pair_3d_masks(centroids, seq_mask, v2, radius_a=12.0)

    raw_blocks = []
    qkv_list = []
    for bidx in range(num_blocks):
        blk = torch.randn((num_heads, n, n), generator=g, dtype=torch.float32) * 1.0
        for hidx in range(num_heads):
            if (bidx, hidx) == (1, 2):
                # Huge symmetric spread (zero contact-vs-distant mean shift) -> must win head_max_spread.
                blk[hidx] = torch.randn((n, n), generator=g) * 18.0
            elif (bidx, hidx) == (0, 3):
                # Strong positive contact (+8) vs negative distant (-16) -> must win head_contact_contrast.
                blk[hidx, distant_m] = -16.0 + torch.randn((int(distant_m.sum().item()),), generator=g) * 0.5
                blk[hidx, contact_m] = 8.0 + torch.randn((int(contact_m.sum().item()),), generator=g) * 0.5
            else:
                blk[hidx, distant_m] = -3.0 + torch.randn((int(distant_m.sum().item()),), generator=g) * 0.5
                blk[hidx, contact_m] = 1.0 + torch.randn((int(contact_m.sum().item()),), generator=g) * 0.5
        blk[:, ~v2] = 1e4
        raw_blocks.append(blk.to(torch.bfloat16))
        q_s = torch.randn((n, num_heads, d), generator=g, dtype=torch.float32) * (0.2 * (d**-0.5))
        k_t = torch.randn((n, num_heads, d), generator=g, dtype=torch.float32) * 0.2
        v_t = torch.randn((n, num_heads, d), generator=g, dtype=torch.bfloat16)
        qkv_list.append((q_s, k_t, v_t))

    lsurf = probe.extract_l_surfaces(raw_blocks, qkv_list, centroids, seq_mask, seq_mask)
    assert lsurf["head_max_spread"]["block_idx"] == 1  # type: ignore[index]
    assert lsurf["head_max_spread"]["head_idx"] == 2  # type: ignore[index]
    assert lsurf["head_contact_contrast"]["block_idx"] == 0  # type: ignore[index]
    assert lsurf["head_contact_contrast"]["head_idx"] == 3  # type: ignore[index]
    assert float(lsurf["head_contact_contrast"]["contact_minus_distant"]) > 20.0  # type: ignore[index]

    for view_name in ("head_max_spread", "head_contact_contrast", "head_mean"):
        view = lsurf[view_name]
        loc = view["local_64x64"]  # type: ignore[index]
        wide = view["wide_64x64"]  # type: ignore[index]
        assert len(loc["signed_l"]) == 64 and len(loc["signed_l"][0]) == 64
        assert len(loc["dist_a_64x64"]) == 64 and len(loc["dist_a_64x64"][0]) == 64
        assert loc["token_indices"] == list(range(8, 72))

        assert len(wide["signed_l"]) == 64 and len(wide["signed_l"][0]) == 64
        assert len(wide["dist_a_64x64"]) == 64 and len(wide["dist_a_64x64"][0]) == 64
        assert len(wide["attn_w_64x64"]) == 64 and len(wide["attn_w_64x64"][0]) == 64
        w_toks = wide["token_indices"]
        assert len(w_toks) == 64 and len(set(w_toks)) == 64
        # First 32 are contiguous local [40-16 .. 40+15] = [24..55]; last 32 are global disjoint tokens.
        assert w_toks[:32] == list(range(24, 56))
        assert set(w_toks[:32]).isdisjoint(set(w_toks[32:]))
        # Softmax weights are valid probabilities with exact full-row sums <= 1.0.
        for row_w in wide["attn_w_64x64"]:
            assert all(0.0 <= w <= 1.0 for w in row_w)
            assert sum(row_w) <= 1.0 + 1e-4

    # Verify head_mean local patch equals exact mean across all 8 (block, head) slices.
    loc_t = torch.tensor(lsurf["head_mean"]["local_64x64"]["token_indices"], dtype=torch.long)  # type: ignore[index]
    expected_mean = torch.stack([b.float()[:, loc_t][:, :, loc_t] for b in raw_blocks], dim=0).mean(dim=(0, 1))
    got_mean = torch.tensor(lsurf["head_mean"]["local_64x64"]["signed_l"], dtype=torch.float32)  # type: ignore[index]
    assert torch.allclose(got_mean, expected_mean, atol=2e-4)

    encoded = json.dumps(lsurf, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_surfaces_only_cli_parsing_and_dry_run(tmp_path: Path) -> None:
    # Default targets switch cleanly from 7NU0,R2,L1 (full) to 7NU0,L1 (--surfaces-only).
    args_full = probe.parse_args(["--mode", "dry-run"])
    assert args_full.surfaces_only is False
    assert args_full.targets == "7NU0,R2,L1"

    args_surf = probe.parse_args(["--mode", "dry-run", "--surfaces-only"])
    assert args_surf.surfaces_only is True
    assert args_surf.targets == "7NU0,L1"

    args_surf_custom = probe.parse_args(["--mode", "dry-run", "--surfaces-only", "--targets", "7NU0,R2,L1"])
    assert args_surf_custom.targets == "7NU0,R2,L1"

    with pytest.raises(SystemExit) as exc:
        probe.parse_args(["--mode", "run", "--surfaces-only"])
    assert exc.value.code == 2

    out_json = tmp_path / "pair_zl_surfaces_dry.json"
    rc = probe.main(["--mode", "dry-run", "--surfaces-only", "--out-json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "dry-run"
    assert data["surfaces_only"] is True
    assert data["targets_requested"] == ["7NU0", "L1"]
    assert data["dry"]["z_surfaces_shapes"] == {
        "z_mid_local_64x128": [64, 128],
        "z_peak_local_64x128": [64, 128],
        "z_mid_mixed_64x128": [64, 128],
        "z_ij_wide_64x64": [64, 64],
    }
    assert float(data["dry"]["z_peak_global_max"]) == pytest.approx(45.0, abs=1e-2)
    json.dumps(data, allow_nan=False)
