"""CPU unit and shell-wrapper tests for ``benchmarks/kernels/virtualfold_pairformer_block_ab_bench.py``."""

from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import virtualfold_pairformer_block_ab_bench as bench
from src.models.af3 import OfficialAF3Config
from src.runtime.block_table import detect_block_table, expand_table_to_dense
from src.runtime.host_grid import active_pinned_bytes
from tests.ports.models.test_virtualfold_models import _af3_symmetric_batch

REPO = Path(__file__).resolve().parents[2]
WRAPPER = REPO / "benchmarks" / "cluster" / "virtualfold_block_ab_job.sh"


def _clean_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    strip_prefixes = (
        "SLURM_",
        "SF_",
        "STAGE",
        "CASES",
        "EXTRA_PREPARED_DIRS",
        "INCLUDE_DEDUP_OOC",
        "WARMUP",
        "REPEATS",
        "LARGE_N_",
        "BLOCK_INDEX",
        "BACKEND",
        "DTYPE",
        "BAND_ROWS",
        "TRIMUL_BAND",
        "ATOL",
        "RTOL",
        "REL_RMSE_TOL",
        "WEIGHTS",
        "MIN_FREE_RAM_GIB",
        "OUT_DIR",
        "PREPARED_DIR",
        "PY",
        "TMPDIR",
        "MPLCONFIGDIR",
        "XDG_CACHE_HOME",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(strip_prefixes)}
    env["SF_REPO"] = str(REPO)
    env["SF_DATA"] = str(tmp_path / "sf_data")
    if extra:
        env.update(extra)
    return env


# ------------------------------------------------------------------ 1. Symbol Resolution


def test_symbol_resolution_all_src_imports_resolve_cleanly() -> None:
    """Mac-side check verifying every imported ``src/`` class and function resolves without CUDA."""
    symbols = [
        bench.AF3Model,
        bench.AF3Model.create_target_feat,
        bench.AF3Model.atom_gathers,
        bench.OfficialAF3Config,
        bench.OfficialParams,
        bench.ParamScope,
        bench.PrecisionPolicy,
        bench.load_official_params,
        bench.af3_evo._ln,
        bench.af3_evo.embed_single,
        bench.af3_fast_trunk.pairformer_block,
        bench.af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
        bench.af3_trunk.TRUNK_PAIRFORMER_SCOPE,
        bench.af3_vf._af3_relative_encoding_trunk_band,
        bench.af3_vf._extract_af3_contact_entries,
        bench.af3_vf._af3_contact_band,
        bench.trunk_gpu.pairformer_iteration,
        bench.trunk_gpu.pair_updates,
        bench.trunk_gpu.triangle_multiplication,
        bench.trunk_gpu.triangle_attention,
        bench.trunk_gpu.transition,
        bench.trunk_gpu._single_pair_logits,
        bench.trunk_gpu.single_attention,
        bench.trunk_virtual.virtual_pairformer_stack,
        bench.trunk_virtual.virtual_pair_updates,
        bench.trunk_virtual._can_stage_block_in_vram,
        bench.trunk_virtual._lse_single_attention_host,
        bench.virtual_pair.ring_window_trimul,
        bench.virtual_pair.row0_triattn,
        bench.virtual_pair.lse_single_attention,
        bench.VirtualPairTable,
        bench.HostOrbitTable,
        bench.BlockTableLayout,
        bench.detect_block_table,
        bench.plan_virtualfold,
        bench.VirtualFoldConfig,
        bench.FastPolicy,
        bench.check_block_equivalence,
    ]
    for sym in symbols:
        assert sym is not None


# ------------------------------------------------------------------ 2. Slice Expand/Extract Bit-Identity


@pytest.mark.parametrize("interleaved", [False, True])
def test_expand_and_extract_bit_identical_to_reference_with_padding(interleaved: bool) -> None:
    m_copies, unit_len, pad_tokens, c_z = 3, 6, 3, 16
    n_valid = m_copies * unit_len
    n_pad = n_valid + pad_tokens
    asym = torch.zeros(n_pad, dtype=torch.long)
    ent = torch.zeros(n_pad, dtype=torch.long)
    sym = torch.zeros(n_pad, dtype=torch.long)
    mask = torch.zeros(n_pad, dtype=torch.bool)
    mask[:n_valid] = True

    if interleaved:
        la, lb = 2, 4
        pos = 0
        aid = 1
        for u in range(m_copies):
            asym[pos : pos + la] = aid
            ent[pos : pos + la] = 1
            sym[pos : pos + la] = u + 1
            pos += la
            aid += 1
        for u in range(m_copies):
            asym[pos : pos + lb] = aid
            ent[pos : pos + lb] = 2
            sym[pos : pos + lb] = u + 1
            pos += lb
            aid += 1
    else:
        for u in range(m_copies):
            s0, s1 = u * unit_len, (u + 1) * unit_len
            asym[s0:s1] = u + 1
            ent[s0:s1] = 1
            sym[s0:s1] = u + 1

    layout = detect_block_table(asym, ent, sym, valid_mask=mask, device="cpu", use_cyclic_relsym=True)
    gen = torch.Generator().manual_seed(77)
    z_tbl = torch.randn((m_copies, unit_len, unit_len, c_z), generator=gen, dtype=torch.float32)

    dense_fast = bench.expand_table_to_dense_cpu(z_tbl, layout)
    dense_ref = expand_table_to_dense(z_tbl, layout, device="cpu", dtype=torch.float32)
    assert torch.equal(dense_fast, dense_ref)

    extracted = bench.extract_unique_rows_from_dense(dense_fast, layout, device="cpu")
    assert torch.equal(extracted, z_tbl)


# ------------------------------------------------------------------ 3. Synthetic M=2 End-to-End CPU A/B Run


def test_synthetic_smoke_cpu_end_to_end_ab_and_ooc(tmp_path: Path) -> None:
    out_json = tmp_path / "block_ab.json"
    out_csv = tmp_path / "block_ab.csv"

    rc = bench.main([
        "--synthetic-smoke",
        "--device", "cpu",
        "--backend", "torch",
        "--dtype", "fp32",
        "--band-rows", "4",
        "--trimul-band", "8",
        "--warmup", "1",
        "--repeats", "3",
        "--include-dedup-ooc",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    assert rc == 0
    assert active_pinned_bytes() == 0
    assert out_json.is_file()
    assert out_csv.is_file()

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["benchmark"] == "virtualfold_pairformer_block_ab"
    assert doc["input_source"] == "synthetic_smoke"
    assert doc["backend"] == "torch"
    assert doc["dtype"] == "float32"
    assert (doc["atol"], doc["rtol"], doc["rel_rmse_tol"]) == bench.DEFAULT_TOL_FP32
    assert doc["active_pinned_bytes_after"] == 0
    assert len(doc["cases"]) == 1

    case = doc["cases"][0]
    assert case["input_source"] == "synthetic_smoke"
    assert case["m_copies"] == 2
    assert case["unit_len"] == 8
    assert case["n_pad"] == 16
    assert case["warmup"] == 1
    assert case["repeats"] == 3

    # Determinism check passed bit-for-bit.
    assert case["determinism"]["passed"] is True
    assert case["determinism"]["pair_max_abs"] == 0.0
    assert case["determinism"]["single_max_abs"] == 0.0

    # Numerical equivalence across dense_gpu, dedup_gpu, and dedup_ooc (< 1e-4).
    for eq_key in ("dense_vs_dedup_gpu", "dense_vs_dedup_ooc", "dedup_gpu_vs_dedup_ooc"):
        eq = case["equivalence"][eq_key]
        assert eq is not None
        assert eq["passed"] is True
        assert eq["pair_passed"] is True
        assert eq["single_passed"] is True
        assert eq["finite"] is True
        assert eq["single_finite"] is True
        assert eq["max_abs"] < 1e-4
        assert eq["ref_max_abs"] > 0.0
        assert eq["max_scaled_err"] <= 1.0
        assert eq["rel_rmse"] < 1e-4
        assert eq["single_max_abs"] < 1e-4
        assert eq["single_ref_max_abs"] > 0.0
        assert eq["single_max_scaled_err"] <= 1.0
        assert eq["single_rel_rmse"] < 1e-4
        assert (eq["atol"], eq["rtol"], eq["rel_rmse_tol"]) == bench.DEFAULT_TOL_FP32

    # Alternating round orders: round 0 dense -> dedup -> ooc, round 1 reversed, round 2 forward.
    assert case["round_orders"] == [
        ["dense_gpu", "dedup_gpu", "dedup_ooc"],
        ["dedup_ooc", "dedup_gpu", "dense_gpu"],
        ["dense_gpu", "dedup_gpu", "dedup_ooc"],
    ]

    # Timing & sublayer assertions for every arm.
    for arm_name in ("dense_gpu", "dedup_gpu", "dedup_ooc"):
        arm = case["arms"][arm_name]
        assert arm["status"] == "ok"
        assert arm["failure_class"] is None
        assert len(arm["rounds_ms"]) == 3
        assert all(t > 0.0 for t in arm["rounds_ms"])
        assert arm["median_ms"] > 0.0
        assert arm["drop_first_median_ms"] > 0.0
        assert arm["min_ms"] <= arm["median_ms"] <= arm["max_ms"]
        assert arm["spread_pct"] >= 0.0
        assert len(arm["order_sequence"]) == 3
        sub = arm["sublayers"]
        assert sub["pair_updates_ms"] > 0.0
        assert sub["single_ms"] > 0.0
        assert 0.0 < sub["pair_share_pct"] < 100.0

    assert case["arms"]["dense_gpu"]["round_positions"] == [0, 2, 0]
    assert case["arms"]["dedup_gpu"]["round_positions"] == [1, 1, 1]
    assert case["arms"]["dedup_ooc"]["round_positions"] == [2, 0, 2]

    # Analytical pair-state reduction is exact M = 2 (50% redundant).
    assert case["paired_ratios"]["pair_state_reduction_ratio"] == pytest.approx(2.0, rel=1e-4)
    assert case["paired_ratios"]["redundant_pair_state_pct"] == pytest.approx(50.0, abs=1e-2)
    assert case["paired_ratios"]["speedup_dense_over_dedup"] > 0.0
    assert case["paired_ratios"]["speedup_dense_over_dedup_ooc"] > 0.0

    # Flat CSV schema and row integrity.
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(bench.CSV_COLUMNS)
        csv_rows = list(reader)
    assert len(csv_rows) == 3
    assert [r["arm"] for r in csv_rows] == ["dense_gpu", "dedup_gpu", "dedup_ooc"]
    by_arm = {r["arm"]: r for r in csv_rows}
    for row in csv_rows:
        assert row["status"] == "ok"
        assert row["input_source"] == "synthetic_smoke"
        assert row["det_passed"] == "True"
        assert float(row["median_ms"]) > 0.0
        assert float(row["drop_first_median_ms"]) > 0.0
        assert float(row["pair_updates_ms"]) > 0.0
        assert float(row["single_ms"]) > 0.0

    # Minor 4: dense_gpu CSV row must not duplicate dedup paired ratios or eq_passed.
    for col in (
        "speedup_dense_over_dedup",
        "redundant_compute_pct",
        "memory_reduction_ratio",
        "redundant_memory_pct",
        "pair_state_reduction_ratio",
        "redundant_pair_state_pct",
        "eq_pair_ref_max_abs",
        "eq_pair_max_scaled_err",
        "eq_single_max_scaled_err",
        "eq_passed",
    ):
        assert by_arm["dense_gpu"][col] == ""
    for dedup_arm in ("dedup_gpu", "dedup_ooc"):
        assert by_arm[dedup_arm]["eq_passed"] == "True"
        assert float(by_arm[dedup_arm]["eq_pair_ref_max_abs"]) > 0.0
        assert float(by_arm[dedup_arm]["eq_pair_max_scaled_err"]) <= 1.0
        assert float(by_arm[dedup_arm]["eq_single_max_scaled_err"]) <= 1.0
        assert float(by_arm[dedup_arm]["speedup_dense_over_dedup"]) > 0.0
        assert float(by_arm[dedup_arm]["pair_state_reduction_ratio"]) == pytest.approx(2.0, rel=1e-4)


def test_synthetic_padded_case_dense_vs_dedup_equivalence() -> None:
    """Padding tokens (n_pad > n_valid) preserve exact dense vs dedup numerical equivalence."""
    blk_w = bench.build_synthetic_smoke_block_weights(c_z=32, c_s=64, triattn_heads=4, triattn_dim=8,
                                                      single_heads=4, single_dim=16, dtype=torch.float32)
    case = bench.build_synthetic_smoke_case(
        m_copies=2, unit_len=4, pad_tokens=3, c_z=32, c_s=64, dtype=torch.float32, case_name="synth_pad",
    )
    policy = bench.FastPolicy(backend="torch", dtype=torch.float32, band_rows=4, trimul_band_rows=4)
    rec = bench.profile_pairformer_block_case(
        blk_w, case, policy=policy, device=torch.device("cpu"), warmup=1, repeats=2, include_dedup_ooc=False,
    )
    eq = rec["equivalence"]["dense_vs_dedup_gpu"]
    assert eq["passed"] is True
    assert eq["max_abs"] < 1e-4
    assert eq["rel_rmse"] < 1e-4
    assert eq["single_max_abs"] < 1e-4
    assert eq["single_rel_rmse"] < 1e-4


def test_build_real_af3_case_and_block0_weights_equivalence(random_af3_params, tmp_path: Path, monkeypatch) -> None:
    """Exercise ``build_real_af3_case`` (InputEmbedder + cyclic_relpos) + real AF3 Block 0 extraction."""
    batch = _af3_symmetric_batch(unit_len=4, m_copies=2, distinct_sym_ids=True, seed=31)
    fake_path = tmp_path / "fake_af3_batch.pkl.zst"
    fake_path.write_bytes(b"placeholder")

    def _fake_load(model: str, path: Path, device: torch.device):
        assert model == "af3"
        assert path == fake_path
        return batch, int(batch["seq_mask"].shape[0]), str(path)

    monkeypatch.setattr(bench.e2e_driver, "_load_batch_from_path", _fake_load)

    config = OfficialAF3Config(num_msa=4)
    prepared = bench.build_real_af3_case(
        random_af3_params,
        config,
        fake_path,
        case_name="real_af3_m2",
        device=torch.device("cpu"),
        dtype=torch.float32,
        band_rows=4,
    )
    assert prepared.input_source == "real_prepared_batch"
    assert prepared.layout.m == 2
    assert prepared.layout.unit_len == 4
    assert tuple(prepared.z_table_init_cpu.shape) == (2, 4, 4, 128)
    assert tuple(prepared.s_unit_init_cpu.shape) == (4, 384)
    assert torch.isfinite(prepared.z_table_init_cpu).all()
    assert torch.isfinite(prepared.s_unit_init_cpu).all()

    blk_w = bench.af3_fast_trunk.pairformer_block(
        bench.ParamScope(random_af3_params, bench.af3_trunk.TRUNK_PAIRFORMER_SCOPE, 0),
        single=True,
    )
    policy = bench.FastPolicy(backend="torch", dtype=torch.float32, band_rows=4, trimul_band_rows=4)
    rec = bench.profile_pairformer_block_case(
        blk_w, prepared, policy=policy, device=torch.device("cpu"), warmup=1, repeats=2, include_dedup_ooc=False,
    )
    assert rec["determinism"]["passed"] is True
    eq = rec["equivalence"]["dense_vs_dedup_gpu"]
    assert eq["passed"] is True
    assert eq["max_abs"] < 1e-4
    assert eq["rel_rmse"] < 1e-4
    assert eq["single_max_abs"] < 1e-4
    assert eq["single_rel_rmse"] < 1e-4


# ------------------------------------------------------------------ 4. Corrupted Stand-In Equivalence Checks


def test_check_block_equivalence_passes_valid_and_rejects_corrupted_standins() -> None:
    gen = torch.Generator().manual_seed(42)
    ref_z = torch.randn((2, 6, 6, 16), generator=gen, dtype=torch.float32)
    ref_s = torch.randn((6, 32), generator=gen, dtype=torch.float32)

    # 1. Valid outputs within tolerance pass cleanly.
    ok_z = ref_z + 1e-6 * torch.randn_like(ref_z)
    ok_s = ref_s + 1e-6 * torch.randn_like(ref_s)
    res = bench.check_block_equivalence(
        ref_z, ok_z, atol=1e-4, rtol=1e-4, rel_rmse_tol=1e-4, dense_s_u=ref_s, dedup_s_u=ok_s,
    )
    assert res["passed"] is True
    assert res["pair_passed"] is True
    assert res["single_passed"] is True
    assert res["finite"] is True
    assert res["single_finite"] is True
    assert res["max_abs"] < 1e-4
    assert res["ref_max_abs"] > 0.0
    assert res["max_scaled_err"] <= 1.0
    assert res["rel_rmse"] < 1e-4
    assert res["single_max_abs"] < 1e-4
    assert res["single_ref_max_abs"] > 0.0
    assert res["single_max_scaled_err"] <= 1.0
    assert res["single_rel_rmse"] < 1e-4
    assert (res["atol"], res["rtol"], res["rel_rmse_tol"]) == (1e-4, 1e-4, 1e-4)

    # 2. Swapped rows fail cleanly.
    swapped_rows = ref_z.clone()
    swapped_rows[:, 0], swapped_rows[:, 1] = ref_z[:, 1].clone(), ref_z[:, 0].clone()
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, swapped_rows, atol=1e-2, rtol=1e-4, rel_rmse_tol=1e-2)

    # 3. Swapped channels fail cleanly.
    swapped_ch = ref_z.clone()
    swapped_ch[..., 0], swapped_ch[..., 1] = ref_z[..., 1].clone(), ref_z[..., 0].clone()
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, swapped_ch, atol=1e-2, rtol=1e-4, rel_rmse_tol=1e-2)

    # 4. Perturbation exceeding tolerance fails cleanly (both pair and single).
    perturbed_z = ref_z.clone()
    perturbed_z[0, 0, 0, 0] += 0.25
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, perturbed_z, atol=1e-2, rtol=1e-4, rel_rmse_tol=1.0)

    perturbed_s = ref_s.clone()
    perturbed_s[0, 0] += 0.5
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(
            ref_z, ref_z, atol=1e-2, rtol=1e-4, rel_rmse_tol=1e-2, dense_s_u=ref_s, dedup_s_u=perturbed_s,
        )

    # 5. NaN / Inf injection fails cleanly.
    nan_z = ref_z.clone()
    nan_z[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, nan_z, atol=1e6, rtol=1e6, rel_rmse_tol=1e6)


def test_check_block_equivalence_bf16_ulp_calibration_control_and_faults() -> None:
    """Calibrated BF16 ULP rule passes 1-ULP real-scale outliers and rejects 5 isolated fault classes."""
    assert bench.DEFAULT_TOL_BF16 == (0.5, 0.016, 0.01)
    assert bench.DEFAULT_TOL_FP32 == (1e-3, 1e-4, 1e-3)
    atol, rtol, rel_rmse_tol = bench.DEFAULT_TOL_BF16

    gen = torch.Generator(device="cpu").manual_seed(2026)
    # 4,194,304 BF16 elements (8 MB): realistic RMS ~26 with +-2048.0 outliers (1 BF16 ULP = 16.0)
    # and a known ~1.0 small entry so single-element spikes keep rel_rmse < 0.001.
    ref_z_f32 = (torch.randn((2, 128, 128, 128), generator=gen, dtype=torch.float32) * 26.2).clamp(-80.0, 80.0)
    ref_z_f32[0, 0, 0, 0] = 2048.0
    ref_z_f32[1, 0, 0, 0] = -2048.0
    ref_z_f32[0, 0, 0, 1] = 1.0
    ref_z = ref_z_f32.to(dtype=torch.bfloat16)

    ref_s_f32 = (torch.randn((128, 384), generator=gen, dtype=torch.float32) * 5.0).clamp(-20.0, 20.0)
    ref_s_f32[0, 0] = 1.0
    ref_s = ref_s_f32.to(dtype=torch.bfloat16)

    def _bf16_relative_drift(t: torch.Tensor, frac: float, max_rel: float) -> torch.Tensor:
        """Apply a genuine BF16 relative perturbation bounded elementwise by ``max_rel * |ref|``."""
        cand = (t.float() * (1.0 + frac)).to(dtype=torch.bfloat16)
        over = (cand.float() - t.float()).abs() > (max_rel * t.float().abs())
        return torch.where(over, torch.nextafter(cand, t), cand)

    # Control (must PASS): 1-ULP (16.0) perturbation on 2048.0 outliers + ~0.44% BF16 background noise.
    cand_ctrl_z = _bf16_relative_drift(ref_z, frac=0.0031, max_rel=0.008)
    cand_ctrl_z[0, 0, 0, 0] = torch.tensor(2064.0, dtype=torch.bfloat16)
    cand_ctrl_z[1, 0, 0, 0] = torch.tensor(-2064.0, dtype=torch.bfloat16)
    cand_ctrl_s = ref_s.clone()
    ctrl_res = bench.check_block_equivalence(
        ref_z,
        cand_ctrl_z,
        atol=atol,
        rtol=rtol,
        rel_rmse_tol=rel_rmse_tol,
        dense_s_u=ref_s,
        dedup_s_u=cand_ctrl_s,
        raise_on_fail=True,
    )
    assert ctrl_res["passed"] is True
    assert ctrl_res["pair_passed"] is True
    assert ctrl_res["single_passed"] is True
    assert ctrl_res["finite"] is True
    assert ctrl_res["ref_max_abs"] == 2048.0
    assert ctrl_res["max_abs"] == 16.0
    assert 24.0 <= ctrl_res["ref_rms"] <= 28.0
    assert 0.0035 <= ctrl_res["rel_rmse"] <= 0.0055
    assert ctrl_res["max_scaled_err"] <= 1.0
    assert ctrl_res["rel_rmse"] <= rel_rmse_tol
    assert ctrl_res["single_max_abs"] == 0.0
    assert ctrl_res["single_max_scaled_err"] == 0.0

    # Fault 1 (must FAIL): 3-ULP spike (48.0 on 2048.0 outlier -> 48.0 > 0.5 + 0.016 * 2048 = 33.268)
    # even though global rel_rmse < 0.001.
    cand_f1 = ref_z.clone()
    cand_f1[0, 0, 0, 0] = torch.tensor(2000.0, dtype=torch.bfloat16)
    f1_res = bench.check_block_equivalence(
        ref_z, cand_f1, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol, raise_on_fail=False,
    )
    assert f1_res["passed"] is False
    assert f1_res["pair_passed"] is False
    assert f1_res["finite"] is True
    assert f1_res["max_abs"] == 48.0
    assert f1_res["rel_rmse"] < 0.001
    assert f1_res["max_scaled_err"] > 1.0
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, cand_f1, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol)

    # Fault 2 (must FAIL): Broad ~1.5% relative drift (0.01 < rel_rmse < 0.05) even though every
    # element satisfies |diff| <= 0.016 * |ref| (proving rel_rmse <= 0.01 is strictly stronger than 0.05).
    cand_f2 = _bf16_relative_drift(ref_z, frac=0.0155, max_rel=rtol)
    assert bool(((cand_f2.float() - ref_z.float()).abs() <= (rtol * ref_z.float().abs())).all().item())
    f2_res = bench.check_block_equivalence(
        ref_z, cand_f2, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol, raise_on_fail=False,
    )
    assert f2_res["passed"] is False
    assert f2_res["pair_passed"] is False
    assert f2_res["finite"] is True
    assert f2_res["max_scaled_err"] < 1.0
    assert 0.01 < f2_res["rel_rmse"] < 0.05
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, cand_f2, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol)

    # Fault 3 (must FAIL): 0.6 error on small ~1.0 entry (0.6015625 > 0.5 + 0.016 * 1.6015625 = 0.525625)
    # proving atol=0.5 preserves small-magnitude sensitivity even when rel_rmse < 0.001.
    cand_f3 = ref_z.clone()
    cand_f3[0, 0, 0, 1] = torch.tensor(1.6, dtype=torch.bfloat16)
    f3_res = bench.check_block_equivalence(
        ref_z, cand_f3, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol, raise_on_fail=False,
    )
    assert f3_res["passed"] is False
    assert f3_res["pair_passed"] is False
    assert f3_res["finite"] is True
    assert f3_res["max_abs"] == pytest.approx(0.6015625, abs=1e-6)
    assert f3_res["rel_rmse"] < 0.001
    assert f3_res["max_scaled_err"] > 1.0
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(ref_z, cand_f3, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol)

    # Fault 4 (must FAIL): NaN, +Inf, and -Inf injection.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        cand_f4 = ref_z.clone()
        cand_f4[0, 1, 1, 1] = torch.tensor(bad_val, dtype=torch.bfloat16)
        f4_res = bench.check_block_equivalence(
            ref_z, cand_f4, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol, raise_on_fail=False,
        )
        assert f4_res["passed"] is False
        assert f4_res["finite"] is False
        with pytest.raises(ValueError, match="block equivalence check failed"):
            bench.check_block_equivalence(ref_z, cand_f4, atol=atol, rtol=rtol, rel_rmse_tol=rel_rmse_tol)

    # Fault 5 (must FAIL): Single-track error exceeding tolerance while pair passes (both spike and drift).
    cand_s_spike = ref_s.clone()
    cand_s_spike[0, 0] = torch.tensor(1.6, dtype=torch.bfloat16)
    f5a_res = bench.check_block_equivalence(
        ref_z,
        cand_ctrl_z,
        atol=atol,
        rtol=rtol,
        rel_rmse_tol=rel_rmse_tol,
        dense_s_u=ref_s,
        dedup_s_u=cand_s_spike,
        raise_on_fail=False,
    )
    assert f5a_res["pair_passed"] is True
    assert f5a_res["single_passed"] is False
    assert f5a_res["passed"] is False
    assert f5a_res["single_max_scaled_err"] > 1.0
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(
            ref_z,
            cand_ctrl_z,
            atol=atol,
            rtol=rtol,
            rel_rmse_tol=rel_rmse_tol,
            dense_s_u=ref_s,
            dedup_s_u=cand_s_spike,
        )

    cand_s_drift = _bf16_relative_drift(ref_s, frac=0.0155, max_rel=rtol)
    assert bool(((cand_s_drift.float() - ref_s.float()).abs() <= (rtol * ref_s.float().abs())).all().item())
    f5b_res = bench.check_block_equivalence(
        ref_z,
        cand_ctrl_z,
        atol=atol,
        rtol=rtol,
        rel_rmse_tol=rel_rmse_tol,
        dense_s_u=ref_s,
        dedup_s_u=cand_s_drift,
        raise_on_fail=False,
    )
    assert f5b_res["pair_passed"] is True
    assert f5b_res["single_passed"] is False
    assert f5b_res["passed"] is False
    assert f5b_res["single_max_scaled_err"] < 1.0
    assert 0.01 < f5b_res["single_rel_rmse"] < 0.05
    with pytest.raises(ValueError, match="block equivalence check failed"):
        bench.check_block_equivalence(
            ref_z,
            cand_ctrl_z,
            atol=atol,
            rtol=rtol,
            rel_rmse_tol=rel_rmse_tol,
            dense_s_u=ref_s,
            dedup_s_u=cand_s_drift,
        )


def test_cli_tolerance_overrides_and_validation(tmp_path: Path) -> None:
    """CLI ``--atol``/``--rtol``/``--rel-rmse-tol`` flags propagate to JSON and enforce stricter gates."""
    out_json = tmp_path / "strict_tol.json"
    out_csv = tmp_path / "strict_tol.csv"
    rc = bench.main([
        "--synthetic-smoke",
        "--device", "cpu",
        "--backend", "torch",
        "--dtype", "fp32",
        "--band-rows", "4",
        "--trimul-band", "8",
        "--warmup", "0",
        "--repeats", "1",
        "--atol", "0.0",
        "--rtol", "0.0",
        "--rel-rmse-tol", "0.0",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    # Dense vs dedup FP32 differs at ~1e-7 rounding, so strict 0.0 tolerances must fail the gate.
    assert rc == 1
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert (doc["atol"], doc["rtol"], doc["rel_rmse_tol"]) == (0.0, 0.0, 0.0)
    assert doc["status"] == "failed"
    c0 = doc["cases"][0]
    assert c0["failure_class"] == "equivalence_failed"
    eq = c0["equivalence"]["dense_vs_dedup_gpu"]
    assert eq["passed"] is False
    assert (eq["atol"], eq["rtol"], eq["rel_rmse_tol"]) == (0.0, 0.0, 0.0)
    assert eq["max_scaled_err"] == float("inf") or eq["max_scaled_err"] > 1.0

    with pytest.raises(ValueError, match="atol must be finite and >= 0"):
        bench.check_block_equivalence(
            torch.zeros(4), torch.zeros(4), atol=-1e-3, rtol=0.0, rel_rmse_tol=0.0,
        )


# ------------------------------------------------------------------ 5. Dense OOM Isolation Test


def test_dense_oom_recorded_cleanly_while_dedup_arms_still_run(tmp_path: Path, monkeypatch) -> None:
    """When ``dense_gpu`` raises ``torch.cuda.OutOfMemoryError``, record OOM and still run dedup arms."""
    def _raise_oom(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated 16k_8wht dense pair)")

    monkeypatch.setattr(bench.trunk_gpu, "pairformer_iteration", _raise_oom)

    out_json = tmp_path / "oom_ab.json"
    out_csv = tmp_path / "oom_ab.csv"
    rc = bench.main([
        "--synthetic-smoke",
        "--device", "cpu",
        "--backend", "torch",
        "--dtype", "fp32",
        "--band-rows", "4",
        "--trimul-band", "8",
        "--warmup", "1",
        "--repeats", "3",
        "--include-dedup-ooc",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    assert rc == 0
    assert active_pinned_bytes() == 0

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    case = doc["cases"][0]

    # Dense arm records OOM cleanly without crashing.
    d_arm = case["arms"]["dense_gpu"]
    assert d_arm["status"] == "oom"
    assert d_arm["failure_class"] == "oom"
    assert "simulated 16k_8wht" in d_arm["error"]
    assert d_arm["median_ms"] is None
    assert d_arm["pair_state_gib"] > 0.0

    # Dedup arms still run, alternate order, and produce valid timings + equivalence.
    assert case["round_orders"] == [
        ["dedup_gpu", "dedup_ooc"],
        ["dedup_ooc", "dedup_gpu"],
        ["dedup_gpu", "dedup_ooc"],
    ]
    for arm_name in ("dedup_gpu", "dedup_ooc"):
        arm = case["arms"][arm_name]
        assert arm["status"] == "ok"
        assert arm["failure_class"] is None
        assert len(arm["rounds_ms"]) == 3
        assert arm["median_ms"] > 0.0
        assert arm["drop_first_median_ms"] > 0.0

    assert case["equivalence"]["dense_vs_dedup_gpu"] is None
    assert case["equivalence"]["dedup_gpu_vs_dedup_ooc"]["passed"] is True
    assert case["equivalence"]["dedup_gpu_vs_dedup_ooc"]["max_abs"] < 1e-4

    # CSV contains all 3 arm rows cleanly.
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    by_arm = {r["arm"]: r for r in csv_rows}
    assert set(by_arm.keys()) == {"dense_gpu", "dedup_gpu", "dedup_ooc"}
    assert by_arm["dense_gpu"]["status"] == "oom"
    assert by_arm["dense_gpu"]["failure_class"] == "oom"
    assert by_arm["dedup_gpu"]["status"] == "ok"
    assert float(by_arm["dedup_gpu"]["median_ms"]) > 0.0
    assert by_arm["dedup_ooc"]["status"] == "ok"
    assert float(by_arm["dedup_ooc"]["median_ms"]) > 0.0


# ------------------------------------------------------------------ 5b. Leak & Gate Regression Tests


def test_no_dedup_gpu_table_leak_during_dedup_ooc_memory_and_timing(monkeypatch) -> None:
    """Blocker 1 regression: zero live dedup_gpu VirtualPairTable / z_table refs during dedup_ooc."""
    orig_run_dedup = bench._run_dedup_block
    gpu_table_refs: list[weakref.ReferenceType] = []
    gpu_tensor_refs: list[weakref.ReferenceType] = []
    ooc_call_count = 0

    def _tracking_run_dedup(blk_w, pair_tbl, s_work, *, plan, policy):
        nonlocal ooc_call_count
        if pair_tbl.is_host_backed:
            ooc_call_count += 1
            gc.collect()
            alive_tables = [r for r in gpu_table_refs if r() is not None]
            alive_tensors = [r for r in gpu_tensor_refs if r() is not None]
            assert alive_tables == [], f"leaked {len(alive_tables)} dedup_gpu VirtualPairTable(s) into dedup_ooc"
            assert alive_tensors == [], f"leaked {len(alive_tensors)} dedup_gpu z_table tensor(s) into dedup_ooc"
        else:
            gpu_table_refs.append(weakref.ref(pair_tbl))
            gpu_tensor_refs.append(weakref.ref(pair_tbl.z_table))
        return orig_run_dedup(blk_w, pair_tbl, s_work, plan=plan, policy=policy)

    monkeypatch.setattr(bench, "_run_dedup_block", _tracking_run_dedup)

    blk_w = bench.build_synthetic_smoke_block_weights(
        c_z=32, c_s=64, triattn_heads=4, triattn_dim=8, single_heads=4, single_dim=16, dtype=torch.float32,
    )
    case = bench.build_synthetic_smoke_case(
        m_copies=2, unit_len=4, pad_tokens=0, c_z=32, c_s=64, dtype=torch.float32, case_name="leak_check",
    )
    policy = bench.FastPolicy(backend="torch", dtype=torch.float32, band_rows=4, trimul_band_rows=4)
    rec = bench.profile_pairformer_block_case(
        blk_w, case, policy=policy, device=torch.device("cpu"), warmup=1, repeats=3, include_dedup_ooc=True,
    )
    assert rec["status"] == "ok"
    # Precheck (1) + isolated peak memory (1) + 2*warmup (2) + repeats (3) = 7 dedup_ooc calls.
    assert ooc_call_count == 7
    assert len(gpu_table_refs) >= 8
    gc.collect()
    assert [r for r in gpu_table_refs if r() is not None] == []
    assert [r for r in gpu_tensor_refs if r() is not None] == []
    assert active_pinned_bytes() == 0


def test_equivalence_failure_marks_failed_omits_ratios_and_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    """Blocker 2 regression: corrupted stand-in fails equivalence, omits speedup ratios, and exits 1."""
    orig_run_dedup = bench._run_dedup_block

    def _corrupted_dedup(blk_w, pair_tbl, s_work, *, plan, policy):
        p_out, s_out = orig_run_dedup(blk_w, pair_tbl, s_work, plan=plan, policy=policy)
        if not pair_tbl.is_host_backed:
            # Deterministic corruption: passes determinism check, fails dense-vs-dedup equivalence.
            p_out.z_table.add_(1.0)
        return p_out, s_out

    monkeypatch.setattr(bench, "_run_dedup_block", _corrupted_dedup)

    # 1. Direct profile_pairformer_block_case check.
    blk_w = bench.build_synthetic_smoke_block_weights(
        c_z=32, c_s=64, triattn_heads=4, triattn_dim=8, single_heads=4, single_dim=16, dtype=torch.float32,
    )
    case = bench.build_synthetic_smoke_case(
        m_copies=2, unit_len=4, pad_tokens=0, c_z=32, c_s=64, dtype=torch.float32, case_name="corrupt_eq",
    )
    policy = bench.FastPolicy(backend="torch", dtype=torch.float32, band_rows=4, trimul_band_rows=4)
    rec = bench.profile_pairformer_block_case(
        blk_w, case, policy=policy, device=torch.device("cpu"), warmup=1, repeats=2, include_dedup_ooc=True,
    )
    assert rec["status"] == "failed"
    assert rec["failure_class"] == "equivalence_failed"
    assert rec["determinism"]["passed"] is True
    assert rec["equivalence"]["dense_vs_dedup_gpu"]["passed"] is False
    assert rec["round_orders"] == []
    assert rec["arms"]["dedup_gpu"]["status"] == "failed"
    assert rec["arms"]["dedup_gpu"]["failure_class"] == "equivalence_failed"
    assert rec["arms"]["dedup_gpu"]["median_ms"] is None
    assert rec["paired_ratios"]["speedup_dense_over_dedup"] is None
    assert rec["paired_ratios"]["redundant_compute_pct"] is None
    assert rec["paired_ratios"]["speedup_dense_over_dedup_ooc"] is None
    assert rec["paired_ratios"]["ooc_vs_gpu_overhead_ratio"] is None

    # 2. CLI main() writes JSON/CSV and returns nonzero exit code 1.
    out_json = tmp_path / "eq_fail.json"
    out_csv = tmp_path / "eq_fail.csv"
    rc = bench.main([
        "--synthetic-smoke",
        "--device", "cpu",
        "--backend", "torch",
        "--dtype", "fp32",
        "--band-rows", "4",
        "--trimul-band", "8",
        "--warmup", "1",
        "--repeats", "2",
        "--include-dedup-ooc",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    assert rc == 1
    assert active_pinned_bytes() == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    assert doc["cases"][0]["status"] == "failed"
    assert doc["cases"][0]["failure_class"] == "equivalence_failed"
    assert doc["cases"][0]["paired_ratios"]["speedup_dense_over_dedup"] is None

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = {r["arm"]: r for r in csv.DictReader(fh)}
    assert rows["dedup_gpu"]["status"] == "failed"
    assert rows["dedup_gpu"]["failure_class"] == "equivalence_failed"
    assert rows["dedup_gpu"]["eq_passed"] == "False"
    assert rows["dedup_gpu"]["det_passed"] == "True"
    assert rows["dedup_gpu"]["speedup_dense_over_dedup"] == ""
    assert rows["dedup_gpu"]["median_ms"] == ""


def test_nondeterminism_failure_stops_early_and_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    """Blocker 2 regression: nondeterministic dedup_gpu stops before timing and exits 1."""
    orig_run_dedup = bench._run_dedup_block
    call_idx = 0

    def _nondet_dedup(blk_w, pair_tbl, s_work, *, plan, policy):
        nonlocal call_idx
        call_idx += 1
        p_out, s_out = orig_run_dedup(blk_w, pair_tbl, s_work, plan=plan, policy=policy)
        p_out.z_table.add_(0.25 * call_idx)
        return p_out, s_out

    monkeypatch.setattr(bench, "_run_dedup_block", _nondet_dedup)

    out_json = tmp_path / "nondet_fail.json"
    out_csv = tmp_path / "nondet_fail.csv"
    rc = bench.main([
        "--synthetic-smoke",
        "--device", "cpu",
        "--backend", "torch",
        "--dtype", "fp32",
        "--band-rows", "4",
        "--trimul-band", "8",
        "--warmup", "1",
        "--repeats", "2",
        "--include-dedup-ooc",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    assert rc == 1
    assert call_idx == 2  # Stopped immediately after the 2 determinism pre-check calls.
    assert active_pinned_bytes() == 0

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    c0 = doc["cases"][0]
    assert c0["status"] == "failed"
    assert c0["failure_class"] == "nondeterministic"
    assert c0["determinism"]["passed"] is False
    assert c0["round_orders"] == []
    assert c0["arms"]["dedup_gpu"]["status"] == "failed"
    assert c0["arms"]["dedup_gpu"]["failure_class"] == "nondeterministic"
    assert c0["paired_ratios"]["speedup_dense_over_dedup"] is None

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = {r["arm"]: r for r in csv.DictReader(fh)}
    assert rows["dedup_gpu"]["status"] == "failed"
    assert rows["dedup_gpu"]["failure_class"] == "nondeterministic"
    assert rows["dedup_gpu"]["det_passed"] == "False"
    assert rows["dedup_gpu"]["speedup_dense_over_dedup"] == ""


# ------------------------------------------------------------------ 6. Shell Wrapper Tests


def test_shell_wrapper_syntax_executable_and_no_bash_s() -> None:
    assert WRAPPER.is_file()
    assert os.access(WRAPPER, os.X_OK), f"{WRAPPER} must be executable (chmod +x)"
    proc = subprocess.run(["bash", "-n", str(WRAPPER)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed:\n{proc.stderr}"
    assert "bash -s" not in WRAPPER.read_text(encoding="utf-8")


def test_shell_wrapper_stage_check_and_error_paths(tmp_path: Path) -> None:
    out_dir = tmp_path / "block_ab_check"
    base = _clean_env(tmp_path, {"PY": sys.executable, "OUT_DIR": str(out_dir)})

    # 1. STAGE=check dry-run exits 0 and prints sentinel (default and explicit tolerance env vars).
    proc_ok = subprocess.run(
        ["bash", str(WRAPPER)],
        env={**base, "STAGE": "check"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"stdout:\n{proc_ok.stdout}\nstderr:\n{proc_ok.stderr}"
    assert "TOLERANCES: ATOL=auto  RTOL=auto  REL_RMSE_TOL=auto" in proc_ok.stdout
    assert "== done virtualfold_block_ab: dry-run check exit 0" in proc_ok.stdout
    assert out_dir.is_dir()

    proc_tol = subprocess.run(
        ["bash", str(WRAPPER)],
        env={**base, "STAGE": "check", "ATOL": "0.5", "RTOL": "0.016", "REL_RMSE_TOL": "0.01"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tol.returncode == 0, f"stdout:\n{proc_tol.stdout}\nstderr:\n{proc_tol.stderr}"
    assert "TOLERANCES: ATOL=0.5  RTOL=0.016  REL_RMSE_TOL=0.01" in proc_tol.stdout
    assert "== done virtualfold_block_ab: dry-run check exit 0" in proc_tol.stdout

    help_text = bench.build_parser().format_help()
    for flag in ("--atol", "--rtol", "--rel-rmse-tol"):
        assert flag in help_text

    # 2. Card-guard conflict: SF_NODE+SF_CARD alongside SF_REQUIRE_PCI_BUS.
    proc_conflict = subprocess.run(
        ["bash", str(WRAPPER)],
        env={**base, "STAGE": "check", "SF_NODE": "fuse1", "SF_CARD": "h100", "SF_REQUIRE_PCI_BUS": "27:00.0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_conflict.returncode == 2
    assert "card guard conflict" in proc_conflict.stderr

    # 3. Card-guard conflict with SF_REQUIRE_PCI_BUS_TRIES.
    proc_tries = subprocess.run(
        ["bash", str(WRAPPER)],
        env={**base, "STAGE": "check", "SF_NODE": "fuse1", "SF_CARD": "h100", "SF_REQUIRE_PCI_BUS_TRIES": "5"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tries.returncode == 2
    assert "card guard conflict" in proc_tries.stderr

    # 4. Incomplete card-guard pair (only SF_NODE or only SF_CARD).
    for partial in ({"SF_NODE": "fuse1"}, {"SF_CARD": "h100"}):
        proc_partial = subprocess.run(
            ["bash", str(WRAPPER)],
            env={**base, "STAGE": "check", **partial},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_partial.returncode == 2
        assert "SF_NODE and SF_CARD" in proc_partial.stderr

    # 5. Missing SLURM_JOB_ID on STAGE=bench exits 2.
    proc_no_slurm = subprocess.run(
        ["bash", str(WRAPPER)],
        env={**base, "STAGE": "bench"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no_slurm.returncode == 2
    assert "SLURM_JOB_ID" in proc_no_slurm.stderr

    # 6. Invalid STAGE exits 2.
    proc_bad = subprocess.run(
        ["bash", str(WRAPPER)],
        env={**base, "STAGE": "invalid"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
