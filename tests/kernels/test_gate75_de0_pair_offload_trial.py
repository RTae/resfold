"""Mac-side CPU unit tests for Gate 75 Phase 1 Track B Trial B3 (``de0_i4_t16_c1`` offload)."""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate73_nvfp4_codesign_proof as gate73
from benchmarks.kernels import gate75_de0_pair_offload_trial as trial_b3
from src.kernels import constants as kconst


def test_trial_b3_symbol_table_resolves_to_real_callables():
    """Gate 75 Rule 3: every table entry must resolve to a real callable before any cluster compile job."""
    assert len(trial_b3.TRIAL_B3_SYMBOLS) >= 15
    for name, obj in trial_b3.TRIAL_B3_SYMBOLS.items():
        assert callable(obj), f"TRIAL_B3_SYMBOLS[{name!r}] is not callable: {obj!r}"


@pytest.mark.parametrize("n", [2248, 4096, 8256])
def test_exact_bytes_match_gate73_and_slab_plan(n: int):
    """Exact byte counts match Gate 73 identically and equal the contiguous per-band host slab sum."""
    b_b3 = trial_b3.compute_trial_b3_bytes("de0_i4_t16_c1", n)
    b_g73 = gate73.compute_gate73_bytes_per_pair("de0_i4_t16_c1", n)
    for key in (
        "gpu_bytes",
        "host_bytes",
        "diag_bytes",
        "total_bytes",
        "gpu_bytes_per_pair",
        "host_bytes_per_pair",
        "offdiag_bytes_per_pair",
        "total_bytes_per_pair",
    ):
        assert b_b3[key] == b_g73[key], f"mismatch on {key} at N={n}: {b_b3[key]} != {b_g73[key]}"

    # Contiguous per-band host slab plan must sum to exact full-grid host_bytes to the single byte.
    _, plan_host_bytes, _ = trial_b3._build_band_slab_plan(n, 256, "de0_i4_t16_c1")
    assert plan_host_bytes == b_b3["host_bytes"]

    b_i48 = trial_b3.compute_trial_b3_bytes("int4_i8lo", n)
    _, plan_i48_bytes, _ = trial_b3._build_band_slab_plan(n, 256, "int4_i8lo")
    assert plan_i48_bytes == b_i48["host_bytes"]


def test_4k_and_8k_byte_cuts_and_host_ram():
    """Verify Gate 75 Section 3.4 numbers: 65.0 B/pair Host, 2.0923x (-52.21%) cut, 8k 4.13 vs 8.63 GiB."""
    b4 = trial_b3.compute_trial_b3_bytes("de0_i4_t16_c1", 4096)
    b8 = trial_b3.compute_trial_b3_bytes("de0_i4_t16_c1", 8256)
    i48_8 = trial_b3.compute_trial_b3_bytes("int4_i8lo", 8256)

    assert b4["host_bytes_per_pair"] == pytest.approx(65.0, abs=1e-6)
    assert b4["gpu_bytes_per_pair"] == pytest.approx(65.0625, abs=1e-6)
    assert b8["host_bytes_per_pair"] == pytest.approx(65.0, abs=1e-6)
    assert b8["gpu_bytes_per_pair"] == pytest.approx(65.031008, abs=1e-5)

    pcie_cut = i48_8["host_bytes"] / b8["host_bytes"]
    pct_cut = 100.0 * (1.0 - b8["host_bytes"] / i48_8["host_bytes"])
    assert pcie_cut == pytest.approx(136.0 / 65.0, rel=1e-5)
    assert pct_cut == pytest.approx(52.2059, abs=1e-2)
    assert round(b8["host_ram_gib"], 2) == pytest.approx(4.13, abs=0.01)
    assert round(i48_8["host_ram_gib"], 2) == pytest.approx(8.63, abs=0.01)


@pytest.mark.parametrize("n", [4096, 8256])
@pytest.mark.parametrize("fmt", ["de0_i4_t16_c1", "int4_i8lo"])
def test_pcie_stretch_passes_guarantees_4gib_floor(n: int, fmt: str):
    """Rule 40 / Gate 75 Sec 3.4: timed PCIe stretches must move >= 4 GiB and reject <= 0 byte sizes."""
    binfo = trial_b3.compute_trial_b3_bytes(fmt, n)
    full_passes = trial_b3.pcie_stretch_passes(binfo["host_bytes"])
    assert full_passes * binfo["host_bytes"] >= trial_b3.MIN_PCIE_STRETCH_BYTES
    if full_passes > 1:
        assert (full_passes - 1) * binfo["host_bytes"] < trial_b3.MIN_PCIE_STRETCH_BYTES

    plan, _, _ = trial_b3._build_band_slab_plan(n, 256, fmt)
    band_bytes = plan[0]["slab_nbytes"]
    band_passes = trial_b3.pcie_stretch_passes(band_bytes)
    assert band_passes * band_bytes >= trial_b3.MIN_PCIE_STRETCH_BYTES
    assert (band_passes - 1) * band_bytes < trial_b3.MIN_PCIE_STRETCH_BYTES

    with pytest.raises(ValueError, match="> 0"):
        trial_b3.pcie_stretch_passes(0)
    with pytest.raises(ValueError, match="> 0"):
        trial_b3.pcie_stretch_passes(-64)


@pytest.mark.parametrize(
    ("shape", "r0", "c0"),
    [
        ((32, 48, 128), 0, 0),
        ((37, 53, 128), 16, 16),
    ],
)
def test_de0_i4_t16_c1_math_parity_diag_zeroing_symmetry_delta_and_hi_only(shape, r0: int, c0: int):
    """Verify exact Gate 73 parity, 0.0 diag error, 2D diag zeroing, 0.0 row-col symmetry, delta, and hi-only."""
    d0, d1, c = shape
    gen = torch.Generator(device="cpu").manual_seed(750 + d0 + r0)
    band = (0.5 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    # Inject 50x diagonal spikes on intersecting (r + r0) == (c + c0) entries.
    rows = torch.arange(d0)
    cols = rows + (r0 - c0)
    valid_diag = (cols >= 0) & (cols < d1)
    assert valid_diag.any()
    rv = rows[valid_diag]
    cv = cols[valid_diag]
    band[rv, cv] = (band[rv, cv].float() * 50.0 + 12.5).to(torch.bfloat16)

    packed = trial_b3.pack_de0_i4_t16_c1_torch(band, r0=r0, c0=c0)
    rec_full = trial_b3.unpack_de0_i4_t16_c1_torch(packed, r0=r0, c0=c0, include_lo=True)
    rec_hi = trial_b3.unpack_de0_i4_t16_c1_torch(packed, r0=r0, c0=c0, include_lo=False)

    # 1. Exact 0.0 1D diagonal error on both full and hi-only unpack.
    assert torch.equal(rec_full[rv, cv], band[rv, cv])
    assert torch.equal(rec_hi[rv, cv], band[rv, cv])
    assert float((rec_full[rv, cv].float() - band[rv, cv].float()).abs().max().item()) == 0.0

    # 2. Diagonal entries MUST be strictly zeroed (0x88 = (0+8) | ((0+8)<<4)) in 2D z_hi and z_lo.
    assert packed["z_hi"][rv, cv].eq(0x88).all()
    assert packed["z_lo"][rv, cv].eq(0x88).all()
    # And off-diagonal scale must NOT be polluted by the 50x diagonal spike!
    dmask = trial_b3._diag_mask(r0, c0, d0, d1, band.device)
    offdiag_max = float(band[~dmask].float().abs().max().item())
    assert float(packed["s_hi"].float().max().item()) <= (offdiag_max / 7.0) * 1.01

    # 3. Exact mathematical parity with Gate 73 quant_i4_t16_c1_2limb (with diagonal preserved verbatim).
    g73_full = gate73.quant_i4_t16_c1_2limb(band, valid=~dmask)
    g73_hi, _ = gate73.quant_i4_t16_c1_2limb(band, valid=~dmask, return_limbs=True)
    assert torch.equal(rec_full, g73_full)
    assert torch.equal(rec_hi, g73_hi)

    # 2-limb residual must substantially beat 1-limb hi-only RMSE on off-diagonal pairs.
    rmse_full = float((rec_full[~dmask].float() - band[~dmask].float()).pow(2).mean().sqrt().item())
    rmse_hi = float((rec_hi[~dmask].float() - band[~dmask].float()).pow(2).mean().sqrt().item())
    assert rmse_full < rmse_hi * 0.25

    # 4. Exact 0.0 row-vs-column transpose symmetry (packing [r0:r1, c0:c1] vs [c0:c1, r0:r1]^T).
    packed_t = trial_b3.pack_de0_i4_t16_c1_torch(band.transpose(0, 1).contiguous(), r0=c0, c0=r0)
    rec_t = trial_b3.unpack_de0_i4_t16_c1_torch(packed_t, r0=c0, c0=r0, include_lo=True).transpose(0, 1).contiguous()
    assert torch.equal(rec_full, rec_t)
    assert float((rec_full.float() - rec_t.float()).abs().max().item()) == 0.0

    # 5. Fused delta add+pack parity: bit-exact on BF16-exact sums, plus tight RMSE + exact diag on random delta.
    base_exact = torch.full(shape, 1.5, dtype=torch.bfloat16)
    delta_exact = torch.full(shape, 0.25, dtype=torch.bfloat16)
    p_add_exact = trial_b3.pack_de0_i4_t16_c1_torch(base_exact, r0=r0, c0=c0, delta=delta_exact)
    p_sum_exact = trial_b3.pack_de0_i4_t16_c1_torch((base_exact + delta_exact).to(torch.bfloat16), r0=r0, c0=c0)
    for k in ("z_hi", "s_hi", "z_lo", "s_lo", "diag_1d"):
        assert torch.equal(p_add_exact[k], p_sum_exact[k])

    delta_rand = (0.15 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    p_add = trial_b3.pack_de0_i4_t16_c1_torch(band, r0=r0, c0=c0, delta=delta_rand)
    u_add = trial_b3.unpack_de0_i4_t16_c1_torch(p_add, r0=r0, c0=c0, include_lo=True)
    target_fp32 = band.float() + delta_rand.float()
    assert torch.equal(u_add[rv, cv], target_fp32[rv, cv].to(torch.bfloat16))
    g73_add = gate73.quant_i4_t16_c1_2limb(target_fp32, valid=~dmask).to(torch.bfloat16)
    assert torch.equal(u_add, g73_add)

    # 6. Contiguous host slab zero-copy slicing round-trip matches standalone tensors bit-for-bit.
    nt_r, nt_c, _, _, slab_nbytes = trial_b3.de0_band_slab_layout(d0, d1)
    slab = torch.empty(slab_nbytes, dtype=torch.uint8)
    z_lo_v, s_lo_v = trial_b3.split_de0_lo_slab(slab, d0, d1)
    out_bufs = {
        "z_hi": torch.empty((d0, d1, trial_b3.HALF_C_PAIR), dtype=torch.uint8),
        "s_hi": torch.empty((nt_r, nt_c, c), dtype=torch.float16),
        "z_lo": z_lo_v,
        "s_lo": s_lo_v,
        "diag_1d": torch.zeros((d0, c), dtype=torch.bfloat16),
    }
    p_slab = trial_b3.pack_de0_i4_t16_c1_torch(band, r0=r0, c0=c0, out_bufs=out_bufs)
    assert torch.equal(p_slab["z_lo"], packed["z_lo"])
    assert torch.equal(p_slab["s_lo"], packed["s_lo"])
    u_slab = trial_b3.unpack_de0_i4_t16_c1_torch(p_slab, r0=r0, c0=c0, out=torch.empty_like(band))
    assert torch.equal(u_slab, rec_full)


def test_zero_and_subfloor_value_regimes():
    """Exact zeros and below-SCALE_FLOOR tensors stay finite with exact zero reconstruction."""
    zeros = torch.zeros((19, 23, 128), dtype=torch.bfloat16)
    p0 = trial_b3.pack_de0_i4_t16_c1_torch(zeros, r0=0, c0=0)
    u0 = trial_b3.unpack_de0_i4_t16_c1_torch(p0, r0=0, c0=0)
    assert u0.eq(0).all()
    assert p0["z_hi"].eq(0x88).all() and p0["z_lo"].eq(0x88).all()

    subfloor = torch.full((16, 16, 128), 1e-8, dtype=torch.bfloat16)
    ps = trial_b3.pack_de0_i4_t16_c1_torch(subfloor, r0=0, c0=0)
    us = trial_b3.unpack_de0_i4_t16_c1_torch(ps, r0=0, c0=0)
    assert us.isfinite().all()
    idx = torch.arange(16)
    assert torch.equal(us[idx, idx], subfloor[idx, idx])


def test_triton_wrappers_fail_fast_on_cpu_and_cute_is_not_runnable():
    """Strict no-silent-fallback contract: Triton calls raise RuntimeError on CPU; CuTe labeled not_runnable."""
    band = torch.randn((16, 16, 128), dtype=torch.bfloat16)
    packed = trial_b3.pack_de0_i4_t16_c1_torch(band, r0=0, c0=0)

    with pytest.raises(RuntimeError, match="no fallback"):
        trial_b3.pack_de0_i4_t16_c1_triton(band, r0=0, c0=0)
    with pytest.raises(RuntimeError, match="no fallback"):
        trial_b3.unpack_de0_i4_t16_c1_triton(packed, r0=0, c0=0)

    support = trial_b3._probe_backend_support(torch.device("cpu"))
    assert support["triton"]["status"] == "not_runnable"
    assert support["cute"]["status"] == "not_runnable"
    assert support["torch"]["status"] == "runnable"


def _make_passing_report() -> dict:
    """Build a valid paired 4k + 8k Trial B3 report with all Section 3.4 columns passing GO bars."""
    rows = []
    for tok in (4096, 8256):
        b_i48 = trial_b3.compute_trial_b3_bytes("int4_i8lo", tok)
        b_de0 = trial_b3.compute_trial_b3_bytes("de0_i4_t16_c1", tok)
        rows.append(
            {
                "tokens": tok,
                "band_rows": 256,
                "format": "int4_i8lo",
                "backend": "triton",
                "gpu_bytes_per_pair": b_i48["gpu_bytes_per_pair"],
                "host_bytes_per_pair": b_i48["host_bytes_per_pair"],
                "pcie_stretch_gib": 4.25 if tok == 4096 else 8.6333,
                "pack_ms": 0.90 if tok == 4096 else 1.80,
                "unpack_ms": 0.70 if tok == 4096 else 1.40,
                "h2d_ms": 2.60 if tok == 4096 else 5.20,
                "d2h_ms": 2.65 if tok == 4096 else 5.30,
                "overlapped_band_ms": 2.75 if tok == 4096 else 5.50,
                "peak_alloc_gib": 1.65 if tok == 4096 else 5.88,
                "host_ram_gib": b_i48["host_ram_gib"],
                "row_col_sym_max_abs": 0.0,
                "diag_1d_max_abs": 0.015,
                "rel_rmse": 0.0021,
                "drop_first_ms": 2.74 if tok == 4096 else 5.49,
                "spread_pct": 1.2,
                "sm_clock_mhz": 2610.0,
                "throttle_hex": "0x0000000000000000",
                "peak_reserved_gib": 1.80 if tok == 4096 else 6.10,
                "det_5x_ok": True,
                "pcie_cut_vs_int4_i8lo": 1.0,
                "pack_unpack_ratio_vs_int4_i8lo": 1.0,
                "overlapped_ratio_vs_int4_i8lo": 1.0,
                "input_origin": "real_af3_block0",
                "l2_cache_mib": 128.0,
                "band_l2_multiple": 3.5 if tok == 4096 else 7.0,
                "full_grid_l2_multiple": 9.0 if tok == 4096 else 36.5,
            }
        )
        rows.append(
            {
                "tokens": tok,
                "band_rows": 256,
                "format": "de0_i4_t16_c1",
                "backend": "triton",
                "gpu_bytes_per_pair": b_de0["gpu_bytes_per_pair"],
                "host_bytes_per_pair": b_de0["host_bytes_per_pair"],
                "pcie_stretch_gib": 4.0625 if tok == 4096 else 4.1262,
                "pack_ms": 0.85 if tok == 4096 else 1.70,
                "unpack_ms": 0.65 if tok == 4096 else 1.30,
                "h2d_ms": 1.25 if tok == 4096 else 2.50,
                "d2h_ms": 1.28 if tok == 4096 else 2.55,
                "overlapped_band_ms": 1.55 if tok == 4096 else 3.10,
                "peak_alloc_gib": 1.45 if tok == 4096 else 5.02,
                "host_ram_gib": b_de0["host_ram_gib"],
                "row_col_sym_max_abs": 0.0,
                "diag_1d_max_abs": 0.0,
                "rel_rmse": 0.0085,
                "drop_first_ms": 1.54 if tok == 4096 else 3.09,
                "spread_pct": 1.1,
                "sm_clock_mhz": 2610.0,
                "throttle_hex": "0x0000000000000000",
                "peak_reserved_gib": 1.60 if tok == 4096 else 5.20,
                "det_5x_ok": True,
                "pcie_cut_vs_int4_i8lo": 2.0923,
                "pack_unpack_ratio_vs_int4_i8lo": 0.9375,
                "overlapped_ratio_vs_int4_i8lo": 0.5636,
                "input_origin": "real_af3_block0",
                "l2_cache_mib": 128.0,
                "band_l2_multiple": 3.0 if tok == 4096 else 6.0,
                "full_grid_l2_multiple": 8.1 if tok == 4096 else 33.0,
            }
        )
    return {"precheck": {"passed": True}, "rows": rows}


def test_section34_schema_and_verdict_go_and_all_nogo_boundaries():
    """Verify exact Section 3.4 columns, GO verdict, and every single NO-GO stop-rule boundary."""
    good = _make_passing_report()
    for row in good["rows"]:
        for col in trial_b3.TRIAL_B3_REQUIRED_COLUMNS:
            assert col in row, f"missing required column {col}"
        for col in trial_b3.TRIAL_B3_TELEMETRY_COLUMNS:
            assert col in row, f"missing telemetry column {col}"

    v_go = trial_b3.evaluate_trial_b3_verdict(good)
    assert v_go["verdict"] == "GO"
    assert v_go["synthetic_only"] is False
    assert v_go["reasons"] == []
    assert v_go["by_tokens"]["n8256"]["pcie_cut_vs_int4_i8lo"] == pytest.approx(2.0923, abs=1e-3)

    # 1. Zero timing on ANY of the 5 timing fields -> NO-GO (Gate 75 Rule 12).
    for tfield in trial_b3.TRIAL_B3_TIMING_FIELDS:
        rep = copy.deepcopy(good)
        rep["rows"][3][tfield] = 0.0
        v = trial_b3.evaluate_trial_b3_verdict(rep)
        assert v["verdict"] == "NO-GO"
        assert any(tfield in r for r in v["reasons"])

    # 2. pack + unpack > 1.05x int4_i8lo -> NO-GO.
    rep_slow = copy.deepcopy(good)
    rep_slow["rows"][3]["pack_ms"] = 2.00  # (2.00 + 1.30) / (1.80 + 1.40) = 1.03125 -> ok; bump further:
    rep_slow["rows"][3]["unpack_ms"] = 1.50  # (2.00 + 1.50) / 3.20 = 1.09375 > 1.05
    v_slow = trial_b3.evaluate_trial_b3_verdict(rep_slow)
    assert v_slow["verdict"] == "NO-GO"
    assert any("pack_unpack_ratio" in r for r in v_slow["reasons"])

    # 3. pcie_stretch_gib < 4.0 -> NO-GO.
    rep_short = copy.deepcopy(good)
    rep_short["rows"][1]["pcie_stretch_gib"] = 3.95
    v_short = trial_b3.evaluate_trial_b3_verdict(rep_short)
    assert v_short["verdict"] == "NO-GO"
    assert any("pcie_stretch_gib" in r for r in v_short["reasons"])

    # 4. pcie_cut < 1.8x -> NO-GO.
    rep_cut = copy.deepcopy(good)
    rep_cut["rows"][3]["host_bytes_per_pair"] = 80.0  # 136 / 80 = 1.70x < 1.8x
    v_cut = trial_b3.evaluate_trial_b3_verdict(rep_cut)
    assert v_cut["verdict"] == "NO-GO"
    assert any("pcie_cut" in r for r in v_cut["reasons"])

    # 5. row_col_sym_max_abs > 0.0 -> NO-GO.
    rep_sym = copy.deepcopy(good)
    rep_sym["rows"][3]["row_col_sym_max_abs"] = 1e-4
    v_sym = trial_b3.evaluate_trial_b3_verdict(rep_sym)
    assert v_sym["verdict"] == "NO-GO"
    assert any("row_col_sym_max_abs" in r for r in v_sym["reasons"])

    # 6. diag_1d_max_abs > 0.0 -> NO-GO.
    rep_diag = copy.deepcopy(good)
    rep_diag["rows"][3]["diag_1d_max_abs"] = 1e-5
    v_diag = trial_b3.evaluate_trial_b3_verdict(rep_diag)
    assert v_diag["verdict"] == "NO-GO"
    assert any("diag_1d_max_abs" in r for r in v_diag["reasons"])

    # 7. det_5x_ok == False -> NO-GO.
    rep_det = copy.deepcopy(good)
    rep_det["rows"][3]["det_5x_ok"] = False
    v_det = trial_b3.evaluate_trial_b3_verdict(rep_det)
    assert v_det["verdict"] == "NO-GO"
    assert any("det_5x_ok" in r for r in v_det["reasons"])

    # 8. generated_input -> NO-GO (never eligible for keep!).
    rep_syn = copy.deepcopy(good)
    for r in rep_syn["rows"]:
        r["input_origin"] = "generated_input"
    v_syn = trial_b3.evaluate_trial_b3_verdict(rep_syn)
    assert v_syn["verdict"] == "NO-GO"
    assert v_syn["synthetic_only"] is True
    assert "generated_input_not_keep_eligible" in v_syn["reasons"]

    # 9. Failed, missing, or skipped child precheck -> NO-GO.
    rep_pre = copy.deepcopy(good)
    rep_pre["precheck"] = {"passed": False}
    v_pre = trial_b3.evaluate_trial_b3_verdict(rep_pre)
    assert v_pre["verdict"] == "NO-GO"
    assert "child_precheck_failed" in v_pre["reasons"]

    rep_missing_pre = copy.deepcopy(good)
    rep_missing_pre["precheck"] = None
    v_mpre = trial_b3.evaluate_trial_b3_verdict(rep_missing_pre)
    assert v_mpre["verdict"] == "NO-GO"
    assert "child_precheck_missing" in v_mpre["reasons"]

    rep_skip_pre = copy.deepcopy(good)
    rep_skip_pre["precheck"] = {"passed": True, "skipped": True}
    v_spre = trial_b3.evaluate_trial_b3_verdict(rep_skip_pre)
    assert v_spre["verdict"] == "NO-GO"
    assert "child_precheck_skipped" in v_spre["reasons"]

    # 10. Nonzero Triton/Torch or Gate 73 parity error -> NO-GO.
    rep_tt = copy.deepcopy(good)
    rep_tt["rows"][3]["triton_torch_parity_max_abs"] = 0.25
    v_tt = trial_b3.evaluate_trial_b3_verdict(rep_tt)
    assert v_tt["verdict"] == "NO-GO"
    assert any("triton_torch_parity_max_abs" in r for r in v_tt["reasons"])

    rep_g73 = copy.deepcopy(good)
    rep_g73["rows"][3]["gate73_parity_max_abs"] = 1e-3
    v_g73 = trial_b3.evaluate_trial_b3_verdict(rep_g73)
    assert v_g73["verdict"] == "NO-GO"
    assert any("gate73_parity_max_abs" in r for r in v_g73["reasons"])

    # 11. Missing required column -> NO-GO.
    rep_col = copy.deepcopy(good)
    del rep_col["rows"][1]["rel_rmse"]
    v_col = trial_b3.evaluate_trial_b3_verdict(rep_col)
    assert v_col["verdict"] == "NO-GO"
    assert any("missing required columns" in r for r in v_col["reasons"])


def test_static_triton_kernel_ast_and_card_pin_validation():
    """Verify Triton kernel AST invariants (tl.int64, do_not_specialize, tl.div_rn, SMEM) and card table lookup."""
    src_path = Path(trial_b3.__file__).resolve()
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(src_path))

    fn_nodes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_pack_de0_i4_t16_c1_kernel" in fn_nodes
    assert "_unpack_de0_i4_t16_c1_kernel" in fn_nodes
    assert "_round_even" in fn_nodes

    pack_fn = fn_nodes["_pack_de0_i4_t16_c1_kernel"]
    unpack_fn = fn_nodes["_unpack_de0_i4_t16_c1_kernel"]
    pack_src = ast.get_source_segment(text, pack_fn)
    unpack_src = ast.get_source_segment(text, unpack_fn)
    assert pack_src is not None and unpack_src is not None

    for kname, fn_node, ksrc in (("pack", pack_fn, pack_src), ("unpack", unpack_fn, unpack_src)):
        dec_src = " ".join(ast.get_source_segment(text, d) or "" for d in fn_node.decorator_list)
        assert "triton.jit" in dec_src, f"{kname} missing @triton.jit decorator"
        assert "do_not_specialize" in dec_src, f"{kname} missing do_not_specialize in decorator"
        for dyn_arg in ("d0", "d1", "r0", "c0"):
            assert f'"{dyn_arg}"' in dec_src, f"{kname} do_not_specialize missing {dyn_arg}"
        assert "tl.int64" in ksrc, f"{kname} missing 64-bit tl.int64 addressing"
    assert "tl.div_rn" in pack_src
    assert "_round_even" in pack_src
    assert "HAS_DELTA" in pack_src
    assert "BLOCK_C" in pack_src
    assert "HAS_LO" in unpack_src
    assert "tl.interleave" in unpack_src

    # Static upper bound on tile working set stays far below RTX 4090 101,376 B SMEM limit.
    assert trial_b3.PACK_BLOCK_C == 32
    assert trial_b3.TILE_PAIRS * trial_b3.PACK_BLOCK_C * 4 < kconst.RTX_4090_SHARED_MEMORY
    assert trial_b3.UNPACK_CHUNK_P * trial_b3.UNPACK_BLOCK_C * 4 < kconst.RTX_4090_SHARED_MEMORY

    # Verify node_cards validation resolves fuse3 pro6000-any cleanly on Mac CPU.
    pin_info = trial_b3._validate_card_pin("fuse3", "pro6000-any", torch.device("cpu"))
    assert pin_info["card_row"]["gres"] == "gpu:PRO6000:1"
    assert "0:38:00.0" in pin_info["allowed_bus_keys"]
    assert "0:16:00.0" in pin_info["allowed_bus_keys"]


def test_torch_reference_uses_ieee_div_matching_triton_div_rn():
    """Guard against PyTorch CUDA lowering ``amax / 7.0`` to reciprocal multiply (1 FP16 ULP drift on delta)."""
    gen = torch.Generator(device="cpu").manual_seed(7501)
    d0, d1 = 32, 48
    band = torch.randn((d0, d1, 128), generator=gen, dtype=torch.bfloat16)
    delta = 0.1 * torch.randn((d0, d1, 128), generator=gen, dtype=torch.bfloat16)
    rows = torch.arange(d0)
    band[rows, rows] *= 35.0
    packed = trial_b3.pack_de0_i4_t16_c1_torch(band, r0=0, c0=0, delta=delta)
    # Recompute scales using explicit IEEE div (tensor/tensor); must match s_hi bit-for-bit.
    src = band.float() + delta.float()
    clean = torch.where(trial_b3._diag_mask(0, 0, d0, d1, torch.device("cpu")).unsqueeze(-1), 0.0, src)
    amax = clean.view(2, 16, 3, 16, 128).abs().amax(dim=(1, 3))
    want_s_hi = torch.div(amax, torch.full((1,), 7.0)).clamp(max=65504.0).to(torch.float16)
    assert torch.equal(packed["s_hi"], want_s_hi)
