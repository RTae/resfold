"""CPU unit tests for Gate 59 Finer-Granularity PoC (59-A1, 59-A2, 59-B) and gate59_job.sh."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.accuracy import gate58_trunk_probe as g58t
from benchmarks.accuracy import gate59_diff_heads_probe as g59a1
from benchmarks.accuracy import gate59_trunk_gating_probe as g59b
from benchmarks.kernels import gate59_tiered_diff_attn_poc as g59a2
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE
from src.runtime.policy import FastPolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE59_JOB_SH = REPO_ROOT / "benchmarks/accuracy/gate59_job.sh"
LOCAL_CAL_JSON = REPO_ROOT / "autoresearch/gate58-motivation-adaptive/gate58a2b3_diff_28837.json"


def test_gate59b_sync_predicates_and_exact_counts_all_arms() -> None:
    assert len(g59b.CORE_ARM_NAMES) == 7
    assert g59b.DENSE_REF_ARM_NAME not in g59b.CORE_ARM_NAMES
    assert len(g59b.GATE59_TRUNK_ARMS) == 8
    assert g59b._resolve_arm_list(None, include_dense_ref=False) == list(g59b.CORE_ARM_NAMES)
    assert g59b._resolve_arm_list(None, include_dense_ref=True) == [
        *g59b.CORE_ARM_NAMES,
        g59b.DENSE_REF_ARM_NAME,
    ]

    expected_syncs = {
        "neg_mxfp8_all11_no_ef": 0,
        "subq_blk_ef_trans": 528,
        "subq_2x_trimul_trans": 1056,
        "subq_depth_tiered_5_1": 1232,
        "subq_depth_tiered_5_0": 880,
        "subq_depth_tiered_5_1_ron2": 1008,
        "ref_mxfp8_i4lo_sub_ef_tf32": 2640,
    }
    expected_chained_savings = {
        "neg_mxfp8_all11_no_ef": 0,
        "subq_blk_ef_trans": 0,
        "subq_2x_trimul_trans": 0,
        "subq_depth_tiered_5_1": 176,
        "subq_depth_tiered_5_0": 176,
        "subq_depth_tiered_5_1_ron2": 144,
        "ref_mxfp8_i4lo_sub_ef_tf32": 528,
    }

    for name, want_sync in expected_syncs.items():
        arm = g59b.GATE59_TRUNK_ARMS[name]
        sched = g59b.evaluate_arm_sync_schedule(arm, num_passes=11, num_blocks=48)
        assert sched["sync_calls"] == want_sync
        assert sched["mxfp8_only_calls"] == 2640 - want_sync
        assert sched["sync_calls"] + sched["mxfp8_only_calls"] == 2640
        assert sched["total_sublayer_calls"] == 2640
        assert sched["chained_sync_savings"] == expected_chained_savings[name]

    # Boundary spot checks: hot blocks (0..7, 40..47) vs quiet middle blocks (8..39), and r_on=2.
    arm_5_1 = g59b.GATE59_TRUNK_ARMS["subq_depth_tiered_5_1"]
    for b in (0, 7, 40, 47):
        assert all(g59b.should_sync_z_lo(arm_5_1, 0, b, s) for s in g59b.PAIR_SUBOP_NAMES)
    for b in (8, 23, 39):
        assert g59b.should_sync_z_lo(arm_5_1, 0, b, "pair_transition") is True
        assert not any(g59b.should_sync_z_lo(arm_5_1, 0, b, s) for s in g59b.PAIR_SUBOP_NAMES[:-1])

    arm_5_0 = g59b.GATE59_TRUNK_ARMS["subq_depth_tiered_5_0"]
    for b in (8, 24, 39):
        assert not any(g59b.should_sync_z_lo(arm_5_0, 5, b, s) for s in g59b.PAIR_SUBOP_NAMES)

    arm_ron2 = g59b.GATE59_TRUNK_ARMS["subq_depth_tiered_5_1_ron2"]
    for p in (0, 1):
        assert not any(g59b.should_sync_z_lo(arm_ron2, p, 0, s) for s in g59b.PAIR_SUBOP_NAMES)
    assert g59b.should_sync_z_lo(arm_ron2, 2, 0, "trimul_out") is True
    assert g59b.should_sync_z_lo(arm_ron2, 2, 20, "pair_transition") is True
    assert g59b.should_sync_z_lo(arm_ron2, 2, 20, "triattn_end") is False

    with pytest.raises(ValueError, match="unknown Pairformer sublayer"):
        g59b.should_sync_z_lo(arm_5_1, 0, 0, "nonexistent_subop")


def test_hardware_faithful_mxfp8_requant_and_z_lo_conservation_on_toy_tensors() -> None:
    g = torch.Generator().manual_seed(5911)
    n, n_valid, c = 40, 34, 128
    z_init = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 2.0
    v2 = (torch.arange(n) < n_valid)[:, None] & (torch.arange(n) < n_valid)[None, :]
    # Extreme masked padding outside valid_2d must not corrupt valid MXFP8/INT4 scales.
    z_init[~v2] = 1e4

    z_hi, z_lo, _, lo_rel0 = g59b.apply_sublayer_gating_step(
        z_init,
        None,
        do_sync=True,
        hi_fmt=g59b.DEFAULT_HI_FMT,
        lo_fmt=g59b.DEFAULT_LO_FMT,
        valid_2d=v2,
    )
    assert z_lo is not None and lo_rel0 is not None
    assert float(z_lo[v2].abs().sum().item()) > 0.0
    z_lo_snapshot = z_lo.clone()

    # Simulate 4 consecutive skipped triangle sublayers (e.g. subq_blk_ef_trans before pair_transition):
    # Z_hi MUST stay strictly quantized in MXFP8 after every sublayer while Z_lo is NEVER zeroed mid-pass.
    for _ in range(4):
        delta = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 0.15
        z_cand = z_hi + delta
        z_hi, z_lo_after, h_rel, l_rel = g59b.apply_sublayer_gating_step(
            z_cand,
            z_lo,
            do_sync=False,
            hi_fmt=g59b.DEFAULT_HI_FMT,
            lo_fmt=g59b.DEFAULT_LO_FMT,
            valid_2d=v2,
        )
        assert h_rel > 0.0
        assert l_rel is None
        assert z_lo_after is z_lo
        assert torch.equal(z_lo_after, z_lo_snapshot)
        # Re-quantizing z_hi into MXFP8 must be idempotent (0 error -> never stayed in 16-bit BF16).
        z_hi_re, re_rel = g58t.quant_sub_no_ef_z(z_hi, hi_fmt=g59b.DEFAULT_HI_FMT, valid_2d=v2)
        assert re_rel == 0.0
        assert torch.equal(z_hi[v2], z_hi_re[v2])

    # Next synced sublayer MUST consume the conserved z_lo and improve fidelity toward (z_cand + z_lo).
    z_pre_sync = z_hi + torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 0.15
    target_with_lo = z_pre_sync.float() + z_lo_snapshot.float()
    z_hi_with_lo, z_lo_new, _, _ = g59b.apply_sublayer_gating_step(
        z_pre_sync,
        z_lo,
        do_sync=True,
        hi_fmt=g59b.DEFAULT_HI_FMT,
        lo_fmt=g59b.DEFAULT_LO_FMT,
        valid_2d=v2,
    )
    z_hi_dropped_lo, z_lo_dropped, _, _ = g59b.apply_sublayer_gating_step(
        z_pre_sync,
        None,
        do_sync=True,
        hi_fmt=g59b.DEFAULT_HI_FMT,
        lo_fmt=g59b.DEFAULT_LO_FMT,
        valid_2d=v2,
    )
    assert z_lo_new is not None and z_lo_dropped is not None
    rec_with_lo = (z_hi_with_lo.float() + z_lo_new.float())[v2]
    rec_dropped_lo = (z_hi_dropped_lo.float() + z_lo_dropped.float())[v2]
    err_with_lo = float((rec_with_lo - target_with_lo[v2]).pow(2).sum().sqrt().item())
    err_dropped_lo = float((rec_dropped_lo - target_with_lo[v2]).pow(2).sum().sqrt().item())
    assert not torch.equal(z_hi_with_lo[v2], z_hi_dropped_lo[v2])
    assert err_with_lo < err_dropped_lo * 0.25


def test_build_gate59_trunk_ops_enforces_2640_sublayer_calls_and_scope_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class DummyOps:
        pairformer_stack: object

    base_calls: list[str] = []

    def fake_base_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        base_calls.append(scope)
        return pair, single

    def fake_layers(p_params, scope, num_layers):
        return range(48 if num_layers is None else num_layers)

    def fake_pairformer_block(scope_obj, *, single: bool):
        return SimpleNamespace(single_attention=None, single_transition=None)

    def fake_run_subops(w_blk, z_cur, pair_mask, fast_pol, on_after_subop):
        for sname in g59b.PAIR_SUBOP_NAMES:
            z_cur.add_(0.01)
            z_cur = on_after_subop(z_cur, sname)
        return z_cur

    monkeypatch.setattr(g59b, "_layers", fake_layers)
    monkeypatch.setattr(g59b, "pairformer_block", fake_pairformer_block)
    monkeypatch.setattr(g59b, "ParamScope", lambda p, scope, idx: (scope, idx))
    monkeypatch.setattr(g58t, "_run_pairformer_subops", fake_run_subops)
    monkeypatch.setattr(g59b.gpu, "_single_pair_logits", lambda w, z, pol, conv: None)
    monkeypatch.setattr(g59b.gpu, "single_attention", lambda w, s, m, pl, pol, conv: s)
    monkeypatch.setattr(g59b.gpu, "transition", lambda w, s, pol, conv: s)

    g = torch.Generator().manual_seed(5912)
    pair0 = torch.randn((4, 4, 32), generator=g, dtype=torch.bfloat16)
    single0 = torch.randn((4, 16), generator=g, dtype=torch.bfloat16)
    v2 = torch.ones((4, 4), dtype=torch.bool)
    s_mask = torch.ones((4,), dtype=torch.bool)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="torch")

    arm = g59b.GATE59_TRUNK_ARMS["subq_depth_tiered_5_1_ron2"]
    trunk_stats: dict = {}
    wrapped = g59b._build_gate59_trunk_ops(DummyOps(fake_base_stack), fast_pol, arm, v2, trunk_stats)

    # Non-trunk scope (e.g. confidence head pairformer) must delegate untouched.
    wrapped.pairformer_stack(None, pair0, single0, v2, s_mask, scope="confidence_head/pairformer")
    assert base_calls == ["confidence_head/pairformer"]
    assert trunk_stats["total_sublayer_calls"] == 0

    for _ in range(11):
        out_p, out_s = wrapped.pairformer_stack(
            None, pair0.clone(), single0.clone(), v2, s_mask, scope=TRUNK_PAIRFORMER_SCOPE
        )
        assert torch.isfinite(out_p).all() and torch.isfinite(out_s).all()

    assert trunk_stats["num_passes"] == 11
    assert trunk_stats["sync_calls"] == 1008
    assert trunk_stats["mxfp8_only_calls"] == 1632
    assert trunk_stats["total_sublayer_calls"] == 2640
    assert trunk_stats["chained_sync_savings"] == 144
    assert trunk_stats["passes"][0]["pass_has_sync"] is False
    assert trunk_stats["passes"][1]["pass_has_sync"] is False
    assert trunk_stats["passes"][2]["pass_has_sync"] is True

    bud_exec = g59b.summarize_gate59_trunk_pcie_budget(arm, trunk_stats)
    bud_sched = g59b.summarize_gate59_trunk_pcie_budget(arm, None)
    assert bud_exec == bud_sched


def test_d4a_physical_pcie_accounting_and_strict_json() -> None:
    expected = {
        "control_bf16": (144.0, 144.0, 1.0, 1.0, 144.0),
        "neg_mxfp8_all11_no_ef": (0.0, 0.0, None, None, 0.0),
        "subq_blk_ef_trans": (9.0, 9.0, 16.0, 16.0, 7.2),
        "subq_2x_trimul_trans": (18.0, 18.0, 8.0, 8.0, 14.4),
        "subq_depth_tiered_5_1": (21.0, 18.0, 6.86, 8.0, 16.8),
        "subq_depth_tiered_5_0": (15.0, 12.0, 9.6, 12.0, 12.0),
        "subq_depth_tiered_5_1_ron2": (17.1818, 14.7273, 8.38, 9.78, 13.7455),
        "ref_mxfp8_i4lo_sub_ef_tf32": (45.0, 36.0, 3.2, 4.0, 36.0),
    }

    all_budgets: dict[str, dict] = {}
    for name, (unfused, chained, red_u, red_c, naive_foot) in expected.items():
        arm = g59b.GATE59_TRUNK_ARMS[name]
        bud = g59b.summarize_gate59_trunk_pcie_budget(arm, None, num_passes=11, num_blocks=48)
        all_budgets[name] = bud
        assert bud["physical_b_per_blk_unfused"] == pytest.approx(unfused, abs=1e-4)
        assert bud["physical_b_per_blk_chained"] == pytest.approx(chained, abs=1e-4)
        assert bud["pcie_reduction_vs_pairstream_unfused_x"] == red_u
        assert bud["pcie_reduction_vs_pairstream_chained_x"] == red_c
        assert bud["gate57_naive_36_over_5_b_per_blk"] == pytest.approx(naive_foot, abs=1e-4)

    neg_bud = all_budgets["neg_mxfp8_all11_no_ef"]
    assert neg_bud["pcie_reduction_vs_pairstream_unfused_x"] is None
    assert neg_bud["pcie_reduction_vs_pairstream_chained_x"] is None
    assert neg_bud["pcie_reduction_vs_dense_sub_ef_unfused_x"] is None
    assert neg_bud["pcie_reduction_vs_dense_sub_ef_chained_x"] is None
    # Strict JSON check: allow_nan=False rejects any NaN/Infinity across all 8 arms.
    encoded = json.dumps(all_budgets, allow_nan=False)
    assert "Infinity" not in encoded and "NaN" not in encoded


def test_gate59_job_sh_pin_fuse3_allocated_bus_selftest() -> None:
    def _run_pin(mock_smi: str) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "GATE59_SELFTEST_PIN": "1",
            "GATE59_MOCK_NVIDIA_SMI": mock_smi,
        }
        return subprocess.run(
            ["bash", str(GATE59_JOB_SH)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # Case 1: Slurm allocated 16:00.0 beside unmanaged 49:00.0 and 5A:00.0.
    r16 = _run_pin("0, 00000000:16:00.0\n1, 00000000:49:00.0\n2, 00000000:5A:00.0\n")
    assert r16.returncode == 0, r16.stderr
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in r16.stdout
    assert "CUDA_VISIBLE_DEVICES=0" in r16.stdout
    assert "SF_CARD_BUS=00000000:16:00.0" in r16.stdout

    # Case 2: Slurm allocated 38:00.0 at index 1 beside unmanaged 49:00.0 and lowercase 5a:00.0.
    r38 = _run_pin("0, 00000000:49:00.0\n1, 00000000:38:00.0\n2, 00000000:5a:00.0\n")
    assert r38.returncode == 0, r38.stderr
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in r38.stdout
    assert "CUDA_VISIBLE_DEVICES=1" in r38.stdout
    assert "SF_CARD_BUS=00000000:38:00.0" in r38.stdout

    # Case 3: Unmanaged GPUs ONLY [49:00.0, 5A:00.0] -> MUST fail with exit 2.
    r_unmanaged = _run_pin("0, 00000000:49:00.0\n1, 00000000:5A:00.0\n")
    assert r_unmanaged.returncode == 2
    assert "found 0" in r_unmanaged.stderr

    # Case 4: Ambiguous >1 allocated buses [16:00.0, 38:00.0] -> MUST fail with exit 2.
    r_both = _run_pin("0, 00000000:16:00.0\n1, 00000000:38:00.0\n2, 00000000:49:00.0\n")
    assert r_both.returncode == 2
    assert "found 2" in r_both.stderr


@pytest.mark.parametrize(
    ("part", "expected_script"),
    [
        ("59a2", "benchmarks/kernels/gate59_tiered_diff_attn_poc.py"),
        ("59a1", "benchmarks/accuracy/gate59_diff_heads_probe.py"),
        ("59b", "benchmarks/accuracy/gate59_trunk_gating_probe.py"),
    ],
)
def test_gate59_job_sh_dry_run_dispatch_and_cache_paths(part: str, expected_script: str) -> None:
    env = {
        **os.environ,
        "DRY_RUN": "1",
        "GATE59_PART": part,
    }
    env.pop("GATE59_SELFTEST_PIN", None)
    env.pop("OMP_NUM_THREADS", None)
    res = subprocess.run(
        ["bash", str(GATE59_JOB_SH)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert expected_script in res.stdout
    assert "OPENBLAS_NUM_THREADS=1" in res.stdout
    # Cache paths must live under /mnt/fuse4_data/tae/run/gate59_poc/.scratch (never /home).
    for var in ("TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert f"{var}=/mnt/fuse4_data/tae/run/gate59_poc/.scratch/" in res.stdout
        assert f"{var}=/home" not in res.stdout
    if part == "59a2":
        assert "OMP_NUM_THREADS=16" in res.stdout
        assert "squeue -a -h -w fuse3" in res.stdout
        assert "--lengths 2048,4096,8192" in res.stdout
        assert "--cal-json " in res.stdout
        assert "--no-real-l1" not in res.stdout
        # Explicit opt-out forwards --no-real-l1 cleanly.
        res_no_l1 = subprocess.run(
            ["bash", str(GATE59_JOB_SH)],
            env={**env, "GATE59_REAL_L1": "0"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_no_l1.returncode == 0, res_no_l1.stderr
        assert "--no-real-l1" in res_no_l1.stdout

    # Unknown part must exit 2.
    bad = subprocess.run(
        ["bash", str(GATE59_JOB_SH)],
        env={**os.environ, "DRY_RUN": "1", "GATE59_PART": "invalid"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2


def test_gate59b_trunk_probe_dry_run_cli(tmp_path: Path) -> None:
    # Default D2a: 7 core arms (no dense ref).
    out_core = tmp_path / "gate59b_core_dry.json"
    rc = g59b.main(["--mode", "dry-run", "--out-json", str(out_core)])
    assert rc == 0
    raw = out_core.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["mode"] == "dry-run"
    assert data["expected_total_sublayer_calls"] == 2640
    assert data["arms_requested"] == list(g59b.CORE_ARM_NAMES)
    assert g59b.DENSE_REF_ARM_NAME not in data["schedules"]
    for aname in g59b.CORE_ARM_NAMES:
        if aname == "control_bf16":
            continue
        sched = data["schedules"][aname]
        assert sched["sync_calls"] + sched["mxfp8_only_calls"] == 2640
    toy = data["toy_conservation_check"]
    assert toy["skip_z_hi_requant_rel_l2"] == 0.0
    assert toy["skip_z_lo_preserved_identical"] is True
    assert toy["resync_finite"] is True

    # Optional --include-dense-ref appends 8th arm.
    out_dense = tmp_path / "gate59b_dense_dry.json"
    rc2 = g59b.main(["--mode", "dry-run", "--include-dense-ref", "--out-json", str(out_dense)])
    assert rc2 == 0
    data2 = json.loads(out_dense.read_text(encoding="utf-8"))
    assert len(data2["arms_requested"]) == 8
    assert data2["arms_requested"][-1] == g59b.DENSE_REF_ARM_NAME
    assert data2["schedules"][g59b.DENSE_REF_ARM_NAME]["physical_b_per_blk_unfused"] == 45.0
    assert data2["schedules"][g59b.DENSE_REF_ARM_NAME]["physical_b_per_blk_chained"] == 36.0


def test_gate59a1_anti_leakage_tiers_random_mask_and_pcie_math() -> None:
    # Anti-leakage guard MUST reject out-of-sample head-tier arms on calibration source target 7NU0.
    for arm_name in (
        "head_cal_top30_3d_t16",
        "head_cal_top20_3d_t16",
        "head_cal_tier_int4_15_3d_15",
        "head_online_top30_3d_t16",
        "head_rand30_3d_t16",
    ):
        with pytest.raises(ValueError, match="ANTI-LEAKAGE GUARD"):
            g59a1.validate_no_calibration_leakage("7NU0", [arm_name])
    # Unseen targets R2 and L1 are permitted for every arm.
    g59a1.validate_no_calibration_leakage("R2", list(g59a1.GATE59_DIFF_ARMS))
    g59a1.validate_no_calibration_leakage("L1", list(g59a1.GATE59_DIFF_ARMS))

    # build_head_tier_masks exact [58, 57, 269] counts and exact 3.2265625 GPU base bpe.
    g = torch.Generator(device="cpu").manual_seed(5921)
    scores = torch.rand((g59a1.NUM_BLOCKS, g59a1.NUM_HEADS), generator=g).tolist()
    _, counts, per_blk, gpu_bpe = g59a1.build_head_tier_masks(scores, n_int4=58, n_u2_3d=57)
    assert counts == {"int4": 58, "u2_3d": 57, "u2_only": 269, "total": 384}
    assert len(per_blk) == g59a1.NUM_BLOCKS
    assert gpu_bpe == pytest.approx(3.2265625, abs=1e-6)

    # build_random_head_mask(seed=1) deterministic and exact 115/384 budget.
    grid1, r_cnt1, _, r_bpe1 = g59a1.build_random_head_mask(seed=1)
    grid2, r_cnt2, _, r_bpe2 = g59a1.build_random_head_mask(seed=1)
    assert grid1 == grid2
    assert r_cnt1 == r_cnt2 == {"int4": 0, "u2_3d": 115, "u2_only": 269, "total": 384}
    assert r_bpe1 == r_bpe2 == pytest.approx(3.0, abs=1e-9)

    # compute_exact_pcie_pct matches L1 hero 0.1689% (6.74x cut vs 1.138% uniform baseline).
    n_vt = 1000
    c3d = 119
    possible = 200 * g59a1.TOTAL_SLICES * n_vt
    pcie_uniform = g59a1.compute_exact_pcie_pct(
        total_active_bh_tiles=68 * g59a1.TOTAL_SLICES * c3d,
        total_possible_bh_tiles=possible,
    )
    pcie_hero = g59a1.compute_exact_pcie_pct(
        total_active_bh_tiles=68 * 57 * c3d,
        total_possible_bh_tiles=possible,
    )
    assert pcie_uniform == pytest.approx(1.138, abs=1e-3)
    assert pcie_hero == pytest.approx(0.1689, abs=1e-4)
    assert (pcie_uniform / pcie_hero) == pytest.approx(6.74, abs=0.01)


def test_gate59a1_diff_heads_dry_run_cli_synthetic_and_local_cal(tmp_path: Path) -> None:
    # 1. Synthetic fallback when --cal-json does not exist.
    out_syn = tmp_path / "gate59a1_syn_dry.json"
    rc_syn = g59a1.main(
        ["--mode", "dry-run", "--cal-json", str(tmp_path / "missing_cal.json"), "--out-json", str(out_syn)]
    )
    assert rc_syn == 0
    raw_syn = out_syn.read_text(encoding="utf-8")
    data_syn = json.loads(raw_syn)
    assert data_syn["mode"] == "dry-run"
    assert data_syn["cal_source_mode"] == "synthetic_fallback"
    assert data_syn["dry_checks"]["tier_counts"]["head_cal_tier_int4_15_3d_15"] == {
        "int4": 58,
        "u2_3d": 57,
        "u2_only": 269,
        "total": 384,
    }
    assert json.dumps(data_syn, allow_nan=False)

    # 2. Real frozen 7NU0 calibration JSON when present in workspace.
    if LOCAL_CAL_JSON.is_file():
        out_cal = tmp_path / "gate59a1_cal_dry.json"
        rc_cal = g59a1.main(
            ["--mode", "dry-run", "--cal-json", str(LOCAL_CAL_JSON), "--out-json", str(out_cal)]
        )
        assert rc_cal == 0
        data_cal = json.loads(out_cal.read_text(encoding="utf-8"))
        assert data_cal["cal_source_mode"] == "file"
        assert data_cal["cal_source_target"] == "7NU0"
        assert data_cal["dry_checks"]["hero_blocks_with_int4"] == 19
        assert data_cal["dry_checks"]["hero_blocks_with_u2_3d"] == 22
        assert data_cal["dry_checks"]["hero_blocks_all_3_tiers"] == 18
        assert json.dumps(data_cal, allow_nan=False)


def test_gate59a2_pack_tiered_block_heads_perm_invertibility_and_modal_counts() -> None:
    g = torch.Generator(device="cpu").manual_seed(5922)
    h_total, n = 16, 64
    bias = torch.randn((h_total, n, n), generator=g, dtype=torch.bfloat16) * 2.0
    modal_tiers = g59a2.FALLBACK_MODAL_TIERS
    blk = g59a2.pack_tiered_block_heads(bias, modal_tiers, backend="torch")

    # Modal block slice counts: 4 INT4 + 3 u2+3D + 9 u2_only = 16 heads.
    assert blk.h_total == 16
    assert (blk.h_int4, blk.h_3d, blk.h_u2_only) == (4, 3, 9)
    assert blk.int4_base is not None and blk.int4_base.codes.shape[0] == 4
    assert blk.u2_base is not None and blk.u2_base.codes.shape[0] == 12
    assert blk.u2_3d_sub is not None and blk.u2_3d_sub.codes.shape[0] == 3
    assert blk.u2_only_sub is not None and blk.u2_only_sub.codes.shape[0] == 9
    assert blk.host_res_codes is not None and blk.host_res_codes.shape[1] == 3
    assert blk.host_res_scales is not None and blk.host_res_scales.shape[1] == 3

    # Exact perm / inv_perm invertibility on both index lists and [H, N, N] tensors.
    assert [blk.perm[i] for i in blk.inv_perm] == list(range(h_total))
    assert [blk.inv_perm[i] for i in blk.perm] == list(range(h_total))
    perm_t = torch.tensor(blk.perm, dtype=torch.long)
    inv_perm_t = torch.tensor(blk.inv_perm, dtype=torch.long)
    assert torch.equal(bias.index_select(0, perm_t).index_select(0, inv_perm_t), bias)


def test_gate59a2_tiered_kernel_poc_dry_run_cli(tmp_path: Path) -> None:
    cal_arg = LOCAL_CAL_JSON if LOCAL_CAL_JSON.is_file() else (tmp_path / "missing_cal.json")
    out_json = tmp_path / "gate59a2_dry.json"
    rc = g59a2.main(["--mode", "dry-run", "--cal-json", str(cal_arg), "--out-json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "dry-run"
    assert data["schedule_counts"] == {"int4": 58, "u2_3d": 57, "u2_only": 269, "total": 384}
    assert data["gpu_base_bpe"] == pytest.approx(3.2265625, abs=1e-6)
    assert len(data["dry_checks"]) >= 2
    for row in data["dry_checks"]:
        assert row["perm_invertible"] is True
        assert row["torch_ref_exact_match"] is True
        assert float(row["wrong_perm_rel_l2"]) > 0.05
    encoded = json.dumps(data, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded
