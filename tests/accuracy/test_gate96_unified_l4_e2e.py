"""Unit tests for Gate 96 True Unified Level-4 P1+P2+P3 Benchmark."""

from __future__ import annotations

from pathlib import Path

import torch

from benchmarks.accuracy import gate96_unified_l4_e2e as gate96
from src.kernels import packed_bias_attention as pba_mod
from src.kernels.packed_bias_attention import PackedBlockBias
from src.runtime.packed_logits import PackedLogitWriter


def test_gate96_stage_check_cpu(tmp_path: Path) -> None:
    res = gate96.run_stage_check(device_str="cpu", out_dir=tmp_path)
    assert res["passed"] is True
    assert len(res["cases"]) == 4
    assert all(c["passed"] for c in res["cases"])
    assert (tmp_path / "gate96_check_summary.json").is_file()


def test_packed_lse_static_table_reuses_p1_3d_slot_map_and_pins_covalent_band() -> None:
    cfg = gate96.GATE96_PRESETS["unified_20_20_bf16"]
    pbb, vk = gate96._make_synthetic_tiered_bias(4, 77, device=torch.device("cpu"), seed=9642, include_sparse=True)

    # Build a 1-block PackedLogitCache through PackedLogitWriter to exercise the full shipping P1 path.
    writer = PackedLogitWriter(
        num_blocks=1,
        num_heads=4,
        n=77,
        fmt="u2max-3d-tiered",
        device=torch.device("cpu"),
        band_rows=77,
        local_band_tiles=1,
        tier_int4_frac=0.25,
        tier_u2_3d_frac=0.25,
    )
    bias = gate96._unpack_base_ref(pbb.base, None)
    writer.write_band(0, 0, bias, valid_k=vk, backend="torch")
    cache = writer.finish()

    tbl = gate96.PackedLseStaticTable(cfg)
    tbl.populate_from_cache(cache, valid_k=vk)
    assert tbl.lse_l[0].shape == (1, 4, 77, 5)
    # Q-block 1 covers [32..63]; local_band_tiles=1 must pin adjacent blocks 1 ([16..31]) and 4 ([64..76]).
    assert bool(tbl.static_fine_mask[0][:, 1, 1].all().item())
    assert bool(tbl.static_fine_mask[0][:, 1, 4].all().item())

    fi_hi, fc_hi, cm_hi, ff_hi = tbl.routing_for_step(0, None)
    fi_lo, fc_lo, cm_lo, ff_lo = tbl.routing_for_step(0, pbb.sparse_res)
    assert fi_hi.ndim == 4 and fc_hi.ndim == 3 and cm_hi.ndim == 4
    assert ff_lo >= ff_hi
    assert bool((fc_lo >= fc_hi).all().item())


def test_patch_gate96_unified_hooks_writer_and_packed_bias_attention() -> None:
    cfg = gate96.GATE96_PRESETS["unified_20_20_fp32"]
    tel = gate96.new_gate96_telemetry()
    gen = torch.Generator().manual_seed(9655)
    h, n, d = 4, 64, 32
    bias = torch.randn((h, n, n), generator=gen)
    vk = torch.ones((n,), dtype=torch.bool)
    q = torch.randn((2, h, n, d), generator=gen) * 0.3
    k = torch.randn((2, h, n, d), generator=gen) * 0.3
    v = torch.randn((2, h, n, d), generator=gen) * 0.4
    km = vk.unsqueeze(0).expand(2, n)

    with gate96.patch_gate96_unified(cfg, telemetry=tel):
        writer = PackedLogitWriter(
            num_blocks=1,
            num_heads=h,
            n=n,
            fmt="u2max-3d-tiered",
            device=torch.device("cpu"),
            band_rows=n,
            local_band_tiles=1,
            tier_int4_frac=0.25,
            tier_u2_3d_frac=0.25,
        )
        writer.write_band(0, 0, bias, valid_k=vk, backend="torch")
        cache = writer.finish()
        out = pba_mod.packed_bias_attention(
            q, k, v, PackedBlockBias(base=cache.bases[0], sparse_res=None),
            key_mask=km, mask_mode="additive", scale=d**-0.5, backend="torch",
        )
        assert out.shape == q.shape
        assert bool(out.isfinite().all().item())

    assert tel["diff_packed_multipole_calls"] == 1
    assert tel["diff_high_noise_calls"] == 1
    assert tel["diff_low_noise_calls"] == 0
    assert tel["lse_l_gpu_gib"] > 0.0


def test_min_fine_blocks_and_isolation_presets_handle_small_n() -> None:
    pbb, vk = gate96._make_synthetic_tiered_bias(4, 77, device=torch.device("cpu"), seed=9688, include_sparse=False)
    writer = PackedLogitWriter(
        num_blocks=1, num_heads=4, n=77, fmt="u2max-3d-tiered",
        device=torch.device("cpu"), band_rows=77, local_band_tiles=1,
        tier_int4_frac=0.25, tier_u2_3d_frac=0.75,
    )
    writer.write_band(0, 0, gate96._unpack_base_ref(pbb.base, None), valid_k=vk, backend="torch")
    cache = writer.finish()

    # min_fine_blocks=48 exceeds nt=5 on N=77: must saturate cleanly to 100% fine with zero crash.
    cfg_mink = gate96.GATE96_PRESETS["unified_mink24_full3d_bf16"]
    tbl = gate96.PackedLseStaticTable(cfg_mink)
    tbl.populate_from_cache(cache, valid_k=vk)
    assert tbl.static_fine_frac[0] == 1.0
    assert int(tbl.static_cold_mask[0].sum().item()) == 0

    # Trunk-only isolation preset must leave packed_bias_attention unhooked.
    tel_tri = gate96.new_gate96_telemetry()
    orig_pba = pba_mod.packed_bias_attention
    with gate96.patch_gate96_unified(gate96.GATE96_PRESETS["diag_tri_only_full3d_bf16"], telemetry=tel_tri):
        assert pba_mod.packed_bias_attention is orig_pba


def test_stage_multi_root_folds_places_cells_directly_under_stage_root(tmp_path: Path) -> None:
    from benchmarks.run.resfold_benchmark import CaseSpec

    r1 = tmp_path / "r1"
    ctrl = tmp_path / "ctrl"
    (ctrl / "boltz2" / "control_bf16" / "4k_10fd" / "seed-1").mkdir(parents=True)
    (r1 / "boltz2" / "g96_unified_20_20_full3d_bf16" / "4k_10fd" / "seed-1").mkdir(parents=True)
    stage = tmp_path / "_score_stage"
    case = CaseSpec(
        name="4k_10fd", pdb_id="10fd", tokens=3802, case_dir=tmp_path,
        fold_input=None, reference_cif=None, af3_batch=None, boltz2_batch=None, openfold3_batch=None,
    )
    gate96._stage_multi_root_folds(
        folds_roots=[r1],
        ctrl_folds_dir=ctrl,
        stage_root=stage,
        models=["boltz2"],
        dir_arms=["control_bf16", "g96_unified_20_20_full3d_bf16"],
        cases=[case],
        seeds=[1],
    )
    assert (stage / "boltz2" / "control_bf16" / "4k_10fd" / "seed-1").is_dir()
    assert (stage / "boltz2" / "g96_unified_20_20_full3d_bf16" / "4k_10fd" / "seed-1").is_dir()
