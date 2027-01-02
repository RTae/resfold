"""CPU unit tests for ``benchmarks/accuracy/virtualfold_layer_symmetry_probe.py``."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.accuracy import virtualfold_layer_symmetry_probe as probe
from benchmarks.run import resfold_e2e as e2e_driver
from src.models.af3 import OfficialAF3Config
from src.models.af3 import diffusion as af3_dm
from src.models.af3 import evoformer as af3_evo
from src.models.af3 import fast_trunk as af3_fast_trunk
from src.models.af3 import features as af3_features
from src.models.af3 import trunk as af3_trunk
from src.models.af3.model import Model as AF3Model
from src.runtime.block_table import detect_block_table, expand_unit_to_1d, project_1d_to_unit
from src.runtime.host_grid import HostGrid, active_pinned_bytes
from src.runtime.pair_stream import PairStream
from src.stacks import gpu as trunk_gpu
from src.stacks import host as trunk_host
from tests.ports.models.test_virtualfold_models import _af3_symmetric_batch


def _make_layout(
    m_copies: int,
    unit_len: int,
    *,
    heteromer: bool = False,
    pad_tokens: int = 0,
    interleaved: bool = False,
):
    """Build a synthetic ``BlockTableLayout`` for ``M`` copies of length ``L``."""
    n_valid = m_copies * unit_len
    n_pad = n_valid + pad_tokens
    asym = torch.zeros(n_pad, dtype=torch.long)
    ent = torch.zeros(n_pad, dtype=torch.long)
    sym = torch.zeros(n_pad, dtype=torch.long)
    seq_mask = torch.zeros(n_pad, dtype=torch.bool)
    seq_mask[:n_valid] = True

    if heteromer and interleaved:
        # Interleave entity 1 copies first, then entity 2 copies (like AF3 multi-entity batches).
        la = unit_len // 2
        lb = unit_len - la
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
        chains_per_unit = 2 if heteromer else 1
        la = unit_len // 2 if heteromer else unit_len
        for u in range(m_copies):
            base = u * unit_len
            for r in range(unit_len):
                is_b = heteromer and (r >= la)
                asym[base + r] = u * chains_per_unit + (2 if is_b else 1)
                ent[base + r] = 2 if is_b else 1
                sym[base + r] = u + 1

    return detect_block_table(asym, ent, sym, valid_mask=seq_mask, device="cpu", use_cyclic_relsym=True)


def _build_exact_circulant_pair(
    layout,
    channels: int,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    pad_noise: float = 5.0,
) -> torch.Tensor:
    """Build ``[N_pad, N_pad, C]`` that is exact block-circulant on valid tokens plus padded junk."""
    gen = torch.Generator().manual_seed(seed)
    m, unit_len, n_pad = layout.m, layout.unit_len, layout.n_pad
    orbits = [torch.randn((unit_len, unit_len, channels), generator=gen, dtype=torch.float32) for _ in range(m)]
    grid = torch.randn((n_pad, n_pad, channels), generator=gen, dtype=torch.float32) * pad_noise
    u_idx = layout.unit_idx.long()
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            grid[u_idx[u][:, None], u_idx[v][None, :]] = orbits[h]
    return grid.to(dtype=dtype).contiguous()


# ------------------------------------------------------------------ Core Metric Unit Tests


@pytest.mark.parametrize(
    ("m_copies", "unit_len", "heteromer", "interleaved"),
    [
        (2, 6, True, False),
        (2, 6, True, True),
        (4, 4, False, False),
        (4, 6, True, True),
    ],
)
def test_exact_circulant_metrics_m2_and_m4_dense_channels_first_and_host_grid(
    m_copies: int,
    unit_len: int,
    heteromer: bool,
    interleaved: bool,
):
    layout = _make_layout(m_copies, unit_len, heteromer=heteromer, pad_tokens=3, interleaved=interleaved)
    assert layout.is_virtual
    assert layout.m == m_copies
    assert layout.unit_len == unit_len

    pair = _build_exact_circulant_pair(layout, channels=16, seed=11)
    m_dense = probe.compute_pair_symmetry_metrics(pair, layout)
    assert m_dense["diag_rel_rmse"] == 0.0
    assert m_dense["diag_max_abs"] == 0.0
    assert m_dense["orbit_rel_rmse"] == 0.0
    assert m_dense["orbit_max_abs"] == 0.0
    assert m_dense["offdiag_rel_rmse"] == 0.0
    assert m_dense["offdiag_max_abs"] == 0.0
    assert m_dense["exact_match_frac"] == 1.0
    assert m_dense["bit_match_frac"] == 1.0
    assert m_dense["diag_exact_match_frac"] == 1.0
    assert m_dense["diag_bit_match_frac"] == 1.0
    assert m_dense["ref_rms"] > 0.5
    assert m_dense["rows_evaluated"] == unit_len
    assert m_dense["exact_full_grid"] is True

    # Channels-first [16, N, N] (Diffusion bias L layout) matches identically.
    bias_l = pair.permute(2, 0, 1).contiguous()
    m_cf = probe.compute_pair_symmetry_metrics(bias_l, layout, channels_first=True)
    assert m_cf["diag_rel_rmse"] == 0.0
    assert m_cf["orbit_rel_rmse"] == 0.0
    assert m_cf["orbit_max_abs"] == 0.0
    assert m_cf["exact_match_frac"] == 1.0
    assert m_cf["bit_match_frac"] == 1.0
    assert m_cf["ref_rms"] == pytest.approx(m_dense["ref_rms"], rel=1e-6)

    # HostGrid (rows and tiles layouts) matches dense identically without GPU allocation.
    for grid_layout in ("rows", "tiles"):
        tile = 4 if grid_layout == "tiles" else 64
        with HostGrid(layout.n_pad, 16, torch.float32, layout=grid_layout, tile=tile, pin=False) as hgrid:
            hgrid.copy_from_dense(pair)
            m_host = probe.compute_pair_symmetry_metrics(hgrid, layout, chunk_rows=2)
            assert m_host["diag_rel_rmse"] == 0.0
            assert m_host["orbit_rel_rmse"] == 0.0
            assert m_host["orbit_max_abs"] == 0.0
            assert m_host["exact_match_frac"] == 1.0
            assert m_host["bit_match_frac"] == 1.0
            assert m_host["ref_rms"] == pytest.approx(m_dense["ref_rms"], rel=1e-6)
    assert active_pinned_bytes() == 0


def test_asymmetric_perturbation_detected_diag_offdiag_and_tolerance():
    layout = _make_layout(m_copies=4, unit_len=5, heteromer=False, pad_tokens=2)
    base = _build_exact_circulant_pair(layout, channels=8, seed=23)
    u_idx = layout.unit_idx.long()

    # 1. Off-diagonal-only perturbation on Block(2, 1): diag remains exact 0.0, orbit/offdiag spikes.
    pert_off = base.clone()
    pert_off[u_idx[2][:, None], u_idx[1][None, :]] += 2.0
    m_off = probe.compute_pair_symmetry_metrics(pert_off, layout, exact_tol=1e-3)
    assert m_off["diag_rel_rmse"] == 0.0
    assert m_off["diag_max_abs"] == 0.0
    assert m_off["diag_bit_match_frac"] == 1.0
    assert m_off["orbit_rel_rmse"] > 0.25
    assert m_off["offdiag_rel_rmse"] > 0.30
    assert m_off["orbit_max_abs"] == pytest.approx(2.0, abs=1e-5)
    assert m_off["offdiag_max_abs"] == pytest.approx(2.0, abs=1e-5)
    # 1 out of M^2 - M = 12 non-Row-0 blocks perturbed -> exact 11/12 match fraction.
    assert m_off["exact_match_frac"] == pytest.approx(11.0 / 12.0, abs=1e-6)
    assert m_off["bit_match_frac"] == pytest.approx(11.0 / 12.0, abs=1e-6)

    # 2. Diagonal-only perturbation on Block(3, 3): offdiag remains exact 0.0, diag spikes.
    pert_diag = base.clone()
    pert_diag[u_idx[3][:, None], u_idx[3][None, :]] -= 1.5
    m_diag = probe.compute_pair_symmetry_metrics(pert_diag, layout, exact_tol=1e-3)
    assert m_diag["diag_rel_rmse"] > 0.50
    assert m_diag["diag_max_abs"] == pytest.approx(1.5, abs=1e-5)
    assert m_diag["offdiag_rel_rmse"] == 0.0
    assert m_diag["offdiag_max_abs"] == 0.0
    assert m_diag["orbit_rel_rmse"] > 0.20
    assert m_diag["diag_bit_match_frac"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert m_diag["exact_match_frac"] == pytest.approx(11.0 / 12.0, abs=1e-6)

    # 3. Sub-tolerance perturbation (5e-4 <= 1e-3): exact_match_frac == 1.0, bit_match_frac < 1.0.
    pert_tiny = base.clone()
    pert_tiny[u_idx[1][:, None], u_idx[2][None, :]] += 5e-4
    m_tiny = probe.compute_pair_symmetry_metrics(pert_tiny, layout, exact_tol=1e-3)
    assert m_tiny["orbit_rel_rmse"] > 0.0
    assert m_tiny["orbit_max_abs"] == pytest.approx(5e-4, abs=1e-6)
    assert m_tiny["exact_match_frac"] == 1.0
    assert m_tiny["bit_match_frac"] == pytest.approx(11.0 / 12.0, abs=1e-6)

    # 4. HostGrid detects the exact same off-diagonal perturbation as dense tensor.
    with HostGrid(layout.n_pad, 8, torch.float32, layout="rows", pin=False) as hgrid:
        hgrid.copy_from_dense(pert_off)
        m_host_off = probe.compute_pair_symmetry_metrics(hgrid, layout, exact_tol=1e-3)
    for key in ("diag_rel_rmse", "orbit_rel_rmse", "orbit_max_abs", "exact_match_frac", "bit_match_frac"):
        assert m_host_off[key] == pytest.approx(m_off[key], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("m_copies", [2, 4])
def test_synthetic_three_phase_trace_zero_trunk_diff_and_confidence_cliff(m_copies: int, tmp_path: Path):
    """Exact circulant across Trunk (0..47) + Diffusion (0..23), then sharp spike on Confidence."""
    layout = _make_layout(m_copies=m_copies, unit_len=4, heteromer=False, pad_tokens=0)
    u_idx = layout.unit_idx.long()
    gen = torch.Generator().manual_seed(100 + m_copies)

    layers: list[dict] = []
    # Trunk 0..47: exact circulant [N, N, 16]
    for blk in range(48):
        z = _build_exact_circulant_pair(layout, channels=16, seed=1000 + blk)
        layers.append({"phase": "trunk", "layer_idx": blk, **probe.compute_pair_symmetry_metrics(z, layout)})

    # Diffusion L 0..23: exact circulant [16, N, N]
    for dl in range(24):
        bias_l = _build_exact_circulant_pair(layout, channels=16, seed=2000 + dl).permute(2, 0, 1).contiguous()
        layers.append({
            "phase": "diffusion",
            "layer_idx": dl,
            **probe.compute_pair_symmetry_metrics(bias_l, layout, channels_first=True),
        })

    # Confidence t=0 entry (conf_init) + blocks 0..3: symmetry broken by asymmetric 3D DistEmbed(x_0)
    z_conf = _build_exact_circulant_pair(layout, channels=16, seed=3000)
    for u in range(m_copies):
        for v in range(m_copies):
            z_conf[u_idx[u][:, None], u_idx[v][None, :]] += torch.randn(
                (layout.unit_len, layout.unit_len, 16), generator=gen,
            ) * 1.2
    layers.append({"phase": "conf_init", "layer_idx": 0, **probe.compute_pair_symmetry_metrics(z_conf, layout)})
    for cl in range(4):
        z_conf = z_conf + torch.randn_like(z_conf) * 0.25
        layers.append({"phase": "confidence", "layer_idx": cl, **probe.compute_pair_symmetry_metrics(z_conf, layout)})

    for step, row in enumerate(layers):
        row["global_step"] = step

    summary = probe._summarize_layers(layers)
    assert len(layers) == 77
    assert summary["n_trunk_layers"] == 48
    assert summary["n_diffusion_layers"] == 24
    assert summary["n_conf_init"] == 1
    assert summary["n_confidence_layers"] == 4
    assert summary["trunk_max_diag_rel_rmse"] == 0.0
    assert summary["trunk_max_orbit_rel_rmse"] == 0.0
    assert summary["diffusion_max_diag_rel_rmse"] == 0.0
    assert summary["diffusion_max_orbit_rel_rmse"] == 0.0
    assert summary["trunk_diff_max_orbit_rel_rmse"] == 0.0
    assert summary["trunk_min_exact_match_frac"] == 1.0
    assert summary["diffusion_min_exact_match_frac"] == 1.0
    assert summary["conf_init_orbit_rel_rmse"] > 0.5
    assert summary["confidence_max_orbit_rel_rmse"] > 0.5
    assert summary["confidence_min_exact_match_frac"] < 0.05

    # Verify JSON and CSV serialization round-trip with full provenance.
    rows = probe._make_provenance_rows(
        layers,
        commit="abc1234",
        gpu_name="cpu",
        case_name=f"synth_m{m_copies}",
        layout=layout,
        mode="cyclic_relpos",
        execution="gpu",
        recycles=10,
        steps=200,
        samples=1,
        seed=1,
    )
    out_json = tmp_path / f"probe_m{m_copies}.json"
    out_csv = tmp_path / f"probe_m{m_copies}.csv"
    doc = {
        "probe": "virtualfold_layer_symmetry_probe",
        "commit": "abc1234",
        "gpu_name": "cpu",
        "runs": [{"case": f"synth_m{m_copies}", "mode": "cyclic_relpos", "summary": summary, "layers": layers}],
        "rows": rows,
    }
    probe._write_json_atomic(out_json, doc)
    probe._write_csv_atomic(out_csv, rows)

    loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded_json["commit"] == "abc1234"
    assert len(loaded_json["rows"]) == 77
    assert loaded_json["runs"][0]["summary"]["trunk_diff_max_orbit_rel_rmse"] == 0.0

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(probe.CSV_COLUMNS)
        csv_rows = list(reader)
    assert len(csv_rows) == 77
    assert csv_rows[0]["phase"] == "trunk"
    assert int(csv_rows[0]["layer_idx"]) == 0
    assert int(csv_rows[0]["global_step"]) == 0
    assert float(csv_rows[0]["orbit_rel_rmse"]) == 0.0
    assert float(csv_rows[0]["exact_match_frac"]) == 1.0
    assert csv_rows[48]["phase"] == "diffusion"
    assert int(csv_rows[48]["layer_idx"]) == 0
    assert int(csv_rows[48]["global_step"]) == 48
    assert float(csv_rows[71]["orbit_rel_rmse"]) == 0.0
    assert csv_rows[72]["phase"] == "conf_init"
    assert float(csv_rows[72]["orbit_rel_rmse"]) > 0.5
    assert csv_rows[76]["phase"] == "confidence"
    assert int(csv_rows[76]["layer_idx"]) == 3
    assert int(csv_rows[76]["global_step"]) == 76
    assert int(csv_rows[0]["m_copies"]) == m_copies
    assert int(csv_rows[0]["unit_len"]) == 4
    assert csv_rows[0]["mode"] == "cyclic_relpos"


# ------------------------------------------------------------------ Cyclic RelPos Patch & Validation Tests


@pytest.mark.parametrize("m_copies", [2, 4])
def test_cyclic_relpos_patch_restores_exact_circulant_symmetry_and_cleans_up(m_copies: int):
    batch = _af3_symmetric_batch(unit_len=4, m_copies=m_copies, distinct_sym_ids=True, pad_tokens=2, seed=5)
    layout = detect_block_table(
        batch["asym_id"], batch["entity_id"], batch["sym_id"], valid_mask=batch["seq_mask"], use_cyclic_relsym=True,
    )
    assert layout.m == m_copies

    orig_fn = af3_features.create_relative_encoding
    raw_rel = af3_features.create_relative_encoding(batch)
    m_raw = probe.compute_pair_symmetry_metrics(raw_rel, layout)
    assert m_raw["diag_rel_rmse"] == 0.0
    assert m_raw["orbit_rel_rmse"] > 0.0  # rel_chain sign asymmetry in unmodified AF3

    patches = probe.build_cyclic_relpos_patches(layout)
    with probe._patched_attrs(patches):
        assert af3_features.create_relative_encoding is af3_evo.create_relative_encoding
        assert af3_features.create_relative_encoding is af3_dm.create_relative_encoding
        cyc_rel = af3_features.create_relative_encoding(batch)
        m_cyc = probe.compute_pair_symmetry_metrics(cyc_rel, layout)
        assert m_cyc["diag_rel_rmse"] == 0.0
        assert m_cyc["orbit_rel_rmse"] == 0.0
        assert m_cyc["orbit_max_abs"] == 0.0
        assert m_cyc["bit_match_frac"] == 1.0
        # Verify row-sliced invocation matches full call identically.
        row_slice = af3_dm.create_relative_encoding(batch, rows=slice(2, 6))
        assert torch.equal(row_slice, cyc_rel[2:6])

    # Patched functions restored cleanly on exit.
    assert af3_features.create_relative_encoding is orig_fn
    assert af3_evo.create_relative_encoding is orig_fn
    assert af3_dm.create_relative_encoding is orig_fn


def test_validation_and_row_sampling_and_cli_defaults():
    # M = 1 layout rejected clearly.
    asym = torch.ones(6, dtype=torch.long)
    ent = torch.ones(6, dtype=torch.long)
    sym = torch.ones(6, dtype=torch.long)
    lay_m1 = detect_block_table(asym, ent, sym)
    assert not lay_m1.is_virtual
    with pytest.raises(ValueError, match="M >= 2"):
        probe.compute_pair_symmetry_metrics(torch.zeros(6, 6, 4), lay_m1)

    # Stratified row sampling records exact_full_grid=False and rows_evaluated == max_rows.
    layout = _make_layout(m_copies=2, unit_len=10)
    pair = _build_exact_circulant_pair(layout, channels=4, seed=7)
    m_sub = probe.compute_pair_symmetry_metrics(pair, layout, max_rows=4)
    assert m_sub["exact_full_grid"] is False
    assert m_sub["rows_evaluated"] == 4
    assert m_sub["orbit_rel_rmse"] == 0.0

    # CLI defaults and auto execution policy for 4k vs 8k on CUDA.
    args = probe.build_parser().parse_args([])
    assert args.mode == "both"
    assert args.recycles == 10
    assert args.steps == 200
    assert args.samples == 1
    assert args.cases == "4k_10fd"
    assert probe._resolve_modes("both") == ["raw", "cyclic_relpos"]
    assert probe._resolve_execution("auto", 4096, torch.device("cuda:0")) == "gpu"
    assert probe._resolve_execution("auto", 8256, torch.device("cuda:0")) == "stream"
    assert probe._resolve_execution("auto", 8256, torch.device("cpu")) == "gpu"


# ------------------------------------------------------------------ End-to-End AF3 Model Probe Tests


def test_end_to_end_af3_probe_exact_circulant_and_raw_modes(random_af3_params, monkeypatch):
    """Run the real AF3 probe hooks across all 48 Trunk + 24 Diffusion + conf_init + 4 Confidence layers."""
    batch = _af3_symmetric_batch(unit_len=4, m_copies=2, distinct_sym_ids=True, seed=19)
    config = OfficialAF3Config(num_msa=4)
    layout = detect_block_table(
        batch["asym_id"], batch["entity_id"], batch["sym_id"], valid_mask=batch["seq_mask"], use_cyclic_relsym=True,
    )

    # 1. Exact-circulant end-to-end check:
    #    - Project target_feat onto unit once so the only asymmetry in Trunk/Diff is raw RelPos sign.
    #    - Run the real diffusion sampler (exercising diffusion_static hook & denoiser), then rescale
    #      the untrained random-weight ~2000 A output positions into physical ~12 A protein scale so
    #      ConfidenceHead's DistEmbed(x_0) (3.25..50.75 A bins) does not saturate in the top bin.
    orig_create_tf = AF3Model.create_target_feat
    orig_sample_diff = AF3Model.sample_diffusion

    def _sym_target_feat(self, b, gathers=None):
        tf = orig_create_tf(self, b, gathers=gathers)
        return expand_unit_to_1d(project_1d_to_unit(tf, layout), layout)

    def _physical_scale_sample_diffusion(self, b, embeddings, **kwargs):
        out = orig_sample_diff(self, b, embeddings, **kwargs)
        pos = out["atom_positions"]
        rms = pos.float().square().mean().sqrt().clamp_min(1.0)
        return {**out, "atom_positions": pos * (12.0 / rms)}

    monkeypatch.setattr(AF3Model, "create_target_feat", _sym_target_feat)
    monkeypatch.setattr(AF3Model, "sample_diffusion", _physical_scale_sample_diffusion)

    # Use recycles=1 (2 trunk passes) to verify intermediate recycles do not duplicate layer rows.
    res_raw = probe.probe_af3_case_mode(
        random_af3_params,
        config,
        batch,
        case_name="synth_m2",
        mode="raw",
        recycles=1,
        steps=2,
        samples=1,
        seed=7,
        backend="torch",
        dtype=torch.float32,
        diffusion_cache_dtype=torch.float32,
        execution="gpu",
        band_rows=4,
        trimul_band=4,
        device="cpu",
    )
    res_cyc = probe.probe_af3_case_mode(
        random_af3_params,
        config,
        batch,
        case_name="synth_m2",
        mode="cyclic_relpos",
        recycles=1,
        steps=2,
        samples=1,
        seed=7,
        backend="torch",
        dtype=torch.float32,
        diffusion_cache_dtype=torch.float32,
        execution="gpu",
        band_rows=4,
        trimul_band=4,
        device="cpu",
    )

    for res in (res_raw, res_cyc):
        assert res["status"] == "ok"
        assert res["coords_finite"] is True
        assert res["active_pinned_bytes_after"] == 0
        assert res["diagnostics"]["diffusion_static_calls"] == 1
        assert len(res["layers"]) == 77
        assert [row["global_step"] for row in res["layers"]] == list(range(77))
        assert res["summary"]["n_trunk_layers"] == 48
        assert res["summary"]["n_diffusion_layers"] == 24
        assert res["summary"]["n_conf_init"] == 1
        assert res["summary"]["n_confidence_layers"] == 4

    # Under cyclic_relpos, all 72 Trunk+Diffusion layers are exact circulant (< 1e-5 FP32 rounding),
    # followed by a sharp t=0 symmetry-breaking cliff at conf_init and Confidence blocks 0..3.
    assert res_cyc["summary"]["trunk_max_diag_rel_rmse"] < 1e-5
    assert res_cyc["summary"]["trunk_max_orbit_rel_rmse"] < 1e-5
    assert res_cyc["summary"]["diffusion_max_orbit_rel_rmse"] < 1e-5
    assert res_cyc["summary"]["trunk_min_exact_match_frac"] == 1.0
    assert res_cyc["summary"]["diffusion_min_exact_match_frac"] == 1.0
    assert res_cyc["summary"]["conf_init_orbit_rel_rmse"] > 1e-2
    assert res_cyc["summary"]["confidence_max_orbit_rel_rmse"] > 1e-2
    assert (
        res_cyc["summary"]["conf_init_orbit_rel_rmse"]
        > 1000.0 * max(res_cyc["summary"]["trunk_diff_max_orbit_rel_rmse"], 1e-9)
    )

    # Raw AF3 has nonzero off-diagonal rel_chain sign discrepancy in Trunk & Diffusion.
    assert res_raw["summary"]["trunk_max_orbit_rel_rmse"] > res_cyc["summary"]["trunk_max_orbit_rel_rmse"] + 1e-2
    assert res_raw["summary"]["diffusion_max_orbit_rel_rmse"] > res_cyc["summary"]["diffusion_max_orbit_rel_rmse"] + 1e-2

    # 2. Stream execution path (HostGrid + PairStream + HostStack) matches GPU path on CPU.
    res_stream = probe.probe_af3_case_mode(
        random_af3_params,
        config,
        batch,
        case_name="synth_m2",
        mode="cyclic_relpos",
        recycles=1,
        steps=2,
        samples=1,
        seed=7,
        backend="torch",
        dtype=torch.float32,
        diffusion_cache_dtype=torch.float32,
        execution="stream",
        band_rows=4,
        trimul_band=4,
        device="cpu",
    )
    assert res_stream["execution"] == "stream"
    assert res_stream["active_pinned_bytes_after"] == 0
    assert len(res_stream["layers"]) == 77
    assert res_stream["summary"]["trunk_diff_max_orbit_rel_rmse"] < 1e-5
    assert res_stream["summary"]["conf_init_orbit_rel_rmse"] == pytest.approx(
        res_cyc["summary"]["conf_init_orbit_rel_rmse"], rel=1e-4, abs=1e-5,
    )
    assert res_stream["summary"]["confidence_final_orbit_rel_rmse"] == pytest.approx(
        res_cyc["summary"]["confidence_final_orbit_rel_rmse"], rel=1e-4, abs=1e-5,
    )


def test_end_to_end_af3_canonical_dedup_with_perturbed_ref_pos_and_bonds(random_af3_params, monkeypatch):
    """Verify ``canonical_dedup`` eliminates per-copy ``ref_pos`` leakage across all 72 Trunk+Diff layers.

    Uses a real synthetic symmetric AF3 batch with:
      - deliberately perturbed per-copy ``ref_pos`` (unpatched ``create_target_feat`` -> raw RMSE > 0),
      - active symmetric templates, active shuffled MSA across ``recycles=1`` (2 passes),
      - active symmetric intra-copy bonds in ``tokens_to_polymer_ligand_bonds``,
      - distinct ``sym_id`` per copy.
    """
    unit_len, m_copies = 4, 2
    batch = _af3_symmetric_batch(unit_len=unit_len, m_copies=m_copies, distinct_sym_ids=True, pad_tokens=2, seed=29)

    # Perturb ref_pos on copy 1 only so AtomAttentionEncoder(ref_pos) creates inter-copy asymmetry.
    pert_gen = torch.Generator().manual_seed(91)
    ref_pos = batch["ref_pos"].clone()
    ref_mask = batch["ref_mask"]
    noise = torch.randn((unit_len, 24, 3), generator=pert_gen, dtype=ref_pos.dtype) * 1.5
    ref_pos[unit_len : 2 * unit_len] += noise * ref_mask[unit_len : 2 * unit_len, :, None].to(ref_pos.dtype)
    batch["ref_pos"] = ref_pos

    # Add symmetric per-copy intra-copy bonds to confirm contact_matrix preserves exact symmetry.
    batch["tokens_to_polymer_ligand_bonds:gather_idxs"] = torch.tensor(
        [[0, 2], [unit_len + 0, unit_len + 2]], dtype=torch.long,
    )
    batch["tokens_to_polymer_ligand_bonds:gather_mask"] = torch.ones((2, 2), dtype=torch.bool)

    config = OfficialAF3Config(num_msa=4)

    # Rescale untrained random-weight diffusion positions to physical ~12 A protein scale so
    # ConfidenceHead DistEmbed(x_0) registers asymmetric 3D distances instead of top-bin saturation.
    orig_sample_diff = AF3Model.sample_diffusion

    def _physical_scale_sample_diffusion(self, b, embeddings, **kwargs):
        out = orig_sample_diff(self, b, embeddings, **kwargs)
        pos = out["atom_positions"]
        rms = pos.float().square().mean().sqrt().clamp_min(1.0)
        return {**out, "atom_positions": pos * (12.0 / rms)}

    monkeypatch.setattr(AF3Model, "sample_diffusion", _physical_scale_sample_diffusion)

    # 1. Under cyclic_relpos alone (no target_feat canonicalization), perturbed ref_pos leaks symmetry.
    res_cyc = probe.probe_af3_case_mode(
        random_af3_params,
        config,
        batch,
        case_name="synth_pert_m2",
        mode="cyclic_relpos",
        recycles=1,
        steps=2,
        samples=1,
        seed=13,
        backend="torch",
        dtype=torch.float32,
        diffusion_cache_dtype=torch.float32,
        execution="gpu",
        band_rows=4,
        trimul_band=4,
        device="cpu",
    )
    assert res_cyc["diagnostics"]["raw_target_feat_copy_rmse"] > 1e-4
    assert res_cyc["diagnostics"]["target_feat_copy_rmse"] == pytest.approx(
        res_cyc["diagnostics"]["raw_target_feat_copy_rmse"], rel=0.0, abs=0.0,
    )
    assert res_cyc["summary"]["trunk_max_orbit_rel_rmse"] > 1e-3

    # 2. Under canonical_dedup (GPU and stream), target_feat is canonicalized -> exact symmetry through
    #    all 48 Trunk blocks and all 24 Diffusion bias layers, followed by the t=0 Confidence cliff.
    for exec_mode in ("gpu", "stream"):
        res_cd = probe.probe_af3_case_mode(
            random_af3_params,
            config,
            batch,
            case_name="synth_pert_m2",
            mode="canonical_dedup",
            recycles=1,
            steps=2,
            samples=1,
            seed=13,
            backend="torch",
            dtype=torch.float32,
            diffusion_cache_dtype=torch.float32,
            execution=exec_mode,
            band_rows=4,
            trimul_band=4,
            device="cpu",
        )
        assert res_cd["status"] == "ok"
        assert res_cd["coords_finite"] is True
        assert res_cd["active_pinned_bytes_after"] == 0
        assert res_cd["diagnostics"]["raw_target_feat_copy_rmse"] == pytest.approx(
            res_cyc["diagnostics"]["raw_target_feat_copy_rmse"], rel=1e-6, abs=1e-7,
        )
        assert res_cd["diagnostics"]["target_feat_copy_rmse"] == 0.0
        assert res_cd["diagnostics"]["trunk_init"]["orbit_rel_rmse"] <= 1e-5

        trunk_layers = [r for r in res_cd["layers"] if r["phase"] == "trunk"]
        diff_layers = [r for r in res_cd["layers"] if r["phase"] == "diffusion"]
        conf_init_layers = [r for r in res_cd["layers"] if r["phase"] == "conf_init"]
        conf_layers = [r for r in res_cd["layers"] if r["phase"] == "confidence"]

        assert len(trunk_layers) == 48
        assert len(diff_layers) == 24
        assert len(conf_init_layers) == 1
        assert len(conf_layers) == 4

        for row in trunk_layers:
            assert row["orbit_rel_rmse"] <= 1e-5, f"trunk layer {row['layer_idx']} broke symmetry: {row}"
            assert row["diag_rel_rmse"] <= 1e-5
        for row in diff_layers:
            assert row["orbit_rel_rmse"] <= 1e-5, f"diffusion layer {row['layer_idx']} broke symmetry: {row}"
            assert row["diag_rel_rmse"] <= 1e-5

        assert conf_init_layers[0]["orbit_rel_rmse"] > 1e-3
        for row in conf_layers:
            assert row["orbit_rel_rmse"] > 1e-3


# ------------------------------------------------------------------ Mode Parsing, Resume & Job Script Tests


def test_mode_parsing_aliases_csv_and_rejections():
    assert probe.VALID_MODES == ("raw", "cyclic_relpos", "canonical_dedup")
    assert probe._resolve_modes("both") == ["raw", "cyclic_relpos"]
    assert probe._resolve_modes("all") == ["raw", "cyclic_relpos", "canonical_dedup"]
    assert probe._resolve_modes("raw") == ["raw"]
    assert probe._resolve_modes("cyclic_relpos") == ["cyclic_relpos"]
    assert probe._resolve_modes("canonical_dedup") == ["canonical_dedup"]
    assert probe._resolve_modes("raw,canonical_dedup") == ["raw", "canonical_dedup"]
    assert probe._resolve_modes(" canonical_dedup , raw ") == ["canonical_dedup", "raw"]
    assert probe._resolve_modes("raw,cyclic_relpos,canonical_dedup") == ["raw", "cyclic_relpos", "canonical_dedup"]

    ns_default = probe.build_parser().parse_args([])
    assert ns_default.mode == "both"
    assert ns_default.resume is False

    ns_csv = probe.build_parser().parse_args(["--mode", "raw,canonical_dedup", "--resume"])
    assert probe._resolve_modes(ns_csv.mode) == ["raw", "canonical_dedup"]
    assert ns_csv.resume is True

    ns_all = probe.build_parser().parse_args(["--mode", "all"])
    assert probe._resolve_modes(ns_all.mode) == ["raw", "cyclic_relpos", "canonical_dedup"]

    for bad in (
        "",
        "   ",
        ",",
        "raw,",
        ",raw",
        "raw,,canonical_dedup",
        "raw, ,canonical_dedup",
        "bogus",
        "raw,bogus",
        "both,canonical_dedup",
        "raw,raw",
    ):
        with pytest.raises(ValueError):
            probe._resolve_modes(bad)


def _fake_probe_result(
    *,
    case_name: str,
    mode: str,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    dtype_name: str = "float32",
    marker: float = 0.01,
) -> dict:
    layers = [
        {
            "phase": "trunk",
            "layer_idx": 0,
            "global_step": 0,
            "diag_rel_rmse": marker,
            "diag_max_abs": marker,
            "orbit_rel_rmse": marker,
            "orbit_max_abs": marker,
            "offdiag_rel_rmse": marker,
            "offdiag_max_abs": marker,
            "exact_match_frac": 1.0,
            "bit_match_frac": 1.0,
            "diag_exact_match_frac": 1.0,
            "diag_bit_match_frac": 1.0,
            "ref_rms": 1.0,
            "rows_evaluated": 4,
            "exact_full_grid": True,
        },
        {
            "phase": "diffusion",
            "layer_idx": 0,
            "global_step": 1,
            "diag_rel_rmse": marker,
            "diag_max_abs": marker,
            "orbit_rel_rmse": marker,
            "orbit_max_abs": marker,
            "offdiag_rel_rmse": marker,
            "offdiag_max_abs": marker,
            "exact_match_frac": 1.0,
            "bit_match_frac": 1.0,
            "diag_exact_match_frac": 1.0,
            "diag_bit_match_frac": 1.0,
            "ref_rms": 1.0,
            "rows_evaluated": 4,
            "exact_full_grid": True,
        },
        {
            "phase": "conf_init",
            "layer_idx": 0,
            "global_step": 2,
            "diag_rel_rmse": 0.5,
            "diag_max_abs": 0.5,
            "orbit_rel_rmse": 0.5,
            "orbit_max_abs": 0.5,
            "offdiag_rel_rmse": 0.5,
            "offdiag_max_abs": 0.5,
            "exact_match_frac": 0.0,
            "bit_match_frac": 0.0,
            "diag_exact_match_frac": 0.0,
            "diag_bit_match_frac": 0.0,
            "ref_rms": 1.0,
            "rows_evaluated": 4,
            "exact_full_grid": True,
        },
        {
            "phase": "confidence",
            "layer_idx": 0,
            "global_step": 3,
            "diag_rel_rmse": 0.6,
            "diag_max_abs": 0.6,
            "orbit_rel_rmse": 0.6,
            "orbit_max_abs": 0.6,
            "offdiag_rel_rmse": 0.6,
            "offdiag_max_abs": 0.6,
            "exact_match_frac": 0.0,
            "bit_match_frac": 0.0,
            "diag_exact_match_frac": 0.0,
            "diag_bit_match_frac": 0.0,
            "ref_rms": 1.0,
            "rows_evaluated": 4,
            "exact_full_grid": True,
        },
    ]
    rows = [
        {
            "commit": "abc1234",
            "gpu_name": "cpu",
            "case": case_name,
            "m_copies": 2,
            "unit_len": 4,
            "n_valid": 8,
            "n_pad": 8,
            "mode": mode,
            "execution": "gpu",
            "recycles": recycles,
            "steps": steps,
            "samples": samples,
            "seed": seed,
            **layer,
        }
        for layer in layers
    ]
    return {
        "case": case_name,
        "mode": mode,
        "status": "ok",
        "execution": "gpu",
        "backend": "torch",
        "dtype": dtype_name,
        "diffusion_cache_dtype": dtype_name,
        "m_copies": 2,
        "unit_len": 4,
        "n_valid": 8,
        "n_pad": 8,
        "entity_copy_counts": {"1": 2},
        "recycles": recycles,
        "steps": steps,
        "samples": samples,
        "seed": seed,
        "exact_tol": 1e-3,
        "wall_s": 0.1,
        "phase_seconds": {"trunk": 0.05, "diffusion": 0.03, "confidence": 0.02},
        "phase_peak_allocated_gib": {"trunk": None, "diffusion": None, "confidence": None},
        "phase_peak_reserved_gib": {"trunk": None, "diffusion": None, "confidence": None},
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "active_pinned_bytes_after": 0,
        "coords_finite": True,
        "diagnostics": {
            "raw_target_feat_copy_rmse": 0.025,
            "target_feat_copy_rmse": 0.0 if mode == "canonical_dedup" else 0.025,
            "trunk_init": None,
            "diffusion_static_calls": 1,
            "confidence_sample_idx": 0,
        },
        "summary": probe._summarize_layers(layers),
        "layers": layers,
        "rows": rows,
    }


def test_resume_skips_completed_merges_without_duplicates_and_recomputes_mismatches(tmp_path: Path, monkeypatch):
    fake_input = tmp_path / "caseA.pkl.zst"
    fake_input.write_bytes(b"placeholder")
    out_json = tmp_path / "probe.json"
    out_csv = tmp_path / "probe.csv"

    calls: list[tuple[str, str, int, int, int, int, str]] = []
    weight_loads: list[int] = []

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda *_a, **_kw: tmp_path / "weights.pt")

    def _fake_load_params(_ns, _dev, _wpath):
        weight_loads.append(1)
        return object(), object()

    monkeypatch.setattr(e2e_driver, "_load_model_params", _fake_load_params)
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda *_a, **_kw: ({}, 8, "fake"))

    def _fake_probe_case_mode(_params, _cfg, _batch, *, case_name, mode, recycles, steps, samples, seed, dtype, **_kw):
        dt_name = str(dtype).removeprefix("torch.")
        calls.append((case_name, mode, recycles, steps, samples, seed, dt_name))
        return _fake_probe_result(
            case_name=case_name,
            mode=mode,
            recycles=recycles,
            steps=steps,
            samples=samples,
            seed=seed,
            dtype_name=dt_name,
            marker=0.0 if mode == "canonical_dedup" else 0.05 * recycles,
        )

    monkeypatch.setattr(probe, "probe_af3_case_mode", _fake_probe_case_mode)

    def _parse(extra: list[str]):
        return probe.build_parser().parse_args([
            "--input", str(fake_input),
            "--case-name", "4k_10fd",
            "--device", "cpu",
            "--backend", "torch",
            "--dtype", "fp32",
            "--out-json", str(out_json),
            "--out-csv", str(out_csv),
            *extra,
        ])

    # 1. Fresh run for mode=raw.
    probe.run_probe(_parse(["--mode", "raw", "--recycles", "1", "--steps", "2", "--samples", "1", "--seed", "7"]))
    assert calls == [("4k_10fd", "raw", 1, 2, 1, 7, "float32")]
    assert len(weight_loads) == 1
    doc1 = json.loads(out_json.read_text(encoding="utf-8"))
    assert [(r["case"], r["mode"]) for r in doc1["runs"]] == [("4k_10fd", "raw")]
    assert len(doc1["rows"]) == 4

    # 2. Resume with mode=raw,canonical_dedup -> skips raw, runs only canonical_dedup, no duplicate rows.
    calls.clear()
    probe.run_probe(
        _parse(["--mode", "raw,canonical_dedup", "--recycles", "1", "--steps", "2", "--samples", "1", "--seed", "7", "--resume"])
    )
    assert calls == [("4k_10fd", "canonical_dedup", 1, 2, 1, 7, "float32")]
    doc2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert [(r["case"], r["mode"]) for r in doc2["runs"]] == [("4k_10fd", "raw"), ("4k_10fd", "canonical_dedup")]
    assert len(doc2["rows"]) == 8
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 8
    assert [r["mode"] for r in csv_rows] == ["raw"] * 4 + ["canonical_dedup"] * 4

    # 3. Full skip: both modes already completed -> 0 probe calls and 0 weight loads.
    calls.clear()
    prev_loads = len(weight_loads)
    probe.run_probe(
        _parse(["--mode", "raw,canonical_dedup", "--recycles", "1", "--steps", "2", "--samples", "1", "--seed", "7", "--resume"])
    )
    assert calls == []
    assert len(weight_loads) == prev_loads

    # 4. Mismatched settings (recycles=2 vs stored recycles=1) -> recomputes raw and replaces old raw rows
    #    without duplicating rows, while preserving untouched canonical_dedup.
    calls.clear()
    probe.run_probe(
        _parse(["--mode", "raw", "--recycles", "2", "--steps", "2", "--samples", "1", "--seed", "7", "--resume"])
    )
    assert calls == [("4k_10fd", "raw", 2, 2, 1, 7, "float32")]
    doc4 = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(doc4["runs"]) == 2
    by_mode = {r["mode"]: r for r in doc4["runs"]}
    assert by_mode["raw"]["recycles"] == 2
    assert by_mode["canonical_dedup"]["recycles"] == 1
    assert len(doc4["rows"]) == 8
    raw_rows = [r for r in doc4["rows"] if r["mode"] == "raw"]
    assert len(raw_rows) == 4 and all(r["recycles"] == 2 for r in raw_rows)

    # 5. Verify mismatch checks on steps, samples, seed, dtype, boolean-int trap, non-ok status, and row count.
    assert not probe._is_completed_resume_entry(
        doc4["runs"], doc4["rows"],
        case_name="4k_10fd", mode="raw", recycles=2, steps=99, samples=1, seed=7, dtype_name="float32",
    )
    assert not probe._is_completed_resume_entry(
        doc4["runs"], doc4["rows"],
        case_name="4k_10fd", mode="raw", recycles=2, steps=2, samples=2, seed=7, dtype_name="float32",
    )
    assert not probe._is_completed_resume_entry(
        doc4["runs"], doc4["rows"],
        case_name="4k_10fd", mode="raw", recycles=2, steps=2, samples=1, seed=8, dtype_name="float32",
    )
    assert not probe._is_completed_resume_entry(
        doc4["runs"], doc4["rows"],
        case_name="4k_10fd", mode="raw", recycles=2, steps=2, samples=1, seed=7, dtype_name="bfloat16",
    )
    bool_run = [{**by_mode["canonical_dedup"], "samples": True}]
    assert not probe._is_completed_resume_entry(
        bool_run, doc4["rows"],
        case_name="4k_10fd", mode="canonical_dedup", recycles=1, steps=2, samples=1, seed=7, dtype_name="float32",
    )
    oom_run = [{"case": "4k_10fd", "mode": "raw", "status": "oom", "recycles": 2, "steps": 2, "samples": 1, "seed": 7}]
    assert not probe._is_completed_resume_entry(
        oom_run, doc4["rows"],
        case_name="4k_10fd", mode="raw", recycles=2, steps=2, samples=1, seed=7, dtype_name="float32",
    )
    # Missing/truncated rows for an otherwise matching ok run must NOT skip.
    assert not probe._is_completed_resume_entry(
        doc4["runs"], doc4["rows"][:-1],
        case_name="4k_10fd", mode="raw", recycles=2, steps=2, samples=1, seed=7, dtype_name="float32",
    )

    # 6. Without --resume, existing file is overwritten cleanly rather than skipped.
    calls.clear()
    probe.run_probe(_parse(["--mode", "raw", "--recycles", "2", "--steps", "2", "--samples", "1", "--seed", "7"]))
    assert calls == [("4k_10fd", "raw", 2, 2, 1, 7, "float32")]
    doc6 = json.loads(out_json.read_text(encoding="utf-8"))
    assert [(r["case"], r["mode"]) for r in doc6["runs"]] == [("4k_10fd", "raw")]
    assert len(doc6["rows"]) == 4


def test_job_script_dry_run_mode_plus_csv_and_resume(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "benchmarks" / "cluster" / "virtualfold_layer_symmetry_probe_job.sh"
    assert script.is_file()

    def _clean_env(extra: dict[str, str]) -> dict[str, str]:
        strip_prefixes = (
            "SLURM_", "SF_", "STAGE", "CASES", "EXTRA_PREPARED_DIRS", "MODE", "RESUME",
            "RECYCLES", "STEPS", "SAMPLES", "SEED", "BACKEND", "DTYPE",
            "DIFFUSION_CACHE_DTYPE", "EXECUTION", "BAND_ROWS", "TRIMUL_BAND",
            "MAX_ROWS", "EXACT_TOL", "CUDA_GRAPH", "WEIGHTS", "PY", "OUT_DIR",
            "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME",
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith(strip_prefixes)}
        env["SF_REPO"] = str(repo_root)
        env["SF_DATA"] = str(tmp_path / "sf_data")
        env["PY"] = sys.executable
        env.update(extra)
        return env

    # 1. MODE=raw+canonical_dedup with RESUME=1 converts '+' to ',' and forwards --resume.
    out_dir1 = tmp_path / "dry_run_resume"
    proc1 = subprocess.run(
        ["bash", str(script)],
        env=_clean_env({
            "STAGE": "check",
            "MODE": "raw+canonical_dedup",
            "RESUME": "1",
            "OUT_DIR": str(out_dir1),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, f"stdout:\n{proc1.stdout}\nstderr:\n{proc1.stderr}"
    assert "MODE: raw,canonical_dedup  RESUME: 1" in proc1.stdout
    assert "CHECK_PARSED_MODES=raw,canonical_dedup" in proc1.stdout
    assert "CHECK_PARSED_RESUME=1" in proc1.stdout
    assert "== done virtualfold_layer_symmetry_probe: dry-run check exit 0" in proc1.stdout
    assert out_dir1.is_dir()

    # 2. MODE=all with RESUME=0.
    out_dir2 = tmp_path / "dry_run_all"
    proc2 = subprocess.run(
        ["bash", str(script)],
        env=_clean_env({
            "STAGE": "check",
            "MODE": "all",
            "RESUME": "0",
            "OUT_DIR": str(out_dir2),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}"
    assert "CHECK_PARSED_MODES=raw,cyclic_relpos,canonical_dedup" in proc2.stdout
    assert "CHECK_PARSED_RESUME=0" in proc2.stdout

    # 3. Invalid MODE token rejected loudly in STAGE=check.
    proc_bad_mode = subprocess.run(
        ["bash", str(script)],
        env=_clean_env({
            "STAGE": "check",
            "MODE": "raw+bogus",
            "RESUME": "1",
            "OUT_DIR": str(tmp_path / "dry_run_bad_mode"),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_mode.returncode != 0
    assert "unknown mode token" in proc_bad_mode.stderr

    # 4. Invalid RESUME rejected loudly with exit 2.
    proc_bad_resume = subprocess.run(
        ["bash", str(script)],
        env=_clean_env({
            "STAGE": "check",
            "MODE": "raw+canonical_dedup",
            "RESUME": "2",
            "OUT_DIR": str(tmp_path / "dry_run_bad_resume"),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_resume.returncode == 2
    assert "invalid RESUME" in proc_bad_resume.stderr


# ------------------------------------------------------------------ Heatmap Export & Trunk-Only Tests


def _make_directed_heteromer_a4_b4(
    *,
    la: int = 6,
    lb: int = 10,
    m_copies: int = 4,
    pad_tokens: int = 3,
    channels: int = 12,
    seed: int = 41,
):
    """Build an interleaved 2-entity cyclic heteromer (A4 B4) with strong directed asymmetry Z[i,j] != Z[j,i]."""
    unit_len = la + lb
    n_valid = m_copies * unit_len
    n_pad = n_valid + pad_tokens

    asym = torch.zeros(n_pad, dtype=torch.long)
    ent = torch.zeros(n_pad, dtype=torch.long)
    sym = torch.zeros(n_pad, dtype=torch.long)
    seq_mask = torch.zeros(n_pad, dtype=torch.bool)
    seq_mask[:n_valid] = True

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

    layout = detect_block_table(asym, ent, sym, valid_mask=seq_mask, device="cpu", use_cyclic_relsym=True)
    assert layout.is_virtual
    assert layout.m == m_copies
    assert layout.unit_len == unit_len

    gen = torch.Generator().manual_seed(seed)
    ramp = torch.linspace(-1.5, 1.5, steps=unit_len, dtype=torch.float32)
    directed_mat = (ramp[:, None] - 0.35 * ramp[None, :]) + 0.6 * torch.sin(
        ramp[:, None] * 1.3 + 0.8 * ramp[None, :]
    )
    pc_dir = torch.randn((channels,), generator=gen, dtype=torch.float32)
    pc_dir = pc_dir / pc_dir.norm()

    orbits = []
    for h in range(m_copies):
        base = torch.randn((unit_len, unit_len, channels), generator=gen, dtype=torch.float32) * 0.25
        # Strong directed cyclic signal: orbit h depends on directed (v - u) mod M and (i - j), never symmetric.
        orbit_weight = float(h + 1) * 1.25
        base = base + (orbit_weight * directed_mat[:, :, None] + float(h - 1.5) * 0.9) * pc_dir[None, None, :]
        orbits.append(base)

    grid = torch.randn((n_pad, n_pad, channels), generator=gen, dtype=torch.float32) * 4.0
    u_idx = layout.unit_idx.long()
    for u in range(m_copies):
        for v in range(m_copies):
            h = (v - u) % m_copies
            grid[u_idx[u][:, None], u_idx[v][None, :]] = orbits[h]

    # Verify raw tensor is truly directed / non-symmetric on valid tokens.
    z_val = grid[:n_valid, :n_valid]
    assert float((z_val - z_val.transpose(0, 1)).norm().item() / z_val.norm().item()) > 0.25
    return layout, asym, ent, sym, seq_mask, grid.contiguous()


def test_extract_pair_heatmap_artifact_directed_heteromer_backends_perturbation_and_npz_schema(tmp_path: Path):
    layout, asym, ent, _sym, seq_mask, pair = _make_directed_heteromer_a4_b4(
        la=6, lb=10, m_copies=4, pad_tokens=3, channels=12, seed=41,
    )
    common_kw = dict(
        entity_id=ent,
        asym_id=asym,
        valid_mask=seq_mask,
        heatmap_grid_bins=32,
        chunk_rows=5,
        case="4k_test",
        pdb_id="TEST",
        mode="canonical_dedup",
        phase="trunk",
        layer_idx=47,
        recycles=10,
        seed=1,
        commit="deadbee",
        gpu_name="cpu",
    )

    art_tensor = probe.extract_pair_heatmap_artifact(pair, layout, **common_kw)

    with HostGrid(layout.n_pad, 12, torch.float32, layout="rows", pin=False) as hgrid_rows:
        hgrid_rows.copy_from_dense(pair)
        art_rows = probe.extract_pair_heatmap_artifact(hgrid_rows, layout, **common_kw)
        pstream = PairStream(hgrid_rows, torch.device("cpu"), band_rows=8)
        art_stream = probe.extract_pair_heatmap_artifact(pstream, layout, **common_kw)

    with HostGrid(layout.n_pad, 12, torch.float32, layout="tiles", tile=8, pin=False) as hgrid_tiles:
        hgrid_tiles.copy_from_dense(pair)
        art_tiles = probe.extract_pair_heatmap_artifact(hgrid_tiles, layout, **common_kw)

    assert active_pinned_bytes() == 0

    # Exact numeric/byte agreement across torch.Tensor, HostGrid(rows), BandStream, and HostGrid(tiles).
    array_keys = (
        "flat_pc1",
        "permuted_pc1",
        "flat_l2",
        "permuted_l2",
        "cyclic_block_rel_rmse",
        "cyclic_block_max_abs",
        "flat_pixel_boundaries",
        "entity_token_boundaries",
    )
    for other in (art_rows, art_stream, art_tiles):
        for key in array_keys:
            assert np.array_equal(art_tensor[key], other[key]), f"backend mismatch on {key}"
        for mkey in (
            "pc1_explained_var_ratio",
            "pc1_asymmetry_ratio",
            "orbit_rel_rmse",
            "non_row0_max_rel_rmse",
            "non_row0_mean_rel_rmse",
            "bins_per_unit",
            "grid_size",
            "flat_run_entity_ids",
            "flat_run_chain_counts",
            "flat_run_token_counts",
        ):
            assert art_tensor["metadata"][mkey] == other["metadata"][mkey]

    # Exact cyclic input properties.
    meta = art_tensor["metadata"]
    assert meta["bins_per_unit"] == 8
    assert meta["grid_size"] == 32
    assert art_tensor["cyclic_block_rel_rmse"].shape == (4, 4)
    assert art_tensor["cyclic_block_rel_rmse"].dtype == np.float64
    assert art_tensor["cyclic_block_max_abs"].shape == (4, 4)
    assert art_tensor["cyclic_block_max_abs"].dtype == np.float64
    assert np.all(art_tensor["cyclic_block_rel_rmse"] == 0.0)
    assert np.all(art_tensor["cyclic_block_max_abs"] == 0.0)
    assert meta["orbit_rel_rmse"] == 0.0
    assert meta["non_row0_max_rel_rmse"] == 0.0
    assert meta["non_row0_mean_rel_rmse"] == 0.0

    # Exact block-circulant equality in permuted_pc1.
    b = meta["bins_per_unit"]
    perm_pc1 = art_tensor["permuted_pc1"]
    assert perm_pc1.shape == (32, 32)
    assert perm_pc1.dtype == np.float32
    for u in range(4):
        for v in range(4):
            h = (v - u) % 4
            assert np.array_equal(
                perm_pc1[u * b : (u + 1) * b, v * b : (v + 1) * b],
                perm_pc1[0:b, h * b : (h + 1) * b],
            )

    # Exact 2-entity boundaries (A4 = 24 tokens -> 12 pixels, B4 = 40 tokens -> 20 pixels).
    assert np.array_equal(art_tensor["entity_token_boundaries"], np.array([0, 24, 64], dtype=np.int64))
    assert np.array_equal(art_tensor["flat_pixel_boundaries"], np.array([0, 12, 32], dtype=np.int64))
    assert meta["flat_run_entity_ids"] == [1, 2]
    assert meta["flat_run_chain_counts"] == [4, 4]
    assert meta["flat_run_token_counts"] == [24, 40]
    assert 0.0 < meta["pc1_explained_var_ratio"] <= 1.0
    assert meta["pc1_asymmetry_ratio"] > 0.1

    # Perturb ONLY block (u=2, v=1) and confirm exact localization across Tensor and tiled HostGrid.
    pert = pair.clone()
    u_idx = layout.unit_idx.long()
    pert[u_idx[2][:, None], u_idx[1][None, :]] += 2.5
    art_pert = probe.extract_pair_heatmap_artifact(pert, layout, **common_kw)
    with HostGrid(layout.n_pad, 12, torch.float32, layout="tiles", tile=8, pin=False) as hgrid_pert:
        hgrid_pert.copy_from_dense(pert)
        art_pert_tiles = probe.extract_pair_heatmap_artifact(hgrid_pert, layout, **common_kw)

    for key in array_keys:
        assert np.array_equal(art_pert[key], art_pert_tiles[key]), f"perturbed mismatch on {key}"

    rel_mat = art_pert["cyclic_block_rel_rmse"]
    max_mat = art_pert["cyclic_block_max_abs"]
    assert rel_mat[2, 1] > 0.1
    assert max_mat[2, 1] == pytest.approx(2.5, abs=1e-5)
    for u in range(4):
        for v in range(4):
            if (u, v) != (2, 1):
                assert rel_mat[u, v] == 0.0
                assert max_mat[u, v] == 0.0
    scalar_ref = probe.compute_pair_symmetry_metrics(pert, layout)
    assert art_pert["metadata"]["orbit_rel_rmse"] == pytest.approx(scalar_ref["orbit_rel_rmse"], rel=1e-12, abs=1e-12)
    assert art_pert["metadata"]["non_row0_max_rel_rmse"] == pytest.approx(float(rel_mat[2, 1]), rel=1e-12)
    assert art_pert["metadata"]["non_row0_mean_rel_rmse"] == pytest.approx(float(rel_mat[2, 1]) / 12.0, rel=1e-12)

    # Atomic .npz round-trip and pinned schema validation.
    npz_path = tmp_path / "subdir" / "heatmap_4k_test.npz"
    written = probe.save_pair_heatmap_npz(npz_path, art_pert)
    assert written == npz_path
    assert npz_path.is_file()

    with np.load(npz_path, allow_pickle=False) as loaded:
        assert set(loaded.files) == set(probe.HEATMAP_NPZ_ARRAY_KEYS)
        assert loaded["flat_pc1"].dtype == np.float32 and loaded["flat_pc1"].shape == (32, 32)
        assert loaded["permuted_pc1"].dtype == np.float32 and loaded["permuted_pc1"].shape == (32, 32)
        assert loaded["flat_l2"].dtype == np.float32 and loaded["flat_l2"].shape == (32, 32)
        assert loaded["permuted_l2"].dtype == np.float32 and loaded["permuted_l2"].shape == (32, 32)
        assert loaded["cyclic_block_rel_rmse"].dtype == np.float64 and loaded["cyclic_block_rel_rmse"].shape == (4, 4)
        assert loaded["cyclic_block_max_abs"].dtype == np.float64 and loaded["cyclic_block_max_abs"].shape == (4, 4)
        assert loaded["flat_pixel_boundaries"].dtype == np.int64 and loaded["flat_pixel_boundaries"].shape == (3,)
        assert loaded["entity_token_boundaries"].dtype == np.int64 and loaded["entity_token_boundaries"].shape == (3,)
        for key in array_keys:
            assert np.array_equal(loaded[key], art_pert[key])

        meta_arr = loaded["metadata_json"]
        assert meta_arr.ndim == 0
        assert meta_arr.dtype.kind == "U"
        parsed_meta = json.loads(str(meta_arr.item()))

    expected_meta_keys = {
        "schema_version",
        "probe",
        "timing_claims_permitted",
        "exact_full_grid",
        "case",
        "pdb_id",
        "mode",
        "phase",
        "layer_idx",
        "m_copies",
        "unit_len",
        "n_valid",
        "n_pad",
        "channels",
        "bins_per_unit",
        "grid_size",
        "entity_copy_counts",
        "flat_run_entity_ids",
        "flat_run_chain_counts",
        "flat_run_token_counts",
        "recycles",
        "seed",
        "dtype",
        "execution",
        "commit",
        "gpu_name",
        "pc1_explained_var_ratio",
        "pc1_asymmetry_ratio",
        "orbit_rel_rmse",
        "non_row0_max_rel_rmse",
        "non_row0_mean_rel_rmse",
    }
    assert expected_meta_keys.issubset(set(parsed_meta.keys()))
    assert parsed_meta["schema_version"] == 1
    assert parsed_meta["probe"] == "virtualfold_layer_symmetry_heatmap"
    assert parsed_meta["timing_claims_permitted"] is False
    assert parsed_meta["exact_full_grid"] is True
    assert parsed_meta["case"] == "4k_test"
    assert parsed_meta["pdb_id"] == "TEST"
    assert parsed_meta["mode"] == "canonical_dedup"
    assert parsed_meta["phase"] == "trunk"
    assert parsed_meta["layer_idx"] == 47
    assert parsed_meta["m_copies"] == 4
    assert parsed_meta["unit_len"] == 16
    assert parsed_meta["n_valid"] == 64
    assert parsed_meta["n_pad"] == 67
    assert parsed_meta["channels"] == 12
    assert parsed_meta["bins_per_unit"] == 8
    assert parsed_meta["grid_size"] == 32
    assert parsed_meta["entity_copy_counts"] == {"1": 4, "2": 4}
    assert parsed_meta["recycles"] == 10
    assert parsed_meta["seed"] == 1
    assert parsed_meta["dtype"] == "float32"
    assert parsed_meta["execution"] == "gpu"
    assert parsed_meta["commit"] == "deadbee"
    assert parsed_meta["gpu_name"] == "cpu"


def test_trunk_only_and_dump_heatmap_cli_mock_e2e_and_resume(tmp_path: Path, monkeypatch):
    # 1. CLI parser defaults and explicit flags + multi-run heatmap path resolution.
    ns_default = probe.build_parser().parse_args([])
    assert ns_default.trunk_only is False
    assert ns_default.dump_heatmap_npz is None
    assert ns_default.heatmap_grid_bins == 192

    hm_base = tmp_path / "layer47_heatmap.npz"
    ns_flags = probe.build_parser().parse_args([
        "--trunk-only",
        "--dump-heatmap-npz",
        str(hm_base),
        "--heatmap-grid-bins",
        "128",
    ])
    assert ns_flags.trunk_only is True
    assert ns_flags.dump_heatmap_npz == hm_base
    assert ns_flags.heatmap_grid_bins == 128

    assert probe._resolve_heatmap_npz_path(hm_base, case_name="8k_8vb4", mode="raw", total_runs=1) == hm_base
    assert probe._resolve_heatmap_npz_path(
        hm_base, case_name="8k_8vb4", mode="canonical_dedup", total_runs=2,
    ) == tmp_path / "layer47_heatmap_8k_8vb4_canonical_dedup.npz"

    # 2. Tiny mock AF3 model verifying trunk_only=True skips sample_diffusion & confidence_heads,
    #    closes HostGrid cleanly in stream mode, and dumps the final trunk layer .npz cleanly.
    layout, asym, ent, sym, seq_mask, base_pair = _make_directed_heteromer_a4_b4(
        la=4, lb=4, m_copies=4, pad_tokens=2, channels=8, seed=53,
    )
    batch = {
        "asym_id": asym,
        "entity_id": ent,
        "sym_id": sym,
        "seq_mask": seq_mask,
    }

    @dataclasses.dataclass(frozen=True)
    class _MockTrunkOps:
        pairformer_stack: object

    call_log: dict[str, int] = {"sample_diffusion": 0, "confidence_heads": 0, "host_grids_closed": 0}
    opened_grids: list[HostGrid] = []

    class _MockAF3Model:
        def __init__(self, params, config, precision, *, fast_policy=None, offload_whole_trunk=False, **_kw):
            self.params = params
            self.offload_whole_trunk = bool(offload_whole_trunk)
            self.trunk_ops = _MockTrunkOps(pairformer_stack=self._default_pf_stack)

        def _default_pf_stack(self, p_params, pair, single, pair_mask, s_mask, *, scope="", num_layers=None):
            return pair, single

        def atom_gathers(self, b):
            return None

        def create_target_feat(self, b, gathers=None):
            gen = torch.Generator().manual_seed(7)
            return torch.randn((layout.n_pad, 16), generator=gen, dtype=torch.float32)

        def run_trunk(self, b, *, target_feat, num_recycles, generator, gathers=None):
            single = torch.zeros((layout.n_pad, 16), dtype=torch.float32)
            pair_mask = seq_mask[:, None] & seq_mask[None, :]
            if self.offload_whole_trunk:
                grid = HostGrid(layout.n_pad, 8, torch.float32, layout="rows", pin=False)
                grid.copy_from_dense(base_pair)
                opened_grids.append(grid)
                stream = PairStream(grid, torch.device("cpu"), band_rows=8)
                pair_obj: torch.Tensor | PairStream = stream
            else:
                pair_obj = base_pair.clone()
            for _ in range(int(num_recycles) + 1):
                pair_obj, single = self.trunk_ops.pairformer_stack(
                    self.params,
                    pair_obj,
                    single,
                    pair_mask,
                    seq_mask,
                    scope=af3_trunk.TRUNK_PAIRFORMER_SCOPE,
                )
            return {"pair": pair_obj.grid if isinstance(pair_obj, PairStream) else pair_obj, "single": single}

        def sample_diffusion(self, b, embeddings, **kwargs):
            call_log["sample_diffusion"] += 1
            raise AssertionError("sample_diffusion must not be called when trunk_only=True")

        def confidence_heads(self, b, embeddings, atom_positions):
            call_log["confidence_heads"] += 1
            raise AssertionError("confidence_heads must not be called when trunk_only=True")

    monkeypatch.setattr(probe, "AF3Model", _MockAF3Model)
    monkeypatch.setattr(af3_trunk, "_layers", lambda _p, _s, _n=None: [0, 1, 2])
    monkeypatch.setattr(af3_fast_trunk, "pairformer_block", lambda scope, single=True: scope)
    monkeypatch.setattr(
        trunk_gpu,
        "_pairformer_iteration",
        lambda _w, pair_w, _pm, single_w, _sm, _pol, _conv: (pair_w, single_w),
    )
    monkeypatch.setattr(
        trunk_host,
        "_pairformer_iteration_chained",
        lambda _w, _pair, _pm, single_w, _sm, _pol, _conv, **_kw: single_w,
    )

    for exec_mode in ("gpu", "stream"):
        npz_out = tmp_path / f"mock_trunk_only_{exec_mode}.npz"
        res = probe.probe_af3_case_mode(
            object(),  # type: ignore[arg-type]
            OfficialAF3Config(num_msa=4),
            batch,
            case_name="4k_10fd",
            mode="canonical_dedup",
            recycles=1,
            steps=2,
            samples=1,
            seed=3,
            backend="torch",
            dtype=torch.float32,
            execution=exec_mode,
            device="cpu",
            trunk_only=True,
            dump_heatmap_npz=npz_out,
            heatmap_grid_bins=16,
        )
        assert res["status"] == "ok"
        assert res["trunk_only"] is True
        assert res["coords_finite"] is None
        assert res["heatmap_npz"] == str(npz_out)
        assert res["active_pinned_bytes_after"] == 0
        assert res["diagnostics"]["diffusion_static_calls"] == 0
        assert res["summary"]["n_trunk_layers"] == 3
        assert res["summary"]["n_diffusion_layers"] == 0
        assert res["summary"]["n_conf_init"] == 0
        assert res["summary"]["n_confidence_layers"] == 0
        assert res["summary"]["diffusion_max_orbit_rel_rmse"] is None
        assert res["summary"]["conf_init_orbit_rel_rmse"] is None
        assert res["summary"]["confidence_max_orbit_rel_rmse"] is None
        assert [row["layer_idx"] for row in res["layers"]] == [0, 1, 2]
        assert npz_out.is_file()

        with np.load(npz_out, allow_pickle=False) as loaded:
            assert set(loaded.files) == set(probe.HEATMAP_NPZ_ARRAY_KEYS)
            meta = json.loads(str(loaded["metadata_json"].item()))
            assert meta["phase"] == "trunk"
            assert meta["layer_idx"] == 2
            assert meta["case"] == "4k_10fd"
            assert meta["pdb_id"] == "10FD"
            assert meta["mode"] == "canonical_dedup"
            assert meta["execution"] == exec_mode
            assert meta["grid_size"] == 16
            assert meta["bins_per_unit"] == 4
            assert meta["exact_full_grid"] is True
            assert meta["timing_claims_permitted"] is False
            assert np.all(loaded["cyclic_block_rel_rmse"] == 0.0)

    assert call_log["sample_diffusion"] == 0
    assert call_log["confidence_heads"] == 0
    assert len(opened_grids) == 1 and opened_grids[0].closed is True

    # 3. Verify run_probe & resume respect trunk_only and missing heatmap_npz cleanly.
    fake_input = tmp_path / "mock_case.pkl.zst"
    fake_input.write_bytes(b"placeholder")
    out_json = tmp_path / "trunk_only.json"
    out_csv = tmp_path / "trunk_only.csv"
    hm_cli = tmp_path / "cli_heatmap.npz"

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda *_a, **_kw: tmp_path / "w.pt")
    monkeypatch.setattr(e2e_driver, "_load_model_params", lambda *_a, **_kw: (object(), OfficialAF3Config(num_msa=4)))
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda *_a, **_kw: (batch, layout.n_pad, "fake"))

    doc = probe.run_probe(
        probe.build_parser().parse_args([
            "--input", str(fake_input),
            "--case-name", "4k_10fd",
            "--mode", "canonical_dedup",
            "--recycles", "1",
            "--steps", "2",
            "--samples", "1",
            "--seed", "3",
            "--device", "cpu",
            "--backend", "torch",
            "--dtype", "fp32",
            "--trunk-only",
            "--dump-heatmap-npz", str(hm_cli),
            "--heatmap-grid-bins", "16",
            "--out-json", str(out_json),
            "--out-csv", str(out_csv),
        ])
    )
    assert doc["trunk_only"] is True
    assert hm_cli.is_file()
    assert out_json.is_file() and out_csv.is_file()

    # Completed trunk_only=True entry matches trunk_only=True, but must NOT satisfy trunk_only=False.
    assert probe._is_completed_resume_entry(
        doc["runs"],
        doc["rows"],
        case_name="4k_10fd",
        mode="canonical_dedup",
        recycles=1,
        steps=2,
        samples=1,
        seed=3,
        dtype_name="float32",
        trunk_only=True,
    )
    assert not probe._is_completed_resume_entry(
        doc["runs"],
        doc["rows"],
        case_name="4k_10fd",
        mode="canonical_dedup",
        recycles=1,
        steps=2,
        samples=1,
        seed=3,
        dtype_name="float32",
        trunk_only=False,
    )


def test_job_script_dry_run_trunk_only_and_dump_heatmap_npz(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "benchmarks" / "cluster" / "virtualfold_layer_symmetry_probe_job.sh"
    assert script.is_file()

    strip_prefixes = (
        "SLURM_", "SF_", "STAGE", "CASES", "EXTRA_PREPARED_DIRS", "MODE", "RESUME",
        "TRUNK_ONLY", "DUMP_HEATMAP_NPZ", "HEATMAP_GRID_BINS",
        "RECYCLES", "STEPS", "SAMPLES", "SEED", "BACKEND", "DTYPE",
        "DIFFUSION_CACHE_DTYPE", "EXECUTION", "BAND_ROWS", "TRIMUL_BAND",
        "MAX_ROWS", "EXACT_TOL", "CUDA_GRAPH", "WEIGHTS", "PY", "OUT_DIR",
        "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME",
    )

    def _clean_env(extra: dict[str, str]) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(strip_prefixes)}
        env["SF_REPO"] = str(repo_root)
        env["SF_DATA"] = str(tmp_path / "sf_data")
        env["PY"] = sys.executable
        env.update(extra)
        return env

    hm_out = tmp_path / "sf_data" / "measure" / "heatmap_8k_8vb4.npz"
    out_dir = tmp_path / "dry_run_trunk_only"
    proc = subprocess.run(
        ["bash", str(script)],
        env=_clean_env({
            "STAGE": "check",
            "CASES": "8k_8vb4",
            "MODE": "raw",
            "TRUNK_ONLY": "1",
            "DUMP_HEATMAP_NPZ": str(hm_out),
            "HEATMAP_GRID_BINS": "192",
            "OUT_DIR": str(out_dir),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert f"TRUNK_ONLY: 1  HEATMAP_GRID_BINS: 192  DUMP_HEATMAP_NPZ: {hm_out}" in proc.stdout
    assert "CHECK_PARSED_TRUNK_ONLY=1" in proc.stdout
    assert f"CHECK_PARSED_DUMP_HEATMAP_NPZ={hm_out}" in proc.stdout
    assert "CHECK_PARSED_HEATMAP_GRID_BINS=192" in proc.stdout
    assert "== done virtualfold_layer_symmetry_probe: dry-run check exit 0" in proc.stdout

    # Invalid TRUNK_ONLY rejected loudly with exit 2.
    proc_bad = subprocess.run(
        ["bash", str(script)],
        env=_clean_env({
            "STAGE": "check",
            "TRUNK_ONLY": "2",
            "OUT_DIR": str(tmp_path / "dry_run_bad_trunk_only"),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert "invalid TRUNK_ONLY" in proc_bad.stderr
