"""CPU unit tests for ``benchmarks/accuracy/virtualfold_layer_symmetry_probe.py``."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import virtualfold_layer_symmetry_probe as probe
from src.models.af3 import OfficialAF3Config
from src.models.af3 import diffusion as af3_dm
from src.models.af3 import evoformer as af3_evo
from src.models.af3 import features as af3_features
from src.models.af3.model import Model as AF3Model
from src.runtime.block_table import detect_block_table, expand_unit_to_1d, project_1d_to_unit
from src.runtime.host_grid import HostGrid, active_pinned_bytes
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
