"""Real-matplotlib verification tests for benchmarks/figures/plot_virtualfold_layer_heatmap.py."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import numpy as np
import pytest

import benchmarks.figures.plot_virtualfold_layer_heatmap as pvh

REPO = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO / "benchmarks" / "figures" / "plot_virtualfold_layer_heatmap.py"


def _make_synthetic_heatmap_npz(
    path: Path,
    *,
    case: str = "8k_8vb4",
    pdb_id: str = "8VB4",
    m_copies: int = 12,
    bins_per_unit: int = 16,
    entity_bin_splits: tuple[int, ...] = (8, 8),
    entity_token_per_unit: tuple[int, ...] = (344, 344),
    layer_idx: int = 24,
    recycles: int = 1,
    mode: str = "canonical_dedup",
    phase: str = "trunk",
    dtype: str = "bfloat16",
    gpu_name: str = "NVIDIA H100 PCIe",
    noise_level: float = 0.018,
    seed: int = 11,
) -> tuple[Path, dict[str, Any]]:
    """Create a realistic heteromer `.npz` matching the pinned heatmap schema."""
    assert sum(entity_bin_splits) == bins_per_unit
    assert len(entity_bin_splits) == len(entity_token_per_unit)

    rng = np.random.default_rng(seed)
    grid_size = m_copies * bins_per_unit
    unit_len = sum(entity_token_per_unit)
    n_valid = m_copies * unit_len
    n_pad = int(np.ceil(n_valid / 64) * 64)
    num_runs = len(entity_bin_splits)

    # Construct distinct cyclic block templates K_d (asymmetric so cyclic != mirror).
    coord = np.linspace(0.0, 1.0, bins_per_unit, dtype=np.float64)
    row_g, col_g = np.meshgrid(coord, coord, indexing="ij")
    split_frac = entity_bin_splits[0] / float(bins_per_unit)

    templates: list[np.ndarray] = []
    for d in range(m_copies):
        ang = 2.0 * np.pi * d / float(m_copies)
        base = (
            0.55 * np.cos(ang) * np.exp(-3.0 * (row_g - col_g) ** 2)
            + 0.35 * np.sin(ang) * np.sin(np.pi * (row_g - 0.5 * col_g))
            + 0.20 * np.cos(2.0 * np.pi * row_g + ang) * np.sin(np.pi * col_g)
        )
        # Stronger intra-unit diagonal and directional nearest-neighbor interface bands.
        if d == 0:
            base += 1.45 * np.exp(-26.0 * (row_g - col_g) ** 2)
            base += 0.45 * ((row_g < split_frac) & (col_g >= split_frac))
            base -= 0.35 * ((row_g >= split_frac) & (col_g < split_frac))
        elif d == 1:
            base += 0.90 * np.exp(-14.0 * (row_g - 0.35) ** 2 - 14.0 * (col_g - 0.72) ** 2)
        elif d == m_copies - 1:
            base -= 0.85 * np.exp(-14.0 * (row_g - 0.75) ** 2 - 14.0 * (col_g - 0.28) ** 2)
        templates.append(base)

    permuted_pc1 = np.zeros((grid_size, grid_size), dtype=np.float64)
    cyclic_block_rel_rmse = np.zeros((m_copies, m_copies), dtype=np.float64)
    cyclic_block_max_abs = np.zeros((m_copies, m_copies), dtype=np.float64)

    for u in range(m_copies):
        for v in range(m_copies):
            d = (v - u) % m_copies
            r0, r1 = u * bins_per_unit, (u + 1) * bins_per_unit
            c0, c1 = v * bins_per_unit, (v + 1) * bins_per_unit
            ref_blk = templates[d]
            if u == 0:
                blk = ref_blk.copy()
            else:
                ref_rms = max(float(np.sqrt(np.mean(ref_blk**2))), 1e-3)
                scale = noise_level * rng.uniform(0.75, 1.25)
                delta = rng.normal(0.0, scale * ref_rms, size=ref_blk.shape)
                blk = ref_blk + delta
                rel = float(np.sqrt(np.mean((blk - ref_blk) ** 2)) / ref_rms)
                cyclic_block_rel_rmse[u, v] = rel
                cyclic_block_max_abs[u, v] = float(np.max(np.abs(blk - ref_blk)))
            permuted_pc1[r0:r1, c0:c1] = blk

    # Map permuted unit order [U_0..U_{M-1}] -> flat entity order [A1..AM, B1..BM, ...].
    perm_to_flat: list[int] = []
    bin_offset = 0
    for ent_bins in entity_bin_splits:
        for u in range(m_copies):
            start = u * bins_per_unit + bin_offset
            perm_to_flat.extend(range(start, start + ent_bins))
        bin_offset += ent_bins
    idx = np.asarray(perm_to_flat, dtype=np.int64)
    flat_pc1 = permuted_pc1[np.ix_(idx, idx)]

    permuted_l2 = np.abs(permuted_pc1) + 0.5
    flat_l2 = permuted_l2[np.ix_(idx, idx)]

    flat_pixel_boundaries = np.zeros(num_runs + 1, dtype=np.int64)
    entity_token_boundaries = np.zeros(num_runs + 1, dtype=np.int64)
    for i, (eb, et) in enumerate(zip(entity_bin_splits, entity_token_per_unit, strict=True)):
        flat_pixel_boundaries[i + 1] = flat_pixel_boundaries[i] + m_copies * eb
        entity_token_boundaries[i + 1] = entity_token_boundaries[i] + m_copies * et

    non_row0 = cyclic_block_rel_rmse[1:]
    asym_num = float(np.linalg.norm(permuted_pc1 - permuted_pc1.T))
    asym_den = max(float(np.linalg.norm(permuted_pc1)), 1e-12)

    meta: dict[str, Any] = {
        "schema_version": 1,
        "probe": "virtualfold_layer_symmetry_heatmap",
        "timing_claims_permitted": False,
        "exact_full_grid": True,
        "case": case,
        "pdb_id": pdb_id,
        "mode": mode,
        "phase": phase,
        "layer_idx": layer_idx,
        "m_copies": m_copies,
        "unit_len": unit_len,
        "n_valid": n_valid,
        "n_pad": n_pad,
        "channels": 128,
        "bins_per_unit": bins_per_unit,
        "grid_size": grid_size,
        "entity_copy_counts": {str(i + 1): m_copies for i in range(num_runs)},
        "flat_run_entity_ids": list(range(1, num_runs + 1)),
        "flat_run_chain_counts": [m_copies] * num_runs,
        "flat_run_token_counts": [m_copies * t for t in entity_token_per_unit],
        "recycles": recycles,
        "seed": seed,
        "dtype": dtype,
        "execution": "stream" if n_valid > 4096 else "gpu",
        "commit": "deadbeef",
        "gpu_name": gpu_name,
        "pc1_explained_var_ratio": 0.438,
        "pc1_asymmetry_ratio": asym_num / asym_den,
        "orbit_rel_rmse": float(np.sqrt(np.mean(non_row0**2))),
        "non_row0_max_rel_rmse": float(np.max(non_row0)),
        "non_row0_mean_rel_rmse": float(np.mean(non_row0)),
    }

    np.savez_compressed(
        path,
        flat_pc1=flat_pc1.astype(np.float32),
        permuted_pc1=permuted_pc1.astype(np.float32),
        flat_l2=flat_l2.astype(np.float32),
        permuted_l2=permuted_l2.astype(np.float32),
        cyclic_block_rel_rmse=cyclic_block_rel_rmse.astype(np.float64),
        cyclic_block_max_abs=cyclic_block_max_abs.astype(np.float64),
        flat_pixel_boundaries=flat_pixel_boundaries,
        entity_token_boundaries=entity_token_boundaries,
        metadata_json=np.array(json.dumps(meta), dtype=np.str_),
    )
    return path, meta


def _assert_clean_bbox_layout(fig) -> None:
    """Assert zero text overlap, zero canvas clipping, square heatmaps, and aligned colorbars."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer)

    def _shrink(box: Bbox, pad: float = 0.8) -> Bbox:
        x0 = min(box.x0 + pad, box.x1)
        x1 = max(box.x1 - pad, x0)
        y0 = min(box.y0 + pad, box.y1)
        y1 = max(box.y1 - pad, y0)
        return Bbox.from_extents(x0, y0, x1, y1)

    assert len(fig.axes) == 5, f"expected 3 heatmap + 2 colorbar axes, got {len(fig.axes)}"
    ax_a, ax_b, cax_ab, ax_c, cax_c = fig.axes

    # Square aspect on all three heatmap panels and exact vertical alignment of both colorbars.
    heatmap_bbs = []
    for name, ax in (("a", ax_a), ("b", ax_b), ("c", ax_c)):
        bb = ax.get_window_extent(renderer)
        assert abs(bb.width - bb.height) <= 1.5, f"panel ({name}) not square: {bb.width:.1f}x{bb.height:.1f}"
        heatmap_bbs.append((name, bb))
    for cname, cax, ref_bb in (("cax_ab", cax_ab, heatmap_bbs[1][1]), ("cax_c", cax_c, heatmap_bbs[2][1])):
        cbb = cax.get_window_extent(renderer)
        assert abs(cbb.y0 - ref_bb.y0) <= 1.5, f"{cname} bottom misaligned: {cbb.y0:.1f} vs {ref_bb.y0:.1f}"
        assert abs(cbb.y1 - ref_bb.y1) <= 1.5, f"{cname} top misaligned: {cbb.y1:.1f} vs {ref_bb.y1:.1f}"

    # Collect every visible text bounding box across header, titles, axis labels, ticks, and annotations.
    text_entries: list[tuple[str, Bbox, str]] = []

    for idx, t in enumerate(fig.texts):
        if t.get_visible() and t.get_text().strip():
            text_entries.append((f"fig.text[{idx}]:{t.get_text()!r}", t.get_window_extent(renderer), "header"))

    axis_names = ("ax_a", "ax_b", "cax_ab", "ax_c", "cax_c")
    for ax_name, ax in zip(axis_names, fig.axes, strict=True):
        if ax.title.get_visible() and ax.title.get_text().strip():
            text_entries.append((f"{ax_name}.title:{ax.title.get_text()!r}", ax.title.get_window_extent(renderer), ax_name))
        if ax.xaxis.label.get_visible() and ax.xaxis.label.get_text().strip():
            text_entries.append(
                (f"{ax_name}.xlabel:{ax.xaxis.label.get_text()!r}", ax.xaxis.label.get_window_extent(renderer), ax_name)
            )
        if ax.yaxis.label.get_visible() and ax.yaxis.label.get_text().strip():
            text_entries.append(
                (f"{ax_name}.ylabel:{ax.yaxis.label.get_text()!r}", ax.yaxis.label.get_window_extent(renderer), ax_name)
            )
        for idx, lbl in enumerate(ax.get_xticklabels()):
            if lbl.get_visible() and lbl.get_text().strip():
                text_entries.append((f"{ax_name}.xtick[{idx}]:{lbl.get_text()!r}", lbl.get_window_extent(renderer), ax_name))
        for idx, lbl in enumerate(ax.get_yticklabels()):
            if lbl.get_visible() and lbl.get_text().strip():
                text_entries.append((f"{ax_name}.ytick[{idx}]:{lbl.get_text()!r}", lbl.get_window_extent(renderer), ax_name))
        for idx, t in enumerate(ax.texts):
            if t.get_visible() and t.get_text().strip():
                text_entries.append((f"{ax_name}.text[{idx}]:{t.get_text()!r}", t.get_window_extent(renderer), f"{ax_name}_inner"))

    # 1) Every text box stays inside the figure canvas.
    for name, box, _ in text_entries:
        assert box.x0 >= fig_bb.x0 - 1.5 and box.x1 <= fig_bb.x1 + 1.5, f"{name} clipped horizontally"
        assert box.y0 >= fig_bb.y0 - 1.5 and box.y1 <= fig_bb.y1 + 1.5, f"{name} clipped vertically"

    # 2) Zero pairwise overlaps between any two visible text boxes.
    for i, (name_i, box_i, _) in enumerate(text_entries):
        si = _shrink(box_i)
        for name_j, box_j, _ in text_entries[i + 1 :]:
            sj = _shrink(box_j)
            assert not si.overlaps(sj), f"overlapping texts: {name_i} vs {name_j}"

    # 3) No external text (header/title/label/tick) overlaps any heatmap or colorbar box.
    all_ax_bbs = [(name, ax.get_window_extent(renderer)) for name, ax in zip(axis_names, fig.axes, strict=True)]
    for tname, tbox, owner in text_entries:
        if owner.endswith("_inner"):
            continue
        st = _shrink(tbox, pad=1.2)
        for aname, abb in all_ax_bbs:
            assert not st.overlaps(_shrink(abb, pad=1.2)), f"{tname} overlaps axis box {aname}"

    # 4) Generous horizontal separation between adjacent panel groups (no cramped y-labels).
    ax_a_bb = ax_a.get_window_extent(renderer)
    ax_b_yl_bb = ax_b.yaxis.label.get_window_extent(renderer)
    cab_yl_bb = cax_ab.yaxis.label.get_window_extent(renderer)
    ax_c_yl_bb = ax_c.yaxis.label.get_window_extent(renderer)
    assert ax_b_yl_bb.x0 - ax_a_bb.x1 >= 18.0, (
        f"Panel (b) ylabel too close to Panel (a) right edge: gap={ax_b_yl_bb.x0 - ax_a_bb.x1:.1f} px"
    )
    assert ax_c_yl_bb.x0 - cab_yl_bb.x1 >= 18.0, (
        f"Panel (c) ylabel too close to diverging colorbar label: gap={ax_c_yl_bb.x0 - cab_yl_bb.x1:.1f} px"
    )


@pytest.mark.parametrize(
    ("case", "pdb_id", "m_copies", "bins_per_unit", "entity_bin_splits", "entity_token_per_unit", "expected_ticks"),
    [
        ("8k_8vb4", "8VB4", 12, 16, (8, 8), (344, 344), (["A1\u2013A12", "B1\u2013B12"], ["U0", "U3", "U6", "U9"])),
        ("2k_9cgq", "9CGQ", 4, 48, (36, 12), (360, 120), (["A1\u2013A4", "B1\u2013B4"], ["U0", "U1", "U2", "U3"])),
    ],
)
def test_render_m12_and_m4_fixtures_layout_values_and_header_free_pdf(
    tmp_path: Path,
    capsys,
    monkeypatch,
    case: str,
    pdb_id: str,
    m_copies: int,
    bins_per_unit: int,
    entity_bin_splits: tuple[int, ...],
    entity_token_per_unit: tuple[int, ...],
    expected_ticks: tuple[list[str], list[str]],
) -> None:
    npz_path, meta = _make_synthetic_heatmap_npz(
        tmp_path / f"heatmap_{pdb_id.lower()}.npz",
        case=case,
        pdb_id=pdb_id,
        m_copies=m_copies,
        bins_per_unit=bins_per_unit,
        entity_bin_splits=entity_bin_splits,
        entity_token_per_unit=entity_token_per_unit,
    )
    loaded = pvh.load_heatmap_npz(npz_path)

    captured: dict[str, Any] = {}
    orig_save = pvh.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_bbox_layout(fig)
        ax_a, ax_b, _, ax_c, _ = fig.axes
        captured["fig_texts"] = [(t.get_text(), t.get_gid()) for t in fig.texts]
        captured["all_text"] = "\n".join(
            [
                *(t.get_text() for t in fig.texts),
                *(ax.get_title(loc="left") for ax in fig.axes),
                *(ax.get_xlabel() for ax in fig.axes),
                *(ax.get_ylabel() for ax in fig.axes),
                *(t.get_text() for ax in fig.axes for t in ax.texts),
                *(lbl.get_text() for ax in fig.axes for lbl in ax.get_xticklabels()),
                *(lbl.get_text() for ax in fig.axes for lbl in ax.get_yticklabels()),
            ]
        )
        captured["a_arr"] = np.array(ax_a.images[0].get_array(), dtype=float)
        captured["b_arr"] = np.array(ax_b.images[0].get_array(), dtype=float)
        captured["c_arr"] = np.array(ax_c.images[0].get_array(), dtype=float)
        captured["a_clim"] = ax_a.images[0].get_clim()
        captured["b_clim"] = ax_b.images[0].get_clim()
        captured["c_clim"] = ax_c.images[0].get_clim()
        captured["a_xticks"] = [t.get_text() for t in ax_a.get_xticklabels()]
        captured["b_xticks"] = [t.get_text() for t in ax_b.get_xticklabels()]
        captured["c_xticks"] = [t.get_text() for t in ax_c.get_xticklabels()]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvh.fs, "save", _spy_save)

    stem = f"fig-test-{pdb_id.lower()}"
    rc = pvh.main(["--data", str(npz_path), "--out-dir", str(tmp_path), "--stem", stem])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert f"[{stem}] PDB={pdb_id}" in stdout
    assert f"M={m_copies}" in stdout
    assert f"L_u={meta['unit_len']}" in stdout
    assert "explained_var=43.80%" in stdout
    assert "asymmetry_ratio=" in stdout
    assert "row0_ref_max=0.0000%" in stdout
    assert "non_row0 min=" in stdout and "median=" in stdout

    png = tmp_path / f"{stem}.png"
    pdf = tmp_path / f"{stem}.pdf"
    assert png.is_file() and png.stat().st_size > 25_000
    assert pdf.is_file() and pdf.stat().st_size > 10_000

    # Verify exact 300 dpi dimensions for the canvas.
    img = mpimg.imread(png)
    assert img.shape[1] == int(round(pvh.FIG_SIZE[0] * 300))
    assert img.shape[0] == int(round(pvh.FIG_SIZE[1] * 300))

    # Verify exact plotted arrays and shared/sequential color limits.
    expected_pc1_vmax = pvh.compute_pc1_vmax(loaded["flat_pc1"], loaded["permuted_pc1"])
    expected_err_vmax = pvh.compute_err_vmax(loaded["cyclic_block_rel_rmse"])
    np.testing.assert_allclose(captured["a_arr"], loaded["flat_pc1"], atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(captured["b_arr"], loaded["permuted_pc1"], atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(captured["c_arr"], loaded["cyclic_block_rel_rmse"] * 100.0, atol=1e-12, rtol=0.0)
    assert captured["a_clim"] == pytest.approx((-expected_pc1_vmax, expected_pc1_vmax), rel=1e-12)
    assert captured["b_clim"] == pytest.approx((-expected_pc1_vmax, expected_pc1_vmax), rel=1e-12)
    assert captured["c_clim"] == pytest.approx((0.0, expected_err_vmax), rel=1e-12)

    exp_flat_ticks, exp_unit_ticks = expected_ticks
    assert captured["a_xticks"] == exp_flat_ticks
    assert captured["b_xticks"] == exp_unit_ticks
    assert captured["c_xticks"] == exp_unit_ticks

    # Header has strictly title + 1 settings line (no footnotes), built from metadata.
    fig_texts = captured["fig_texts"]
    assert len(fig_texts) == 2
    assert all(gid == pvh.fs._HEADER_GID for _, gid in fig_texts)
    assert fig_texts[0][0] == pvh.TITLE
    assert f"AF3 {pdb_id}" in fig_texts[1][0]
    assert f"M={m_copies}" in fig_texts[1][0]
    assert "NVIDIA H100 PCIe 80 GiB" in fig_texts[1][0]

    # Zero forbidden strings (case prefixes, commits, raw mode tags, paths, timing, 80 GB).
    combined = captured["all_text"]
    for forbidden in (
        case,
        "deadbeef",
        "canonical_dedup",
        "wall_s",
        "fuse1",
        "80 GB",
        "/Users/",
        "/mnt/",
        "benchmarks/",
    ):
        assert forbidden.lower() not in combined.lower(), f"forbidden {forbidden!r} in figure:\n{combined}"
    for forbidden in ("deadbeef", "wall_s", "fuse1", "/Users/", "/mnt/"):
        assert forbidden not in stdout, f"forbidden {forbidden!r} in stdout:\n{stdout}"

    # Verify PDF contains zero header title/subtitle while preserving panel labels.
    pdftotext = shutil.which("pdftotext")
    assert pdftotext is not None, "pdftotext required to verify header-free PDF"
    pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    assert pvh.TITLE not in pdf_txt, f"header title leaked into PDF:\n{pdf_txt}"
    assert "NVIDIA H100 PCIe 80 GiB" not in pdf_txt, f"header subtitle leaked into PDF:\n{pdf_txt}"
    assert f"AF3 {pdb_id}" not in pdf_txt, f"header subtitle leaked into PDF:\n{pdf_txt}"
    for kept in (
        f"(a) Flat entity order (Layer {meta['layer_idx']})",
        f"(b) Permuted units U0\u2013U{m_copies - 1}",
        "(c) Cyclic block error vs. Row U0",
        "Pair PC1 activation (a.u.)",
        "Relative RMSE (%)",
        "Row U0 reference (0.0%)",
    ):
        assert kept in pdf_txt, f"expected PDF text {kept!r} missing:\n{pdf_txt}"


def test_draw_accepts_loaded_dict_and_default_stem(tmp_path: Path) -> None:
    npz_path, _ = _make_synthetic_heatmap_npz(tmp_path / "m4.npz", case="2k_9cgq", pdb_id="9CGQ", m_copies=4, bins_per_unit=48, entity_bin_splits=(24, 24), entity_token_per_unit=(240, 240))
    loaded = pvh.load_heatmap_npz(npz_path)
    paths = pvh.draw(loaded, tmp_path)
    assert paths == [
        tmp_path / f"{pvh.DEFAULT_STEM}.png",
        tmp_path / f"{pvh.DEFAULT_STEM}.pdf",
    ]
    assert all(p.is_file() and p.stat().st_size > 10_000 for p in paths)


def test_rejects_invalid_provenance_and_shape_mismatches(tmp_path: Path) -> None:
    npz_path, _ = _make_synthetic_heatmap_npz(tmp_path / "valid.npz")
    valid = pvh.load_heatmap_npz(npz_path)
    base_arrays = {k: valid[k] for k in pvh.REQUIRED_ARRAYS if k != "metadata_json"}
    base_meta = copy.deepcopy(valid["meta"])

    # 1) timing_claims_permitted must be False.
    bad_timing = copy.deepcopy(base_meta)
    bad_timing["timing_claims_permitted"] = True
    with pytest.raises(ValueError, match="timing_claims_permitted"):
        pvh.validate_heatmap_data(base_arrays, bad_timing)

    # 2) exact_full_grid must be True.
    bad_grid = copy.deepcopy(base_meta)
    bad_grid["exact_full_grid"] = False
    with pytest.raises(ValueError, match="exact_full_grid"):
        pvh.validate_heatmap_data(base_arrays, bad_grid)

    # 3) Array shape disagreement with metadata_json.
    bad_flat = dict(base_arrays)
    bad_flat["flat_pc1"] = base_arrays["flat_pc1"][:-1, :-1]
    with pytest.raises(ValueError, match="flat_pc1 shape mismatch"):
        pvh.validate_heatmap_data(bad_flat, base_meta)

    bad_err = dict(base_arrays)
    bad_err["cyclic_block_rel_rmse"] = base_arrays["cyclic_block_rel_rmse"][:-1, :-1]
    with pytest.raises(ValueError, match="cyclic_block_rel_rmse shape mismatch"):
        pvh.validate_heatmap_data(bad_err, base_meta)

    bad_bounds = dict(base_arrays)
    bad_bounds["flat_pixel_boundaries"] = np.array([0, 96, 190], dtype=np.int64)
    with pytest.raises(ValueError, match="flat_pixel_boundaries must end at"):
        pvh.validate_heatmap_data(bad_bounds, base_meta)

    bad_meta_grid = copy.deepcopy(base_meta)
    bad_meta_grid["grid_size"] = 180
    with pytest.raises(ValueError, match="grid_size"):
        pvh.validate_heatmap_data(base_arrays, bad_meta_grid)

    # 4) Non-zero Row 0 reference row must fail fast.
    bad_row0 = dict(base_arrays)
    err_copy = base_arrays["cyclic_block_rel_rmse"].copy()
    err_copy[0, 1] = 0.02
    bad_row0["cyclic_block_rel_rmse"] = err_copy
    with pytest.raises(ValueError, match="Row 0"):
        pvh.validate_heatmap_data(bad_row0, base_meta)


def test_script_follows_figstyle_and_has_no_vault_paths() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "import figstyle as fs" in src
    assert "fs.apply(" in src
    assert "fs.header(" in src
    assert "fs.save(" in src
    assert "fs.settings(" in src
    assert "tight_layout" not in src
    assert 'layout="constrained"' not in src
    assert "streamfold-note" not in src
    assert "report-note" not in src
