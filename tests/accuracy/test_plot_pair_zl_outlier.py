"""Real-matplotlib tests for benchmarks/figures/plot_pair_zl_outlier.py.

Run with:
    uv run pytest -v tests/accuracy/test_plot_pair_zl_outlier.py
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def pzl(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_pair_zl_outlier")
    yield module
    module.plt.close("all")


def _make_synthetic_docs() -> tuple[dict, dict]:
    """Build matching synthetic outlier + surfaces JSONs with the audited schemas."""
    gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    rng = np.random.default_rng(17)

    def _drift_row(drift: float, pearson_r: float, jaccard: float) -> dict:
        return {
            "final_drift_rel_l2": drift,
            "final_dgram12_pearson_r": pearson_r,
            "final_dgram12_pair_jaccard": jaccard,
            "pass_trace": [{"pass": p, "exact_pass_drift_rel_l2": drift} for p in range(11)],
            "block_drift_trace": [
                {"global_block": 0, "pass": 0, "block": 0, "rel_l2_sampled": drift * 0.1},
                {"global_block": 527, "pass": 10, "block": 47, "rel_l2_sampled": drift},
            ],
        }

    ch_amax = rng.uniform(420.0, 2600.0, size=128)
    ch_amax[69] = 4768.0
    ch_amax[0] = 890.0

    outlier_doc = {
        "probe": "pair_zl_outlier_probe",
        "gpu_name": gpu,
        "num_recycles": 10,
        "num_steps": 200,
        "targets": {
            "L1": {
                "target": "L1",
                "valid_tokens": 1872,
                "bucket": 2048,
                "part_a_trunk_z": {
                    "snapshots": {
                        "p10_b47": {
                            "n_channels": 128,
                            "pass": 10,
                            "block": 47,
                            "ch_amax": ch_amax.tolist(),
                            "within_ch_max_over_p50_med": 114.2,
                            "within_ch_max_over_p50_max": 663.0,
                        }
                    }
                },
                "part_b_trunk_z_drift": {
                    "int4_plain": _drift_row(1.56, 0.072, 0.022),
                    "int4_per_channel": _drift_row(6.90, 0.033, 0.024),
                    "int4_hadamard": _drift_row(1.18, 0.145, 0.022),
                    "int4_sparse_abs_5pct": _drift_row(0.37, 0.991, 0.784),
                    "mxfp8_plain": _drift_row(0.39, 0.989, 0.700),
                    "mxfp8_per_channel": _drift_row(0.375, 0.982, 0.864),
                    "mxfp8_hadamard": _drift_row(0.43, 0.992, 0.832),
                    "mxfp8_sparse_abs_1pct": _drift_row(0.398, 0.996, 0.774),
                    "mxfp8_sparse_abs_5pct": _drift_row(0.123, 0.9996, 0.968),
                    "mxfp8_int4_ef": _drift_row(0.0945, 0.9998, 0.978),
                },
                "part_a_diffusion_l": {
                    "step": 180,
                    "t_hat": 0.1264,
                    "abs_l_outlier_detector_audit": {
                        "groups": {
                            "top_1pct_abs_L": {
                                "elem_frac": 0.01,
                                "frac_negative": 0.683,
                                "frac_distant_gt12A": 0.922,
                                "share_of_total_softmax_mass": 0.218,
                            },
                            "contact_12A": {
                                "elem_frac": 0.0174,
                                "frac_negative": 0.361,
                                "frac_distant_gt12A": 0.0,
                                "share_of_total_softmax_mass": 0.492,
                            },
                        }
                    },
                },
                "part_b_diffusion_l": {
                    "step": 180,
                    "t_hat": 0.1264,
                    "baselines": {
                        "int4_plain": {"mean_attn_mse": 0.0023, "mean_peak_logit_mae": 0.017, "mean_keep_frac": 0.0},
                        "int4_hadamard_32": {"mean_attn_mse": 0.0165, "mean_peak_logit_mae": 0.314, "mean_keep_frac": 0.0},
                        "mxfp4_plain": {"mean_attn_mse": 0.0193, "mean_peak_logit_mae": 0.418, "mean_keep_frac": 0.0},
                        "mxfp4_hadamard_32": {"mean_attn_mse": 0.0131, "mean_peak_logit_mae": 0.314, "mean_keep_frac": 0.0},
                        "mxfp4_sparse_abs_1pct": {"mean_attn_mse": 0.0041, "mean_peak_logit_mae": 0.140, "mean_keep_frac": 0.01},
                        "mxfp4_sparse_abs_5pct": {"mean_attn_mse": 0.0033, "mean_peak_logit_mae": 0.103, "mean_keep_frac": 0.05},
                        "u2_max_plain": {"mean_attn_mse": 0.0169, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.0},
                        "u2_max_sparse_abs_1pct": {"mean_attn_mse": 0.0065, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.01},
                        "u2_max_sparse_abs_5pct": {"mean_attn_mse": 0.0054, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.05},
                        "u2_max_3d_int4_15pct": {"mean_attn_mse": 0.00109, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.15},
                        "u2_max_3d_int4_25pct": {"mean_attn_mse": 0.00037, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.25},
                    },
                },
            }
        },
    }

    abs_z = rng.uniform(1.0, 12.0, size=(64, 128))
    abs_z[32, :] = rng.uniform(150.0, 950.0, size=128)
    abs_z[32, 69] = 3168.0
    max_abs_z_ij = rng.uniform(40.0, 320.0, size=(64, 64))
    np.fill_diagonal(max_abs_z_ij, rng.uniform(2200.0, 4200.0, size=64))
    max_abs_z_ij[16, 16] = 4608.0
    rms_z_ij = rng.uniform(12.0, 30.0, size=(64, 64))
    np.fill_diagonal(rms_z_ij, rng.uniform(650.0, 920.0, size=64))
    wide_toks = list(range(920, 952)) + [int(x) for x in np.linspace(0, 1871, 32)]
    signed_l = rng.uniform(-18.0, -12.0, size=(64, 64))
    signed_l[:32, :32] = rng.uniform(-6.0, 14.0, size=(32, 32))
    signed_l[13, 12] = 16.78
    signed_l[2, 37] = -20.63

    surfaces_doc = {
        "probe": "pair_zl_outlier_probe",
        "surfaces_only": True,
        "gpu_name": gpu,
        "num_recycles": 10,
        "num_steps": 200,
        "targets": {
            "L1": {
                "target": "L1",
                "valid_tokens": 1872,
                "step": 180,
                "t_hat": 0.1264,
                "z_surfaces": {
                    "valid_tokens": 1872,
                    "n_channels": 128,
                    "radius_a": 12.0,
                    "z_mid_local_64x128": {
                        "row_idx": 936,
                        "col_indices": list(range(904, 968)),
                        "abs_z": abs_z.tolist(),
                    },
                    "z_ij_wide_64x64": {
                        "max_abs_z": max_abs_z_ij.tolist(),
                        "rms_z": rms_z_ij.tolist(),
                        "token_indices": wide_toks,
                    },
                },
                "l_surfaces": {
                    "num_blocks": 24,
                    "num_heads": 16,
                    "head_contact_contrast": {
                        "block_idx": 10,
                        "head_idx": 11,
                        "wide_64x64": {
                            "local_count": 32,
                            "global_count": 32,
                            "token_indices": wide_toks,
                            "signed_l": signed_l.tolist(),
                        },
                    },
                },
            }
        },
    }
    return outlier_doc, surfaces_doc


def _assert_pdf_omits_header(pdf_path: Path, forbidden_fragments: list[str]) -> str:
    if shutil.which("pdftotext") is None:
        return ""
    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    for frag in forbidden_fragments:
        assert frag not in txt, f"{pdf_path.name} unexpectedly contains header text: {frag!r}"
    return txt


def _assert_non_overlapping_2d_layout(fig, axes: dict) -> None:
    """Verify via real Agg renderer bboxes that 2D titles, labels, annotations, arrows, and legends never overlap."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer)

    def _shrink(b, pad_px: float = 1.0):
        x0 = min(b.x0 + pad_px, b.x1)
        x1 = max(b.x1 - pad_px, x0)
        y0 = min(b.y0 + pad_px, b.y1)
        y1 = max(b.y1 - pad_px, y0)
        return Bbox.from_extents(x0, y0, x1, y1)

    for key, ax in axes.items():
        title_box = ax.title.get_window_extent(renderer)
        xlabel_box = ax.xaxis.label.get_window_extent(renderer)
        ylabel_box = ax.yaxis.label.get_window_extent(renderer)
        leg = ax.get_legend()
        leg_box = leg.get_window_extent(renderer) if leg is not None else None

        for name, box in (("title", title_box), ("xlabel", xlabel_box), ("ylabel", ylabel_box)):
            assert box.x0 >= fig_bbox.x0 - 2.0 and box.x1 <= fig_bbox.x1 + 2.0, f"panel ({key}) {name} clipped horizontally"
            assert box.y0 >= fig_bbox.y0 - 2.0 and box.y1 <= fig_bbox.y1 + 2.0, f"panel ({key}) {name} clipped vertically"

        text_items = []
        arrow_paths = []
        for t in ax.texts:
            if not t.get_visible():
                continue
            arrow_patch = getattr(t, "arrow_patch", None)
            if arrow_patch is not None and arrow_patch.get_visible():
                path = arrow_patch.get_path().interpolated(24)
                pts = arrow_patch.get_transform().transform(path.vertices)
                arrow_paths.append((t, t.get_text().strip() or "<arrow>", pts))
            if not t.get_text().strip():
                continue
            tb = Text.get_window_extent(t, renderer)
            assert tb.x0 >= fig_bbox.x0 - 2.0 and tb.x1 <= fig_bbox.x1 + 2.0, (
                f"panel ({key}) text {t.get_text()!r} clipped horizontally"
            )
            assert tb.y0 >= fig_bbox.y0 - 2.0 and tb.y1 <= fig_bbox.y1 + 2.0, (
                f"panel ({key}) text {t.get_text()!r} clipped vertically"
            )
            text_items.append((t, t.get_text().strip(), _shrink(tb)))

        for i, (_, txt_i, box_i) in enumerate(text_items):
            for _, txt_j, box_j in text_items[i + 1:]:
                assert not box_i.overlaps(box_j), f"panel ({key}) overlapping annotations: {txt_i!r} vs {txt_j!r}"
            for role, other in (("title", title_box), ("xlabel", xlabel_box), ("ylabel", ylabel_box)):
                assert not box_i.overlaps(_shrink(other)), (
                    f"panel ({key}) annotation {txt_i!r} overlaps {role}"
                )
            if leg_box is not None:
                assert not box_i.overlaps(_shrink(leg_box)), (
                    f"panel ({key}) annotation {txt_i!r} overlaps legend"
                )

        for owner, owner_lbl, pts in arrow_paths:
            for other_t, other_lbl, other_box in text_items:
                if other_t is owner:
                    continue
                hit = any(other_box.contains(px, py) for px, py in pts)
                assert not hit, f"panel ({key}) arrow of {owner_lbl!r} crosses label {other_lbl!r}"

        xt_boxes = [
            (lbl.get_text().strip(), _shrink(lbl.get_window_extent(renderer), pad_px=0.5))
            for lbl in ax.get_xticklabels()
            if lbl.get_visible() and lbl.get_text().strip()
        ]
        for i, (lbl_i, bx_i) in enumerate(xt_boxes):
            for lbl_j, bx_j in xt_boxes[i + 1:]:
                assert not bx_i.overlaps(bx_j), f"panel ({key}) x-tick labels overlap: {lbl_i!r} vs {lbl_j!r}"


def _assert_heatmap_layout_non_overlapping(fig, axes: dict) -> None:
    """Verify heatmap titles, axis labels, colorbar labels, callouts, and footers stay unclipped and disjoint."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer)

    def _shrink(b, pad_px: float = 1.0):
        x0 = min(b.x0 + pad_px, b.x1)
        x1 = max(b.x1 - pad_px, x0)
        y0 = min(b.y0 + pad_px, b.y1)
        y1 = max(b.y1 - pad_px, y0)
        return Bbox.from_extents(x0, y0, x1, y1)

    all_items = []
    for key, ax in axes.items():
        title_box = ax.title.get_window_extent(renderer)
        assert title_box.x0 >= fig_bbox.x0 - 2.0 and title_box.x1 <= fig_bbox.x1 + 2.0
        assert title_box.y0 >= fig_bbox.y0 - 2.0 and title_box.y1 <= fig_bbox.y1 + 2.0
        all_items.append((f"panel ({key}) title", _shrink(title_box)))

        for axis_name, axis_obj in (("xlabel", ax.xaxis), ("ylabel", ax.yaxis)):
            lbl = axis_obj.label
            if not lbl.get_visible() or not lbl.get_text().strip():
                continue
            lb = lbl.get_window_extent(renderer)
            assert lb.x0 >= fig_bbox.x0 - 1.0 and lb.x1 <= fig_bbox.x1 + 1.0, (
                f"panel ({key}) {axis_name} {lbl.get_text()!r} clipped horizontally"
            )
            assert lb.y0 >= fig_bbox.y0 - 1.0 and lb.y1 <= fig_bbox.y1 + 1.0, (
                f"panel ({key}) {axis_name} {lbl.get_text()!r} clipped vertically"
            )
            all_items.append((f"panel ({key}) {axis_name} {lbl.get_text().strip()!r}", _shrink(lb)))

        for t in ax.texts:
            if not t.get_visible() or not t.get_text().strip():
                continue
            tb = Text.get_window_extent(t, renderer)
            assert tb.x0 >= fig_bbox.x0 - 2.0 and tb.x1 <= fig_bbox.x1 + 2.0, (
                f"panel ({key}) text {t.get_text()!r} clipped horizontally"
            )
            assert tb.y0 >= fig_bbox.y0 - 2.0 and tb.y1 <= fig_bbox.y1 + 2.0, (
                f"panel ({key}) text {t.get_text()!r} clipped vertically"
            )
            all_items.append((f"panel ({key}) {t.get_text().strip()!r}", _shrink(tb)))

    # Colorbar labels and ticks must also stay strictly inside canvas and disjoint from panel texts.
    main_axes_set = set(axes.values())
    for cb_idx, cb_ax in enumerate(a for a in fig.axes if a not in main_axes_set):
        for lbl in (cb_ax.yaxis.label, *cb_ax.get_yticklabels()):
            if not lbl.get_visible() or not lbl.get_text().strip():
                continue
            lb = lbl.get_window_extent(renderer)
            assert lb.x0 >= fig_bbox.x0 - 2.0 and lb.x1 <= fig_bbox.x1 + 2.0, (
                f"colorbar {cb_idx} label {lbl.get_text()!r} clipped horizontally"
            )
            assert lb.y0 >= fig_bbox.y0 - 2.0 and lb.y1 <= fig_bbox.y1 + 2.0, (
                f"colorbar {cb_idx} label {lbl.get_text()!r} clipped vertically"
            )
            all_items.append((f"colorbar ({cb_idx}) {lbl.get_text().strip()!r}", _shrink(lb)))

    for i, (name_i, box_i) in enumerate(all_items):
        for name_j, box_j in all_items[i + 1:]:
            assert not box_i.overlaps(box_j), f"overlapping heatmap labels: {name_i} vs {name_j}"


def test_cli_help_succeeds():
    script = ROOT / "benchmarks" / "figures" / "plot_pair_zl_outlier.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--outlier-json", "--surfaces-json", "--out-dir", "--target", "--option-a", "--option-b"):
        assert flag in proc.stdout


def test_script_style_and_provenance_guards():
    script_text = (ROOT / "benchmarks" / "figures" / "plot_pair_zl_outlier.py").read_text(encoding="utf-8")
    assert "\u2014" not in script_text
    assert re.search(r"#[0-9A-Fa-f]{6}\b", script_text) is None, "hardcoded hex color found; use fs.PALETTE"
    assert "import figstyle as fs" in script_text
    assert "fs.header(" in script_text
    assert "fs.save(" in script_text


def _assert_no_jargon_in_figure(fig) -> None:
    """Confirm no internal jargon (u2_max, bucket, DMA) appears in any rendered figure text."""
    jargon_re = re.compile(r"u2_max|bucket|\bDMA\b", re.IGNORECASE)
    texts = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        texts.append(ax.get_title())
        texts.append(ax.get_xlabel())
        texts.append(ax.get_ylabel())
        texts.extend(t.get_text() for t in ax.texts)
        texts.extend(t.get_text() for t in ax.get_xticklabels())
        texts.extend(t.get_text() for t in ax.get_yticklabels())
        leg = ax.get_legend()
        if leg is not None:
            texts.extend(t.get_text() for t in leg.get_texts())
    for txt in texts:
        assert jargon_re.search(txt) is None, f"internal jargon found in rendered text: {txt!r}"


def test_render_all_synthetic_writes_all_three_pngs_and_header_free_pdfs(pzl, tmp_path, monkeypatch):
    outlier_doc, surfaces_doc = _make_synthetic_docs()
    outlier_path = tmp_path / "outlier.json"
    surfaces_path = tmp_path / "surfaces.json"
    outlier_path.write_text(json.dumps(outlier_doc), encoding="utf-8")
    surfaces_path.write_text(json.dumps(surfaces_doc), encoding="utf-8")
    out_dir = tmp_path / "out"

    header_states: dict[str, list[bool]] = {}
    orig_savefig = pzl.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        header_states[p.name] = [t.get_visible() for t in fig.texts if t.get_gid() == pzl.fs._HEADER_GID]
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(pzl.plt.Figure, "savefig", spy_savefig)

    paths = pzl.render_all(outlier_path, surfaces_path, out_dir)
    expected_stems = (pzl.STEM_TRUNK_OUTLIERS, pzl.STEM_DIFFUSION_OUTLIERS, pzl.STEM_BASELINES)
    assert {p.name for p in paths} == {f"{stem}.{ext}" for stem in expected_stems for ext in ("png", "pdf")}
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    for stem in expected_stems:
        assert header_states[f"{stem}.png"] == [True, True]
        assert header_states[f"{stem}.pdf"] == [False, False]

    trunk_pdf_txt = _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_TRUNK_OUTLIERS}.pdf",
        [pzl.TITLE_TRUNK_OUTLIERS, "RTX PRO 6000 Blackwell", "pass 10 block 47", "u2_max", "bucket"],
    )
    if trunk_pdf_txt:
        assert "Diagonal i == j spikes span all 128 channels" in trunk_pdf_txt

    diff_pdf_txt = _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_DIFFUSION_OUTLIERS}.pdf",
        [pzl.TITLE_DIFFUSION_OUTLIERS, "RTX PRO 6000 Blackwell", "head b10h11", "u2_max", "bucket"],
    )
    if diff_pdf_txt:
        assert "Magnitude |L| protects useless negative zeros" in diff_pdf_txt

    base_pdf_txt = _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_BASELINES}.pdf",
        [pzl.TITLE_BASELINES, "RTX PRO 6000 Blackwell", "11 trunk passes", "u2_max", "bucket"],
    )
    if base_pdf_txt:
        assert "MXFP8 GPU +" in base_pdf_txt
        assert "2-bit GPU +" in base_pdf_txt
        assert re.search(r"\bDMA\b", base_pdf_txt) is None


def test_extractors_reject_invalid_inputs(pzl):
    outlier_doc, surfaces_doc = _make_synthetic_docs()

    # GPU mismatch across JSONs.
    bad_gpu = json.loads(json.dumps(surfaces_doc))
    bad_gpu["gpu_name"] = "NVIDIA GeForce RTX 5090"
    with pytest.raises(ValueError, match="GPU mismatch"):
        pzl.extract_surfaces_data(outlier_doc, bad_gpu)

    # valid_tokens mismatch across JSONs.
    bad_tok = json.loads(json.dumps(surfaces_doc))
    bad_tok["targets"]["L1"]["valid_tokens"] = 999
    with pytest.raises(ValueError, match="valid_tokens mismatch"):
        pzl.extract_surfaces_data(outlier_doc, bad_tok)

    # Diffusion step mismatch across JSONs.
    bad_step = json.loads(json.dumps(surfaces_doc))
    bad_step["targets"]["L1"]["step"] = 175
    with pytest.raises(ValueError, match="step/t_hat mismatch"):
        pzl.extract_surfaces_data(outlier_doc, bad_step)

    # Wrong abs_z surface shape.
    bad_shape = json.loads(json.dumps(surfaces_doc))
    bad_shape["targets"]["L1"]["z_surfaces"]["z_mid_local_64x128"]["abs_z"] = [[1.0] * 10 for _ in range(64)]
    with pytest.raises(ValueError, match="expected shape"):
        pzl.extract_surfaces_data(outlier_doc, bad_shape)

    # NaN in 3D surface.
    bad_nan = json.loads(json.dumps(surfaces_doc))
    bad_nan["targets"]["L1"]["z_surfaces"]["z_mid_local_64x128"]["abs_z"][0][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        pzl.extract_surfaces_data(outlier_doc, bad_nan)

    # Negative value in |Z| surface.
    bad_neg = json.loads(json.dumps(surfaces_doc))
    bad_neg["targets"]["L1"]["z_surfaces"]["z_mid_local_64x128"]["abs_z"][1][1] = -2.0
    with pytest.raises(ValueError, match="negative values"):
        pzl.extract_surfaces_data(outlier_doc, bad_neg)

    # Non-diverging signed_l surface.
    bad_pos_l = json.loads(json.dumps(surfaces_doc))
    bad_pos_l["targets"]["L1"]["l_surfaces"]["head_contact_contrast"]["wide_64x64"]["signed_l"] = [
        [1.0] * 64 for _ in range(64)
    ]
    with pytest.raises(ValueError, match="span negative and positive"):
        pzl.extract_surfaces_data(outlier_doc, bad_pos_l)

    # Non-positive drift & missing baseline arm.
    bad_drift = json.loads(json.dumps(outlier_doc))
    bad_drift["targets"]["L1"]["part_b_trunk_z_drift"]["int4_plain"]["final_drift_rel_l2"] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        pzl.extract_baselines_data(bad_drift)

    bad_diff = json.loads(json.dumps(outlier_doc))
    del bad_diff["targets"]["L1"]["part_b_diffusion_l"]["baselines"]["int4_hadamard_32"]
    with pytest.raises(ValueError, match="missing 'int4_hadamard_32'"):
        pzl.extract_baselines_data(bad_diff)


def test_real_jsons_separate_outliers_and_baselines_fidelity_no_nans_and_layout(pzl, tmp_path, capsys):
    using_real = pzl.DEFAULT_OUTLIER_JSON.exists() and pzl.DEFAULT_SURFACES_OPTION_B_JSON.exists()
    if using_real:
        outlier_path = pzl.DEFAULT_OUTLIER_JSON
        surfaces_path = pzl.DEFAULT_SURFACES_OPTION_B_JSON
        outlier_doc = pzl.load_json(outlier_path)
        surfaces_doc = pzl.load_json(surfaces_path)
    else:
        outlier_doc, surfaces_doc = _make_synthetic_docs()
        outlier_path = tmp_path / "outlier_fallback.json"
        surfaces_path = tmp_path / "surfaces_fallback.json"
        outlier_path.write_text(json.dumps(outlier_doc), encoding="utf-8")
        surfaces_path.write_text(json.dumps(surfaces_doc), encoding="utf-8")

    st_l1 = surfaces_doc["targets"]["L1"]
    ot_l1 = outlier_doc["targets"]["L1"]
    raw_ch_amax = np.asarray(ot_l1["part_a_trunk_z"]["snapshots"]["p10_b47"]["ch_amax"], dtype=float)
    raw_max_abs_z = np.asarray(st_l1["z_surfaces"]["z_ij_wide_64x64"]["max_abs_z"], dtype=float)
    raw_signed_l = np.asarray(
        st_l1["l_surfaces"]["head_contact_contrast"]["wide_64x64"]["signed_l"],
        dtype=float,
    )

    # 1. Standalone Figure A (AlphaFold 3 Trunk Outliers): exact data fidelity, zero jargon, clean layout.
    opt_b_data = pzl.extract_option_b_data(outlier_doc, surfaces_doc, target="L1")
    fig_t, axes_t = pzl.build_trunk_outliers_figure(opt_b_data)
    try:
        assert len(fig_t.axes) == 3  # top strip + heatmap + colorbar
        top_heights = np.array([patch.get_height() for patch in axes_t["top"].patches], dtype=float)
        assert top_heights.size == 128
        np.testing.assert_allclose(top_heights, raw_ch_amax, rtol=1e-12, atol=1e-12)

        im_t = axes_t["map"].images[0]
        got_t = np.asarray(im_t.get_array(), dtype=float)
        assert got_t.shape == raw_max_abs_z.shape == (64, 64)
        assert np.all(np.isfinite(got_t))
        np.testing.assert_allclose(got_t, raw_max_abs_z, rtol=1e-12, atol=1e-12)
        assert isinstance(im_t.norm, pzl.LogNorm)
        assert len(axes_t["map"].lines) == 2

        _assert_heatmap_layout_non_overlapping(fig_t, axes_t)
        _assert_no_jargon_in_figure(fig_t)
    finally:
        pzl.plt.close(fig_t)

    # 2. Standalone Figure B (AlphaFold 3 Diffusion Outliers): symmetric [-20.6, +20.6] norm, exact data, clean layout.
    fig_d, axes_d = pzl.build_diffusion_outliers_figure(opt_b_data)
    try:
        assert len(fig_d.axes) == 2  # heatmap + colorbar
        im_d = axes_d["map"].images[0]
        got_d = np.asarray(im_d.get_array(), dtype=float)
        assert got_d.shape == raw_signed_l.shape == (64, 64)
        assert np.all(np.isfinite(got_d))
        np.testing.assert_allclose(got_d, raw_signed_l, rtol=1e-12, atol=1e-12)
        assert isinstance(im_d.norm, pzl.TwoSlopeNorm)
        assert im_d.norm.vcenter == pytest.approx(0.0)
        exp_sym = max(abs(float(np.min(raw_signed_l))), abs(float(np.max(raw_signed_l))))
        assert im_d.norm.vmin == pytest.approx(-exp_sym)
        assert im_d.norm.vmax == pytest.approx(exp_sym)
        assert len(axes_d["map"].lines) == 2

        _assert_heatmap_layout_non_overlapping(fig_d, axes_d)
        _assert_no_jargon_in_figure(fig_d)
    finally:
        pzl.plt.close(fig_d)

    # 3. Baselines figure (LLM Quantization Test on AlphaFold 3): exact bars, zero jargon, clean Agg layout.
    b_data = pzl.extract_baselines_data(outlier_doc, target="L1")
    fig_b, axes_b = pzl.build_baselines_figure(b_data)
    try:
        expected_a = [float(ot_l1["part_b_trunk_z_drift"][k]["final_drift_rel_l2"]) for k, _, _ in pzl.TRUNK_DRIFT_BAR_SPEC]
        a_heights = [patch.get_height() for patch in axes_b["a"].patches]
        assert len(a_heights) == len(expected_a) == 10
        assert np.all(np.isfinite(a_heights))
        np.testing.assert_allclose(a_heights, expected_a, rtol=1e-12, atol=1e-12)

        expected_b = [float(ot_l1["part_b_diffusion_l"]["baselines"][k]["mean_attn_mse"]) for k, _, _ in pzl.DIFFUSION_BAR_SPEC]
        b_heights = [patch.get_height() for patch in axes_b["b"].patches]
        assert len(b_heights) == len(expected_b) == 11
        assert np.all(np.isfinite(b_heights))
        np.testing.assert_allclose(b_heights, expected_b, rtol=1e-12, atol=1e-12)

        _assert_non_overlapping_2d_layout(fig_b, axes_b)
        _assert_no_jargon_in_figure(fig_b)
    finally:
        pzl.plt.close(fig_b)

    # 4. End-to-end render_all writes all 3 PNG + header-free PDF pairs.
    out_dir = tmp_path / "real_out"
    paths = pzl.render_all(outlier_path, surfaces_path, out_dir)
    out_text = capsys.readouterr().out
    expected_stems = (pzl.STEM_TRUNK_OUTLIERS, pzl.STEM_DIFFUSION_OUTLIERS, pzl.STEM_BASELINES)
    assert {p.name for p in paths} == {f"{stem}.{ext}" for stem in expected_stems for ext in ("png", "pdf")}
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_TRUNK_OUTLIERS}.pdf",
        [pzl.TITLE_TRUNK_OUTLIERS, "RTX PRO 6000 Blackwell", "pass 10 block 47", "u2_max", "bucket"],
    )
    _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_DIFFUSION_OUTLIERS}.pdf",
        [pzl.TITLE_DIFFUSION_OUTLIERS, "RTX PRO 6000 Blackwell", "head b10h11", "u2_max", "bucket"],
    )
    _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_BASELINES}.pdf",
        [pzl.TITLE_BASELINES, "RTX PRO 6000 Blackwell", "11 trunk passes", "u2_max", "bucket"],
    )

    if using_real:
        assert opt_b_data["gpu_name"] == "RTX PRO 6000 Blackwell"
        assert opt_b_data["n_valid"] == 1872
        assert opt_b_data["z_ij"]["diag_med"] == pytest.approx(3488.0, abs=1e-2)
        assert opt_b_data["z_ij"]["diag_max"] == pytest.approx(4608.0, abs=1e-2)
        assert opt_b_data["z_ij"]["off_diag_med"] == pytest.approx(147.0, abs=1e-2)
        assert opt_b_data["z_ij"]["rms_diag_vs_off_x"] == pytest.approx(36.9959, abs=1e-2)
        assert opt_b_data["l_surface"]["block_idx"] == 10
        assert opt_b_data["l_surface"]["head_idx"] == 11
        assert opt_b_data["l_surface"]["l_min"] == pytest.approx(-20.6342, abs=1e-3)
        assert opt_b_data["l_surface"]["l_max"] == pytest.approx(16.7786, abs=1e-3)
        assert opt_b_data["l_surface"]["contact_pair_pct"] == pytest.approx(1.7394, abs=1e-2)
        assert opt_b_data["l_surface"]["contact_mass_pct"] == pytest.approx(49.2223, abs=1e-2)
        assert opt_b_data["l_surface"]["top1_neg_pct"] == pytest.approx(68.3208, abs=1e-2)
        assert opt_b_data["l_surface"]["top1_dist_pct"] == pytest.approx(92.1555, abs=1e-2)

        assert b_data["passes"] == 11
        assert b_data["total_blocks"] == 528
        assert b_data["diff_step"] == 180
        assert b_data["diff_t_hat"] == pytest.approx(0.1264, abs=1e-4)
        assert b_data["diffusion"]["quarot_vs_int4_x"] == pytest.approx(7.1968, abs=1e-3)
        assert b_data["diffusion"]["sparse_min_vs_ours25_x"] == pytest.approx(9.0914, abs=1e-3)
        assert b_data["diffusion"]["sparse_max_vs_ours25_x"] == pytest.approx(17.5691, abs=1e-3)
        assert b_data["diffusion"]["ours_max_peak_mae"] == 0.0
        for expected_substr in (
            "rms_ratio=37.00x",
            "diag med=3488.0",
            "sym_lim=20.63",
            "min=-20.63, max=16.78",
            "6.90154",
            "0.09446",
            "r=0.99980",
            "7.20x",
            "9.09x-17.57x",
        ):
            assert expected_substr in out_text


def test_option_b_synthetic_header_free_pdf_and_invalid_inputs(pzl, tmp_path, monkeypatch):
    outlier_doc, surfaces_doc = _make_synthetic_docs()

    # Invalid input guards for Option B.
    missing_ij = json.loads(json.dumps(surfaces_doc))
    del missing_ij["targets"]["L1"]["z_surfaces"]["z_ij_wide_64x64"]
    with pytest.raises(ValueError, match="z_ij_wide_64x64"):
        pzl.extract_option_b_data(outlier_doc, missing_ij)

    mismatch_tok = json.loads(json.dumps(surfaces_doc))
    mismatch_tok["targets"]["L1"]["z_surfaces"]["z_ij_wide_64x64"]["token_indices"][0] += 1
    with pytest.raises(ValueError, match="token_indices mismatch"):
        pzl.extract_option_b_data(outlier_doc, mismatch_tok)

    bad_val = json.loads(json.dumps(surfaces_doc))
    bad_val["targets"]["L1"]["z_surfaces"]["z_ij_wide_64x64"]["max_abs_z"][0][0] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        pzl.extract_option_b_data(outlier_doc, bad_val)

    # Render synthetic Option B PNG + header-free PDF with header visibility spy.
    outlier_path = tmp_path / "outlier.json"
    surfaces_path = tmp_path / "surfaces.json"
    outlier_path.write_text(json.dumps(outlier_doc), encoding="utf-8")
    surfaces_path.write_text(json.dumps(surfaces_doc), encoding="utf-8")
    out_dir = tmp_path / "optb_out"

    header_states: dict[str, list[bool]] = {}
    orig_savefig = pzl.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        header_states[p.name] = [t.get_visible() for t in fig.texts if t.get_gid() == pzl.fs._HEADER_GID]
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(pzl.plt.Figure, "savefig", spy_savefig)

    paths = pzl.render_option_b(outlier_path, surfaces_path, out_dir)
    assert {p.name for p in paths} == {f"{pzl.STEM_OPTION_B}.png", f"{pzl.STEM_OPTION_B}.pdf"}
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    assert header_states[f"{pzl.STEM_OPTION_B}.png"] == [True, True]
    assert header_states[f"{pzl.STEM_OPTION_B}.pdf"] == [False, False]

    pdf_txt = _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_OPTION_B}.pdf",
        [pzl.TITLE_SURFACES, "RTX PRO 6000 Blackwell", "pass 10 block 47"],
    )
    if pdf_txt:
        assert "Trunk Z: diagonal i == j spike" in pdf_txt
        assert "Diffusion L: positive peaks vs negative zeros" in pdf_txt


def test_real_jsons_option_b_fidelity_no_nans_and_layout(pzl, tmp_path, capsys):
    using_real = pzl.DEFAULT_OUTLIER_JSON.exists() and pzl.DEFAULT_SURFACES_OPTION_B_JSON.exists()
    if using_real:
        outlier_path = pzl.DEFAULT_OUTLIER_JSON
        surfaces_path = pzl.DEFAULT_SURFACES_OPTION_B_JSON
        outlier_doc = pzl.load_json(outlier_path)
        surfaces_doc = pzl.load_json(surfaces_path)
    else:
        outlier_doc, surfaces_doc = _make_synthetic_docs()
        outlier_path = tmp_path / "outlier_fallback.json"
        surfaces_path = tmp_path / "surfaces_fallback.json"
        outlier_path.write_text(json.dumps(outlier_doc), encoding="utf-8")
        surfaces_path.write_text(json.dumps(surfaces_doc), encoding="utf-8")

    b_opt_data = pzl.extract_option_b_data(outlier_doc, surfaces_doc, target="L1")
    fig, axes = pzl.build_option_b_figure(b_opt_data)
    try:
        st_l1 = surfaces_doc["targets"]["L1"]
        ot_l1 = outlier_doc["targets"]["L1"]
        raw_ch_amax = np.asarray(ot_l1["part_a_trunk_z"]["snapshots"]["p10_b47"]["ch_amax"], dtype=float)
        raw_max_abs_z = np.asarray(st_l1["z_surfaces"]["z_ij_wide_64x64"]["max_abs_z"], dtype=float)
        raw_signed_l = np.asarray(
            st_l1["l_surfaces"]["head_contact_contrast"]["wide_64x64"]["signed_l"],
            dtype=float,
        )

        # 5 axes total: top marginal + 2 heatmaps + 2 colorbars.
        assert len(fig.axes) == 5

        # Top marginal bar heights match 128-channel ch_amax exactly.
        top_heights = np.array([patch.get_height() for patch in axes["a_top"].patches], dtype=float)
        assert top_heights.size == 128
        assert np.all(np.isfinite(top_heights))
        np.testing.assert_allclose(top_heights, raw_ch_amax, rtol=1e-12, atol=1e-12)

        # Panel (a) 64x64 (i, j) max_c |Z| heatmap fidelity + LogNorm + 31.5 dashed dividers.
        im_a = axes["a"].images[0]
        got_a = np.asarray(im_a.get_array(), dtype=float)
        assert got_a.shape == raw_max_abs_z.shape == (64, 64)
        assert np.all(np.isfinite(got_a))
        np.testing.assert_allclose(got_a, raw_max_abs_z, rtol=1e-12, atol=1e-12)
        assert isinstance(im_a.norm, pzl.LogNorm)
        assert len(axes["a"].lines) == 2

        # Panel (b) 64x64 Diffusion signed L heatmap fidelity + TwoSlopeNorm + 31.5 dashed dividers.
        im_b = axes["b"].images[0]
        got_b = np.asarray(im_b.get_array(), dtype=float)
        assert got_b.shape == raw_signed_l.shape == (64, 64)
        assert np.all(np.isfinite(got_b))
        np.testing.assert_allclose(got_b, raw_signed_l, rtol=1e-12, atol=1e-12)
        assert isinstance(im_b.norm, pzl.TwoSlopeNorm)
        assert im_b.norm.vcenter == pytest.approx(0.0)
        assert len(axes["b"].lines) == 2

        # Non-overlap & canvas containment across all axes plus figure-level footers.
        _assert_heatmap_layout_non_overlapping(fig, axes)
        renderer = fig.canvas.get_renderer()
        fig_bbox = fig.get_window_extent(renderer)
        footer_boxes = []
        for ft in fig.texts:
            if ft.get_gid() == pzl.fs._HEADER_GID or not ft.get_text().strip():
                continue
            fb = ft.get_window_extent(renderer)
            assert fb.x0 >= fig_bbox.x0 - 2.0 and fb.x1 <= fig_bbox.x1 + 2.0
            assert fb.y0 >= fig_bbox.y0 - 2.0 and fb.y1 <= fig_bbox.y1 + 2.0
            footer_boxes.append((ft.get_text().strip(), fb))
        assert len(footer_boxes) == 4
        for i, (t_i, b_i) in enumerate(footer_boxes):
            for t_j, b_j in footer_boxes[i + 1:]:
                assert not b_i.overlaps(b_j), f"overlapping Option B footers: {t_i!r} vs {t_j!r}"
    finally:
        pzl.plt.close(fig)

    out_dir = tmp_path / "real_optb"
    paths = pzl.render_option_b(outlier_path, surfaces_path, out_dir)
    out_text = capsys.readouterr().out
    assert {p.name for p in paths} == {f"{pzl.STEM_OPTION_B}.png", f"{pzl.STEM_OPTION_B}.pdf"}
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024
    _assert_pdf_omits_header(
        out_dir / f"{pzl.STEM_OPTION_B}.pdf",
        [pzl.TITLE_SURFACES, "RTX PRO 6000 Blackwell", "pass 10 block 47"],
    )

    if using_real:
        assert b_opt_data["z_ij"]["diag_med"] == pytest.approx(3488.0, abs=1e-2)
        assert b_opt_data["z_ij"]["diag_max"] == pytest.approx(4608.0, abs=1e-2)
        assert b_opt_data["z_ij"]["off_diag_med"] == pytest.approx(147.0, abs=1e-2)
        assert b_opt_data["marginals"]["ch_amax_med"] == pytest.approx(890.0, abs=1e-2)
        assert b_opt_data["marginals"]["frac_ch_gt_6x_med_pct"] == 0.0
        for expected_substr in ("diag med=3488.0", "max=4608.0", "off_diag med=147.0", "ch_amax med=890.0"):
            assert expected_substr in out_text
