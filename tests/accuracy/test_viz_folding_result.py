"""Tests for ``benchmarks/figures/viz_folding_result.py`` and ``resfold viz``."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

import numpy as np

from benchmarks.figures import viz_folding_result as viz
from src import cli


def _helix_coords(
    n: int,
    *,
    radius: float = 2.3,
    rise: float = 1.5,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    t = np.arange(n, dtype=np.float32)
    angle = t * (100.0 * math.pi / 180.0)
    x = radius * np.cos(angle) + offset[0]
    y = radius * np.sin(angle) + offset[1]
    z = rise * t + offset[2]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _write_ca_mmcif(
    path: Path,
    coords: np.ndarray,
    chains: list[str],
    res_ids: list[int],
    bfactors: list[float],
    *,
    res_names: list[str] | None = None,
    entry_id: str = "SYNTH",
) -> None:
    lines = [
        f"data_{entry_id}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    ent_map: dict[str, int] = {}
    rnames = res_names or ["ALA"] * len(coords)
    for idx, (xyz, ch, rid, bfac, rname) in enumerate(
        zip(coords, chains, res_ids, bfactors, rnames, strict=True), start=1
    ):
        eid = ent_map.setdefault(ch, len(ent_map) + 1)
        lines.append(
            f"ATOM {idx} C CA . {rname} {ch} {eid} {rid} ? "
            f"{float(xyz[0]):.3f} {float(xyz[1]):.3f} {float(xyz[2]):.3f} "
            f"1.00 {float(bfac):.2f} {rid} {ch} 1"
        )
    lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_viz_run_dir_multichain_pae_pdf_strip_and_html(tmp_path: Path):
    run_dir = tmp_path / "helix_run"
    run_dir.mkdir()
    c_a = _helix_coords(20, offset=(0.0, 0.0, 0.0))
    c_b = _helix_coords(20, offset=(12.0, 4.0, 5.0))
    coords = np.concatenate([c_a, c_b], axis=0)
    chains = ["A"] * 20 + ["B"] * 20
    res_ids = list(range(1, 21)) + list(range(1, 21))
    plddt = np.concatenate([np.linspace(95.0, 62.0, 20), np.linspace(45.0, 92.0, 20)]).astype(np.float32)

    pae = np.full((40, 40), 22.0, dtype=np.float32)
    pae[:20, :20] = 2.5
    pae[20:, 20:] = 3.2
    np.fill_diagonal(pae, 0.5)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1)).astype(np.float32)

    cif_path = run_dir / "top_model.cif"
    _write_ca_mmcif(cif_path, coords, chains, res_ids, plddt.tolist(), entry_id="HELIXDIMER")
    # Inject uppercase </SCRIPT> in a CIF comment line to verify XSS-safe JSON embedding.
    cif_path.write_text(cif_path.read_text(encoding="utf-8") + "\n# </SCRIPT><script>alert(1)</script>\n", encoding="utf-8")

    np.savez_compressed(
        run_dir / "viz_data.npz",
        ca_coords=coords,
        ca_plddt=plddt,
        ca_chains=np.array(chains, dtype=str),
        ca_res_idx=np.array(res_ids, dtype=np.int32),
        chain_breaks=np.array([20], dtype=np.int32),
        has_pae=np.array([1], dtype=np.int32),
        pae_map=pae,
        pae_stride=np.array([1], dtype=np.int32),
        dist_map=dist,
        dist_stride=np.array([1], dtype=np.int32),
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps({
            "target": "helix_dimer",
            "model": "af3",
            "arm": "resfold_mxfp8_head_mixed",
            "gpu_name": "NVIDIA RTX PRO 6000",
            "workload": {"samples": 2, "recycles": 3, "steps": 200},
            "confidence": {"mean_plddt": float(plddt.mean()), "ptm": 0.891, "iptm": 0.812},
            "wall_s": 14.2,
            "memory": {"peak_allocated_gib": 3.45},
            "top_cif": str(cif_path),
            "viz_data_npz": str(run_dir / "viz_data.npz"),
        }),
        encoding="utf-8",
    )

    rc = viz.main(["--run-dir", str(run_dir)])
    assert rc == 0

    viz_dir = run_dir / "viz"
    png_path = viz_dir / "fig-fold-overview.png"
    pdf_path = viz_dir / "fig-fold-overview.pdf"
    html_path = viz_dir / "structure_3d.html"

    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert pdf_path.is_file() and pdf_path.stat().st_size > 2_000
    assert pdf_path.read_bytes().startswith(b"%PDF-")

    if shutil.which("pdftotext"):
        txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
        assert "ResFold structure prediction:" not in txt
        assert "NVIDIA RTX PRO 6000" not in txt
        assert "Runtime telemetry:" not in txt
        assert "Scored residue" in txt and "Aligned residue" in txt

    html_text = html_path.read_text(encoding="utf-8")
    assert "helix_dimer" in html_text
    assert "</SCRIPT>" not in html_text
    assert "<script>alert(1)</script>" not in html_text
    assert '<script type="application/json" id="cif-data">' in html_text
    assert "lastPts" in html_text
    assert "syncCanvasSize" in html_text
    if shutil.which("node"):
        m = re.search(r"<script>\n([\s\S]*?)\n  </script>", html_text)
        assert m is not None
        js_file = tmp_path / "check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        subprocess.run(["node", "--check", str(js_file)], check=True)


def test_viz_reference_symmetry_shifted_chains_and_multimodel_nmr(tmp_path: Path, capsys):
    # 1. Swapped homodimer (identical sequences in A & B, but coordinates swapped between A and B).
    c_a = _helix_coords(18, offset=(0.0, 0.0, 0.0))
    c_b = _helix_coords(18, offset=(14.0, 3.0, -4.0))
    pred_cif = tmp_path / "homo_pred.cif"
    ref_cif = tmp_path / "homo_ref.cif"
    _write_ca_mmcif(
        pred_cif,
        np.concatenate([c_a, c_b]),
        ["A"] * 18 + ["B"] * 18,
        list(range(1, 19)) * 2,
        [91.0] * 36,
    )
    _write_ca_mmcif(
        ref_cif,
        np.concatenate([c_b, c_a]),  # B and A coords swapped vs pred
        ["A"] * 18 + ["B"] * 18,
        list(range(1, 19)) * 2,
        [12.0] * 36,
    )
    rc = viz.main(["--cif", str(pred_cif), "--reference", str(ref_cif), "--out-dir", str(tmp_path / "viz_homo")])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "CA RMSD=0.00 A" in txt and "CA lDDT=1.000" in txt

    # 2. Shifted heterodimer (pred chains A, B with distinct sequences vs ref chains B, C).
    seq_u = ["GLY"] * 14
    seq_v = ["TRP"] * 16
    cu = _helix_coords(14, offset=(0.0, 0.0, 0.0))
    cv = _helix_coords(16, offset=(11.0, -5.0, 2.0))
    pred_het = tmp_path / "het_pred.cif"
    ref_het = tmp_path / "het_ref.cif"
    _write_ca_mmcif(
        pred_het,
        np.concatenate([cu, cv]),
        ["A"] * 14 + ["B"] * 16,
        list(range(1, 15)) + list(range(1, 17)),
        [88.0] * 30,
        res_names=seq_u + seq_v,
    )
    # Apply rotation + shift and relabel A->B, B->C
    theta = math.radians(120.0)
    rot = np.array(
        [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    shift = np.array([15.0, -9.0, 4.0], dtype=np.float32)
    _write_ca_mmcif(
        ref_het,
        np.concatenate([cu, cv]) @ rot + shift,
        ["B"] * 14 + ["C"] * 16,
        list(range(1, 15)) + list(range(1, 17)),
        [10.0] * 30,
        res_names=seq_u + seq_v,
    )
    rc_het = cli.main(["viz", "--cif", str(pred_het), "--reference", str(ref_het), "--out-dir", str(tmp_path / "viz_het")])
    assert rc_het == 0
    txt_het = capsys.readouterr().out
    assert "CA RMSD=0.00 A" in txt_het and "CA lDDT=1.000" in txt_het

    # 3. Multi-model NMR reference keeps only model 1.
    nmr_lines = [
        line.replace(" 1", " 2") if line.startswith("ATOM") else line
        for line in ref_het.read_text(encoding="utf-8").splitlines()
        if line.startswith("ATOM")
    ]
    nmr_ref = tmp_path / "nmr_ref.cif"
    base_txt = ref_het.read_text(encoding="utf-8").rstrip("\n#\n")
    nmr_ref.write_text(base_txt + "\n" + "\n".join(nmr_lines) + "\n#\n", encoding="utf-8")
    info_nmr = viz._align_reference(pred_het, nmr_ref, np.concatenate([cu, cv]))
    assert info_nmr is not None
    assert info_nmr["ref_coords"].shape == (30, 3)


def test_parse_ca_mixed_polymers_ins_codes_mse_and_long_distance_axes(tmp_path: Path):
    # Fractional 0..1 B-factors, mixed protein + DNA + insertion codes + HETATM MSE.
    mixed_cif = tmp_path / "mixed.cif"
    mixed_cif.write_text(
        "\n".join([
            "data_MIXED",
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 C CA . ALA A 1 . ? 0.000 0.000 0.000 1.00 0.92 100 A 1",
            "ATOM 2 C CA . GLY A 1 . A 3.800 0.000 0.000 1.00 0.85 100 A 1",
            "HETATM 3 C CA . MSE A 1 . ? 7.600 0.000 0.000 1.00 0.78 101 A 1",
            "ATOM 4 P P . DA B 2 1 ? 15.000 2.000 1.000 1.00 0.65 1 B 1",
            "ATOM 5 C \"C4'\" . DA B 2 1 ? 15.500 2.500 1.200 1.00 0.72 1 B 1",
            "#",
        ]) + "\n",
        encoding="utf-8",
    )
    parsed = viz.parse_ca_from_cif(mixed_cif)
    assert parsed["ca_coords"].shape == (4, 3)  # 100, 100A, MSE(101), DA(B:1) using C4' over P
    assert parsed["ca_chains"].tolist() == ["A", "A", "A", "B"]
    assert parsed["cif_plddt_scale"] == 100.0
    assert np.allclose(parsed["ca_plddt"], [92.0, 85.0, 78.0, 72.0], atol=1e-2)

    out_mix = tmp_path / "viz_mix"
    assert viz.main(["--cif", str(mixed_cif), "--out-dir", str(out_mix)]) == 0
    if shutil.which("pdftotext"):
        txt = subprocess.check_output(["pdftotext", str(out_mix / "fig-fold-overview.pdf"), "-"], text=True)
        assert "Residue index" in txt
        assert "Scored residue" not in txt
        assert "Aligned residue" not in txt
    html_txt = (out_mix / "structure_3d.html").read_text(encoding="utf-8")
    assert '"plddtScale": 100.0' in html_txt

    # Long structure N=600 -> dist_stride=2, 300x300 downsampled distance matrix.
    c_long = _helix_coords(600)
    long_cif = tmp_path / "long600.cif"
    _write_ca_mmcif(long_cif, c_long, ["A"] * 600, list(range(1, 601)), [82.0] * 600)
    parsed_long = viz.parse_ca_from_cif(long_cif)
    assert parsed_long["dist_stride"] == 2
    assert parsed_long["dist_map"].shape == (300, 300)
    assert viz.main(["--cif", str(long_cif), "--no-html", "--out-dir", str(tmp_path / "viz_long")]) == 0


def test_viz_no_html_and_error_exits(tmp_path: Path):
    coords = _helix_coords(12)
    pred_cif = tmp_path / "mini.cif"
    _write_ca_mmcif(pred_cif, coords, ["A"] * 12, list(range(1, 13)), [85.0] * 12)

    out_no_html = tmp_path / "no_html"
    rc = viz.main(["--cif", str(pred_cif), "--no-html", "--out-dir", str(out_no_html)])
    assert rc == 0
    assert (out_no_html / "fig-fold-overview.png").is_file()
    assert (out_no_html / "fig-fold-overview.pdf").is_file()
    assert not (out_no_html / "structure_3d.html").exists()

    assert viz.main(["--cif", str(tmp_path / "missing.cif")]) == 2
    assert viz.main(["--run-dir", str(tmp_path / "missing_dir")]) == 2
    assert viz.main(["--cif", str(pred_cif), "--reference", str(tmp_path / "missing_ref.cif")]) == 2
